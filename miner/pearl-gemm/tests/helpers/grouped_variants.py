"""Problems and launches shared by the SM100 ``grouped_mixed_gemm`` variant tests:
prefill routing tables read by index, constant-block (``store_rows``) launches
over ``[A_real ; A_pad]`` and the in-GEMM route with its host reference tables."""

import torch

from pearl_gemm.grouped_fp8_gemm._kernel import peel_flag_words
from pearl_gemm.grouped_mixed_gemm import GemmRoute, Prologue, SwiGLU
from pearl_gemm.protocol_constants import R
from tests.helpers.grouped_mixed import (
    a_side,
    b_side,
    launch,
    pinned,
    ragged_ops,
    segment_table,
)

B_SIDE = ("b_prime", "b_peel", "inv_alpha_b", "m_indptr", "m_valid", "max_m")

# The SM100 tiles that take indexed A (no N pair).
PINNED = {
    "2cta": lambda: pinned(2, 256),
    "1sm-64x128": lambda: pinned(1, 128, 64),
    "1sm-128x128": lambda: pinned(1, 128),
    "1sm-128x256": lambda: pinned(1, 256),
}


# -- prefill routing tables read by index ----------------------------------------

# Rows per expert: empty, below one gather4, ragged around 64/128/256-row
# tiles (rows past an expert read as zeros on the indexed side and as the
# next expert's rows on the copy), and several whole 2-CTA tiles.
COUNTS = (0, 1, 3, 5, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300, 513, 2, 0, 90)


def indexed_operands(index, rows, groups, n, k, g):
    """Sources of ``rows`` rows, their copies permuted by ``index`` and the B side."""
    src = a_side(rows, k, g)
    ops = {}
    for side, name in (("a", "a"), ("peel", "a_peel"), ("alpha", "alpha_a")):
        ops[f"{side}_src"] = src[name]
        ops[f"{side}_mat"] = src[name][index].contiguous()
    return {**ops, "a_rows": index.to(torch.int32), **b_side(groups, n, k, g)}


def prefill_problem(tokens, n, k, seed=5, counts=COUNTS):
    """A prefill routing table: each expert's distinct tokens, ascending."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    blocks = [torch.randperm(tokens, generator=g, device="cuda")[:c].sort().values for c in counts]
    sizes = torch.tensor(counts)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), sizes.cumsum(0)]).to(torch.int32)
    index = torch.cat(blocks).to(torch.int32).long()
    return {
        **indexed_operands(index, tokens, len(counts), n, k, g),
        "m_indptr": indptr.cuda(),
        "m_valid": sizes.to(torch.int32).cuda(),
        "cum_m": int(indptr[-1]),
        "max_m": int(sizes.max()),
        "n": n,
        "k": k,
    }


def problem_ops(p, indexed: bool):
    """``p``'s launch operands: the sources (read by index) or their permuted copies."""
    src = "src" if indexed else "mat"
    return {
        "a": p[f"a_{src}"],
        "a_peel": p[f"peel_{src}"],
        "alpha_a": p[f"alpha_{src}"],
        **{name: p[name] for name in B_SIDE},
    }


def serve(p, config, *, indexed, swiglu=False, fp8=False, **lottery):
    """The output (and FP8 group scales) of one launch over sentinel-filled
    buffers; ``lottery``: ``launch``'s ``record_hits`` / ``unmined``."""
    cum_m, n = p["cum_m"], p["n"]
    width = n // 2 if swiglu else n
    if fp8:
        out = torch.full((cum_m, width), 7, dtype=torch.uint8, device="cuda").view(
            torch.float8_e4m3fn
        )
    else:
        out = torch.full((cum_m, width), -3.0, dtype=torch.bfloat16, device="cuda")
    scales = torch.full((cum_m, n // 256), -1.0, device="cuda") if fp8 else None
    launch(
        problem_ops(p, indexed),
        SwiGLU(out, scales) if swiglu else out,
        config,
        rows=p["a_rows"] if indexed else None,
        **lottery,
    )
    return out, scales


def assert_same(got, want, fp8=False):
    assert torch.equal(got[0].view(torch.uint8), want[0].view(torch.uint8))
    if fp8:
        assert torch.equal(got[1].view(torch.int32), want[1].view(torch.int32))


# -- constant-block launches over [A_real ; A_pad] --------------------------------

EXPERT_BASE = 40
BLOCK_ROWS = 256


def pad_key(e: int) -> bytes:
    return bytes(range(e + 64, e + 96))


def padded_problem(real_counts, n, k, seed=11, *, pad_credited=True):
    """Each expert's block is its real rows (rounded up to lottery tiles,
    filler rows repeating its last token) then pad rows filling one 256-row
    block (at most 256 real rows), read by index from ``[A_real ; A_pad]``; the
    real segment is never credited (``valid`` 0), the pad segment is unless
    ``pad_credited`` is off. Group ``e``'s hits name expert ``EXPERT_BASE + e``
    and its pad segment hashes under ``pad_key(e)``."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    t, real_rows, lt = BLOCK_ROWS, 300, 4
    indptr, a_rows, store_rows, segs = [0], [], [], []
    for e, r in enumerate(real_counts):
        rr = -(-r // lt) * lt
        assert rr <= t, "one constant block per expert"
        pad = t - rr
        tokens = torch.randperm(real_rows, generator=g, device="cuda")[:r].sort().values.tolist()
        filler = [tokens[-1] if tokens else 0] * (rr - r)
        a_rows += tokens + filler + [real_rows + j for j in range(pad)]
        base = indptr[-1]
        key_real = bytes(range(e, e + 32))
        segs.append(
            [(base, rr, 0, key_real), (base + rr, pad, pad if pad_credited else 0, pad_key(e))]
        )
        store_rows.append(r)
        indptr.append(base + t)
    groups = len(real_counts)
    index = torch.tensor(a_rows, dtype=torch.int64, device="cuda")
    m_indptr = torch.tensor(indptr, dtype=torch.int32, device="cuda")
    return {
        **indexed_operands(index, real_rows + t, groups, n, k, g),
        "m_indptr": m_indptr,
        "m_valid": m_indptr[1:] - m_indptr[:-1],
        "segments": segment_table(
            indptr, segs, tile_rows=lt, experts=[EXPERT_BASE + e for e in range(groups)]
        ).cuda(),
        "store_rows": torch.tensor(store_rows, dtype=torch.int32, device="cuda"),
        "cum_m": indptr[-1],
        "max_m": t,
        "n": n,
        "k": k,
    }


def padded_launch(p, config, *, indexed: bool, peel=None, flags=None, signal=None):
    """The constant-block launch (mining only the experts with stored rows), at
    threshold 0 (no hit), or into ``signal`` at the all-ones threshold (every
    credited tile wins; one publishes). ``peel`` (with ``flags``): the in-launch
    peel."""
    out = torch.full((p["cum_m"], p["n"]), -1.0, dtype=torch.bfloat16, device="cuda")
    return launch(
        problem_ops(p, indexed),
        out,
        config,
        pow_key=torch.zeros(32, dtype=torch.uint8, device="cuda"),
        threshold=0 if signal is None else 0xFF,
        signal=signal,
        rows=p["a_rows"] if indexed else None,
        segments=p["segments"],
        store_rows=p["store_rows"],
        prologue=None if peel is None else Prologue(flags, peel=peel),
    )


# -- the in-GEMM route ---------------------------------------------------------------

# 32 local of 256 global experts, a 4096-wide gate/up (I = 2048).
E, G, TOP_K, N, K = 32, 256, 8, 4096, 2048
BLOCK = 256  # rows per expert block
REAL, D_REAL = 512, 4096  # both pad planes' first source rows
TILE_ROWS = 4  # lottery tile rows
# A dropped route's launch row in ``down_positions``: past every launch row.
DROPPED = 0x3FFFFFFF
# The tables a GemmRoute carries for the launch to write.
ROUTE_TABLES = (
    "pad_valid",
    "down_segments",
    "down_a_rows",
    "down_positions",
    "ordered",
    "routed_indptr",
)
I32 = {"dtype": torch.int32, "device": "cuda"}


def _canonical_row(row: list[int], id_map: list[int]) -> list[int]:
    """A router row's local experts (``E``: not local); a row naming an id
    off the map or repeating a local expert routes to ``0..top_k-1``."""
    local = [id_map[v] for v in row]  # -1 reads the map's last entry
    real = [x for x in local if x < E]
    if any(not 0 <= x <= E for x in local) or len(set(real)) != len(real):
        return list(range(len(row)))
    return local


def _records(base: int, rr: int, pad: int, e: int, key: torch.Tensor) -> list[int]:
    """An expert's two segments: its routed rows (never credited), then its pad rows."""
    return [base, rr, 0, e, *[0] * 8, base + rr, pad, pad, e, *key.view(torch.int32).tolist()]


def route_tables(ids, id_map, key, d_key) -> dict:
    """The tables (and overflow count) the route writes for router ``ids``."""
    rows = ids.shape[0]
    imap = id_map.cpu().tolist()
    routed: list[list[tuple[int, int]]] = [[] for _ in range(E)]
    overflow = 0
    for t, row in enumerate(ids.cpu().tolist()):
        for j, x in enumerate(_canonical_row(row, imap)):
            if x < E and len(routed[x]) < BLOCK:
                routed[x].append((t, t * TOP_K + j))
            else:
                overflow += x < E
    segments = [2 * e for e in range(E + 1)]
    d_segments = list(segments)
    a_rows, d_a_rows = [], []
    ordered = [0] * (rows * TOP_K)
    positions = [DROPPED] * (rows * TOP_K)
    indptr, store, pad_valid = [0], [], []
    for e, found in enumerate(routed):
        r = len(found)
        rr = -(-r // TILE_ROWS) * TILE_ROWS
        pad, base, lo = BLOCK - rr, e * BLOCK, indptr[-1]
        tokens = [t for t, _ in found]
        a_rows += tokens + tokens[-1:] * (rr - r) + [REAL + j for j in range(pad)]
        own = [base + j for j in range(r)]
        d_a_rows += own + own[-1:] * (rr - r) + [D_REAL + j for j in range(pad)]
        for j, (_, slot) in enumerate(found):
            ordered[lo + j] = base + j
            positions[slot] = base + j
        segments += _records(base, rr, pad, e, key)
        d_segments += _records(base, rr, pad, e, d_key)
        indptr.append(lo + r)
        store.append(r)
        pad_valid.append(0 if r == 0 else pad)
    tables = {
        "segments": segments,
        "a_rows": a_rows,
        "store_rows": store,
        "pad_valid": pad_valid,
        "down_segments": d_segments,
        "down_a_rows": d_a_rows,
        "down_positions": positions,
        "ordered": ordered,
        "routed_indptr": indptr,
    }
    want = {k: torch.tensor(v, dtype=torch.int32, device="cuda") for k, v in tables.items()}
    want["overflow"] = overflow
    return want


def route_case(tokens: int, seed: int, *, empty=(), hot: int = 0) -> dict:
    """Router ids in a packed dispatch row (a row stride past 8, as the
    gathered rows carry them) and the launch operands. ``empty`` experts draw
    no routes; the first ``hot`` tokens route local expert 0. Row 3 repeats an
    expert (malformed: it routes to 0..7) and row 5 is a CUDA-graph padding
    row (-1: routed nowhere)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, G, generator=g, device="cuda")
    scores[:, list(empty)] = -1.0
    scores[:hot, 0] = 2.0
    ids = scores.topk(TOP_K, dim=1).indices.int()
    if tokens > 5:
        ids[3, 1] = ids[3, 0]
        ids[5] = -1
    packed = torch.zeros(tokens, 16, dtype=torch.int32, device="cuda")
    packed[:, 4:12] = ids

    def rand_bytes() -> torch.Tensor:
        return torch.randint(0, 256, (32,), dtype=torch.uint8, device="cuda", generator=g)

    p = {
        "packed": packed,
        "ids": packed[:, 4:12],
        "id_map": torch.cat((torch.arange(E), torch.full((G - E + 1,), E))).cuda().int(),
        "key": rand_bytes(),
        "d_key": rand_bytes(),
        # Constant expert blocks over the source rows ``[A_real ; A_pad]``.
        "ops": ragged_ops([BLOCK] * E, N, K, generator=g, a_rows=REAL + BLOCK),
        "flags": torch.zeros(peel_flag_words(E), dtype=torch.int32, device="cuda"),
    }
    p["ops"]["a_peel"][:, :R] = 0  # zero-nonce pad rows: the zero peel head
    return p


def route_gemm(p, *, a_rows, rows: int = E * BLOCK, **layout) -> torch.Tensor:
    """A launch on the unpaired 2-CTA tile (128-row CTAs, 256 wide, no N pair)
    over ``p``'s source rows read by ``a_rows``."""
    out = torch.full((rows, N), -1.0, dtype=torch.bfloat16, device="cuda")
    pow_key = torch.zeros(32, dtype=torch.uint8, device="cuda")
    config = pinned(2, 256, ltile_rows=TILE_ROWS, ltile_cols=64)
    return launch(
        p["ops"], out, config, pow_key=pow_key, rows=a_rows, zero_peel_head=True, **layout
    )


def route_launch(p, segments, a_rows, store_rows, *, route=None, peel=None):
    """The launch over given tables, or (``route``) over the tables it routes
    itself into them; ``peel``: its in-launch peel."""
    prologue = None if route is None and peel is None else Prologue(p["flags"], peel, route)
    return route_gemm(p, a_rows=a_rows, segments=segments, store_rows=store_rows, prologue=prologue)


def poisoned_route(p, want) -> tuple[GemmRoute, tuple[torch.Tensor, ...]]:
    """The route and the ``segments`` / ``a_rows`` / ``store_rows`` it writes,
    every table poisoned first."""
    tokens = p["ids"].shape[0]

    def poisoned(name: str) -> torch.Tensor:
        return torch.full_like(want[name], -9)

    route = GemmRoute(
        ids=p["ids"],
        id_map=p["id_map"],
        pad_key=p["key"].view(torch.int32),
        down_key=p["d_key"].view(torch.int32),
        real_rows=REAL,
        down_real_rows=D_REAL,
        pad_valid=poisoned("pad_valid"),
        down_segments=poisoned("down_segments"),
        down_a_rows=poisoned("down_a_rows"),
        down_positions=poisoned("down_positions"),
        ordered=poisoned("ordered"),
        routed_indptr=poisoned("routed_indptr"),
        overflow=torch.zeros(1, dtype=torch.int32, device="cuda") if tokens > 256 else None,
    )
    return route, (poisoned("segments"), poisoned("a_rows"), poisoned("store_rows"))


def assert_tables(route: GemmRoute, tables, want) -> None:
    got = dict(zip(("segments", "a_rows", "store_rows"), tables, strict=True))
    got.update((name, getattr(route, name)) for name in ROUTE_TABLES)
    for name, tensor in got.items():
        assert torch.equal(tensor, want[name]), name
    if route.overflow is not None:
        assert int(route.overflow) == want["overflow"]
    else:
        assert want["overflow"] == 0


def assert_stored(got, ref, want, *, exact: bool = True) -> None:
    """Every expert's stored rows equal the reference launch's (bit for bit, or
    to bf16 rounding when not ``exact``) and no pad row is stored; an expert
    without routed rows (not mined) stores nothing."""
    for e, stored in enumerate(want["store_rows"].tolist()):
        block = got[BLOCK * e : BLOCK * (e + 1)]
        assert bool((block[stored:] == -1.0).all()), f"expert {e} stored a pad row"
        rows = slice(BLOCK * e, BLOCK * e + stored)
        if exact:
            assert torch.equal(got[rows].view(torch.int16), ref[rows].view(torch.int16)), e
        else:
            torch.testing.assert_close(got[rows].float(), ref[rows].float(), rtol=2e-2, atol=2e-2)
        if stored == 0:
            assert bool((block == -1.0).all()), e
