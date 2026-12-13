"""``grouped_mixed_gemm(route=GemmRoute(...))``: a segmented launch routing its
gathered rows itself (SM100, the unpaired 2-CTA tile over constant 256-row
expert blocks).

The reference is :func:`_route_tables`, built on the host from the router ids
alone. At every token count (one block per expert up to 256 tokens, the
512-row variant past it) the launch writes exactly its tables -- ``a_rows``,
``segments``, ``store_rows``, ``pad_valid``, ``ordered``, ``routed_indptr``
and the down launch's ``down_segments`` / ``down_a_rows`` /
``down_positions`` -- and its overflow count, stores the rows of the launch
over the reference tables bit for bit, and leaves its launch flags zero. Its
``down_flags`` carry each expert's stored tiles and the tables-ready word to
an early ``down_rows``, which zeroes them again.
"""

import pytest
import torch

from pearl_gemm import GroupedMixedGemmConfig
from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.down_rows import DownRowsEarly, down_rows
from pearl_gemm.grouped_fp8_gemm._kernel import (
    early_done_word,
    peel_flag_words,
    stored_ready_words,
    tables_ready_word,
)
from pearl_gemm.grouped_mixed_gemm import GemmRoute
from pearl_gemm.protocol_constants import R
from tests.helpers.grouped_mixed import launch, pinned

pytestmark = pytest.mark.skipif(
    arch_of() is not Arch.SM100, reason="the in-GEMM route is SM100-only"
)

# 32 local of 256 global experts, a 4096-wide gate/up (I = 2048).
_E, _G, _TOP_K, _N, _K = 32, 256, 8, 4096, 2048
_BLOCK = 256  # rows per expert block (const_blocks)
_REAL, _D_REAL = 512, 4096  # both pad planes' first source rows
_TILE_ROWS = 4  # lottery tile rows
_SEG_WORDS = 12
# A dropped route's launch row in ``down_positions``: past every launch row.
_DROPPED = 0x3FFFFFFF
_TOKENS = [1, 256, 257, 512]
# The tables a GemmRoute carries for the launch to write.
_ROUTE_TABLES = (
    "pad_valid",
    "down_segments",
    "down_a_rows",
    "down_positions",
    "ordered",
    "routed_indptr",
)
_I32 = {"dtype": torch.int32, "device": "cuda"}


def _canonical_row(row: list[int], id_map: list[int]) -> list[int]:
    """A router row's local experts (``_E``: not local); a row naming an id
    off the map or repeating a local expert routes to ``0..top_k-1``."""
    local = [id_map[v] for v in row]  # -1 reads the map's last entry
    real = [x for x in local if x < _E]
    if any(not 0 <= x <= _E for x in local) or len(set(real)) != len(real):
        return list(range(len(row)))
    return local


def _records(base: int, rr: int, pad: int, e: int, key: torch.Tensor) -> list[int]:
    """An expert's two segments: its routed rows (never credited), then its pad rows."""
    return [base, rr, 0, e, *[0] * 8, base + rr, pad, pad, e, *key.view(torch.int32).tolist()]


def _route_tables(ids, id_map, key, d_key, *, active: bool = True) -> dict:
    """The tables (and overflow count) the route writes for router ``ids``."""
    rows = ids.shape[0]
    imap = id_map.cpu().tolist()
    routed: list[list[tuple[int, int]]] = [[] for _ in range(_E)]
    overflow = 0
    for t, row in enumerate(ids.cpu().tolist()):
        for j, x in enumerate(_canonical_row(row, imap)):
            if x < _E and len(routed[x]) < _BLOCK:
                routed[x].append((t, t * _TOP_K + j))
            else:
                overflow += x < _E
    segments = [2 * e for e in range(_E + 1)]
    d_segments = list(segments)
    a_rows, d_a_rows = [], []
    ordered = [0] * (rows * _TOP_K)
    positions = [_DROPPED] * (rows * _TOP_K)
    indptr, store, pad_valid = [0], [], []
    for e, found in enumerate(routed):
        r = len(found)
        rr = -(-r // _TILE_ROWS) * _TILE_ROWS
        pad, base, lo = _BLOCK - rr, e * _BLOCK, indptr[-1]
        tokens = [t for t, _ in found]
        a_rows += tokens + tokens[-1:] * (rr - r) + [_REAL + j for j in range(pad)]
        own = [base + j for j in range(r)]
        d_a_rows += own + own[-1:] * (rr - r) + [_D_REAL + j for j in range(pad)]
        for j, (_, slot) in enumerate(found):
            ordered[lo + j] = base + j
            positions[slot] = base + j
        segments += _records(base, rr, pad, e, key)
        d_segments += _records(base, rr, pad, e, d_key)
        indptr.append(lo + r)
        store.append(r)
        pad_valid.append(0 if active and r == 0 else pad)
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


def _case(tokens: int, seed: int, *, empty=(), hot: int = 0) -> dict:
    """Router ids in a packed dispatch row (a row stride past 8, as the
    gathered rows carry them) and the launch operands. ``empty`` experts draw
    no routes; the first ``hot`` tokens route local expert 0. Row 3 repeats an
    expert (malformed: it routes to 0..7) and row 5 is a CUDA-graph padding
    row (-1: routed nowhere)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, _G, generator=g, device="cuda")
    scores[:, list(empty)] = -1.0
    scores[:hot, 0] = 2.0
    ids = scores.topk(_TOP_K, dim=1).indices.int()
    if tokens > 5:
        ids[3, 1] = ids[3, 0]
        ids[5] = -1
    packed = torch.zeros(tokens, 16, dtype=torch.int32, device="cuda")
    packed[:, 4:12] = ids
    rows = _REAL + _BLOCK

    def rand_bytes() -> torch.Tensor:
        return torch.randint(0, 256, (32,), dtype=torch.uint8, device="cuda", generator=g)

    p = {
        "packed": packed,
        "ids": packed[:, 4:12],
        "id_map": torch.cat((torch.arange(_E), torch.full((_G - _E + 1,), _E))).cuda().int(),
        "key": rand_bytes(),
        "d_key": rand_bytes(),
        "a": (torch.randn(rows, _K, generator=g, device="cuda") * 0.1).to(torch.float8_e4m3fn),
        "b": (torch.randn(_E, _N, _K, generator=g, device="cuda") * 0.1).to(torch.float8_e4m3fn),
        "peel": torch.randn(rows, 2 * R, generator=g, device="cuda").to(torch.bfloat16) * 0.1,
        "b_peel": torch.randn(_E, _N, 2 * R, generator=g, device="cuda").to(torch.bfloat16) * 0.1,
        "alpha": (torch.rand(rows, generator=g, device="cuda") + 0.5).to(torch.bfloat16),
        "inv_b": torch.reciprocal(torch.rand(_E, _N, generator=g, device="cuda") + 0.5),
        "flags": torch.zeros(peel_flag_words(_E), dtype=torch.int32, device="cuda"),
    }
    p["peel"][:, :R] = 0  # zero-nonce pad rows and peel_zero_head
    return p


def _config() -> GroupedMixedGemmConfig:
    """The unpaired 2-CTA tile: 128-row CTAs, 256 wide, no N pair."""
    return pinned(2, 256, ltile_rows=_TILE_ROWS, ltile_cols=64)


def _gemm(p, rows: int = _E * _BLOCK, **features) -> torch.Tensor:
    ops = {
        "a": p["a"],
        "b_prime": p["b"],
        "a_peel": p["peel"],
        "b_peel": p["b_peel"],
        "alpha_a": p["alpha"],
        "inv_alpha_b": p["inv_b"],
        "m_indptr": torch.arange(0, (_E + 1) * _BLOCK, _BLOCK, **_I32),
        "m_valid": torch.full((_E,), _BLOCK, **_I32),
        "max_m": _BLOCK,
    }
    out = torch.full((rows, _N), -1.0, dtype=torch.bfloat16, device="cuda")
    pow_key = torch.zeros(32, dtype=torch.uint8, device="cuda")
    return launch(
        ops, out, _config(), pow_key=pow_key, peel_zero_head=True, const_blocks=True, **features
    )


def _launch(p, segments, a_rows, store_rows, *, route=None, down_flags=None, active=True):
    return _gemm(
        p,
        segments=segments,
        a_rows=a_rows,
        store_rows=store_rows,
        route=route,
        launch_flags=None if route is None else p["flags"],
        active_experts=active,
        down_flags=down_flags,
    )


def _route(p, want) -> tuple[GemmRoute, tuple[torch.Tensor, ...]]:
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
        real_rows=_REAL,
        down_real_rows=_D_REAL,
        pad_valid=poisoned("pad_valid"),
        down_segments=poisoned("down_segments"),
        down_a_rows=poisoned("down_a_rows"),
        down_positions=poisoned("down_positions"),
        ordered=poisoned("ordered"),
        routed_indptr=poisoned("routed_indptr"),
        overflow=torch.zeros(1, dtype=torch.int32, device="cuda") if tokens > 256 else None,
    )
    return route, (poisoned("segments"), poisoned("a_rows"), poisoned("store_rows"))


def _assert_tables(route: GemmRoute, tables, want) -> None:
    got = dict(zip(("segments", "a_rows", "store_rows"), tables, strict=True))
    got.update((name, getattr(route, name)) for name in _ROUTE_TABLES)
    for name, tensor in got.items():
        assert torch.equal(tensor, want[name]), name
    if route.overflow is not None:
        assert int(route.overflow) == want["overflow"]
    else:
        assert want["overflow"] == 0


def _assert_stored(got, ref, want, *, active: bool = True) -> None:
    """Every expert's stored rows equal the reference launch's bit for bit and
    no pad row is stored; under active experts an expert without routed rows
    stores nothing."""
    for e, stored in enumerate(want["store_rows"].tolist()):
        block = got[_BLOCK * e : _BLOCK * (e + 1)]
        assert bool((block[stored:] == -1.0).all()), f"expert {e} stored a pad row"
        rows = slice(_BLOCK * e, _BLOCK * e + stored)
        assert torch.equal(got[rows].view(torch.int16), ref[rows].view(torch.int16)), e
        if active and stored == 0:
            assert bool((block == -1.0).all()), e


def _early_down_rows(out, route: GemmRoute, store_rows, down_flags) -> tuple[torch.Tensor, ...]:
    """The down rows of the routed slots, started early on the route launch's
    ``down_flags`` (its stored tiles and tables-ready word)."""
    tword, dword = tables_ready_word(_E), early_done_word(_E)
    codes = torch.empty(out.shape[0], _N // 2, dtype=torch.float8_e4m3fn, device="cuda")
    alpha = torch.empty(out.shape[0], dtype=torch.bfloat16, device="cuda")
    down_rows(
        out,
        route.routed_indptr[-1:],
        route.ordered,
        None,
        (codes, None, alpha),
        early=DownRowsEarly(
            stored=stored_ready_words(down_flags, _E),
            tables=down_flags[tword : tword + 1],
            store_rows=store_rows,
            done=down_flags[dword : dword + 1],
            w13_n_tiles=_N // 256,
        ),
        blocks=route.routed_indptr,
    )
    torch.cuda.synchronize()
    return codes, alpha


@pytest.mark.parametrize("tokens", _TOKENS)
def test_route_writes_the_reference_tables_and_signals_the_down_rows(tokens):
    """The route's tables and overflow count are the reference's, its stored
    rows those of the launch over the reference tables, launch after launch
    (the flags it leaves zero are reused). Its ``down_flags`` count each
    expert's stored tiles and raise the tables word; the early ``down_rows``
    over them reads the same rows as a plain ``down_rows`` and zeroes them."""
    p = _case(tokens, 100 + tokens, empty=(12, 19, 27))
    want = _route_tables(p["ids"], p["id_map"], p["key"], p["d_key"])
    assert all(int(want["store_rows"][e]) == 0 for e in (12, 19, 27))
    ref = _launch(p, want["segments"], want["a_rows"], want["store_rows"])
    route, tables = _route(p, want)
    down_flags = torch.zeros(peel_flag_words(_E), dtype=torch.int32, device="cuda")
    for _ in range(2):
        got = _launch(p, *tables, route=route, down_flags=down_flags)
        assert not p["flags"].any()
        _assert_tables(route, tables, want)
        _assert_stored(got, ref, want)

        stored = stored_ready_words(down_flags, _E)
        assert torch.equal(stored, (_N // 256) * ((want["store_rows"] + 127) // 128))
        assert int(down_flags[tables_ready_word(_E)]) == _E
        early = _early_down_rows(got, route, tables[2], down_flags)
        assert not down_flags.any()
        codes, alpha = (torch.empty_like(t) for t in early)
        down_rows(got, route.routed_indptr[-1:], route.ordered, None, (codes, None, alpha),
                  blocks=route.routed_indptr)  # fmt: skip
        torch.cuda.synchronize()
        for e, routed in enumerate(want["store_rows"].tolist()):
            rows = slice(_BLOCK * e, _BLOCK * e + routed)
            assert torch.equal(early[0][rows].view(torch.uint8), codes[rows].view(torch.uint8))
            assert torch.equal(early[1][rows], alpha[rows])


def test_every_expert_mines_without_active_experts():
    """Without ``active_experts`` an expert with no routed rows still mines its
    whole block of pad rows (``pad_valid`` the full block)."""
    p = _case(64, 7, empty=(20, 31))
    want = _route_tables(p["ids"], p["id_map"], p["key"], p["d_key"], active=False)
    assert int(want["pad_valid"][20]) == _BLOCK
    ref = _launch(p, want["segments"], want["a_rows"], want["store_rows"], active=False)
    route, tables = _route(p, want)
    got = _launch(p, *tables, route=route, active=False)
    _assert_tables(route, tables, want)
    _assert_stored(got, ref, want, active=False)


def test_an_overflowing_expert_keeps_its_block_and_drops_the_rest():
    """Past 256 tokens an expert routing ~300 of 512 tokens keeps its block's
    first 256 routes in token order; its later routes read as dropped in
    ``down_positions`` and the overflow word counts them, adding to what it
    held (the launch never resets it)."""
    p = _case(512, 9, hot=300)
    want = _route_tables(p["ids"], p["id_map"], p["key"], p["d_key"])
    assert int(want["store_rows"][0]) == _BLOCK and want["overflow"] >= 300 - _BLOCK
    ref = _launch(p, want["segments"], want["a_rows"], want["store_rows"])
    route, tables = _route(p, want)
    got = _launch(p, *tables, route=route)
    _assert_tables(route, tables, want)
    _assert_stored(got, ref, want)
    local = (p["id_map"][p["ids"].long()] < _E).reshape(-1)
    dropped = route.down_positions == _DROPPED
    assert int((dropped & local).sum()) == want["overflow"]
    _launch(p, *tables, route=route)
    assert int(route.overflow) == 2 * want["overflow"]


_FLAG_WORDS = peel_flag_words(_E)
# Each case's operand change (from the valid 64-token route launch) and its error.
_INVALID = {
    "not-a-gemm-route": (lambda p, r, t: {"route": tuple(r)}, "route must be a GemmRoute"),
    "unsegmented": (
        lambda p, r, t: {"segments": None},
        "needs an indexed-A segmented store_rows launch",
    ),
    "no-store-rows": (
        lambda p, r, t: {"store_rows": None},
        "needs an indexed-A segmented store_rows launch",
    ),
    "short-segments": (lambda p, r, t: {"segments": t[0][:-1]}, "segments needs at least"),
    "short-a-rows": (
        lambda p, r, t: {"a_rows": t[1][:-4], "rows": _E * _BLOCK - 4},
        "a_rows to hold 32 blocks",
    ),
    "negative-real-rows": (
        lambda p, r, t: {"route": r._replace(real_rows=-1)},
        "route.real_rows must be an int",
    ),
    "negative-down-real-rows": (
        lambda p, r, t: {"route": r._replace(down_real_rows=-1)},
        "route.down_real_rows must be an int",
    ),
    "empty-id-map": (
        lambda p, r, t: {"route": r._replace(id_map=r.id_map[:0])},
        "route.id_map must be 1-D with 1 to 288",
    ),
    "id-map-past-the-shared-copy": (
        lambda p, r, t: {"route": r._replace(id_map=torch.zeros(289, **_I32))},
        "route.id_map must be 1-D with 1 to 288",
    ),
    "seven-columns": (
        lambda p, r, t: {"route": r._replace(ids=r.ids[:, :7])},
        r"route ids must be \(T, 8\)",
    ),
    "513-tokens": (
        lambda p, r, t: {"route": r._replace(ids=torch.zeros(513, 8, **_I32))},
        r"0 < T <= 512",
    ),
    "overflow-at-64-tokens": (
        lambda p, r, t: {"route": r._replace(overflow=torch.zeros(1, **_I32))},
        "overflow word past 256 tokens only",
    ),
    "no-overflow-at-257-tokens": (
        lambda p, r, t: {"route": r._replace(ids=torch.zeros(257, 8, **_I32))},
        "overflow word past 256 tokens only",
    ),
    "strided-ids": (
        lambda p, r, t: {"route": r._replace(ids=torch.zeros(8, 64, **_I32).t())},
        "unit-stride",
    ),
    "pad-valid-shape": (
        lambda p, r, t: {"route": r._replace(pad_valid=torch.zeros(_E + 1, **_I32))},
        "route.pad_valid must have shape",
    ),
    "ordered-dtype": (
        lambda p, r, t: {"route": r._replace(ordered=r.ordered.float())},
        "route.ordered must have dtype",
    ),
    "short-launch-flags": (
        lambda p, r, t: {"launch_flags": torch.zeros(2, **_I32)},
        "launch_flags must be 1-D with at least 3",
    ),
    "short-down-flags": (
        lambda p, r, t: {"down_flags": torch.zeros(_FLAG_WORDS - 1, **_I32)},
        f"down_flags must be 1-D with at least {_FLAG_WORDS}",
    ),
    "down-flags-without-route": (
        lambda p, r, t: {
            "route": None,
            "launch_flags": None,
            "down_flags": torch.zeros(_FLAG_WORDS, **_I32),
        },
        "down_flags needs an SM100 route launch",
    ),
    "table-aliases-the-ids": (
        lambda p, r, t: {
            "route": r._replace(down_positions=p["packed"].view(-1)[: r.down_positions.numel()])
        },
        "route.down_positions is written and must not overlap route.ids",
    ),
}


@pytest.mark.parametrize("case", list(_INVALID), ids=list(_INVALID))
def test_invalid_route_operands_raise(case):
    """Every route operand is validated on the host before any launch."""
    change, match = _INVALID[case]
    p = _case(64, 3)
    f = _valid_features(p)
    tables = (f["segments"], f["a_rows"], f["store_rows"])
    with pytest.raises(ValueError, match=match):
        _gemm(p, **(f | change(p, f["route"], tables)))


def _valid_features(p) -> dict:
    """The operands of a valid 64-token route launch."""
    want = _route_tables(p["ids"], p["id_map"], p["key"], p["d_key"])
    route, tables = _route(p, want)
    return {
        "segments": tables[0],
        "a_rows": tables[1],
        "store_rows": tables[2],
        "route": route,
        "launch_flags": p["flags"],
        "active_experts": True,
    }


def test_route_rejects_groups_past_its_32_bit_mask():
    """The router's duplicate mask is one 32-bit word (experts ``e`` and
    ``e + 32`` would collide): a 33-group route is refused before launch."""
    p = _case(64, 3)
    p["b"] = p["b"][:1].expand(_E + 1, -1, -1)
    p["b_peel"] = torch.cat((p["b_peel"], p["b_peel"][:1]))
    p["inv_b"] = torch.cat((p["inv_b"], p["inv_b"][:1]))
    with pytest.raises(ValueError, match="route supports at most 32 groups"):
        _gemm(p, **_valid_features(p))


def test_route_rejects_more_groups_than_the_grid_routes(monkeypatch):
    """Four epilogue warps per CTA route one group each: a grid of fewer than
    ``groups / 4`` CTAs (here two 2-CTA clusters) is refused instead of waiting
    forever on groups no warp routes."""
    from pearl_gemm.grouped_mixed_gemm import _host

    monkeypatch.setattr(_host, "get_max_active_clusters", lambda cluster_size: 2)
    p = _case(64, 3)
    with pytest.raises(ValueError, match="route needs at most 16 groups on this grid"):
        _gemm(p, **_valid_features(p))
