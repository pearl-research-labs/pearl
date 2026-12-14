"""``grouped_mixed_gemm`` SM100 launch variants, each against the plain
launch (or host reference) it must reproduce:

* ``store_rows``, indexed A (``a_rows``), the lottery-free output
  (``lottery=False``) and the segmented padded-block launch with its
  in-launch peel and token combine;
* the fused SwiGLU epilogue (``swiglu=True``): the ``(cum_m, n/2)`` output
  equals the unfused bf16 gate/up output pushed through SwiGLU in the
  kernel's rounding order (the silu exp is ``ex2.approx`` and its divide
  ``div.full``, so a few elements may round differently), and its FP8 quant;
* the in-GEMM route (``route=GemmRoute(...)``): a segmented launch routing
  its gathered rows itself, against :func:`_route_tables` built on the host
  from the router ids alone -- its tables, overflow count, stored rows and
  the ``down_flags`` an early ``down_rows`` consumes and zeroes;
* the segmented lottery (per-source MoE launches merged into one grouped
  GEMM): each segment is its own lottery (the tile lattice restarts at its
  first row, only tiles in its real rows exist, hashed under its own key),
  against the host enumeration (``tests.helpers.grouped_mixed``) run per segment.
"""

import pytest
import torch

from pearl_gemm import GroupedMixedGemmConfig, HitSignal, HitSignalConfig
from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.down_rows import DownRowsEarly, down_rows
from pearl_gemm.grouped_fp8_gemm._kernel import (
    FP8_GROUP,
    early_done_word,
    peel_flag_words,
    stored_ready_words,
    tables_ready_word,
)
from pearl_gemm.grouped_mixed_gemm import GemmRoute, _host, interleave_gate_up
from pearl_gemm.protocol_constants import R
from tests.helpers.down_rows import fold_weight, reference
from tests.helpers.grouped_mixed import (
    SM100_TILES,
    a_side,
    b_side,
    hit_coords,
    launch,
    lottery_hashes,
    make_inputs,
    pinned,
    ragged_ops,
    reference_acc,
    segment_table,
    threshold_bytes,
    tile_digests,
)
from tests.helpers.preprocess import default_config

pytestmark = pytest.mark.skipif(arch_of() is not Arch.SM100, reason="SM100-only launch variants")

_B_SIDE = ("b_prime", "b_peel", "inv_alpha_b", "m_indptr", "m_valid", "max_m")


# -- store_rows ---------------------------------------------------------------

# (rows per group, stored rows per group, n, k, config)
_STORE_CASES = {
    "2cta": ([256, 512, 128], [16, 300, 128], 512, 1024, None),
    # 256-row blocks of a few real rows (one empty), unpaired.
    "2cta-sparse": ([256] * 4, [40, 0, 256, 1], 512, 1024, 128),
    "2cta-pad512": ([512, 512, 256], [16, 300, 0], 512, 1024, 128),
}
_LTILE = {"ltile_rows": 4, "ltile_cols": 64}


def _store_config(tile_m, mma_sm=2, tile_n=256):
    if tile_m is None:
        return GroupedMixedGemmConfig(mma_sm=mma_sm, tile_n=tile_n, **_LTILE)
    return pinned(mma_sm, tile_n, tile_m, **_LTILE)


def _store(ops, config, store_rows=None):
    out = torch.full((ops["a"].shape[0], ops["b_prime"].shape[1]), -7.0, dtype=torch.bfloat16)
    return launch(ops, out.cuda(), config, store_rows=store_rows)


@pytest.mark.parametrize("case", list(_STORE_CASES), ids=list(_STORE_CASES))
def test_store_rows_writes_only_the_prefix(case):
    """Each group's first ``store_rows[g]`` rows equal the full launch's bit
    for bit; later rows keep what ``out`` held."""
    counts, stored, n, k, tile_m = _STORE_CASES[case]
    ops = ragged_ops(counts, n, k)
    config = _store_config(tile_m)
    want_out = _store(ops, config)
    got_out = _store(ops, config, torch.tensor(stored, dtype=torch.int32, device="cuda"))
    start = 0
    for count, keep in zip(counts, stored, strict=True):
        keep = min(keep, count)
        got, want = got_out[start : start + count], want_out[start : start + count]
        assert torch.equal(got[:keep].view(torch.int16), want[:keep].view(torch.int16))
        assert bool((got[keep:] == -7.0).all()), "a row past store_rows was written"
        start += count


def test_store_rows_is_validated():
    counts, stored, n, k, tile_m = _STORE_CASES["2cta"]
    ops = ragged_ops(counts, n, k)
    config = _store_config(tile_m)
    for bad in (
        torch.tensor(stored, dtype=torch.int64, device="cuda"),
        torch.tensor(stored[:-1], dtype=torch.int32, device="cuda"),
    ):
        with pytest.raises(ValueError, match="store_rows"):
            _store(ops, config, bad)
    # Row-stored (128-column) tiles take no store_rows.
    with pytest.raises(ValueError, match="TMA-stored"):
        _store(
            ops,
            _store_config(128, mma_sm=1, tile_n=128),
            torch.tensor(stored, dtype=torch.int32, device="cuda"),
        )


# -- indexed A and the lottery-free output ------------------------------------

# Rows per expert: empty, below one gather4, ragged around 64/128/256-row
# tiles (rows past an expert read as zeros on the indexed side and as the
# next expert's rows on the copy), and several whole 2-CTA tiles.
_COUNTS = (0, 1, 3, 5, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300, 513, 2, 0, 90)


def _indexed_operands(index, rows, groups, n, k, g):
    """Sources of ``rows`` rows, their copies permuted by ``index`` and the B side."""
    src = a_side(rows, k, g)
    ops = {}
    for side, name in (("a", "a"), ("peel", "a_peel"), ("alpha", "alpha_a")):
        ops[f"{side}_src"] = src[name]
        ops[f"{side}_mat"] = src[name][index].contiguous()
    return {**ops, "a_rows": index.to(torch.int32), **b_side(groups, n, k, g)}


def _problem(tokens, n, k, seed=5):
    """A prefill routing table: each expert's distinct tokens, ascending."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    blocks = [torch.randperm(tokens, generator=g, device="cuda")[:c].sort().values for c in _COUNTS]
    counts = torch.tensor(_COUNTS)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)]).to(torch.int32)
    index = torch.cat(blocks).to(torch.int32).long()
    return {
        **_indexed_operands(index, tokens, len(_COUNTS), n, k, g),
        "m_indptr": indptr.cuda(),
        "m_valid": counts.to(torch.int32).cuda(),
        "cum_m": int(indptr[-1]),
        "max_m": int(counts.max()),
        "n": n,
        "k": k,
    }


def _ops(p, indexed: bool):
    src = "src" if indexed else "mat"
    return {
        "a": p[f"a_{src}"],
        "a_peel": p[f"peel_{src}"],
        "alpha_a": p[f"alpha_{src}"],
        **{name: p[name] for name in _B_SIDE},
    }


def _serve(p, config, *, indexed, lottery=True, swiglu=False, fp8=False, **features):
    """The output (and FP8 group scales) of one launch over sentinel-filled buffers."""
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
        _ops(p, indexed),
        out,
        config,
        swiglu=swiglu,
        swiglu_scales=scales,
        a_rows=p["a_rows"] if indexed else None,
        lottery=lottery,
        **features,
    )
    return out, scales


def _assert_same(got, want, fp8=False):
    assert torch.equal(got[0].view(torch.uint8), want[0].view(torch.uint8))
    if fp8:
        assert torch.equal(got[1].view(torch.int32), want[1].view(torch.int32))


_PINNED = {
    "2cta": lambda: pinned(2, 256),
    "1sm-64x128": lambda: pinned(1, 128, 64),
    "1sm-128x128": lambda: pinned(1, 128),
    "1sm-128x256": lambda: pinned(1, 256),
}


@pytest.mark.parametrize("tile", ["2cta", "1sm-64x128", "1sm-128x128"])
@pytest.mark.parametrize("n", [512, 4096], ids=["n512", "n4096"])
def test_indexed_a_matches_the_materialized_copy(n, tile):
    """At the gate/up depth (k 6144) the output read by index equals the
    output over the permuted copy bit for bit, on each tile that takes it."""
    p = _problem(1024, n, 6144)
    config = _PINNED[tile]()
    assert _host.supports_a_rows(config, p["cum_m"], len(_COUNTS), Arch.SM100)
    want = _serve(p, config, indexed=False)
    _assert_same(_serve(p, config, indexed=True), want)


def test_indexed_a_is_validated():
    """Indexed A has no N-paired form (its A multicast), and the index covers
    every permuted row."""
    p = _problem(256, 256, 512)
    paired = pinned(1, 128, cluster_n=2)
    assert not _host.supports_a_rows(paired, p["cum_m"], len(_COUNTS), Arch.SM100)
    with pytest.raises(ValueError, match="indexed A"):
        _serve(p, paired, indexed=True)
    assert _host.supports_a_rows(pinned(1, 128), p["cum_m"], len(_COUNTS), Arch.SM100)
    unpaired = _host.unpaired_config(paired)
    assert unpaired.tile_m == paired.tile_m
    assert _host.supports_a_rows(unpaired, p["cum_m"], len(_COUNTS), Arch.SM100)
    p = _problem(1024, 256, 512)
    p["a_rows"] = p["a_rows"].long()
    with pytest.raises(ValueError, match="a_rows"):
        _serve(p, pinned(2, 256), indexed=True)


@pytest.mark.parametrize(
    "fp8,tile",
    [
        (False, "2cta"),
        (True, "2cta"),
        (False, "1sm-64x128"),
        (False, "1sm-128x128"),
        (True, "1sm-128x256"),
    ],
)
def test_indexed_a_feeds_the_fused_swiglu(fp8, tile):
    """A fused-SwiGLU launch reads indexed A: the same SwiGLU output (FP8 codes
    and group scales alike) as over the materialized copy."""
    p = _problem(1024, 4096, 6144)
    config = _PINNED[tile]()
    want = _serve(p, config, indexed=False, swiglu=True, fp8=fp8)
    _assert_same(_serve(p, config, indexed=True, swiglu=True, fp8=fp8), want, fp8)


# (tokens, n, k, seed) of each lottery-free case.
_GATE_UP, _MANY_TILES, _DOWN = (1024, 512, 6144, 5), (4096, 4096, 6144, 13), (1024, 6144, 2048, 9)


@pytest.mark.parametrize(
    ("shape", "tile", "swiglu", "fp8", "indexed"),
    [
        (_GATE_UP, "2cta", True, False, True),
        (_GATE_UP, "2cta", True, True, True),
        (_GATE_UP, "2cta", False, False, True),
        (_GATE_UP, "2cta", False, False, False),
        (_GATE_UP, "1sm-128x128", False, False, False),
        (_GATE_UP, "1sm-64x128", True, False, False),
        # Every CTA runs many tiles: the ring (and indexed A's helper warps)
        # walk many own-peel entries.
        (_MANY_TILES, "2cta", True, False, True),
        (_MANY_TILES, "2cta", True, False, False),
        (_DOWN, "2cta", False, False, False),
    ],
    ids=[
        "2cta-swiglu-indexed",
        "2cta-swiglu-fp8",
        "2cta-indexed",
        "2cta",
        "1sm128",
        "1sm64-swiglu",
        "many-tiles-indexed",
        "many-tiles-gathered",
        "down",
    ],
)
def test_lottery_free_serve_writes_the_lottery_launchs_output(shape, tile, swiglu, fp8, indexed):
    """Ragged groups (empty, partial and whole tiles): every output byte (and
    FP8 group scale) of ``lottery=False`` matches the lottery launch."""
    tokens, n, k, seed = shape
    p = _problem(tokens, n, k, seed=seed)
    config = _PINNED[tile]()
    kw = {"indexed": indexed, "swiglu": swiglu, "fp8": fp8, "record_hits": False}
    want = _serve(p, config, lottery=True, **kw)
    _assert_same(_serve(p, config, lottery=False, **kw), want, fp8)


def test_lottery_free_needs_an_unmined_output_launch():
    p = _problem(256, 256, 512)
    with pytest.raises(ValueError, match="lottery=False"):
        _serve(p, pinned(2, 256), indexed=False, lottery=False)  # record_hits
    with pytest.raises(ValueError, match="lottery=False"):
        launch(_ops(p, False), None, pinned(2, 256), record_hits=False, lottery=False)


# -- the segmented padded-block launch ----------------------------------------

_EXPERT_BASE = 40
_BLOCK_ROWS = 256


def _pad_key(e: int) -> bytes:
    return bytes(range(e + 64, e + 96))


def _padded_problem(real_counts, n, k, seed=11, *, pad_credited=True):
    """Each expert's block is its real rows (rounded up to lottery tiles,
    filler rows repeating its last token) then pad rows filling whole 256-row
    blocks, read by index from ``[A_real ; A_pad]``; the real segment is never
    credited (``valid`` 0), the pad segment is unless ``pad_credited`` is off.
    Group ``e``'s hits name expert ``_EXPERT_BASE + e`` and its pad segment
    hashes under ``_pad_key(e)``."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    t, real_rows, lt = _BLOCK_ROWS, 300, 4
    indptr, a_rows, store_rows, segs = [0], [], [], []
    for e, r in enumerate(real_counts):
        rr = -(-r // lt) * lt
        block = max(-(-rr // t), 1) * t
        pad = block - rr
        tokens = torch.randperm(real_rows, generator=g, device="cuda")[:r].sort().values.tolist()
        filler = [tokens[-1] if tokens else 0] * (rr - r)
        a_rows += tokens + filler + [real_rows + j for j in range(pad)]
        base = indptr[-1]
        key_real = bytes(range(e, e + 32))
        segs.append(
            [(base, rr, 0, key_real), (base + rr, pad, pad if pad_credited else 0, _pad_key(e))]
        )
        store_rows.append(r)
        indptr.append(base + block)
    groups = len(real_counts)
    index = torch.tensor(a_rows, dtype=torch.int64, device="cuda")
    m_indptr = torch.tensor(indptr, dtype=torch.int32, device="cuda")
    return {
        **_indexed_operands(index, real_rows + t, groups, n, k, g),
        "m_indptr": m_indptr,
        "m_valid": m_indptr[1:] - m_indptr[:-1],
        "segments": segment_table(
            indptr, segs, tile_rows=lt, experts=[_EXPERT_BASE + e for e in range(groups)]
        ).cuda(),
        "store_rows": torch.tensor(store_rows, dtype=torch.int32, device="cuda"),
        "cum_m": indptr[-1],
        "max_m": t,
        "n": n,
        "k": k,
    }


def _padded_launch(p, config, *, indexed: bool, gemm_peel=None, signal=None, **features):
    """The launch at threshold 0 (no hit), or into ``signal`` at the all-ones
    threshold (every credited tile wins; one publishes)."""
    out = torch.full((p["cum_m"], p["n"]), -1.0, dtype=torch.bfloat16, device="cuda")
    peel = dict(zip(("f2", "x_scale", "launch_flags"), gemm_peel, strict=True)) if gemm_peel else {}
    return launch(
        _ops(p, indexed),
        out,
        config,
        pow_key=torch.zeros(32, dtype=torch.uint8, device="cuda"),
        threshold=0 if signal is None else 0xFF,
        signal=signal,
        segments=p["segments"],
        a_rows=p["a_rows"] if indexed else None,
        store_rows=p["store_rows"],
        peel_zero_head=gemm_peel is not None,
        **peel,
        **features,
    )


def test_segmented_launch_reads_by_index_and_stores_the_real_rows():
    """2-CTA tile, a real and a pad segment per expert, ``a_rows`` into
    ``[A_real ; A_pad]``, ``store_rows`` the real rows: the stored real rows
    equal the launch over the materialized copy and no pad row is stored."""
    p = _padded_problem([0, 3, 130, 256, 61], 256, 512)
    config = pinned(2, 256)
    assert _host.supports_a_rows(config, p["cum_m"], len(p["store_rows"]), Arch.SM100)
    want_out = _padded_launch(p, config, indexed=False)
    got_out = _padded_launch(p, config, indexed=True)
    assert torch.equal(got_out.view(torch.int16), want_out.view(torch.int16))
    indptr, stored = p["m_indptr"].tolist(), p["store_rows"].tolist()
    for e, r in enumerate(stored):
        rows = got_out[indptr[e] : indptr[e + 1]]
        assert bool((rows[r:] == -1.0).all()), f"expert {e}: a pad row was stored"


def test_segmented_launch_reads_row_strided_a():
    """``[A_real ; A_pad]`` in rows 6224 bytes apart: the stored rows of the
    contiguous source's launch, bit for bit."""
    p = _padded_problem([0, 3, 130, 256, 61], 256, 6144)
    config = pinned(2, 256)
    want_out = _padded_launch(p, config, indexed=True)
    rows = torch.zeros(p["a_src"].shape[0], 6224, dtype=torch.uint8, device="cuda")
    rows[:, : p["k"]] = p["a_src"].view(torch.uint8)
    p["a_src"] = rows.view(torch.float8_e4m3fn)[:, : p["k"]]
    got_out = _padded_launch(p, config, indexed=True)
    assert torch.equal(got_out.view(torch.int16), want_out.view(torch.int16))


def test_segmented_launch_computes_the_real_rows_peel():
    """``f2=`` (gemm_peel): the launch writes the first ``m`` source rows'
    ``a_peel = [0 | bf16(A' F2^T)]`` itself (two F2 jobs at m = 300) and reads
    their ``alpha_a`` as ``bf16(1 / x_scale)``: the stored rows equal the launch
    over precomputed operands to bf16 rounding, and the flags are left zero."""
    p = _padded_problem([0, 3, 130, 256, 61], 256, 6144)
    config = pinned(2, 256)
    m, k = 300, p["k"]
    g = torch.Generator(device="cuda").manual_seed(3)
    f2 = (torch.randn(R, k, generator=g, device="cuda") * 2).to(torch.float8_e4m3fn)
    packed = torch.rand(m, 7, generator=g, device="cuda") + 0.5
    x_scale = packed[:, 3]
    proj = (p["a_src"][:m].float() @ f2.float().T).to(torch.bfloat16)
    p["peel_src"][:m, :R] = 0
    p["peel_src"][:m, R:] = proj
    p["alpha_src"][:m] = (1.0 / x_scale).to(torch.bfloat16)
    want_out = _padded_launch(p, config, indexed=True)
    p["peel_src"][:m] = float("nan")
    p["alpha_src"][:m] = float("nan")
    flags = torch.zeros(2, dtype=torch.int32, device="cuda")
    for _ in range(2):  # the second launch reuses the flags the first left
        got_out = _padded_launch(p, config, indexed=True, gemm_peel=(f2, x_scale, flags))
        assert not flags.any()
        assert not p["peel_src"][:m, :R].any()
        torch.testing.assert_close(
            p["peel_src"][:m, R:].float(), proj.float(), rtol=1e-2, atol=1e-2
        )
        indptr, stored = p["m_indptr"].tolist(), p["store_rows"].tolist()
        for e, r in enumerate(stored):
            rows = slice(indptr[e], indptr[e] + r)
            torch.testing.assert_close(
                got_out[rows].float(), want_out[rows].float(), rtol=2e-2, atol=2e-2
            )


def _signal(p) -> HitSignal:
    return HitSignal(HitSignalConfig(max_m=p["max_m"], max_k=p["k"]))


def test_pad_segment_hit_names_its_expert_segment_and_key():
    """At the all-ones threshold every credited tile wins and one publishes: a
    pad segment's (its group's credited one), with the table's expert id, the
    pad segment's key and its segment-local rows and tile coordinates."""
    p = _padded_problem([0, 3, 130, 61], 256, 512)
    signal = _signal(p)
    _padded_launch(p, pinned(2, 256), indexed=True, signal=signal)
    hit = signal.read_hit()
    assert hit is not None and hit.valid
    e = hit.group_id - _EXPERT_BASE
    assert 0 <= e < len(p["store_rows"])
    indptr = p["m_indptr"].tolist()
    pad = indptr[e + 1] - indptr[e] - -(-int(p["store_rows"][e]) // 4) * 4
    assert hit.commitment_hash_A == _pad_key(e)
    assert hit.m == pad
    assert 0 <= hit.tile_row < pad // 4 and 0 <= hit.tile_column < p["n"] // 128
    signal.reset_hit()


def test_active_experts_mine_only_the_groups_with_stored_rows():
    """``active_experts`` on a const-block launch: a group without stored rows
    runs no tile, so at the all-ones threshold every hit is the one stored
    group's, and the stored rows equal the launch that mines every group."""
    p = _padded_problem([0, 0, 37, 0], 256, 512)
    config = pinned(2, 256)
    want = _padded_launch(p, config, indexed=True, const_blocks=True)
    got = _padded_launch(p, config, indexed=True, const_blocks=True, active_experts=True)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    for _ in range(3):
        signal = _signal(p)
        _padded_launch(
            p, config, indexed=True, signal=signal, const_blocks=True, active_experts=True
        )
        hit = signal.read_hit()
        assert hit is not None and hit.valid and hit.group_id == _EXPERT_BASE + 2
        signal.reset_hit()


def test_peel_order_peels_the_routed_rows_in_any_order():
    """``peel_order``: the in-launch peel over routed rows (source rows
    ``peel_order[s]``, counted by the routed prefix ``peel_indptr``) writes the
    same ``a_peel`` rows and stores the same outputs as the plain in-launch peel
    of those rows, bit for bit, and leaves the flags zero. Power-of-two row
    scales make ``bf16(1 / x_scale)``, which the plain launch reads, equal the
    ``alpha_a`` the routed launch is given."""
    p = _padded_problem([0, 3, 130, 61], 256, 6144)
    config = pinned(2, 256)
    m, k = 300, p["k"]
    g = torch.Generator(device="cuda").manual_seed(5)
    f2 = (torch.randn(R, k, generator=g, device="cuda") * 2).to(torch.float8_e4m3fn)
    x_scale = 2.0 ** torch.randint(-2, 3, (m,), generator=g, device="cuda").float()
    p["alpha_src"][:m] = (1.0 / x_scale).to(torch.bfloat16)
    flags = torch.zeros(2, dtype=torch.int32, device="cuda")
    p["peel_src"][:m] = float("nan")
    want_out = _padded_launch(
        p, config, indexed=True, gemm_peel=(f2, x_scale, flags), const_blocks=True
    )
    want_peel = p["peel_src"][:m].clone()
    routed_prefix = torch.tensor([0, 75, 150, 225, m], dtype=torch.int32, device="cuda")
    order = torch.randperm(m, generator=g, device="cuda").to(torch.int32)
    # Launch after launch: the last CTA zeroes the flags only once every CTA's
    # schedule warp is past its poll of them.
    for _ in range(8):
        p["peel_src"][:m] = float("nan")
        got_out = _padded_launch(
            p,
            config,
            indexed=True,
            gemm_peel=(f2, None, flags),
            const_blocks=True,
            peel_order=order,
            peel_indptr=routed_prefix,
        )
        assert not flags.any()
        assert torch.equal(p["peel_src"][:m].view(torch.int16), want_peel.view(torch.int16))
        assert torch.equal(got_out.view(torch.int16), want_out.view(torch.int16))


@pytest.mark.parametrize("routed", [False, True], ids=["x_scale", "peel_order"])
def test_in_launch_peel_rows_past_the_grid_are_refused(monkeypatch, routed):
    """Each cluster runs at most one 64-row F2 job and every tile waits for all
    of them: rows needing more jobs than the grid has clusters (300 rows, five
    jobs, on a two-cluster grid) are refused instead of hanging the launch."""
    p = _padded_problem([0, 3, 130, 61], 256, 512)
    m, k = 300, p["k"]
    f2 = torch.zeros(R, k, dtype=torch.float8_e4m3fn, device="cuda")
    flags = torch.zeros(2, dtype=torch.int32, device="cuda")
    rows = torch.ones(m, device="cuda")
    features = {"const_blocks": True}
    if routed:
        features |= {
            "peel_order": torch.arange(m, dtype=torch.int32, device="cuda"),
            "peel_indptr": torch.tensor([0, 0, 0, 0, m], dtype=torch.int32, device="cuda"),
        }
    monkeypatch.setattr(_host, "get_max_active_clusters", lambda cluster_size: 2)
    with pytest.raises(ValueError, match="need 5 F2 jobs, past the grid's 2 clusters"):
        _padded_launch(
            p,
            pinned(2, 256),
            indexed=True,
            gemm_peel=(f2, None if routed else rows, flags),
            **features,
        )


@pytest.mark.parametrize("stray", [False, True], ids=["tokens", "stray-entries"])
def test_combine_tokens_adds_each_row_into_its_token(stray):
    """``combine_tokens``: every stored row's output is added into its token's
    row of ``out``. Each token takes two rows and bf16 addition commutes, so the
    sums equal the per-row launch's rows added on the host, bit for bit.
    Power-of-two row scales make the per-row launch's reciprocal of ``alpha_a``
    the exact fp32 factor the combining launch is given. ``stray``: an entry
    outside ``out``'s rows (-1, or past the last token) adds nothing, and the
    rows around ``out`` stay untouched."""
    tokens, groups, n, k = 96, 4, 256, 512
    g = torch.Generator(device="cuda").manual_seed(13)
    picks = torch.stack(
        [torch.randperm(groups, generator=g, device="cuda")[:2] for _ in range(tokens)]
    )
    rows_of = [(picks == e).any(1).nonzero().flatten() for e in range(groups)]
    counts = [len(rows) for rows in rows_of]
    a_rows = torch.cat(rows_of).to(torch.int32)
    cum_m = sum(counts)
    alpha = (2.0 ** torch.randint(-1, 2, (tokens,), generator=g, device="cuda")).to(torch.bfloat16)
    store_rows = torch.tensor(counts, dtype=torch.int32, device="cuda")
    ops = ragged_ops(counts, n, k, generator=g, a_rows=tokens) | {"max_m": tokens}

    def combine(out, alpha_a, combine_tokens=None):
        return launch(
            ops | {"alpha_a": alpha_a},
            out,
            pinned(2, 256),
            a_rows=a_rows,
            store_rows=store_rows,
            combine_tokens=combine_tokens,
        )

    per_row = combine(torch.empty(cum_m, n, dtype=torch.bfloat16, device="cuda"), alpha)
    combine_tokens = a_rows.clone()
    keep = torch.ones(cum_m, dtype=torch.bool)
    if stray:
        combine_tokens[0::7] = -1
        combine_tokens[3::7] = tokens
        keep[0::7] = keep[3::7] = False
    guarded = torch.zeros(tokens + 2, n, dtype=torch.bfloat16, device="cuda")
    combined = combine(guarded[1:-1], 1.0 / alpha.float(), combine_tokens=combine_tokens)
    keep = keep.cuda()
    want = torch.zeros(tokens, n, device="cuda").index_add_(
        0, a_rows.long()[keep], per_row.float()[keep]
    )
    assert torch.equal(combined.view(torch.int16), want.to(torch.bfloat16).view(torch.int16))
    assert not guarded[0].any() and not guarded[-1].any()


# -- the fused SwiGLU ---------------------------------------------------------

_NEG_LOG2E = -1.4426950408889634  # rounds to 0xBFB8AA3B in fp32
_SENTINEL = 12345.0
_CODE_SENTINEL = 0x55  # an e4m3 code no zero-filled overhang produces
_TAIL = 8

# (expert token counts, n = gate + up, k).
_SWIGLU_CASES = {
    "ragged": ([128, 260, 4, 120, 0, 37], 256, 512),
    "unaligned-tiny": ([3] * 20 + [1, 130, 2], 512, 512),
    "wide": ([256] * 8, 4096, 6144),
}


def _swiglu_run(inputs, config, swiglu, fp8=False, out_offset=0):
    """The unfused bf16 gate/up launch, or (``swiglu``) the fused one over the
    interleaved B side; the output buffer has ``_TAIL`` sentinel rows past the
    last expert. ``fp8`` quantizes in the epilogue and returns (codes, scales),
    both with sentinel tails; ``out_offset`` shifts the codes by that many bytes."""
    cum_m, n = inputs["a"].shape[0], inputs["b_prime"].shape[1]
    ops = dict(inputs)
    if swiglu:
        for name in ("b_prime", "b_peel", "inv_alpha_b"):
            ops[name] = interleave_gate_up(inputs[name])
    width = n // 2 if swiglu else n
    out_big = torch.full((cum_m + _TAIL, width), _SENTINEL, dtype=torch.bfloat16, device="cuda")
    scales_big = None
    if fp8:
        flat = torch.full(
            ((cum_m + _TAIL) * width + out_offset,),
            _CODE_SENTINEL,
            dtype=torch.uint8,
            device="cuda",
        )
        out_big = flat[out_offset:].view(torch.float8_e4m3fn).view(cum_m + _TAIL, width)
        scales_big = torch.full(
            (cum_m + _TAIL, width // FP8_GROUP), _SENTINEL, dtype=torch.float32, device="cuda"
        )
    launch(
        ops,
        out_big[:cum_m],
        config,
        swiglu=swiglu,
        swiglu_scales=None if scales_big is None else scales_big[:cum_m],
    )
    return (out_big, scales_big) if fp8 else out_big


def _swiglu_reference(gate_up: torch.Tensor) -> torch.Tensor:
    half = gate_up.shape[1] // 2
    x, y = gate_up[:, :half].float(), gate_up[:, half:].float()
    e = torch.exp2(x * torch.tensor(_NEG_LOG2E, dtype=torch.float32))
    silu = (x / (e + 1.0)).to(torch.bfloat16).float()
    return (silu * y).to(torch.bfloat16)


@pytest.mark.parametrize("shape", list(SM100_TILES), ids=list(SM100_TILES))
@pytest.mark.parametrize("case", list(_SWIGLU_CASES), ids=list(_SWIGLU_CASES))
def test_fused_swiglu_matches_unfused(case, shape):
    inputs = ragged_ops(*_SWIGLU_CASES[case])
    config = GroupedMixedGemmConfig(**SM100_TILES[shape])
    cum_m = inputs["a"].shape[0]
    ref = _swiglu_reference(_swiglu_run(inputs, config, False)[:cum_m])
    got_big = _swiglu_run(inputs, config, True)
    got = got_big[:cum_m]

    assert torch.isfinite(got.float()).all()
    mismatch = (got.view(torch.int16) != ref.view(torch.int16)).float().mean().item()
    assert mismatch < 1e-3
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-3)
    assert (got_big[cum_m:] == _SENTINEL).all(), "rows past the last expert were written"


def _e4m3_step(codes: torch.Tensor) -> torch.Tensor:
    """Signed position on the e4m3 grid (+0 and -0 both 0)."""
    u8 = codes.view(torch.uint8).int()
    return torch.where(u8 & 0x80 != 0, -(u8 & 0x7F), u8 & 0x7F)


def _group_quant_reference(y: torch.Tensor):
    """``per_token_group_quant_fp8`` (1x128, e4m3) of the bf16 SwiGLU."""
    g = y.float().unflatten(1, (-1, FP8_GROUP))
    scale = g.abs().amax(-1).clamp(min=1e-10) / 448.0
    codes = (g / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes.flatten(1), scale


@pytest.mark.parametrize("case", list(_SWIGLU_CASES), ids=list(_SWIGLU_CASES))
def test_fused_swiglu_fp8_matches_group_quant(case):
    """The epilogue's FP8 quant equals quantizing the fused bf16 output: the
    same scales, and codes up to one e4m3 step at the reciprocal multiply's
    rounding ties (~0.1% of codes)."""
    inputs = ragged_ops(*_SWIGLU_CASES[case])
    config = GroupedMixedGemmConfig(**SM100_TILES["sm2_n256"])
    cum_m = inputs["a"].shape[0]
    ref_codes, ref_scales = _group_quant_reference(_swiglu_run(inputs, config, True)[:cum_m])
    codes_big, scales_big = _swiglu_run(inputs, config, True, fp8=True)
    codes, scales = codes_big[:cum_m], scales_big[:cum_m]

    torch.testing.assert_close(scales, ref_scales, rtol=1e-6, atol=0)
    same = (codes.view(torch.uint8) == ref_codes.view(torch.uint8)).float().mean().item()
    assert same >= 0.998
    # The rest differ by one e4m3 step (the reciprocal multiply vs the divide
    # at a rounding tie).
    assert (_e4m3_step(codes) - _e4m3_step(ref_codes)).abs().max().item() <= 1
    assert (scales_big[cum_m:] == _SENTINEL).all(), "rows past the last expert were written"
    assert (codes_big[cum_m:].view(torch.uint8) == _CODE_SENTINEL).all()


@pytest.mark.parametrize(
    ("counts", "n", "shape", "out_offset", "match"),
    [
        (_SWIGLU_CASES["ragged"][0], 256, "sm1_n128", 0, "tile_n=256"),
        # n / 2 must be whole 128-code groups (n=384 would overrun each row).
        ([64, 37, 5], 384, "sm2_n256", 0, "n % 256"),
        (_SWIGLU_CASES["ragged"][0], 256, "sm2_n256", 16, "out must be 32-byte aligned"),
    ],
    ids=["tile", "whole-groups", "aligned-codes"],
)
def test_fused_swiglu_fp8_is_validated(counts, n, shape, out_offset, match):
    with pytest.raises(ValueError, match=match):
        _swiglu_run(
            ragged_ops(counts, n, 512),
            GroupedMixedGemmConfig(**SM100_TILES[shape]),
            True,
            fp8=True,
            out_offset=out_offset,
        )


@pytest.mark.parametrize("shape", list(SM100_TILES), ids=list(SM100_TILES))
def test_fused_swiglu_publishes_the_lottery_winner(shape):
    """With the committed B interleaved, the fused launch publishes exactly the
    host lottery's single winner (expert, tile row, tile column)."""
    counts, n, k = [128, 64, 200, 4], 256, 512
    inputs = make_inputs(counts, n, k, seed=41)
    for name in ("b_prime", "b_peel", "inv_alpha_b"):
        inputs[name] = interleave_gate_up(inputs[name])
    config = GroupedMixedGemmConfig(**SM100_TILES[shape])
    hashes = lottery_hashes(inputs, reference_acc(inputs), default_config(k))
    coord, only_winner = min(hashes.items(), key=lambda item: item[1])

    cum_m = inputs["a_prime"].shape[0]
    signal = inputs["hit_signal"]
    ops = {"a": inputs["a_prime"]} | {name: inputs[name] for name in _B_SIDE[:-1]}
    ops |= {"a_peel": inputs["a_peel"], "alpha_a": inputs["alpha_a"]}
    for threshold, want in ((only_winner, coord), (only_winner - 1, None)):
        if signal.doorbell():
            signal.reset_hit()
        launch(
            ops,
            torch.empty(cum_m, n // 2, dtype=torch.bfloat16, device="cuda"),
            config,
            pow_key=inputs["pow_key"],
            threshold=threshold_bytes(threshold),
            signal=signal,
            swiglu=True,
        )
        assert hit_coords(signal) == want
    if signal.doorbell():
        signal.reset_hit()


def test_interleave_gate_up_blocks():
    t = torch.arange(2 * 64).reshape(2, 64)
    il = interleave_gate_up(t)
    assert il[0, :16].tolist() == list(range(16))
    assert il[0, 16:32].tolist() == list(range(32, 48))
    assert il[1, 32:48].tolist() == list(range(64 + 16, 64 + 32))


# -- the in-GEMM route ---------------------------------------------------------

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


def _route_case(tokens: int, seed: int, *, empty=(), hot: int = 0) -> dict:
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

    def rand_bytes() -> torch.Tensor:
        return torch.randint(0, 256, (32,), dtype=torch.uint8, device="cuda", generator=g)

    p = {
        "packed": packed,
        "ids": packed[:, 4:12],
        "id_map": torch.cat((torch.arange(_E), torch.full((_G - _E + 1,), _E))).cuda().int(),
        "key": rand_bytes(),
        "d_key": rand_bytes(),
        # Constant expert blocks over the source rows ``[A_real ; A_pad]``.
        "ops": ragged_ops([_BLOCK] * _E, _N, _K, generator=g, a_rows=_REAL + _BLOCK),
        "flags": torch.zeros(peel_flag_words(_E), dtype=torch.int32, device="cuda"),
    }
    p["ops"]["a_peel"][:, :R] = 0  # zero-nonce pad rows and peel_zero_head
    return p


def _gemm(p, rows: int = _E * _BLOCK, **features) -> torch.Tensor:
    """A launch on the unpaired 2-CTA tile (128-row CTAs, 256 wide, no N pair)."""
    out = torch.full((rows, _N), -1.0, dtype=torch.bfloat16, device="cuda")
    pow_key = torch.zeros(32, dtype=torch.uint8, device="cuda")
    config = pinned(2, 256, ltile_rows=_TILE_ROWS, ltile_cols=64)
    return launch(
        p["ops"], out, config, pow_key=pow_key, peel_zero_head=True, const_blocks=True, **features
    )


def _route_launch(p, segments, a_rows, store_rows, *, route=None, down_flags=None, active=True):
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


def _early_down_rows(out, route: GemmRoute, store_rows, down_flags, rows):
    """The down rows of the routed slots ``rows``, started early on the route
    launch's ``down_flags`` (its stored tiles and tables-ready word)."""
    tword, dword = tables_ready_word(_E), early_done_word(_E)
    codes = torch.empty(out.shape[0], _N // 2, dtype=torch.float8_e4m3fn, device="cuda")
    alpha = torch.empty(out.shape[0], dtype=torch.bfloat16, device="cuda")
    fold = fold_weight(out.shape[0], rows)
    down_rows(
        out,
        route.routed_indptr[-1:],
        route.ordered,
        (codes, alpha),
        pdl=True,
        early=DownRowsEarly(
            stored=stored_ready_words(down_flags, _E),
            tables=down_flags[tword : tword + 1],
            store_rows=store_rows,
            done=down_flags[dword : dword + 1],
            w13_n_tiles=_N // 256,
        ),
        blocks=route.routed_indptr,
        fold_weight=fold,
    )
    torch.cuda.synchronize()
    return codes, fold


@pytest.mark.parametrize("tokens", _TOKENS)
def test_route_writes_the_reference_tables_and_signals_the_down_rows(tokens):
    """The route's tables and overflow count are the reference's, its stored
    rows those of the launch over the reference tables, launch after launch
    (the flags it leaves zero are reused). Its ``down_flags`` count each
    expert's stored tiles and raise the tables word; the early ``down_rows``
    over them quantizes exactly the stored rows (the reference's codes) and zeroes them."""
    p = _route_case(tokens, 100 + tokens, empty=(12, 19, 27))
    want = _route_tables(p["ids"], p["id_map"], p["key"], p["d_key"])
    assert all(int(want["store_rows"][e]) == 0 for e in (12, 19, 27))
    ref = _route_launch(p, want["segments"], want["a_rows"], want["store_rows"])
    route, tables = _route(p, want)
    down_flags = torch.zeros(peel_flag_words(_E), dtype=torch.int32, device="cuda")
    for _ in range(2):
        got = _route_launch(p, *tables, route=route, down_flags=down_flags)
        assert not p["flags"].any()
        _assert_tables(route, tables, want)
        _assert_stored(got, ref, want)

        stored = stored_ready_words(down_flags, _E)
        assert torch.equal(stored, (_N // 256) * ((want["store_rows"] + 127) // 128))
        assert int(down_flags[tables_ready_word(_E)]) == _E
        rows = torch.cat(
            [
                torch.arange(_BLOCK * e, _BLOCK * e + routed, dtype=torch.int32, device="cuda")
                for e, routed in enumerate(want["store_rows"].tolist())
            ]
        )
        codes, fold = _early_down_rows(got, route, tables[2], down_flags, rows)
        assert not down_flags.any()
        want_codes = torch.empty_like(codes)
        end = torch.tensor([rows.numel()], dtype=torch.int32, device="cuda")
        scale = reference(got, end, rows, (want_codes,), 0)
        hit = rows.long()
        assert torch.equal(codes[hit].view(torch.uint8), want_codes[hit].view(torch.uint8))
        # The folded scale of slot i is its row's scale times choice i's weight.
        want_scale = scale[hit] * fold.weights.reshape(-1)[: hit.numel()]
        assert torch.equal(fold.row_scale[hit].view(torch.int32), want_scale.view(torch.int32))


def test_every_expert_mines_without_active_experts():
    """Without ``active_experts`` an expert with no routed rows still mines its
    whole block of pad rows (``pad_valid`` the full block)."""
    p = _route_case(64, 7, empty=(20, 31))
    want = _route_tables(p["ids"], p["id_map"], p["key"], p["d_key"], active=False)
    assert int(want["pad_valid"][20]) == _BLOCK
    ref = _route_launch(p, want["segments"], want["a_rows"], want["store_rows"], active=False)
    route, tables = _route(p, want)
    got = _route_launch(p, *tables, route=route, active=False)
    _assert_tables(route, tables, want)
    _assert_stored(got, ref, want, active=False)


def test_an_overflowing_expert_keeps_its_block_and_drops_the_rest():
    """Past 256 tokens an expert routing ~300 of 512 tokens keeps its block's
    first 256 routes in token order; its later routes read as dropped in
    ``down_positions`` and the overflow word counts them, adding to what it
    held (the launch never resets it)."""
    p = _route_case(512, 9, hot=300)
    want = _route_tables(p["ids"], p["id_map"], p["key"], p["d_key"])
    assert int(want["store_rows"][0]) == _BLOCK and want["overflow"] >= 300 - _BLOCK
    ref = _route_launch(p, want["segments"], want["a_rows"], want["store_rows"])
    route, tables = _route(p, want)
    got = _route_launch(p, *tables, route=route)
    _assert_tables(route, tables, want)
    _assert_stored(got, ref, want)
    local = (p["id_map"][p["ids"].long()] < _E).reshape(-1)
    dropped = route.down_positions == _DROPPED
    assert int((dropped & local).sum()) == want["overflow"]
    _route_launch(p, *tables, route=route)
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
    p = _route_case(64, 3)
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
    p = _route_case(64, 3)
    ops = p["ops"]
    ops["b_prime"] = ops["b_prime"][:1].expand(_E + 1, -1, -1)
    ops["b_peel"] = torch.cat((ops["b_peel"], ops["b_peel"][:1]))
    ops["inv_alpha_b"] = torch.cat((ops["inv_alpha_b"], ops["inv_alpha_b"][:1]))
    with pytest.raises(ValueError, match="route supports at most 32 groups"):
        _gemm(p, **_valid_features(p))


def test_route_rejects_more_groups_than_the_grid_routes(monkeypatch):
    """Four epilogue warps per CTA route one group each: a grid of fewer than
    ``groups / 4`` CTAs (here two 2-CTA clusters) is refused instead of waiting
    forever on groups no warp routes."""
    monkeypatch.setattr(_host, "get_max_active_clusters", lambda cluster_size: 2)
    p = _route_case(64, 3)
    with pytest.raises(ValueError, match="route needs at most 16 groups on this grid"):
        _gemm(p, **_valid_features(p))


# -- the segmented lottery -----------------------------------------------------

_LT = 4  # lottery tile rows
# Expert ids the tables carry: a hit's GROUP_ID comes from the table, not the
# group index.
_SEG_EXPERT_BASE = 100


# Per expert, the real row count of each source's segment. Average rows per
# expert picks the tile: <= 32 the 64-row tile, 32..160 the N-paired 128-row
# tile, >= 160 (with mma_sm=2) the 2-CTA wide tile.
_SEGMENT_CASES = {
    "small-64row": [[5, 0, 12, 3], [], [0, 0], [9, 7], [1, 2, 3, 4, 5], [16]],
    "mid-paired": [[40, 1, 0, 37], [100], [0, 0, 0], [61, 22, 9]],
    "wide-2cta": [[130, 77, 0, 64], [300], [0], [161, 160, 3]],
}


def _layout(segments_per_expert: list[list[int]]):
    """``(m_indptr, [(expert, row0, rows, real)])`` with every segment padded
    to whole lottery tiles."""
    indptr, segs, row = [], [], 0
    for e, reals in enumerate(segments_per_expert):
        indptr.append(row)
        for real in reals:
            rows = -(-real // _LT) * _LT
            segs.append((e, row, rows, real))
            row += rows
    indptr.append(row)
    return indptr, segs


def _segments_run(
    case, tile_kw, threshold: int, seed: int = 0, header=None, layout=None, raw_table=None
):
    """``layout``: an explicit ``(m_indptr, segs)`` built without tile padding
    (its table skips ``segment_table``'s alignment check, as a device-built
    table would)."""
    n, k = 256, 512
    indptr, segs = _layout(_SEGMENT_CASES[case]) if layout is None else layout
    cum_m, groups = indptr[-1], len(indptr) - 1
    g = torch.Generator().manual_seed(seed)
    # Integer-valued e4m3 operands: the host accumulator is exact.
    a_int = torch.randint(-2, 3, (cum_m, k), generator=g)
    b_int = torch.randint(-2, 3, (groups, n, k), generator=g)
    ops = {
        "a": a_int.to(torch.float8_e4m3fn).cuda(),
        "b_prime": b_int.to(torch.float8_e4m3fn).cuda(),
        "a_peel": (torch.randn(cum_m, 2 * R, generator=g) * 0.1).to(torch.bfloat16).cuda(),
        "b_peel": (torch.randn(groups, n, 2 * R, generator=g) * 0.1).to(torch.bfloat16).cuda(),
        "alpha_a": (torch.rand(cum_m, generator=g) + 0.5).to(torch.bfloat16).cuda(),
        "inv_alpha_b": torch.reciprocal(torch.rand(groups, n, generator=g) + 0.5).cuda(),
    }
    keys = [
        bytes(torch.randint(0, 256, (32,), generator=g, dtype=torch.uint8).tolist()) for _ in segs
    ]
    table = segment_table(
        indptr,
        [
            [(row0, rows, real, keys[i]) for i, (e, row0, rows, real) in enumerate(segs) if e == ex]
            for ex in range(groups)
        ],
        tile_rows=_LT if layout is None else 1,
        experts=[_SEG_EXPERT_BASE + ex for ex in range(groups)],
    ).cuda()
    if raw_table is not None:
        table = torch.tensor(raw_table, dtype=torch.int32, device="cuda")
    if header is not None:  # overwrite the group header words (device-side only)
        table[: groups + 1] = torch.tensor(header(indptr, table), dtype=torch.int32)
    ops["m_indptr"] = torch.tensor(indptr, dtype=torch.int32, device="cuda")
    ops["m_valid"] = ops["m_indptr"][1:] - ops["m_indptr"][:-1]
    signal = HitSignal(HitSignalConfig(max_m=256, max_k=k))
    launch(
        ops,
        torch.empty(cum_m, n, dtype=torch.bfloat16, device="cuda"),
        GroupedMixedGemmConfig(**tile_kw),
        pow_key=torch.zeros(32, dtype=torch.uint8, device="cuda"),
        threshold=threshold_bytes(threshold),
        signal=signal,
        segments=table,
    )
    acc = torch.zeros(cum_m, n, dtype=torch.float64)
    for ex in range(groups):
        rows = slice(indptr[ex], indptr[ex + 1])
        acc[rows] = a_int[rows].double() @ b_int[ex].double().T
    return segs, keys, acc.float(), signal, k


def _segment_reference(segs, keys, acc, k):
    """``{(segment, tile_row, tile_col): digest}`` over every segment's own
    lattice and real rows, under its own key."""
    protocol = default_config(k)
    lt, lc = protocol.tile_rows, protocol.tile_cols
    out = {}
    for s, (_, row0, _, real) in enumerate(segs):
        coords = [(r, c) for r in range(real // lt) for c in range(acc.shape[1] // lc)]
        if not coords:
            continue
        tiles = torch.stack(
            [acc[row0 + r * lt : row0 + (r + 1) * lt, c * lc : (c + 1) * lc] for r, c in coords]
        )
        for (r, c), digest in zip(coords, tile_digests(tiles, keys[s], protocol), strict=True):
            out[(s, r, c)] = digest
    return out


@pytest.mark.parametrize("tile", list(SM100_TILES), ids=list(SM100_TILES))
@pytest.mark.parametrize("case", list(_SEGMENT_CASES), ids=list(_SEGMENT_CASES))
def test_unique_winner_is_the_segment_ticket_under_its_key(case, tile):
    """The launch publishes exactly the host's lowest segment ticket, with the
    table's expert id, segment-local tile coordinates and rows, and that
    segment's key (which names the segment); one below it, nothing."""
    segs, keys, acc, _, k = _segments_run(case, SM100_TILES[tile], threshold=0)
    ordered = sorted(_segment_reference(segs, keys, acc, k).items(), key=lambda item: item[1])
    (s, tile_row, tile_col), best = ordered[0]
    assert ordered[1][1] > best
    _, _, _, signal, _ = _segments_run(case, SM100_TILES[tile], threshold=best)
    hit = signal.read_hit()
    assert hit is not None and hit.valid
    assert hit.group_id == _SEG_EXPERT_BASE + segs[s][0]
    assert (hit.tile_row, hit.tile_column) == (tile_row, tile_col)
    assert hit.commitment_hash_A == keys[s]
    assert hit.m == segs[s][2]
    _, _, _, signal, _ = _segments_run(case, SM100_TILES[tile], threshold=best - 1)
    assert signal.read_hit() is None


def test_segment_table_rejects_starts_off_the_tile_lattice():
    key = bytes(32)
    with pytest.raises(ValueError, match="tile boundary"):
        segment_table([0, 12], [[(0, 5, 5, key), (5, 7, 7, key)]], tile_rows=4)


@pytest.mark.parametrize("tile", list(SM100_TILES), ids=list(SM100_TILES))
def test_overhang_rows_publish_nothing_under_a_later_groups_header(tile):
    """Group 0 names only later groups' records; every other range is empty."""

    def header(indptr, table):
        n_header = len(indptr)
        records = (table.numel() - n_header) // 12
        later = next(i for i in range(records) if int(table[n_header + i * 12]) >= indptr[1])
        return [later] + [records + 7] * (n_header - 1)

    *_, signal, _ = _segments_run("small-64row", SM100_TILES[tile], 2**256 - 1, header=header)
    assert signal.read_hit() is None


@pytest.mark.parametrize("tile", list(SM100_TILES), ids=list(SM100_TILES))
@pytest.mark.parametrize(
    "raw_table",
    [
        [-(2**31), -(2**31)],
        [0, 0],
        [0, 1, -4, 8, 8, _SEG_EXPERT_BASE, *([0] * 8)],
        [0, 1, 0, 8, 8, _SEG_EXPERT_BASE, *([0] * 8)],
        [0, 1, -(2**31), 2**31 - 1, 2**31 - 1, _SEG_EXPERT_BASE, *([0] * 8)],
        [0, 1, 0, -4, 4, _SEG_EXPERT_BASE, *([0] * 8)],
        [0, 1, 0, 4, 0, _SEG_EXPERT_BASE, *([0] * 8)],
        [0, 1, 0, 4, 3, _SEG_EXPERT_BASE, *([0] * 8)],
    ],
    ids=[
        "empty-int-min",
        "empty-zero",
        "before-group",
        "past-group",
        "int-overflow",
        "negative-rows",
        "pad-only",
        "partial-tile",
    ],
)
def test_invalid_segment_range_publishes_nothing(tile, raw_table):
    """A nonempty expert publishes no ticket from an empty or invalid range."""
    layout = ([0, 4], [(0, 0, 4, 4)])
    *_, signal, _ = _segments_run(
        None, SM100_TILES[tile], 2**256 - 1, layout=layout, raw_table=raw_table
    )
    assert signal.read_hit() is None


@pytest.mark.parametrize("tile", list(SM100_TILES), ids=list(SM100_TILES))
def test_segment_off_the_tile_lattice_publishes_nothing(tile):
    """A table that bypassed ``segment_table`` with a segment starting off its
    group's tile lattice (a 2-row segment, then 10 rows from row 2): every
    tile is admitted, yet none publishes -- the first segment has no whole
    tile and the second's tiles are misaligned, so the kernel fails closed."""
    layout = ([0, 12], [(0, 0, 2, 2), (0, 2, 10, 10)])
    *_, signal, _ = _segments_run(None, SM100_TILES[tile], 2**256 - 1, layout=layout)
    assert signal.read_hit() is None
