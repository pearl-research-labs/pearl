"""``grouped_mixed_gemm`` launch variants (SM100): ``store_rows``, indexed A
(``a_rows``), the lottery-free output (``lottery=False``) and the segmented
padded-block launch with its in-launch peel and token combine, each against
the plain launch it must reproduce."""

import pytest
import torch

from pearl_gemm import GroupedMixedGemmConfig, HitSignal, HitSignalConfig
from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.grouped_mixed_gemm import _host
from pearl_gemm.protocol_constants import R
from tests.helpers.grouped_mixed import launch, pinned

pytestmark = pytest.mark.skipif(arch_of() is not Arch.SM100, reason="SM100-only launch variants")

_B_SIDE = ("b_prime", "b_peel", "inv_alpha_b", "m_indptr", "m_valid", "max_m")


def _b_side(groups, n, k, g):
    return {
        "b_prime": (torch.randn(groups, n, k, generator=g, device="cuda") * 0.1).to(
            torch.float8_e4m3fn
        ),
        "b_peel": torch.randn(groups, n, 2 * R, generator=g, device="cuda").to(torch.bfloat16)
        * 0.1,
        "inv_alpha_b": torch.reciprocal(torch.rand(groups, n, generator=g, device="cuda") + 0.5),
    }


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


def _ragged(counts, n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    groups, cum_m = len(counts), sum(counts)
    indptr = torch.tensor([0, *torch.cumsum(torch.tensor(counts), 0).tolist()], dtype=torch.int32)
    return {
        "a": (torch.randn(cum_m, k, generator=g, device="cuda") * 0.1).to(torch.float8_e4m3fn),
        "b_prime": (torch.randn(groups, n, k, generator=g, device="cuda") * 0.1).to(
            torch.float8_e4m3fn
        ),
        "a_peel": (torch.randn(cum_m, 2 * R, generator=g, device="cuda") * 0.1).to(torch.bfloat16),
        "b_peel": (torch.randn(groups, n, 2 * R, generator=g, device="cuda") * 0.1).to(
            torch.bfloat16
        ),
        "alpha_a": (torch.rand(cum_m, generator=g, device="cuda") + 0.5).to(torch.bfloat16),
        "inv_alpha_b": torch.reciprocal(torch.rand(groups, n, generator=g, device="cuda") + 0.5),
        "m_indptr": indptr.cuda(),
        "m_valid": (indptr[1:] - indptr[:-1]).cuda(),
        "max_m": max(1, max(counts)),
    }


def _store(ops, config, store_rows=None):
    out = torch.full((ops["a"].shape[0], ops["b_prime"].shape[1]), -7.0, dtype=torch.bfloat16)
    return launch(ops, out.cuda(), config, store_rows=store_rows)


@pytest.mark.parametrize("case", list(_STORE_CASES), ids=list(_STORE_CASES))
def test_store_rows_writes_only_the_prefix(case):
    """Each group's first ``store_rows[g]`` rows equal the full launch's bit
    for bit; later rows keep what ``out`` held."""
    counts, stored, n, k, tile_m = _STORE_CASES[case]
    ops = _ragged(counts, n, k)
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
    ops = _ragged(counts, n, k)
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
    a_src = (torch.randn(rows, k, generator=g, device="cuda") * 0.1).to(torch.float8_e4m3fn)
    peel_src = torch.randn(rows, 2 * R, generator=g, device="cuda").to(torch.bfloat16) * 0.1
    alpha_src = (torch.rand(rows, generator=g, device="cuda") + 0.5).to(torch.bfloat16)
    return {
        "a_src": a_src,
        "peel_src": peel_src,
        "alpha_src": alpha_src,
        "a_mat": a_src[index].contiguous(),
        "peel_mat": peel_src[index].contiguous(),
        "alpha_mat": alpha_src[index].contiguous(),
        "a_rows": index.to(torch.int32),
        **_b_side(groups, n, k, g),
    }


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


_TILES = {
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
    config = _TILES[tile]()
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
    config = _TILES[tile]()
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
    config = _TILES[tile]()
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
    from pearl_gemm.grouped_mixed_gemm._host import segment_table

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
    m_indptr = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32)
    a_rows = torch.cat(rows_of).to(torch.int32)
    cum_m = int(m_indptr[-1])
    alpha = (2.0 ** torch.randint(-1, 2, (tokens,), generator=g, device="cuda")).to(torch.bfloat16)
    a_src = (torch.randn(tokens, k, generator=g, device="cuda") * 0.1).to(torch.float8_e4m3fn)
    b_prime = (torch.randn(groups, n, k, generator=g, device="cuda") * 0.1).to(torch.float8_e4m3fn)
    a_peel = torch.randn(tokens, 2 * R, generator=g, device="cuda").to(torch.bfloat16) * 0.1
    b_peel = torch.randn(groups, n, 2 * R, generator=g, device="cuda").to(torch.bfloat16) * 0.1
    inv_alpha_b = torch.reciprocal(torch.rand(groups, n, generator=g, device="cuda") + 0.5)
    store_rows = torch.tensor(counts, dtype=torch.int32, device="cuda")
    ops = {
        "a": a_src,
        "b_prime": b_prime,
        "a_peel": a_peel,
        "b_peel": b_peel,
        "inv_alpha_b": inv_alpha_b,
        "m_indptr": m_indptr.cuda(),
        "m_valid": store_rows,
        "max_m": tokens,
    }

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
