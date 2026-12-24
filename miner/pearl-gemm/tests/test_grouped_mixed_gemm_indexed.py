"""``grouped_mixed_gemm`` indexed A (``ASide.rows``) and the unmined serve
(:class:`Unmined`): each against the launch over the materialized copy, or the
mined launch, bit for bit."""

import dataclasses

import pytest

from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.grouped_mixed_gemm import supports_a_rows
from tests.helpers.grouped_mixed import launch, pinned
from tests.helpers.grouped_variants import (
    COUNTS,
    PINNED,
    assert_same,
    padded_problem,
    prefill_problem,
    problem_ops,
    serve,
)

pytestmark = pytest.mark.skipif(arch_of() is not Arch.SM100, reason="SM100-only launch variants")


@pytest.mark.parametrize("tile", ["2cta", "1sm-64x128", "1sm-128x128"])
@pytest.mark.parametrize("n", [512, 4096], ids=["n512", "n4096"])
def test_indexed_a_matches_the_materialized_copy(n, tile):
    """At the gate/up depth (k 6144) the output read by index equals the
    output over the permuted copy bit for bit, on each tile that takes it."""
    p = prefill_problem(1024, n, 6144)
    config = PINNED[tile]()
    assert supports_a_rows(config, p["cum_m"], len(COUNTS), Arch.SM100)
    want = serve(p, config, indexed=False)
    assert_same(serve(p, config, indexed=True), want)


def test_indexed_a_is_validated():
    """Indexed A has no N-paired form (its A multicast), and the index covers
    every permuted row."""
    p = prefill_problem(256, 256, 512)
    paired = pinned(1, 128, cluster_n=2)
    assert not supports_a_rows(paired, p["cum_m"], len(COUNTS), Arch.SM100)
    with pytest.raises(ValueError, match="indexed A"):
        serve(p, paired, indexed=True)
    assert supports_a_rows(pinned(1, 128), p["cum_m"], len(COUNTS), Arch.SM100)
    unpaired = dataclasses.replace(paired, cluster_n=1)
    assert unpaired.tile_m == paired.tile_m
    assert supports_a_rows(unpaired, p["cum_m"], len(COUNTS), Arch.SM100)
    p = prefill_problem(1024, 256, 512)
    p["a_rows"] = p["a_rows"].long()
    with pytest.raises(ValueError, match=r"a\.rows"):
        serve(p, pinned(2, 256), indexed=True)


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
    p = prefill_problem(1024, 4096, 6144)
    config = PINNED[tile]()
    want = serve(p, config, indexed=False, swiglu=True, fp8=fp8)
    assert_same(serve(p, config, indexed=True, swiglu=True, fp8=fp8), want, fp8)


# (tokens, n, k, seed) of each unmined case.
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
    """Ragged groups (empty, partial and whole tiles): on the unpaired tiles an
    :class:`Unmined` serve runs the lottery-free kernel, and every output byte
    (and FP8 group scale) matches the mined launch."""
    tokens, n, k, seed = shape
    p = prefill_problem(tokens, n, k, seed=seed)
    config = PINNED[tile]()
    kw = {"indexed": indexed, "swiglu": swiglu, "fp8": fp8}
    want = serve(p, config, record_hits=False, **kw)
    assert_same(serve(p, config, unmined=True, **kw), want, fp8)


def test_unmined_serve_takes_no_mining_layout():
    """An unmined serve has no segments, stored rows or zero peel head (the
    mined decode launches' layout)."""
    p = padded_problem([0, 3, 61], 256, 512)
    ops = problem_ops(p, True)
    for layout in (
        {"segments": p["segments"]},
        {"store_rows": p["store_rows"]},
        {"zero_peel_head": True},
    ):
        with pytest.raises(ValueError, match="unmined launch"):
            launch(ops, None, pinned(2, 256), unmined=True, rows=p["a_rows"], **layout)
