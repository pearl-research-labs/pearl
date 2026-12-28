"""Caller-owned host launch for the MoE mining grouped GEMM (CuTe DSL).

The grouped counterpart of ``mixed_gemm``: one launch runs every expert's
``A'[rows_e] @ B'[e].T`` with the mining fold, keyed BLAKE3 lottery, first-hit
publish and the BF16 peel and the per-row / per-column unscale. Operands are
the protocol's MoE inputs with A rows permuted so each expert's tokens are
contiguous and in ascending token order (the protocol's ``R[w]``), so a
lottery tile's rows are ``R[w][4r : 4r + 4]``. SM100 runs
``GroupedGemmSm100``, SM90 / SM120 the grouped mode of their fused kernel.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32
from quack.cute_dsl_utils import get_max_active_clusters

from .._utils._arch import Arch, arch_of, require_arch
from .._utils._compile import make_fake_stream, make_fake_tensor, single_flight_compile
from .._utils._stream import get_stream
from .._utils._validation import (
    require_bool,
    require_disjoint_writes,
    require_hit_signal,
    require_tensor,
    require_u32,
)
from ..grouped_fp8_gemm._host import (
    _INT32_MAX,
    _problem_dims,
    _require_scheduler_geometry,
    _sym,
    _validate_indptr,
    launch_clusters,
    launch_tile_m,
    tile_list_fits,
)
from ..grouped_fp8_gemm._kernel import (
    _ACTIVE_MAX_GROUPS,
    _F2_ROWS,
    _ROUTE_MAP_BYTES,
    _ROUTE_ONE_BLOCK_ROWS,
    FP8_GROUP,
    PEEL_FLAG_WORDS,
    ROUTE_FLAG_WORDS,
    ROUTE_ROWS,
    ROUTE_TOP_K,
    SEGMENT_WORDS,
    SWIGLU_INTERLEAVE,
    GroupedGemmSm100,
    peel_flag_words,
)
from ..grouped_fp8_gemm._schedule import CTA_TILE_M
from ..mixed_gemm._kernel_register_acc import LTILE_ROWS
from ..mixed_gemm._lottery import R2
from ..pow import HIT_PAYLOAD_K_ALIGN
from ._config import GroupedMixedGemmConfig, launch_cluster_n, supports_a_rows
from ._kernel import _GroupedFusedGemmSm90, _GroupedFusedGemmSm120
from ._spec import (
    ASide,
    BSide,
    Combine,
    GemmRoute,
    Groups,
    Lottery,
    PeelRoutedRows,
    PeelRows,
    Prologue,
    SwiGLU,
    Unmined,
)

_SUPPORTED_ARCHS = (Arch.SM90, Arch.SM100, Arch.SM120)

# The lottery column lattice: ``n`` is a multiple of it, so a lottery tile
# never straddles experts whatever the CTA tile width.
_LOTTERY_N = 128


def supports_grouped_mixed_gemm(
    device: torch.device | int | tuple[int, int] | None = None,
) -> bool:
    """Whether ``device`` (the current one when omitted; a ``(major, minor)``
    capability is also accepted) has the MoE mining grouped GEMM: SM100
    (``GroupedGemmSm100``) and SM90 / SM120 (their grouped fused kernel).
    Unknown majors return false, so expert layers stay on their unquantized
    path."""
    try:
        return arch_of(device) in _SUPPORTED_ARCHS
    except ValueError:
        return False


def grouped_mixed_gemm(
    a: ASide,
    b: BSide,
    groups: Groups,
    out: torch.Tensor | SwiGLU | Combine,
    lottery: Lottery | Unmined,
    *,
    config: GroupedMixedGemmConfig | None = None,
    segments: torch.Tensor | None = None,
    store_rows: torch.Tensor | None = None,
    prologue: Prologue | None = None,
) -> None:
    """Launch the MoE mining grouped GEMM into caller-owned outputs.

    ``a`` (:class:`ASide`) holds ``cum_m`` permuted rows (or indexes them),
    ``b`` (:class:`BSide`) the ``num_groups`` stacked ``(n, k)`` experts and
    ``groups`` (:class:`Groups`) each expert's row block. ``out`` is the bf16
    ``(cum_m, n)`` output, or a :class:`SwiGLU` or :class:`Combine` epilogue.
    ``n`` is a multiple of 128 and ``k`` of ``HIT_PAYLOAD_K_ALIGN``. Written
    buffers must not share bytes with any other operand. The host never reads
    device values.

    SM100 only:

    - ``segments`` (int32 table laid out as in ``GroupedGemmSm100.mine``):
      independently committed A segments per group, each with its own jackpot
      key, lottery lattice and credited rows; starts are multiples of
      ``ltile_rows`` within the group, a hit records the segment's key as its A
      commitment hash, and ``Lottery.pow_key`` is unused.
    - ``store_rows`` ``(num_groups,)`` int32, at most 32 groups, a tile wider
      than 128 and no SwiGLU: the constant-block launch. Every group is one
      whole cluster tile of rows, only its first ``store_rows[g]`` rows of
      ``out`` are written (every row is still mined), and groups without
      stored rows are not mined at all.
    - ``prologue`` (:class:`Prologue`, on an indexed-A segmented ``store_rows``
      launch): the in-grid routing (:class:`GemmRoute`, which writes
      ``a.rows``, ``segments`` and ``store_rows``) and / or the in-launch peel
      (:class:`PeelRows`, :class:`PeelRoutedRows`).

    Hits publish into ``lottery.hit_signal`` with ``M`` the expert's (or
    segment's) row count, ``TILE_ROW`` local to it and ``GROUP_ID`` the
    expert. ``config=None`` picks the tile shape from the average tokens per
    expert (``GroupedMixedGemmConfig.auto``).
    """
    cum_m, num_groups, n, k = _problem_dims(a.prime, b.prime)
    if a.rows is not None:
        cum_m = _indexed_rows(a.rows)
    device = a.prime.device
    arch = require_arch("grouped_mixed_gemm", device, *_SUPPORTED_ARCHS)
    if config is None:
        config = GroupedMixedGemmConfig.auto(cum_m, num_groups, n=n, arch=arch)
    _require_fused_kernel_config(arch, config)
    _require_extents(cum_m, num_groups, n, k)
    sm100 = arch is Arch.SM100
    # SM90/SM120 compile a fixed tile shape; a row-dependent key would only
    # add compile variants.
    cluster_n = launch_cluster_n(config, cum_m, num_groups) if sm100 else 1
    tile_m = launch_tile_m(config, cum_m, num_groups) if sm100 else CTA_TILE_M
    cluster_tile_shape_mn = (tile_m * config.mma_sm, config.tile_n * cluster_n)
    _require_scheduler_geometry(cum_m, num_groups, n, cluster_tile_shape_mn)

    swiglu = out if isinstance(out, SwiGLU) else None
    combine = out if isinstance(out, Combine) else None
    c = out if swiglu is None and combine is None else out.out
    peel = route = None
    if prologue is not None:
        peel, route = prologue.peel, prologue.route
    # The lottery-free kernel is the unmined serve's on the tiles that have one.
    unmined = isinstance(lottery, Unmined)
    if unmined:
        lottery = lottery.as_lottery()
        if segments is not None or store_rows is not None or a.zero_peel_head:
            raise ValueError("an unmined launch takes no segments, store_rows or zero peel head")
    if not sm100:
        _reject_sm100_features(arch, a, swiglu, combine, segments, store_rows, prologue)

    _require_a_side(a, config, cum_m, num_groups, k, arch)
    _require_output(
        c, a, b, swiglu, combine, cum_m, num_groups, n, device, config, store_rows, route
    )
    _require_store_rows(store_rows, swiglu, config, num_groups, device)
    _require_prologue(prologue, a, segments, store_rows, num_groups, k, device)
    _require_route(route, a.rows, segments, num_groups, cluster_tile_shape_mn[0], device)
    _require_lottery(lottery, device)
    _validate_indptr(groups.indptr, num_groups, device)
    # Values are the kernel's to clamp into the group's block (see
    # ``_validate_indptr``); no host read.
    require_tensor(
        "groups.valid",
        groups.valid,
        dtype=torch.int32,
        shape=(num_groups,),
        device=device,
        alignment=4,
    )
    _require_segments(segments, num_groups, device)
    _require_disjoint_operands(
        a, b, groups, c, lottery, swiglu, combine, segments, store_rows, prologue
    )

    # An SM90 256-row tile is one CTA, not a CTA pair.
    max_active_clusters = get_max_active_clusters(
        1 if arch is Arch.SM90 else config.mma_sm * cluster_n
    )
    if prologue is not None:
        _require_launch_grid(
            launch_clusters(cum_m, num_groups, n, cluster_tile_shape_mn, max_active_clusters),
            config.mma_sm,
            num_groups,
            route,
            peel,
        )
    variant = _Variant(
        ltile_rows=config.ltile_rows,
        ltile_cols=config.ltile_cols,
        mma_sm=config.mma_sm,
        tile_n=config.tile_n,
        cluster_n=cluster_n,
        tile_m=tile_m,
        max_active_clusters=max_active_clusters,
        swiglu=swiglu is not None,
        swiglu_fp8=swiglu is not None and swiglu.scales is not None,
        segmented=segments is not None,
        a_gather=a.rows is not None,
        store_rows=store_rows is not None,
        peel_half=a.zero_peel_head or peel is not None,
        tile_list=sm100
        and tile_list_fits(cum_m, num_groups, n, cluster_tile_shape_mn, max_active_clusters),
        lottery=not (unmined and sm100 and cluster_n == 1),
        gemm_peel=peel is not None,
        gemm_route=route is not None,
        # A route lays its groups out in whole blocks itself.
        const_blocks=store_rows is not None and route is None,
        peel_ordered=isinstance(peel, PeelRoutedRows),
        signal_down=route is not None and route.down_flags is not None,
        reduce_combine=combine is not None,
        route_rows=ROUTE_ROWS[0] if route is None else route.rows,
    )
    _compile_variant(torch.cuda.get_device_capability(device), variant)(
        a.prime,
        b.prime.view(num_groups * n, k),
        c,
        groups.indptr,
        groups.valid,
        a.peel,
        b.peel.view(num_groups * n, R2),
        a.alpha,
        b.inv_alpha.view(num_groups * n),
        lottery.pow_key.view(torch.uint32),
        lottery.threshold.view(torch.uint32),
        lottery.hit_signal.record_device_view,
        lottery.hit_signal.lock,
        lottery.commitment_hash_b.view(torch.uint32),
        Int32(n),
        Int32(lottery.layer_id),
        Int32(lottery.record_hits),
        get_stream(device.index or 0),
        *_trailing_operands(
            swiglu_scales=None if swiglu is None else swiglu.scales,
            segments=None if segments is None else segments.view(torch.uint32),
            a_rows=a.rows,
            store_rows=store_rows,
            f2=None if peel is None else peel.f2,
            x_scale=_f2_count_operand(peel),
            launch_flags=None if prologue is None else prologue.flags,
            route=_route_operands(route),
            peel_order=peel.order if isinstance(peel, PeelRoutedRows) else None,
            down_flags=None if route is None else route.down_flags,
            combine_tokens=None if combine is None else combine.tokens,
            route_overflow=None if route is None else route.overflow,
        ),
    )


# -- the compiled kernel --------------------------------------------------------


@dataclass(frozen=True)
class _Variant:
    """Every compile-time switch of one mining kernel (the compile cache key)."""

    ltile_rows: int
    ltile_cols: int
    mma_sm: int
    tile_n: int
    cluster_n: int
    tile_m: int
    max_active_clusters: int
    swiglu: bool
    swiglu_fp8: bool
    segmented: bool
    a_gather: bool
    store_rows: bool
    peel_half: bool
    tile_list: bool
    lottery: bool
    gemm_peel: bool
    gemm_route: bool
    const_blocks: bool
    peel_ordered: bool
    signal_down: bool
    reduce_combine: bool
    route_rows: int


def _make_kernel(arch: Arch, v: _Variant):
    lottery_flags = {
        "ltile_rows": v.ltile_rows,
        "ltile_cols": v.ltile_cols,
    }
    if arch is Arch.SM120:
        return _GroupedFusedGemmSm120(CTA_TILE_M, v.tile_n, **lottery_flags)
    if arch is Arch.SM90:
        return _GroupedFusedGemmSm90(CTA_TILE_M * v.mma_sm, v.tile_n, **lottery_flags)
    # Every other switch is a same-named ``GroupedGemmSm100`` keyword; the
    # cluster budget only sizes the launch. The stored-row launches mine only
    # their active groups (and only they do).
    switches = {f.name: getattr(v, f.name) for f in fields(v) if f.name != "max_active_clusters"}
    return GroupedGemmSm100(**switches, active_experts=v.store_rows)


def _i32_fake():
    return make_fake_tensor(cutlass.Int32, (_sym(),), leading_dim=0, divisibility=1)


def _u32_fake():
    return make_fake_tensor(cutlass.Uint32, (_sym(),), leading_dim=0, divisibility=4)


def _route_fakes():
    """``mine``'s ``route_*`` operand placeholders, in :func:`_route_operands` order."""
    return (
        make_fake_tensor(cutlass.Int32, (_sym(), ROUTE_TOP_K), leading_dim=1, divisibility=1),
        _i32_fake(),
        _u32_fake(),
        _u32_fake(),
        Int32(0),
        Int32(0),
        _i32_fake(),
        make_fake_tensor(cutlass.Uint32, (_sym(),), leading_dim=0, divisibility=1),
        _i32_fake(),
        _i32_fake(),
        _i32_fake(),
        _i32_fake(),
    )


_NO_ROUTE = (None,) * 12


def _route_operands(route: GemmRoute | None) -> tuple:
    """``route`` as ``mine``'s ``route_ids`` .. ``route_indptr`` (u32 key words,
    Int32 row offsets)."""
    if route is None:
        return _NO_ROUTE
    return (
        route.ids,
        route.id_map,
        route.pad_key.view(torch.uint32),
        route.down_key.view(torch.uint32),
        Int32(route.real_rows),
        Int32(route.down_real_rows),
        route.pad_valid,
        route.down_segments.view(torch.uint32),
        route.down_a_rows,
        route.down_positions,
        route.ordered,
        route.routed_indptr,
    )


def _f2_count_operand(peel: PeelRows | PeelRoutedRows | None) -> torch.Tensor | None:
    """``mine``'s one operand counting the in-launch peel's rows (its ``x_scale``):
    the row scales, or for routed rows the routed prefix whose last word counts them."""
    if peel is None:
        return None
    return peel.indptr if isinstance(peel, PeelRoutedRows) else peel.x_scale


def _trailing_operands(
    *,
    swiglu_scales=None,
    segments=None,
    a_rows=None,
    store_rows=None,
    f2=None,
    x_scale=None,
    launch_flags=None,
    route=_NO_ROUTE,
    peel_order=None,
    down_flags=None,
    combine_tokens=None,
    route_overflow=None,
) -> tuple:
    """``mine``'s optional trailing operands, named as its parameters, in its
    order; absent ones before a present one stay None, trailing ones are dropped."""
    operands = [
        swiglu_scales,
        segments,
        a_rows,
        store_rows,
        f2,
        x_scale,
        launch_flags,
        *route,
        peel_order,
        down_flags,
        combine_tokens,
        route_overflow,
    ]
    while operands and operands[-1] is None:
        operands.pop()
    return tuple(operands)


@single_flight_compile
def _compile_variant(capability: tuple, v: _Variant):
    kernel = _make_kernel(arch_of(capability), v)
    fp8 = cutlass.Float8E4M3FN
    bf16 = cutlass.BFloat16
    a_fake = make_fake_tensor(fp8, (_sym(), _sym(16)), leading_dim=1, divisibility=16)
    b_fake = make_fake_tensor(fp8, (_sym(), _sym(16)), leading_dim=1, divisibility=16)
    c_fake = (
        make_fake_tensor(fp8, (_sym(), _sym(16)), leading_dim=1, divisibility=16)
        if v.swiglu_fp8
        else make_fake_tensor(bf16, (_sym(), _sym(8)), leading_dim=1, divisibility=8)
    )
    pa_fake = make_fake_tensor(bf16, (_sym(), R2), leading_dim=1, divisibility=8)
    pb_fake = make_fake_tensor(bf16, (_sym(), R2), leading_dim=1, divisibility=8)
    ala_fake = (
        make_fake_tensor(cutlass.Float32, (_sym(),), leading_dim=0, divisibility=4)
        if v.reduce_combine
        else make_fake_tensor(bf16, (_sym(),), leading_dim=0, divisibility=8)
    )
    alb_fake = make_fake_tensor(cutlass.Float32, (_sym(),), leading_dim=0, divisibility=4)
    key_fake, thr_fake, hash_b_fake = _u32_fake(), _u32_fake(), _u32_fake()
    record_fake = _u32_fake()
    lock_fake = make_fake_tensor(cutlass.Int32, (_sym(),), leading_dim=0, divisibility=4)
    return cute.compile(
        kernel.mine,
        a_fake,
        b_fake,
        c_fake,
        _i32_fake(),  # m_indptr
        _i32_fake(),  # m_valid
        pa_fake,
        pb_fake,
        ala_fake,
        alb_fake,
        key_fake,
        thr_fake,
        record_fake,
        lock_fake,
        hash_b_fake,
        Int32(0),  # n
        Int32(0),  # layer_id
        Int32(0),  # record_hits
        v.max_active_clusters,
        make_fake_stream(),
        *_trailing_operands(
            swiglu_scales=make_fake_tensor(
                cutlass.Float32, (_sym(), _sym()), leading_dim=1, divisibility=1
            )
            if v.swiglu_fp8
            else None,
            segments=_u32_fake() if v.segmented else None,
            a_rows=_i32_fake() if v.a_gather else None,
            store_rows=_i32_fake() if v.store_rows else None,
            f2=make_fake_tensor(fp8, (R2 // 2, _sym(16)), leading_dim=1, divisibility=16)
            if v.gemm_peel
            else None,
            x_scale=make_fake_tensor(
                cutlass.Int32 if v.peel_ordered else cutlass.Float32,
                (_sym(),),
                leading_dim=None,
                divisibility=1,
            )
            if v.gemm_peel
            else None,
            launch_flags=_i32_fake() if v.gemm_peel or v.gemm_route else None,
            route=_route_fakes() if v.gemm_route else _NO_ROUTE,
            peel_order=_i32_fake() if v.peel_ordered else None,
            down_flags=_i32_fake() if v.signal_down else None,
            combine_tokens=_i32_fake() if v.reduce_combine else None,
            route_overflow=_i32_fake() if v.route_rows > _ROUTE_ONE_BLOCK_ROWS else None,
        ),
        options="--enable-tvm-ffi",
    )


# -- validation -----------------------------------------------------------------


def _require_fused_kernel_config(arch: Arch, config: GroupedMixedGemmConfig) -> None:
    """SM90 / SM120 run one CTA per tile and the register accumulator's 4-row
    lottery tiles; SM90 tiles are 128 wide."""
    if arch is Arch.SM100:
        return
    if (
        config.ltile_rows != LTILE_ROWS
        or (arch is Arch.SM120 and config.mma_sm != 1)
        or (arch is Arch.SM90 and config.tile_n != 128)
    ):
        raise ValueError(
            f"{arch.name} runs ltile_rows {LTILE_ROWS} and "
            + ("mma_sm 1 (no CTA pairs)" if arch is Arch.SM120 else "tile_n 128")
        )


def _require_extents(cum_m: int, num_groups: int, n: int, k: int) -> None:
    # ``_problem_dims`` only checks divisibility; the mining launch has no
    # empty-problem policy, so every extent must be positive.
    if num_groups <= 0 or n <= 0 or k <= 0:
        raise ValueError("num_groups, n, and k must be positive")
    if cum_m <= 0:
        raise ValueError("cum_m must be positive")
    if n % _LOTTERY_N:
        raise ValueError(f"n must be a multiple of {_LOTTERY_N}, got {n}")
    if k % HIT_PAYLOAD_K_ALIGN:
        raise ValueError(f"k must be divisible by {HIT_PAYLOAD_K_ALIGN}")


def _reject_sm100_features(arch, a, swiglu, combine, segments, store_rows, prologue) -> None:
    """SM90 / SM120 run the plain mined (or unmined) launch only."""
    used = [
        name
        for name, present in (
            ("SwiGLU", swiglu is not None),
            ("Combine", combine is not None),
            ("indexed A", a.rows is not None),
            ("zero_peel_head", a.zero_peel_head),
            ("segments", segments is not None),
            ("store_rows", store_rows is not None),
            ("prologue", prologue is not None),
        )
        if present
    ]
    if used:
        raise ValueError(f"{', '.join(used)}: SM100-only, got {arch.name}")


def _indexed_rows(a_rows: torch.Tensor) -> int:
    """The permuted row count under indexed A: ``a.rows``' length."""
    if a_rows.dim() != 1:
        raise ValueError(f"a.rows must be 1-D, got shape {tuple(a_rows.shape)}")
    return a_rows.shape[0]


def _require_a_side(
    a: ASide, config: GroupedMixedGemmConfig, cum_m: int, num_groups: int, k: int, arch: Arch
) -> None:
    """``a.prime`` is ``(cum_m, k)``, or under indexed A any ``(rows, k)``
    source with its ``a.rows`` index, rows at any 16-byte-aligned stride."""
    device = a.prime.device
    require_tensor(
        "a.prime",
        a.prime,
        dtype=torch.float8_e4m3fn,
        shape=(cum_m if a.rows is None else a.prime.shape[0], k),
        device=device,
        alignment=16,
        contiguous=a.rows is None,
    )
    require_bool("a.zero_peel_head", a.zero_peel_head)
    if a.rows is None:
        return
    if a.prime.stride(1) != 1 or a.prime.stride(0) % 16:
        raise ValueError("indexed A rows must be unit-stride with a 16-byte-aligned row stride")
    if not supports_a_rows(config, cum_m, num_groups, arch):
        raise ValueError("indexed A needs an SM100 tile without the N pair")
    require_tensor("a.rows", a.rows, dtype=torch.int32, shape=(cum_m,), device=device, alignment=4)


def _require_output(
    c: torch.Tensor,
    a: ASide,
    b: BSide,
    swiglu: SwiGLU | None,
    combine: Combine | None,
    cum_m: int,
    num_groups: int,
    n: int,
    device: torch.device,
    config: GroupedMixedGemmConfig,
    store_rows: torch.Tensor | None,
    route: GemmRoute | None,
) -> None:
    """The output with its epilogue's operands, and the peel and unscale operands
    it is computed from (all required). Under indexed A ``a.peel`` / ``a.alpha``
    are the unpermuted sources the kernel reads by index."""
    if any(t is None for t in (c, a.peel, b.peel, a.alpha, b.inv_alpha)):
        raise ValueError("out, a.peel, a.alpha, b.peel and b.inv_alpha are required")
    fp8 = swiglu is not None and swiglu.scales is not None
    if fp8:
        if config.tile_n != 2 * FP8_GROUP:
            raise ValueError(f"SwiGLU scales need config.tile_n={2 * FP8_GROUP}")
        # Each output row is whole FP8_GROUP groups: a partial group would mix in
        # the next expert's columns and write past the row.
        if n % (2 * FP8_GROUP):
            raise ValueError(f"SwiGLU scales need n % {2 * FP8_GROUP} == 0, got {n}")
        require_tensor(
            "swiglu.scales",
            swiglu.scales,
            dtype=torch.float32,
            shape=(cum_m, n // (2 * FP8_GROUP)),
            device=device,
            alignment=4,
        )
    out_rows = cum_m
    if combine is not None:
        if a.rows is None or store_rows is None or route is not None or config.tile_n <= 128:
            raise ValueError(
                "Combine needs an indexed-A store_rows launch on a tile wider than 128, "
                "without a route"
            )
        require_tensor(
            "combine.tokens", combine.tokens, dtype=torch.int32, shape=(cum_m,), device=device
        )
        out_rows = c.shape[0] if c.dim() == 2 else cum_m
    source_rows = cum_m if a.rows is None else a.prime.shape[0]
    for name, tensor, dtype, shape in (
        ("a.peel", a.peel, torch.bfloat16, (source_rows, R2)),
        ("b.peel", b.peel, torch.bfloat16, (num_groups, n, R2)),
        (
            "a.alpha",
            a.alpha,
            torch.float32 if combine is not None else torch.bfloat16,
            (source_rows,),
        ),
        ("b.inv_alpha", b.inv_alpha, torch.float32, (num_groups, n)),
        (
            "out",
            c,
            torch.float8_e4m3fn if fp8 else torch.bfloat16,
            (out_rows, n // 2 if swiglu is not None else n),
        ),
    ):
        # The FP8 SwiGLU epilogue stores each 128-code group as 32-byte words.
        alignment = 32 if name == "out" and fp8 else 16
        require_tensor(name, tensor, dtype=dtype, shape=shape, device=device, alignment=alignment)


def _require_lottery(lottery: Lottery, device: torch.device) -> None:
    require_u32("lottery.layer_id", lottery.layer_id)
    require_bool("lottery.record_hits", lottery.record_hits)
    require_hit_signal(lottery.hit_signal, device)
    for name, tensor in (
        ("lottery.pow_key", lottery.pow_key),
        ("lottery.threshold", lottery.threshold),
        ("lottery.commitment_hash_b", lottery.commitment_hash_b),
    ):
        require_tensor(name, tensor, dtype=torch.uint8, shape=(32,), device=device, alignment=16)


def _require_segments(segments: torch.Tensor | None, num_groups: int, device) -> None:
    """The segmented lottery's table (see ``grouped_mixed_gemm``)."""
    if segments is None:
        return
    require_tensor("segments", segments, dtype=torch.int32, device=device, alignment=4)
    words = segments.numel() - num_groups - 1
    if segments.dim() != 1 or words < 0 or words % SEGMENT_WORDS:
        raise ValueError(
            f"segments must be flat: {num_groups + 1} group words then {SEGMENT_WORDS} per segment"
        )


def _require_store_rows(
    store_rows: torch.Tensor | None,
    swiglu: SwiGLU | None,
    config: GroupedMixedGemmConfig,
    num_groups: int,
    device,
) -> None:
    """The constant-block launch: the TMA-stored C's ragged bound per group, and
    one mask word of active groups."""
    if store_rows is None:
        return
    if swiglu is not None or config.tile_n <= 128:
        raise ValueError(
            "store_rows needs a TMA-stored tile (tile_n > 128) without the fused SwiGLU"
        )
    # The active-group mask is one 32-bit word (and the router's duplicate check
    # and shared id map hold int8 local ids).
    if num_groups > _ACTIVE_MAX_GROUPS:
        raise ValueError(
            f"a store_rows launch mines at most {_ACTIVE_MAX_GROUPS} groups, got {num_groups}"
        )
    require_tensor(
        "store_rows", store_rows, dtype=torch.int32, shape=(num_groups,), device=device, alignment=4
    )


def _require_prologue(
    prologue: Prologue | None,
    a: ASide,
    segments: torch.Tensor | None,
    store_rows: torch.Tensor | None,
    num_groups: int,
    k: int,
    device,
) -> None:
    """The in-grid jobs' flags and the in-launch peel's operands."""
    if prologue is None:
        return
    peel, route = prologue.peel, prologue.route
    if peel is None and route is None:
        raise ValueError("a prologue runs a route, an in-launch peel or both")
    if a.rows is None or segments is None or store_rows is None:
        raise ValueError("a prologue needs an indexed-A segmented store_rows launch")
    _require_flags(
        "prologue.flags",
        prologue.flags,
        PEEL_FLAG_WORDS if route is None else ROUTE_FLAG_WORDS,
        device,
    )
    if peel is None:
        return
    require_tensor(
        "peel.f2",
        peel.f2,
        dtype=torch.float8_e4m3fn,
        shape=(R2 // 2, k),
        device=device,
        alignment=16,
    )
    if isinstance(peel, PeelRows):
        require_tensor(
            "peel.x_scale", peel.x_scale, dtype=torch.float32, device=device, contiguous=False
        )
        if peel.x_scale.dim() != 1 or not 0 < peel.x_scale.shape[0] <= a.prime.shape[0]:
            raise ValueError("peel.x_scale must be (m,) with 0 < m <= a.prime's rows")
        return
    if route is not None:
        raise ValueError("PeelRoutedRows peels a constant-block launch's rows: no route")
    require_tensor("peel.order", peel.order, dtype=torch.int32, device=device)
    if peel.order.dim() != 1:
        raise ValueError("peel.order must be (slots,)")
    require_tensor(
        "peel.indptr",
        peel.indptr,
        dtype=torch.int32,
        shape=(num_groups + 1,),
        device=device,
        contiguous=False,
    )


def _require_route(
    route: GemmRoute | None,
    a_rows: torch.Tensor | None,
    segments: torch.Tensor | None,
    num_groups: int,
    block: int,
    device,
) -> None:
    """The in-launch routing's operands (after :func:`_require_prologue`, which
    requires ``a_rows`` and ``segments``); every group is one ``block``-row
    cluster tile."""
    if route is None:
        return
    _require_route_bounds(route, a_rows, segments, num_groups, block)
    ids = route.ids
    max_rows = ROUTE_ROWS[-1]
    if ids.dim() != 2 or ids.shape[1] != ROUTE_TOP_K or not 0 < ids.shape[0] <= max_rows:
        raise ValueError(f"route ids must be (T, {ROUTE_TOP_K}) with 0 < T <= {max_rows}")
    if (route.overflow is not None) != (ids.shape[0] > _ROUTE_ONE_BLOCK_ROWS):
        raise ValueError(f"route takes the overflow word past {_ROUTE_ONE_BLOCK_ROWS} tokens only")
    require_tensor("route.ids", ids, dtype=torch.int32, device=device, contiguous=False)
    if ids.stride(1) != 1:
        raise ValueError("route ids rows must be unit-stride")
    require_tensor("route.id_map", route.id_map, dtype=torch.int32, device=device)
    slots = ids.shape[0] * ROUTE_TOP_K
    for name, tensor, shape in (
        ("route.pad_key", route.pad_key, (8,)),
        ("route.down_key", route.down_key, (8,)),
        ("route.pad_valid", route.pad_valid, (num_groups,)),
        ("route.down_segments", route.down_segments, tuple(segments.shape)),
        ("route.down_a_rows", route.down_a_rows, tuple(a_rows.shape)),
        ("route.down_positions", route.down_positions, (slots,)),
        ("route.ordered", route.ordered, (slots,)),
        ("route.routed_indptr", route.routed_indptr, (num_groups + 1,)),
        ("route.overflow", route.overflow, (1,)),
    ):
        if tensor is not None:
            require_tensor(name, tensor, dtype=torch.int32, shape=shape, device=device)
    if route.down_flags is not None:
        _require_flags("route.down_flags", route.down_flags, peel_flag_words(num_groups), device)


def _require_route_bounds(
    route: GemmRoute, a_rows: torch.Tensor, segments: torch.Tensor, num_groups: int, block: int
) -> None:
    """The route's extents: its id map, the tables it writes and its row offsets."""
    if route.id_map.dim() != 1 or not 0 < route.id_map.numel() <= _ROUTE_MAP_BYTES:
        raise ValueError(f"route.id_map must be 1-D with 1 to {_ROUTE_MAP_BYTES} entries")
    if a_rows.numel() < num_groups * block:
        raise ValueError(f"route needs a.rows to hold {num_groups} blocks of {block} rows")
    if segments.numel() < num_groups + 1 + 2 * num_groups * SEGMENT_WORDS:
        raise ValueError(
            f"route writes two segments per group: segments needs at least "
            f"{num_groups + 1 + 2 * num_groups * SEGMENT_WORDS} words"
        )
    for name, rows in (
        ("route.real_rows", route.real_rows),
        ("route.down_real_rows", route.down_real_rows),
    ):
        if not isinstance(rows, int) or not 0 <= rows <= _INT32_MAX - block:
            raise ValueError(f"{name} must be an int in [0, {_INT32_MAX - block}], got {rows!r}")


def _require_flags(name: str, flags, words: int, device) -> None:
    """``flags``: a 1-D int32 tensor of at least ``words`` words (the launch uses and
    re-zeroes its first ``words``)."""
    require_tensor(name, flags, dtype=torch.int32, device=device, alignment=4)
    if flags.dim() != 1 or flags.shape[0] < words:
        raise ValueError(f"{name} must be 1-D with at least {words} int32 words")


def _require_disjoint_operands(
    a, b, groups, c, lottery, swiglu, combine, segments, store_rows, prologue
) -> None:
    """Every buffer the kernel writes, the signal's record (published fields; its
    CUDA alias shares the pinned record's address) and claim latch included,
    shares no byte with another operand: an input carved from one would be
    overwritten mid-launch. A route writes its own ``a.rows`` / ``segments`` /
    ``store_rows`` tables; the in-launch peel writes ``a.peel``'s rows."""
    peel = None if prologue is None else prologue.peel
    route = None if prologue is None else prologue.route
    written = [
        ("out", c),
        ("swiglu.scales", None if swiglu is None else swiglu.scales),
        ("prologue.flags", None if prologue is None else prologue.flags),
        ("hit_signal.record", lottery.hit_signal.record_device_view),
        ("hit_signal.lock", lottery.hit_signal.lock),
    ]
    read = [
        ("a.prime", a.prime),
        ("b.prime", b.prime),
        ("b.peel", b.peel),
        ("a.alpha", a.alpha),
        ("b.inv_alpha", b.inv_alpha),
        ("lottery.pow_key", lottery.pow_key),
        ("lottery.threshold", lottery.threshold),
        ("groups.indptr", groups.indptr),
        ("groups.valid", groups.valid),
        ("lottery.commitment_hash_b", lottery.commitment_hash_b),
        ("combine.tokens", None if combine is None else combine.tokens),
    ]
    if peel is not None:
        read.append(("peel.f2", peel.f2))
        if isinstance(peel, PeelRows):
            read.append(("peel.x_scale", peel.x_scale))
        else:
            read += [("peel.order", peel.order), ("peel.indptr", peel.indptr)]
    (written if peel is not None else read).append(("a.peel", a.peel))
    route_tables = [("a.rows", a.rows), ("segments", segments), ("store_rows", store_rows)]
    if route is None:
        read += route_tables
    else:
        written += route_tables + list(route.tables())
        read += [("route.ids", route.ids), ("route.id_map", route.id_map)]
        read += [("route.pad_key", route.pad_key), ("route.down_key", route.down_key)]
    require_disjoint_writes(written, read)


def _require_launch_grid(
    num_clusters: int,
    mma_sm: int,
    num_groups: int,
    route: GemmRoute | None,
    peel: PeelRows | PeelRoutedRows | None,
) -> None:
    """The persistent grid's CTAs cover the prologue's jobs, which every CTA waits
    for: ``route``'s routing warps (four per CTA, one per group) and the F2 jobs
    (one per cluster, ``2 * _F2_ROWS`` source rows each, as many as ``x_scale``'s
    rows or -- bounding the routed rows -- ``order``'s)."""
    ctas = num_clusters * mma_sm
    if route is not None and num_groups > 4 * ctas:
        raise ValueError(f"route needs at most {4 * ctas} groups on this grid, got {num_groups}")
    if peel is not None:
        rows = (peel.order if isinstance(peel, PeelRoutedRows) else peel.x_scale).shape[0]
        jobs = -(-rows // (2 * _F2_ROWS))
        if jobs > num_clusters:
            raise ValueError(
                f"the in-launch peel's {rows} rows need {jobs} F2 jobs, past the "
                f"grid's {num_clusters} clusters (at most {2 * _F2_ROWS * num_clusters} rows)"
            )


def interleave_gate_up(t: torch.Tensor) -> torch.Tensor:
    """``(groups, 2I, ...)`` with gate rows ``[0, I)`` and up rows ``[I, 2I)`` ->
    blocks of ``SWIGLU_INTERLEAVE`` gate rows then the matching up rows: the
    B-side row order a :class:`SwiGLU` launch reads.

    A mining integration permutes the bf16 expert weights before the layer is
    committed (commitment, seedB and noise), so the committed B is the
    interleaved one and a hit's ``TILE_COLUMN`` indexes it. Permuting an
    already-noised B' (and its peel and unscale) gives the same GEMM output
    but proofs the verifier cannot rebuild; only kernel tests do that."""
    groups, n, *rest = t.shape
    if n % (2 * SWIGLU_INTERLEAVE):
        raise ValueError(f"gate + up rows ({n}) must be a multiple of {2 * SWIGLU_INTERLEAVE}")
    blocks = n // (2 * SWIGLU_INTERLEAVE)
    return (
        t.reshape(groups, 2, blocks, SWIGLU_INTERLEAVE, *rest)
        .transpose(1, 2)
        .reshape(groups, n, *rest)
        .contiguous()
    )
