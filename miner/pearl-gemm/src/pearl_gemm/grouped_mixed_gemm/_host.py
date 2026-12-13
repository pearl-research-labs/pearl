"""Caller-owned host launch for the MoE mining grouped GEMM (CuTe DSL).

The grouped counterpart of ``mixed_gemm``: one launch runs every expert's
``A'[rows_e] @ B'[e].T`` with the mining fold, keyed BLAKE3 lottery, first-hit
publish and (output mode) the BF16 peel and the per-row / per-column unscale.
Operands are the protocol's MoE inputs with A rows permuted so each expert's
tokens are contiguous and in ascending token order (the protocol's
``R[w]``), so a lottery tile's rows are ``R[w][4r : 4r + 4]``. SM100 runs
``GroupedGemmSm100``, SM90 / SM120 the grouped mode of their fused kernel.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import NamedTuple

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
    _SMALL_TILE_M_ROWS,
    _TILE_M_ROWS,
    WIDE_TILE_MIN_TOKENS_PER_GROUP,
    _problem_dims,
    _require_scheduler_geometry,
    _sched_counter,
    _sym,
    _validate_group_order,
    _validate_indptr,
    launch_clusters,
    launch_tile_m,
    select_cluster_n,
    select_tile_m,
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
from ..grouped_fp8_gemm._schedule import CTA_TILE_M, SCHED_COUNTER_WORDS, SCHEDULERS
from ..mixed_gemm._kernel_register_acc import LTILE_ROWS
from ..mixed_gemm._lottery import (
    DEFAULT_LTILE_COLS,
    DEFAULT_LTILE_ROWS,
    R2,
    SUPPORTED_LTILE_COLS,
    SUPPORTED_LTILE_ROWS,
)
from ..pow import HIT_PAYLOAD_K_ALIGN, HitSignal
from ..protocol_constants import BLOCK_SCALE_GROUP
from ._kernel import _GroupedFusedGemmSm90, _GroupedFusedGemmSm120

_SUPPORTED_ARCHS = (Arch.SM90, Arch.SM100, Arch.SM120)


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


# The lottery column lattice: ``n`` is a multiple of it, so a lottery tile
# never straddles experts whatever the CTA tile width.
_LOTTERY_N = 128


class GemmRoute(NamedTuple):
    """``grouped_mixed_gemm``'s ``route``: a segmented launch routes its gathered
    rows itself. ``ids`` are the ``(T, 8)`` int32 router ids (unit-stride rows at any
    row stride), ``id_map`` the ``(global experts + 1,)`` int32 global-to-local id
    map, the keys the pad and down pad planes' ``(8,)`` int32 jackpot key words
    and the row counts both pad planes' first source rows. The launch writes the
    tables: ``pad_valid`` ``(G,)`` (pad rows mined), the down launch's
    ``down_segments`` / ``down_a_rows`` (shaped as ``segments`` / ``a_rows``) and
    its router-slot ``down_positions`` ``(T * 8,)``, ``ordered`` ``(T * 8,)`` (the
    routed rows' source rows, group order) and ``routed_indptr`` ``(G + 1,)``
    (their exclusive prefix). Up to 256 tokens every group fits its one block;
    past it (the 512-row variant) a group routing more rows than its block keeps
    the block's first rows, drops the rest's router slots and adds them to
    ``overflow``, a ``(1,)`` int32 word the launch never resets (``None`` up to
    256 tokens)."""

    ids: torch.Tensor
    id_map: torch.Tensor
    pad_key: torch.Tensor
    down_key: torch.Tensor
    real_rows: int
    down_real_rows: int
    pad_valid: torch.Tensor
    down_segments: torch.Tensor
    down_a_rows: torch.Tensor
    down_positions: torch.Tensor
    ordered: torch.Tensor
    routed_indptr: torch.Tensor
    overflow: torch.Tensor | None = None

    @property
    def rows(self) -> int:
        """The launch's router rows: the compile variant (256 or 512) the tokens need."""
        return ROUTE_ROWS[0] if self.ids.shape[0] <= _ROUTE_ONE_BLOCK_ROWS else ROUTE_ROWS[-1]

    def tables(self) -> tuple[tuple[str, torch.Tensor], ...]:
        """The tables the launch writes, by name."""
        return (
            ("route.pad_valid", self.pad_valid),
            ("route.down_segments", self.down_segments),
            ("route.down_a_rows", self.down_a_rows),
            ("route.down_positions", self.down_positions),
            ("route.ordered", self.ordered),
            ("route.routed_indptr", self.routed_indptr),
            ("route.overflow", self.overflow),
        )


@dataclass(frozen=True)
class GroupedMixedGemmConfig:
    """Compile-time knobs of the MoE mining kernel.

    SM100: ``mma_sm`` / ``tile_n`` select the UMMA shape and the per-CTA tile
    width exactly as ``GroupedFp8GemmConfig`` does (``tile_m`` x ``tile_n``
    per CTA, the 2-CTA pair covering 256 rows); SM120 has no CTA pairs (``mma_sm=1``)
    and runs the static schedule only. SM90 runs the static schedule with
    ``tile_n=128``; ``mma_sm=2`` selects the 256-row tile, one CTA with two
    consumer warpgroups.
    The lottery observables are the same for every tile shape: the lottery
    lattice is expert-local and in ``ltile_rows x ltile_cols`` units, and hit
    records report lottery-tile coordinates.
    """

    ltile_rows: int = DEFAULT_LTILE_ROWS
    ltile_cols: int = DEFAULT_LTILE_COLS
    # Persistent tile schedule, as ``GroupedFp8GemmConfig.scheduler``. The
    # lottery observables (accumulators, messages, the single first winner
    # at a one-winner threshold) do not depend on which CTA runs a tile.
    scheduler: str = "static"
    mma_sm: int = 1
    tile_n: int = 128
    # CTA tile height and cluster N extent, pinned by ``auto`` from the rows it
    # was given (see ``grouped_fp8_gemm._host.launch_tile_m`` and
    # ``launch_cluster_n``); None on every explicitly constructed config. Not
    # knobs: neither changes any observable; both are compile-variant keys, so
    # ``auto`` fixes them once per row bucket. Ignored by equality and repr.
    # ``dataclasses.replace`` yields an explicit config (both pins reset and
    # each launch decides them, e.g. unpaired once the scheduler is dynamic);
    # call ``auto`` again with the changed knob to keep the bucket's variant.
    tile_m: int | None = field(default=None, init=False, compare=False, repr=False)
    cluster_n: int | None = field(default=None, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.scheduler not in SCHEDULERS:
            raise ValueError(f"scheduler must be one of {SCHEDULERS}")
        if type(self.mma_sm) is not int or self.mma_sm not in (1, 2):
            raise ValueError("mma_sm must be 1 or 2")
        if type(self.tile_n) is not int or self.tile_n not in (128, 256):
            raise ValueError("tile_n must be 128 or 256")
        for name, value in (("ltile_rows", self.ltile_rows), ("ltile_cols", self.ltile_cols)):
            if type(value) is not int:
                raise ValueError(f"{name} must be an int, got {value!r}")
        if self.ltile_rows not in SUPPORTED_LTILE_ROWS:
            raise ValueError(f"ltile_rows must be one of {SUPPORTED_LTILE_ROWS}")
        if self.ltile_cols not in SUPPORTED_LTILE_COLS[self.ltile_rows]:
            raise ValueError(
                f"ltile_cols must be one of {SUPPORTED_LTILE_COLS[self.ltile_rows]} "
                f"for ltile_rows={self.ltile_rows}"
            )
        if self.tile_n % self.ltile_cols:
            raise ValueError(f"ltile_cols must divide the {self.tile_n}-wide CTA tile")

    @property
    def cluster_tile_shape_mn(self) -> tuple[int, int]:
        """Output tile of one cluster at the pinned tile height and cluster N extent
        (128 rows and no N pair unpinned)."""
        return (self.tile_m or CTA_TILE_M) * self.mma_sm, self.tile_n * (self.cluster_n or 1)

    @classmethod
    def auto(
        cls,
        cum_m: int,
        num_groups: int,
        *,
        n: int | None = None,
        arch: Arch | None = None,
        device: torch.device | int | None = None,
        **knobs,
    ) -> GroupedMixedGemmConfig:
        """Tile shape for ``arch`` from the host-known average tokens per expert.

        SM100: the rule of ``GroupedFp8GemmConfig.auto`` (the mining kernel
        is always full-K): the 2-CTA 256-wide tile from
        ``WIDE_TILE_MIN_TOKENS_PER_GROUP`` tokens per expert on average, the
        1-SM 128-wide tile below -- 64 rows up to
        ``SMALL_TILE_MAX_TOKENS_PER_GROUP`` tokens per expert on average, else
        128, and between the two thresholds run as the N-adjacent cluster pair
        with A multicast (``select_cluster_n``); both pinned on the config.
        SM90: the same rule picks the 256- or 128-row tile, always 128 wide.
        SM120: the 128x128 tile. Explicit tile knobs win. ``arch`` defaults
        to ``device``'s.

        ``n`` (the expert width) clamps the auto-selected ``tile_n`` so the
        CTA tile never exceeds the expert: pass the per-expert ``n_e``, not
        the stacked ``num_groups * n_e``.
        """
        if arch is None:
            arch = arch_of(device)
        if arch is Arch.SM120:
            return cls(**knobs)
        wide = cum_m >= WIDE_TILE_MIN_TOKENS_PER_GROUP * num_groups
        knobs.setdefault("mma_sm", 2 if wide else 1)
        default_tile_n = 256 if wide and arch is Arch.SM100 else 128
        if n is not None and default_tile_n > n:
            default_tile_n = 128
        knobs.setdefault("tile_n", default_tile_n)
        cfg = cls(**knobs)
        if arch is Arch.SM100:
            # Only the SM100 kernel has the 64-row tile and the N-adjacent
            # cluster pair; SM90/SM120 compile their own fixed tile shape.
            object.__setattr__(
                cfg, "tile_m", select_tile_m(cfg.mma_sm, cfg.tile_n, cum_m, num_groups)
            )
            object.__setattr__(
                cfg, "cluster_n", _mining_cluster_n(cfg.scheduler, cfg.mma_sm, cum_m, num_groups)
            )
        return cfg

    @classmethod
    def pinned(cls, *, tile_m: int, cluster_n: int, **knobs) -> GroupedMixedGemmConfig:
        """An SM100 config with its CTA tile height and cluster N extent pinned
        as ``auto`` pins them, for a launch whose rows are only known on the
        device (a segmented launch over constant expert blocks). Only pins
        ``auto`` can choose: the 64-row tile on the 1-SM 128-wide tile, the
        N pair (``cluster_n=2``) on the 1-SM tile under the static schedule."""
        cfg = cls(**knobs)
        small = cfg.mma_sm == 1 and cfg.tile_n == 128
        if tile_m not in ((_SMALL_TILE_M_ROWS, _TILE_M_ROWS) if small else (_TILE_M_ROWS,)):
            raise ValueError(
                f"tile_m={tile_m!r} is no tile height of mma_sm={cfg.mma_sm}, tile_n={cfg.tile_n}"
            )
        paired = cfg.mma_sm == 1 and cfg.scheduler == "static"
        if cluster_n not in ((1, 2) if paired else (1,)):
            raise ValueError(
                f"cluster_n={cluster_n!r}: 1, or 2 on the 1-SM tile under the static schedule"
            )
        object.__setattr__(cfg, "tile_m", tile_m)
        object.__setattr__(cfg, "cluster_n", cluster_n)
        return cfg


def _mining_cluster_n(scheduler: str, mma_sm: int, cum_m: int, num_groups: int) -> int:
    """``select_cluster_n`` for the mining kernel, which pairs only under the
    static schedule: the N pair's publish token is one arrive and one wait per
    tile, so both ranks must run the same tile count, and only the static
    schedule fixes that count per cluster."""
    if scheduler != "static":
        return 1
    return select_cluster_n(mma_sm, cum_m, num_groups)


def launch_cluster_n(config: GroupedMixedGemmConfig, cum_m: int, num_groups: int) -> int:
    """The cluster N extent a launch compiles for: the one ``auto`` pinned, or -- for
    an explicitly constructed config -- the launch's own (``_mining_cluster_n``)."""
    if config.cluster_n is not None:
        return config.cluster_n
    return _mining_cluster_n(config.scheduler, config.mma_sm, cum_m, num_groups)


# The operands that exist only to produce ``out``: the BF16 peel matrices and
# the row/column unscale vectors. Dropping ``out`` drops all of them.
_OUTPUT_OPERANDS = ("out", "a_peel", "b_peel", "alpha_a", "inv_alpha_b")


def _route_fakes():
    """``gemm_route``'s operand placeholders, in ``grouped_mixed_gemm``'s ``route`` order."""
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


def _u32_fake():
    return make_fake_tensor(cutlass.Uint32, (_sym(),), leading_dim=0, divisibility=4)


@dataclass(frozen=True)
class _Variant:
    """Every compile-time switch of one mining kernel (the compile cache key)."""

    emit_output: bool
    snapshot_payload: bool
    ltile_rows: int
    ltile_cols: int
    scheduler: str
    has_group_order: bool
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
    active_experts: bool
    signal_down: bool
    reduce_combine: bool
    route_rows: int


def _make_kernel(arch: Arch, v: _Variant):
    lottery_flags = {
        "snapshot_payload": v.snapshot_payload,
        "ltile_rows": v.ltile_rows,
        "ltile_cols": v.ltile_cols,
    }
    if arch is Arch.SM120:
        return _GroupedFusedGemmSm120(CTA_TILE_M, v.tile_n, **lottery_flags)
    if arch is Arch.SM90:
        return _GroupedFusedGemmSm90(CTA_TILE_M * v.mma_sm, v.tile_n, **lottery_flags)
    return GroupedGemmSm100(
        scale_major_k=False,
        mma_sm=v.mma_sm,
        mining=True,
        emit_output=v.emit_output,
        scheduler=v.scheduler,
        has_group_order=v.has_group_order,
        tile_n=v.tile_n,
        cluster_n=v.cluster_n,
        tile_m=v.tile_m,
        swiglu=v.swiglu,
        swiglu_fp8=v.swiglu_fp8,
        segmented=v.segmented,
        a_gather=v.a_gather,
        store_rows=v.store_rows,
        peel_half=v.peel_half,
        tile_list=v.tile_list,
        lottery=v.lottery,
        gemm_peel=v.gemm_peel,
        gemm_route=v.gemm_route,
        const_blocks=v.const_blocks,
        peel_ordered=v.peel_ordered,
        active_experts=v.active_experts,
        signal_down=v.signal_down,
        reduce_combine=v.reduce_combine,
        route_rows=v.route_rows,
        **lottery_flags,
    )


def _i32_fake():
    return make_fake_tensor(cutlass.Int32, (_sym(),), leading_dim=0, divisibility=1)


@single_flight_compile
def _compile_variant(capability: tuple, v: _Variant):
    kernel = _make_kernel(arch_of(capability), v)
    fp8 = cutlass.Float8E4M3FN
    bf16 = cutlass.BFloat16
    a_fake = make_fake_tensor(fp8, (_sym(), _sym(16)), leading_dim=1, divisibility=16)
    b_fake = make_fake_tensor(fp8, (_sym(), _sym(16)), leading_dim=1, divisibility=16)
    c_fake = pa_fake = pb_fake = ala_fake = alb_fake = None
    if v.emit_output:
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
    payload_fakes = tuple(_u32_fake() if v.snapshot_payload else None for _ in range(4))
    sched_fake = (
        make_fake_tensor(cutlass.Int32, (SCHED_COUNTER_WORDS,), leading_dim=0, divisibility=1)
        if v.scheduler == "dynamic"
        else None
    )
    return cute.compile(
        kernel.mine,
        a_fake,
        b_fake,
        c_fake,
        _i32_fake(),  # m_indptr
        _i32_fake(),  # m_valid
        sched_fake,
        _i32_fake() if v.has_group_order else None,
        pa_fake,
        pb_fake,
        ala_fake,
        alb_fake,
        key_fake,
        thr_fake,
        record_fake,
        lock_fake,
        hash_b_fake,
        *payload_fakes,
        Int32(0),  # n
        Int32(0),  # layer_id
        Int32(0),  # record_hits
        v.max_active_clusters,
        make_fake_stream(),
        *_trailing_operands(
            make_fake_tensor(cutlass.Float32, (_sym(), _sym()), leading_dim=1, divisibility=1)
            if v.swiglu_fp8
            else None,
            _u32_fake() if v.segmented else None,
            _i32_fake() if v.a_gather else None,
            _i32_fake() if v.store_rows else None,
            make_fake_tensor(fp8, (R2 // 2, _sym(16)), leading_dim=1, divisibility=16)
            if v.gemm_peel
            else None,
            make_fake_tensor(
                cutlass.Int32 if v.peel_ordered else cutlass.Float32,
                (_sym(),),
                leading_dim=None,
                divisibility=1,
            )
            if v.gemm_peel
            else None,
            _i32_fake() if v.gemm_peel or v.gemm_route else None,
            *(_route_fakes() if v.gemm_route else (None,) * 12),
            _i32_fake() if v.peel_ordered else None,
            _i32_fake() if v.signal_down else None,
            _i32_fake() if v.reduce_combine else None,
            _i32_fake() if v.route_rows > _ROUTE_ONE_BLOCK_ROWS else None,
        ),
        options="--enable-tvm-ffi",
    )


def _route_operands(route: GemmRoute | None) -> tuple:
    """``route`` as ``mine``'s trailing operands (u32 key words, Int32 row offsets)."""
    if route is None:
        return (None,) * 12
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


def _trailing_operands(*operands):
    """``mine``'s optional trailing operands (SwiGLU scales, segment table,
    indexed-A row index, stored rows) positionally: an absent one keeps its
    slot as None when a later one is present, and trailing absent ones are
    dropped."""
    operands = list(operands)
    while operands and operands[-1] is None:
        operands.pop()
    return tuple(operands)


def _resolve_emit_output(
    out: torch.Tensor | None,
    a_peel: torch.Tensor | None,
    b_peel: torch.Tensor | None,
    alpha_a: torch.Tensor | None,
    inv_alpha_b: torch.Tensor | None,
    cum_m: int,
    num_groups: int,
    n: int,
    device: torch.device,
    swiglu: bool = False,
    swiglu_fp8: bool = False,
    source_rows: int | None = None,
    reduce_combine: bool = False,
) -> bool:
    """Select and validate the output or the lottery-only variant.

    ``source_rows`` (indexed A): ``a_peel`` / ``alpha_a`` are the
    unpermuted ``source_rows``-row operands the kernel reads by index.

    All five operands present compiles the output kernel, all five ``None``
    the lottery-only kernel; any other mixture is a caller bug and raises.
    """
    operands = (out, a_peel, b_peel, alpha_a, inv_alpha_b)
    present = [t is not None for t in operands]
    if any(present) != all(present):
        raise ValueError(
            f"{', '.join(_OUTPUT_OPERANDS)} must be all present (output kernel) "
            "or all None (lottery-only kernel)"
        )
    if not any(present):
        if swiglu or reduce_combine:
            raise ValueError("swiglu / reduce_combine needs the output variant")
        return False
    out_rows = out.shape[0] if reduce_combine and out.dim() == 2 else cum_m
    for name, tensor, dtype, shape in (
        ("a_peel", a_peel, torch.bfloat16, (source_rows or cum_m, R2)),
        ("b_peel", b_peel, torch.bfloat16, (num_groups, n, R2)),
        (
            "alpha_a",
            alpha_a,
            torch.float32 if reduce_combine else torch.bfloat16,
            (source_rows or cum_m,),
        ),
        ("inv_alpha_b", inv_alpha_b, torch.float32, (num_groups, n)),
        (
            "out",
            out,
            torch.float8_e4m3fn if swiglu_fp8 else torch.bfloat16,
            (out_rows, n // 2 if swiglu else n),
        ),
    ):
        # The FP8 SwiGLU epilogue stores each 128-code group as 32-byte words.
        alignment = 32 if name == "out" and swiglu_fp8 else 16
        require_tensor(name, tensor, dtype=dtype, shape=shape, device=device, alignment=alignment)
    return True


def _resolve_payload_planes(
    a_codes: torch.Tensor | None,
    a_scales: torch.Tensor | None,
    cum_m: int,
    k: int,
    device: torch.device,
) -> bool:
    """Select and validate the payload (both planes) or payload-less (both
    ``None``) variant; a mixture is a caller bug and raises."""
    if (a_codes is None) != (a_scales is None):
        raise ValueError("a_codes and a_scales must be both present (payload) or both None")
    if a_codes is None:
        return False
    require_tensor(
        "a_codes", a_codes, dtype=torch.int8, shape=(cum_m, k), device=device, alignment=16
    )
    require_tensor(
        "a_scales",
        a_scales,
        dtype=torch.bfloat16,
        shape=(cum_m, k // BLOCK_SCALE_GROUP),
        device=device,
        alignment=16,
    )
    return True


def _require_fused_kernel_config(
    arch: Arch, config: GroupedMixedGemmConfig, group_order: torch.Tensor | None
) -> None:
    """SM90 / SM120 run the static schedule in expert order with one CTA per
    tile and the register accumulator's 4-row lottery tiles; SM90 tiles are
    128 wide."""
    if arch is Arch.SM100:
        return
    if (
        config.scheduler != "static"
        or group_order is not None
        or config.ltile_rows != LTILE_ROWS
        or (arch is Arch.SM120 and config.mma_sm != 1)
        or (arch is Arch.SM90 and config.tile_n != 128)
    ):
        raise ValueError(
            f"{arch.name} runs the static schedule in expert order: scheduler must be "
            f"'static', group_order None and ltile_rows {LTILE_ROWS}"
            + (", mma_sm 1 (no CTA pairs)" if arch is Arch.SM120 else ", tile_n 128")
        )


def _validate_segments(
    segments: torch.Tensor, num_groups: int, arch: Arch, snapshot_payload: bool, device
) -> None:
    """The segmented lottery's preconditions (see ``grouped_mixed_gemm``)."""
    if arch is not Arch.SM100:
        raise ValueError("segments are implemented on SM100 only")
    if snapshot_payload:
        raise ValueError("segments publish payload-less records: pass a_codes/a_scales as None")
    require_tensor("segments", segments, dtype=torch.int32, device=device, alignment=4)
    words = segments.numel() - num_groups - 1
    if segments.dim() != 1 or words < 0 or words % SEGMENT_WORDS:
        raise ValueError(
            f"segments must be flat: {num_groups + 1} group words then {SEGMENT_WORDS} per segment"
        )


def grouped_mixed_gemm(
    a_prime: torch.Tensor,
    b_prime: torch.Tensor,
    a_peel: torch.Tensor | None,
    b_peel: torch.Tensor | None,
    alpha_a: torch.Tensor | None,
    inv_alpha_b: torch.Tensor | None,
    pow_key: torch.Tensor,
    threshold: torch.Tensor,
    out: torch.Tensor | None,
    m_indptr: torch.Tensor,
    hit_signal: HitSignal,
    a_codes: torch.Tensor | None,
    a_scales: torch.Tensor | None,
    commitment_hash_b: torch.Tensor,
    m_valid: torch.Tensor,
    *,
    config: GroupedMixedGemmConfig | None = None,
    layer_id: int = 0,
    record_hits: bool = True,
    group_order: torch.Tensor | None = None,
    swiglu: bool = False,
    swiglu_scales: torch.Tensor | None = None,
    segments: torch.Tensor | None = None,
    a_rows: torch.Tensor | None = None,
    store_rows: torch.Tensor | None = None,
    peel_zero_head: bool = False,
    lottery: bool = True,
    f2: torch.Tensor | None = None,
    x_scale: torch.Tensor | None = None,
    launch_flags: torch.Tensor | None = None,
    route: GemmRoute | None = None,
    const_blocks: bool = False,
    peel_order: torch.Tensor | None = None,
    peel_indptr: torch.Tensor | None = None,
    active_experts: bool = False,
    down_flags: torch.Tensor | None = None,
    combine_tokens: torch.Tensor | None = None,
) -> None:
    """Launch the MoE mining grouped GEMM into caller-owned outputs.

    Operands. A-side tensors (``a_prime`` ``(cum_m, k)`` e4m3, ``a_peel``,
    ``alpha_a``, ``a_codes``, ``a_scales``) are permuted so expert ``e`` owns rows
    ``[m_indptr[e], m_indptr[e + 1])`` in ascending token order; B-side tensors
    (``b_prime`` ``(num_groups, n, k)`` e4m3, ``b_peel``, ``inv_alpha_b``) are
    stacked per expert. ``m_valid`` ``(num_groups,)`` int32 is each expert's real
    row count; tiles reaching past it are hashed but never published. ``n`` is a
    multiple of 128 and ``k`` of ``HIT_PAYLOAD_K_ALIGN``. Written buffers must not
    share bytes with any other operand. The host never reads device values.

    Variants (SM100 unless noted; each a compile variant):

    - ``out``, ``a_peel``, ``b_peel``, ``alpha_a``, ``inv_alpha_b`` all ``None``:
      the lottery-only kernel. SM90 / SM120 compile the output kernel only.
    - ``a_codes`` / ``a_scales``: a hit record carries the expert's rows as payload
      when they fit; both ``None`` publishes payload-less records.
    - ``group_order``: the persistent schedule's group visiting order.
    - ``swiglu``: ``out`` is the bf16 ``(cum_m, n / 2)`` silu(gate) * up of
      gate/up-interleaved B rows (:func:`interleave_gate_up`); with
      ``swiglu_scales`` ``(cum_m, n / 256)`` f32 it is quantized to e4m3 in 1x128
      groups (``tile_n == 256``).
    - ``segments`` (payload-less, see :func:`segment_table`): independently
      committed A segments per group, each with its own jackpot key, lottery
      lattice and credited rows; starts are multiples of ``ltile_rows`` within
      the group, a hit records the segment's key as its A commitment hash, and
      ``pow_key`` is unused.
    - ``a_rows``: indexed A. ``a_prime``, ``a_peel``, ``alpha_a`` are unpermuted
      sources and permuted row ``r`` is source row ``a_rows[r]``; an entry outside
      ``[0, rows)`` gathers zeros and stores zeros. No N pair.
    - ``store_rows`` ``(num_groups,)`` int32: only each group's first
      ``store_rows[g]`` rows of ``out`` are written; every row is still mined.
    - ``const_blocks``: every group is one whole cluster tile of rows; ``route``
      implies it.
    - ``peel_zero_head``: ``a_peel[:, :R]`` is zero, so the peel issues only the
      second half of its K.
    - ``lottery=False``: an unmined serve (no fold, hash or publish), same ``out``.
    - ``f2`` with ``x_scale`` and ``launch_flags`` (indexed-A ``store_rows`` with
      ``peel_zero_head``): the launch writes the first ``m = len(x_scale)`` source
      rows' ``a_peel = [0 | bf16(A' F2^T)]`` itself; the grid's first
      ``ceil(m / 64)`` clusters run one 64-row F2 job each, so ``m`` is bounded by
      the grid. ``launch_flags`` (at least ``PEEL_FLAG_WORDS`` int32 words) is zero
      before the first launch and left zero by every launch.
    - ``peel_order`` with ``peel_indptr`` (with ``f2`` and ``const_blocks``, no
      ``route`` or ``x_scale``): the in-launch peel's rows are source rows
      ``peel_order[s]`` for ``s < peel_indptr[-1] <= len(peel_order)``.
    - ``active_experts`` (``const_blocks`` or ``route`` with ``store_rows``, at
      most 32 groups): only groups with routed rows are mined.
    - ``route`` (a :class:`GemmRoute`, with ``launch_flags`` of at least
      ``ROUTE_FLAG_WORDS`` words; indexed-A segmented ``store_rows``, at most 32
      groups): the launch routes its rows itself and writes ``a_rows``,
      ``segments``, ``store_rows`` and ``route``'s tables.
    - ``down_flags`` (``route`` with ``store_rows``; ``peel_flag_words(G)`` words,
      zero before the first launch): signals the down launch's ``down_rows``.
    - ``combine_tokens`` ``(cum_m,)`` int32 (indexed-A ``store_rows`` output on a
      tile wider than 128, no SwiGLU or ``route``): row ``r``'s output is added
      into ``out`` row ``combine_tokens[r]`` (an entry outside ``out``'s rows adds
      nothing), and ``alpha_a`` is the fp32 factor applied in place of
      ``1 / alpha_a``.

    Hits publish into ``hit_signal`` with ``M`` the expert's (or segment's) row
    count, ``TILE_ROW`` local to it and ``GROUP_ID`` the expert. ``config=None``
    picks the tile shape from the average tokens per expert
    (``GroupedMixedGemmConfig.auto``).
    """
    cum_m, num_groups, n, k = _problem_dims(a_prime, b_prime)
    cum_m = _indexed_cum_m(a_rows, cum_m)
    device = a_prime.device
    arch = require_arch("grouped_mixed_gemm", device, *_SUPPORTED_ARCHS)
    capability = torch.cuda.get_device_capability(device)
    if config is None:
        config = GroupedMixedGemmConfig.auto(cum_m, num_groups, n=n, arch=arch)
    _require_fused_kernel_config(arch, config, group_order)
    _require_extents(cum_m, num_groups, n, k)
    sm100 = arch is Arch.SM100
    # SM90/SM120 compile a fixed tile shape; a row-dependent key would only
    # add compile variants.
    cluster_n = launch_cluster_n(config, cum_m, num_groups) if sm100 else 1
    tile_m = launch_tile_m(config, cum_m, num_groups) if sm100 else CTA_TILE_M
    cluster_tile_shape_mn = (tile_m * config.mma_sm, config.tile_n * cluster_n)
    _require_scheduler_geometry(cum_m, num_groups, n, cluster_tile_shape_mn)
    _require_swiglu(swiglu, swiglu_scales, arch, config, cum_m, n, device)
    # Before the output checks: under indexed A they size against a_rows'
    # length, so a config that cannot take a_rows must fail here first.
    _require_a_rows(a_prime, a_rows, config, cum_m, num_groups, k, arch)
    _require_sm100_variants(
        arch, lottery=lottery, peel_zero_head=peel_zero_head, const_blocks=const_blocks
    )
    _require_unmined_output(
        lottery=lottery,
        record_hits=record_hits,
        out=out,
        segments=segments,
        store_rows=store_rows,
        a_codes=a_codes,
        peel_zero_head=peel_zero_head,
    )
    reduce_combine = _require_combine(
        combine_tokens, arch, a_rows, swiglu, store_rows, route, config, cum_m, device
    )
    emit_output = _resolve_emit_output(
        out,
        a_peel,
        b_peel,
        alpha_a,
        inv_alpha_b,
        cum_m,
        num_groups,
        n,
        device,
        swiglu,
        swiglu_scales is not None,
        a_prime.shape[0] if a_rows is not None else None,
        reduce_combine=reduce_combine,
    )
    if not emit_output and arch is not Arch.SM100:
        raise ValueError(f"the lottery-only kernel is implemented on SM100 only, got {arch.name}")
    require_u32("layer_id", layer_id)
    require_bool("record_hits", record_hits)
    require_hit_signal(hit_signal, device)
    gemm_peel = _require_gemm_peel(
        f2=f2,
        x_scale=x_scale,
        launch_flags=launch_flags,
        a_prime=a_prime,
        a_rows=a_rows,
        segments=segments,
        peel_zero_head=peel_zero_head,
        arch=arch,
        peel_order=peel_order,
        peel_indptr=peel_indptr,
        num_groups=num_groups,
    )
    _require_peel_order(peel_order, route, const_blocks)
    _require_gemm_route(
        route, launch_flags, a_rows, segments, store_rows, num_groups, cluster_tile_shape_mn[0]
    )
    store_rows = _resolve_store_rows(
        store_rows, emit_output, swiglu, config, num_groups, device, arch
    )
    _require_active_experts(
        active_experts, const_blocks or route is not None, store_rows, num_groups
    )
    _require_down_flags(down_flags, route is not None, store_rows, num_groups, arch, device)
    require_tensor(
        "b_prime",
        b_prime,
        dtype=torch.float8_e4m3fn,
        shape=(num_groups, n, k),
        device=device,
        alignment=16,
    )
    for name, tensor in (
        ("pow_key", pow_key),
        ("threshold", threshold),
        ("commitment_hash_b", commitment_hash_b),
    ):
        require_tensor(name, tensor, dtype=torch.uint8, shape=(32,), device=device, alignment=16)
    _validate_indptr(m_indptr, num_groups, device)
    snapshot_payload = _resolve_payload_planes(a_codes, a_scales, cum_m, k, device)
    if segments is not None:
        _validate_segments(segments, num_groups, arch, snapshot_payload, device)
    # Values are the kernel's to clamp into the group's block (see
    # ``_validate_indptr``); no host read.
    require_tensor(
        "m_valid", m_valid, dtype=torch.int32, shape=(num_groups,), device=device, alignment=4
    )
    _validate_group_order(group_order, num_groups, device)
    # Every buffer the kernel writes, the signal's record (published fields;
    # its CUDA alias shares the pinned record's address) and claim latch
    # included: an input carved from either would be overwritten mid-launch.
    # The routing launch writes its own a_rows / segments / store_rows tables;
    # the in-launch peel writes a_peel's rows.
    written = [
        ("out", out),
        ("swiglu_scales", swiglu_scales),
        ("launch_flags", launch_flags),
        ("down_flags", down_flags),
        ("hit_signal.record", hit_signal.record_device_view),
        ("hit_signal.lock", hit_signal.lock),
        ("hit_signal.codes_payload", hit_signal.codes_payload),
        ("hit_signal.scales_payload", hit_signal.scales_payload),
    ]
    read = [
        ("a_prime", a_prime),
        ("b_prime", b_prime),
        ("b_peel", b_peel),
        ("alpha_a", alpha_a),
        ("inv_alpha_b", inv_alpha_b),
        ("pow_key", pow_key),
        ("threshold", threshold),
        ("m_indptr", m_indptr),
        ("m_valid", m_valid),
        ("a_codes", a_codes),
        ("a_scales", a_scales),
        ("commitment_hash_b", commitment_hash_b),
        ("group_order", group_order),
        ("combine_tokens", combine_tokens),
        ("f2", f2),
        ("x_scale", x_scale),
        ("peel_order", peel_order),
        ("peel_indptr", peel_indptr),
    ]
    (written if gemm_peel else read).append(("a_peel", a_peel))
    route_tables = [("a_rows", a_rows), ("segments", segments), ("store_rows", store_rows)]
    if route is None:
        read += route_tables
    else:
        written += route_tables + list(route.tables())
        read += [("route.ids", route.ids), ("route.id_map", route.id_map)]
        read += [("route.pad_key", route.pad_key), ("route.down_key", route.down_key)]
    require_disjoint_writes(written, read)

    # With the planes present the snapshot is decided per hit at run time
    # (the winning group's rows must fit the signal); without them the
    # variant carries no copy and records publish payload-less.
    payload_views = (
        (
            a_codes.view(torch.uint32).reshape(-1),
            a_scales.view(torch.uint32).reshape(-1),
            hit_signal.codes_payload.view(torch.uint32),
            hit_signal.scales_payload.view(torch.uint32),
        )
        if snapshot_payload
        else (None, None, None, None)
    )
    # An SM90 256-row tile is one CTA, not a CTA pair.
    max_active_clusters = get_max_active_clusters(
        1 if arch is Arch.SM90 else config.mma_sm * cluster_n
    )
    if gemm_peel or route is not None:
        _require_launch_grid(
            launch_clusters(cum_m, num_groups, n, cluster_tile_shape_mn, max_active_clusters),
            config.mma_sm,
            num_groups,
            route,
            x_scale if peel_order is None else peel_order,
        )
    variant = _Variant(
        emit_output=emit_output,
        snapshot_payload=snapshot_payload,
        ltile_rows=config.ltile_rows,
        ltile_cols=config.ltile_cols,
        scheduler=config.scheduler,
        has_group_order=group_order is not None,
        mma_sm=config.mma_sm,
        tile_n=config.tile_n,
        cluster_n=cluster_n,
        tile_m=tile_m,
        max_active_clusters=max_active_clusters,
        swiglu=swiglu,
        swiglu_fp8=swiglu_scales is not None,
        segmented=segments is not None,
        a_gather=a_rows is not None,
        store_rows=store_rows is not None,
        peel_half=peel_zero_head and out is not None,
        tile_list=sm100
        and tile_list_fits(
            config.scheduler, cum_m, num_groups, n, cluster_tile_shape_mn, max_active_clusters
        ),
        lottery=lottery,
        gemm_peel=gemm_peel,
        gemm_route=route is not None,
        const_blocks=const_blocks,
        peel_ordered=peel_order is not None,
        active_experts=active_experts,
        signal_down=down_flags is not None,
        reduce_combine=reduce_combine,
        route_rows=ROUTE_ROWS[0] if route is None else route.rows,
    )
    _compile_variant(capability, variant)(
        a_prime,
        b_prime.view(num_groups * n, k),
        out,
        m_indptr,
        m_valid,
        _sched_counter(device) if config.scheduler == "dynamic" else None,
        group_order,
        a_peel,
        None if b_peel is None else b_peel.view(num_groups * n, R2),
        alpha_a,
        None if inv_alpha_b is None else inv_alpha_b.view(num_groups * n),
        pow_key.view(torch.uint32),
        threshold.view(torch.uint32),
        hit_signal.record_device_view,
        hit_signal.lock,
        commitment_hash_b.view(torch.uint32),
        *payload_views,
        Int32(n),
        Int32(layer_id),
        Int32(record_hits),
        get_stream(device.index or 0),
        *_trailing_operands(
            swiglu_scales,
            None if segments is None else segments.view(torch.uint32),
            a_rows,
            store_rows,
            f2,
            # The kernel's one F2-job operand: the routed prefix under peel_order.
            x_scale if peel_order is None else peel_indptr,
            launch_flags,
            *_route_operands(route),
            peel_order,
            down_flags,
            combine_tokens,
            None if route is None else route.overflow,
        ),
    )


def _require_gemm_peel(
    *,
    f2: torch.Tensor | None,
    x_scale: torch.Tensor | None,
    launch_flags: torch.Tensor | None,
    a_prime: torch.Tensor,
    a_rows: torch.Tensor | None,
    segments: torch.Tensor | None,
    peel_zero_head: bool,
    arch: Arch,
    peel_order: torch.Tensor | None,
    peel_indptr: torch.Tensor | None,
    num_groups: int,
) -> bool:
    """Validate the in-launch peel operands (``f2`` / ``x_scale`` / ``launch_flags``, or
    ``peel_order`` / ``peel_indptr``); whether the launch computes the real rows' peel."""
    if f2 is None:
        if any(t is not None for t in (x_scale, peel_order, peel_indptr)):
            raise ValueError("x_scale, peel_order and peel_indptr need f2 (the in-launch peel)")
        return False
    if a_rows is None or segments is None or not peel_zero_head or arch is not Arch.SM100:
        raise ValueError("f2 (the in-launch peel) needs an SM100 indexed-A segmented launch")
    device, k = a_prime.device, a_prime.shape[1]
    require_tensor(
        "f2", f2, dtype=torch.float8_e4m3fn, shape=(R2 // 2, k), device=device, alignment=16
    )
    if (peel_order is None) != (peel_indptr is None):
        raise ValueError("peel_order and peel_indptr come together")
    if peel_order is not None:
        if x_scale is not None:
            raise ValueError("peel_order reads alpha_a as given: pass no x_scale")
        require_tensor("peel_order", peel_order, dtype=torch.int32, device=device)
        require_tensor(
            "peel_indptr",
            peel_indptr,
            dtype=torch.int32,
            shape=(num_groups + 1,),
            device=device,
            contiguous=False,
        )
        if peel_order.dim() != 1:
            raise ValueError("peel_order must be (slots,)")
        _require_flags("launch_flags", launch_flags, PEEL_FLAG_WORDS, device)
        return True
    require_tensor("x_scale", x_scale, dtype=torch.float32, device=device, contiguous=False)
    _require_flags("launch_flags", launch_flags, PEEL_FLAG_WORDS, device)
    if x_scale.dim() != 1 or not 0 < x_scale.shape[0] <= a_prime.shape[0]:
        raise ValueError("x_scale must be (m,) with 0 < m <= a_prime's rows")
    return True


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


def _require_combine(
    combine_tokens, arch, a_rows, swiglu, store_rows, route, config, cum_m, device
) -> bool:
    """Whether the launch reduces its rows into ``combine_tokens``' tokens."""
    if combine_tokens is None:
        return False
    if (
        arch is not Arch.SM100
        or a_rows is None
        or store_rows is None
        or swiglu
        or route is not None
        or config.tile_n <= 128
    ):
        raise ValueError(
            "combine_tokens needs an SM100 indexed-A store_rows output launch on a tile wider "
            "than 128, without swiglu or route"
        )
    require_tensor(
        "combine_tokens", combine_tokens, dtype=torch.int32, shape=(cum_m,), device=device
    )
    return True


def _require_peel_order(
    peel_order: torch.Tensor | None, route: GemmRoute | None, const_blocks: bool
) -> None:
    if peel_order is not None and (route is not None or not const_blocks):
        raise ValueError("peel_order needs const_blocks and no route")


def _require_active_experts(
    active_experts: bool, whole_blocks: bool, store_rows, num_groups: int
) -> None:
    if active_experts and (
        not whole_blocks or store_rows is None or num_groups > _ACTIVE_MAX_GROUPS
    ):
        raise ValueError(
            f"active_experts needs const_blocks or route, store_rows and at most "
            f"{_ACTIVE_MAX_GROUPS} groups"
        )


def _require_down_flags(down_flags, gemm_route: bool, store_rows, num_groups: int, arch, device):
    if down_flags is None:
        return
    if not gemm_route or store_rows is None or arch is not Arch.SM100:
        raise ValueError("down_flags needs an SM100 route launch with store_rows")
    _require_flags("down_flags", down_flags, peel_flag_words(num_groups), device)


def _require_gemm_route(
    route: GemmRoute | None,
    launch_flags: torch.Tensor | None,
    a_rows: torch.Tensor | None,
    segments: torch.Tensor | None,
    store_rows: torch.Tensor | None,
    num_groups: int,
    block: int,
) -> None:
    """Validate the in-launch routing operands (``route``); every group is one
    ``block``-row cluster tile."""
    if route is None:
        return
    if not isinstance(route, GemmRoute):
        raise ValueError("route must be a GemmRoute")
    if a_rows is None or segments is None or store_rows is None:
        raise ValueError(
            "route (the in-launch routing) needs an indexed-A segmented store_rows launch"
        )
    device = a_rows.device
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
    _require_flags("launch_flags", launch_flags, ROUTE_FLAG_WORDS, device)


def _require_route_bounds(
    route: GemmRoute, a_rows: torch.Tensor, segments: torch.Tensor, num_groups: int, block: int
) -> None:
    """The route's extents: its groups, the tables it writes and its row offsets."""
    # The router's duplicate check is one 32-bit mask and its shared id map
    # holds int8 local ids.
    if num_groups > _ACTIVE_MAX_GROUPS:
        raise ValueError(f"route supports at most {_ACTIVE_MAX_GROUPS} groups, got {num_groups}")
    if route.id_map.dim() != 1 or not 0 < route.id_map.numel() <= _ROUTE_MAP_BYTES:
        raise ValueError(f"route.id_map must be 1-D with 1 to {_ROUTE_MAP_BYTES} entries")
    if a_rows.numel() < num_groups * block:
        raise ValueError(f"route needs a_rows to hold {num_groups} blocks of {block} rows")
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


def _require_launch_grid(
    num_clusters: int,
    mma_sm: int,
    num_groups: int,
    route: GemmRoute | None,
    f2_rows: torch.Tensor | None,
) -> None:
    """The persistent grid's CTAs cover the launch's in-grid jobs, which every CTA
    waits for: ``route``'s routing warps (four per CTA, one per group) and the F2
    jobs (one per cluster, ``2 * _F2_ROWS`` source rows each; ``f2_rows`` is
    ``x_scale``, or ``peel_order``, whose length bounds the routed rows)."""
    ctas = num_clusters * mma_sm
    if route is not None and num_groups > 4 * ctas:
        raise ValueError(f"route needs at most {4 * ctas} groups on this grid, got {num_groups}")
    if f2_rows is not None:
        jobs = -(-f2_rows.shape[0] // (2 * _F2_ROWS))
        if jobs > num_clusters:
            raise ValueError(
                f"the in-launch peel's {f2_rows.shape[0]} rows need {jobs} F2 jobs, past the "
                f"grid's {num_clusters} clusters (at most {2 * _F2_ROWS * num_clusters} rows)"
            )


def _resolve_store_rows(
    store_rows: torch.Tensor | None,
    emit_output: bool,
    swiglu: bool,
    config: GroupedMixedGemmConfig,
    num_groups: int,
    device,
    arch: Arch,
) -> torch.Tensor | None:
    """Validate ``store_rows``: the rows of each group the kernel stores (the
    TMA-stored C's ragged bound)."""
    if store_rows is None:
        return None
    if arch is not Arch.SM100 or not emit_output or swiglu or config.tile_n <= 128:
        raise ValueError(
            "store_rows needs SM100 and the output variant on a TMA-stored tile "
            "(tile_n > 128) without the fused SwiGLU"
        )
    require_tensor(
        "store_rows", store_rows, dtype=torch.int32, shape=(num_groups,), device=device, alignment=4
    )
    return store_rows


def supports_unmined_output(
    config: GroupedMixedGemmConfig, cum_m: int, num_groups: int, arch: Arch
) -> bool:
    """Whether a launch of ``config`` over ``cum_m`` rows can take
    ``lottery=False``: SM100 without the N cluster pair (whose publish token
    pairs the two ranks' lottery) -- the tiles that take indexed A."""
    return supports_a_rows(config, cum_m, num_groups, arch)


def _require_sm100_variants(
    arch: Arch, *, lottery: bool, peel_zero_head: bool, const_blocks: bool
) -> None:
    """``lottery=False``, ``peel_zero_head`` and ``const_blocks`` are SM100 compile variants."""
    if arch is not Arch.SM100 and (not lottery or peel_zero_head or const_blocks):
        raise ValueError(
            f"lottery=False, peel_zero_head and const_blocks are SM100-only, got {arch.name}"
        )


def _require_unmined_output(
    *,
    lottery: bool,
    record_hits: bool,
    out: torch.Tensor | None,
    segments: torch.Tensor | None,
    store_rows: torch.Tensor | None,
    a_codes: torch.Tensor | None,
    peel_zero_head: bool,
) -> None:
    """``lottery=False``'s launch: ``record_hits`` off, ``out`` given, and none
    of ``segments``, ``store_rows``, the payload or ``peel_zero_head``."""
    if lottery:
        return
    if (
        record_hits
        or out is None
        or peel_zero_head
        or segments is not None
        or store_rows is not None
        or a_codes is not None
    ):
        raise ValueError(
            "lottery=False is an unmined output launch: record_hits=False with out, and no "
            "segments, store_rows, payload or peel_zero_head"
        )


def _indexed_cum_m(a_rows: torch.Tensor | None, cum_m: int) -> int:
    """The permuted row count: ``a_rows``' length under indexed A."""
    if a_rows is None:
        return cum_m
    if a_rows.dim() != 1:
        raise ValueError(f"a_rows must be 1-D, got shape {tuple(a_rows.shape)}")
    return a_rows.shape[0]


def _require_a_rows(
    a_prime: torch.Tensor,
    a_rows: torch.Tensor | None,
    config: GroupedMixedGemmConfig,
    cum_m: int,
    num_groups: int,
    k: int,
    arch: Arch,
) -> None:
    """``a_prime`` is ``(cum_m, k)``, or under indexed A any ``(rows, k)``
    source with its ``a_rows`` index, rows at any 16-byte-aligned stride."""
    device = a_prime.device
    rows = cum_m if a_rows is None else a_prime.shape[0]
    require_tensor(
        "a_prime",
        a_prime,
        dtype=torch.float8_e4m3fn,
        shape=(rows, k),
        device=device,
        alignment=16,
        contiguous=a_rows is None,
    )
    if a_rows is None:
        return
    if a_prime.stride(1) != 1 or a_prime.stride(0) % 16:
        raise ValueError("indexed A rows must be unit-stride with a 16-byte-aligned row stride")
    if not supports_a_rows(config, cum_m, num_groups, arch):
        raise ValueError("indexed A needs an SM100 tile without the N pair")
    require_tensor("a_rows", a_rows, dtype=torch.int32, shape=(cum_m,), device=device, alignment=4)


def unpaired_config(config: GroupedMixedGemmConfig) -> GroupedMixedGemmConfig:
    """An ``auto`` config with its pinned CTA tile height and the cluster N extent 1
    (no N pair): the same tile without the A multicast, so it takes indexed A
    (:func:`supports_a_rows`). Any cluster extent computes the same bytes."""
    knobs = {f.name: getattr(config, f.name) for f in fields(config) if f.init}
    return GroupedMixedGemmConfig.pinned(tile_m=config.tile_m, cluster_n=1, **knobs)


def supports_a_rows(
    config: GroupedMixedGemmConfig, cum_m: int, num_groups: int, arch: Arch
) -> bool:
    """Whether a launch of ``config`` over ``cum_m`` rows can take indexed A:
    an SM100 tile (2-CTA or 1-SM) without the N cluster pair, whose A
    multicast has no gather form here."""
    return arch is Arch.SM100 and launch_cluster_n(config, cum_m, num_groups) == 1


def _require_swiglu(
    swiglu: bool,
    swiglu_scales: torch.Tensor | None,
    arch: Arch,
    config: GroupedMixedGemmConfig,
    cum_m: int,
    n: int,
    device: torch.device,
) -> None:
    if swiglu and arch is not Arch.SM100:
        raise ValueError(f"swiglu requires SM100, got {arch.name}")
    if swiglu_scales is None:
        return
    if not swiglu or config.tile_n != 2 * FP8_GROUP:
        raise ValueError(f"swiglu_scales needs swiglu and config.tile_n={2 * FP8_GROUP}")
    # Each output row is whole FP8_GROUP groups: a partial group would mix in
    # the next expert's columns and write past the row.
    if n % (2 * FP8_GROUP):
        raise ValueError(f"swiglu_scales needs n % {2 * FP8_GROUP} == 0, got {n}")
    require_tensor(
        "swiglu_scales",
        swiglu_scales,
        dtype=torch.float32,
        shape=(cum_m, n // (2 * FP8_GROUP)),
        device=device,
        alignment=4,
    )


def interleave_gate_up(t: torch.Tensor) -> torch.Tensor:
    """``(groups, 2I, ...)`` with gate rows ``[0, I)`` and up rows ``[I, 2I)`` ->
    blocks of ``SWIGLU_INTERLEAVE`` gate rows then the matching up rows: the
    B-side row order ``grouped_mixed_gemm(swiglu=True)`` reads.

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


def segment_table(
    m_indptr: list[int],
    segments: list[list[tuple[int, int, int, bytes]]],
    *,
    tile_rows: int,
    experts: list[int] | None = None,
) -> torch.Tensor:
    """The flat ``segments`` operand from host values: per group ``g``, its
    segments as ``(first row, rows, real rows, 32-byte jackpot key)``, in row
    order, tiling ``[m_indptr[g], m_indptr[g + 1])``. Each segment starts on
    a ``tile_rows`` (the launch's lottery tile rows) boundary of its group:
    the kernel publishes a segment's tiles on the group's own tile lattice.
    ``experts[g]`` is the expert id a hit in group ``g`` names (its record's
    ``GROUP_ID``: the id of the segments' committed routing); ``g`` when
    omitted."""
    if len(segments) != len(m_indptr) - 1:
        raise ValueError("one segment list per group")
    if experts is None:
        experts = list(range(len(segments)))
    if len(experts) != len(segments) or any(e < 0 for e in experts):
        raise ValueError("one non-negative expert id per group")
    starts, words = [0], []
    for g, group in enumerate(segments):
        row = m_indptr[g]
        for row0, rows, valid, key in group:
            if row0 != row or len(key) != 32 or not 0 <= valid <= rows:
                raise ValueError(f"group {g}: segments must tile its rows with 32-byte keys")
            if (row0 - m_indptr[g]) % tile_rows:
                raise ValueError(
                    f"group {g}: segment at row {row0} is not on a {tile_rows}-row tile boundary"
                )
            row += rows
            words += [
                row0,
                rows,
                valid,
                experts[g],
                *torch.frombuffer(bytearray(key), dtype=torch.int32).tolist(),
            ]
        if row != m_indptr[g + 1]:
            raise ValueError(f"group {g}: segments cover {row - m_indptr[g]} rows")
        starts.append(starts[-1] + len(group))
    return torch.tensor(starts + words, dtype=torch.int32)
