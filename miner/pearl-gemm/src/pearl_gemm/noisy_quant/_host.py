"""Functional host launch for fused stats, noising, quantization, and peel."""

import functools
import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

from .._utils._arch import Arch, arch_of, require_arch
from .._utils._compile import get_or_compile
from .._utils._stream import get_stream
from .._utils._validation import require_disjoint_writes, require_tensor
from ..protocol_constants import (
    BLOCK_SCALE_GROUP,
    NOISE_TARGET_NORM,
    PACKED_NOISE_K,
    PEEL_COLS,
    R,
    delta_for_capability,
)
from ._kernel import (
    _CLUSTER_KSPLIT_MAX,
    _PAD_CODES_WORD,
    _PAD_ROUTING_WORD,
    _PAD_SCALES_WORD,
    PAD_RECORD_WORDS,
    _NoisyQuantSm100,
)
from ._kernel_common import (
    _NOISE_SKEW_ELEMS,
    _OUT_STAGES,
    _PEEL_PARTIAL_WARPS,
    _PEEL_VALUES_PER_THREAD,
    HALF_TILE_ROWS,
    NoiseLoadMode,
    _NoisyQuant,
)
from ._kernel_sm90 import _NoisyQuantSm90
from ._kernel_sm120 import _NoisyQuantSm120
from ._quantization_ops import _L_E1, _noise_base_words

# One fused kernel per architecture family; the host path, the tuning knobs
# and every output are shared.
_KERNELS: dict[Arch, type[_NoisyQuant]] = {
    Arch.SM90: _NoisyQuantSm90,
    Arch.SM100: _NoisyQuantSm100,
    Arch.SM120: _NoisyQuantSm120,
}
_SUPPORTED_ARCHS = tuple(_KERNELS)

# The record's tail of the pad plane's last row: its last 64 codes (one nonce
# byte per 8-element group), then their group scales and its last stats pair.
_PAD_TAIL_CODES = 4 * (_PAD_SCALES_WORD - _PAD_CODES_WORD)


class PadScatter(NamedTuple):
    """A staged zero-pad record and the buffers a pad-plane launch scatters it to.

    ``record`` is ``PAD_RECORD_WORDS`` u32 words: a_keys (24) | HR || HO (16)
    | the last row's code tail (16) | its scale tail (4) | its stats pair (2)
    | padding. The kernel copies the keys to ``a_keys``, HR || HO to
    ``routing``, and the tails into the launch's own ``codes``, ``scales`` and
    ``commit_stats`` before it reads them.
    """

    record: torch.Tensor
    a_keys: torch.Tensor
    routing: torch.Tensor


@dataclass(frozen=True)
class NoisyQuantConfig:
    """Requested compile-time noising configuration."""

    noise_bk: int = 128
    noise_stages: int = 4
    noise_ksplit: int = 4
    noise_out_stages: int = _OUT_STAGES
    noise_load_mode: NoiseLoadMode | str = NoiseLoadMode.RESIDENT
    noise_rows: int = 32
    # F1/F2 factor ring depth, decoupled from the A ring (``noise_stages``);
    # 0 ties the two. SM100 only: the factor TMA runs further ahead of the
    # noise UMMA without the A ring paying 20 KB per extra stage.
    noise_factor_stages: int = 0
    # TODO(perf): revisit factor-tile cluster multicast if traffic patterns change.

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "noise_load_mode",
            NoiseLoadMode(self.noise_load_mode),
        )


# Library defaults per family, for launches without a tuned record. SM100's
# is the frozen dataclass's own (the resident A k-slice behind a deep
# pipeline); SM120's ~99 KB CTA cannot hold a resident slice at large k, so
# it defaults to the tile-granular merged A pipe, whose footprint is
# k-independent.
_DEFAULT_CONFIGS: dict[Arch, NoisyQuantConfig] = {
    Arch.SM90: NoisyQuantConfig(),
    Arch.SM100: NoisyQuantConfig(),
    Arch.SM120: NoisyQuantConfig(
        noise_bk=128,
        noise_stages=3,
        noise_ksplit=4,
        noise_out_stages=_OUT_STAGES,
        noise_load_mode=NoiseLoadMode.MERGED,
        noise_rows=32,
    ),
}


def default_noisy_quant_config(arch: Arch | None = None) -> NoisyQuantConfig:
    """The library default configuration for ``arch`` (the current device's when omitted)."""
    return _DEFAULT_CONFIGS[arch_of() if arch is None else arch]


_compile_cache: dict[tuple, object] = {}


def _require_bool(name: str, value: object) -> None:
    """Reject truthy non-bools (``1`` aliases ``True`` as a compile-cache key)."""
    if type(value) is not bool:
        raise TypeError(f"{name} must be bool, got {type(value).__name__}")


# Shared-memory geometry mirrored from the kernels' SharedStorage (shared terms):
_F1_BYTES_PER_COLUMN = PACKED_NOISE_K  # e4m3 codes zero-padded to the atom's K
_F2_BYTES_PER_COLUMN = R
_F32_BYTES = 4
_MBARRIER_BYTES = 8
# Per SM100 CTA beyond its SharedStorage: the allocator's 1 KiB alignment
# slack in the dynamic allocation, and the driver's reserve. The SM holds
# ``smem_capacity_bytes`` plus one driver reserve.
_DRIVER_SMEM_PER_CTA_BYTES = 1024
_CTA_SMEM_OVERHEAD_BYTES = 1024 + _DRIVER_SMEM_PER_CTA_BYTES
# Minimum resident SM100 CTAs per SM preserved when sizing cluster rendezvous
# and factor rings.
_RESIDENT_CTAS_KEPT = 2
# The register-direct peel's cross-warp partials (SM90, SM120): the
# publishing warps' 16 x R f32 accumulators.
_PEEL_PARTIALS_BYTES = _PEEL_PARTIAL_WARPS * 32 * _PEEL_VALUES_PER_THREAD * _F32_BYTES


@dataclass(frozen=True)
class _SmemGeometry:
    """The SharedStorage terms that differ between the kernel families."""

    # A' stage rows (None: the tile's own rows). The SM100 peel UMMA consumes
    # whole 64-row operand tiles; SM90 and SM120 stage only what the TMA
    # store needs.
    aprime_stage_rows: int | None
    # The skewed f32 (rows, bk) noise staging tile (SM100's TMEM drain for
    # rows < 64, SM90's WGMMA accumulator transpose); SM120 quantizes
    # straight from the accumulator registers, and SM100's rows == 64
    # direct orientation reads its fragments straight from TMEM.
    noise_staging: bool
    # E1 operand image rows (None: the tile's own rows): a 64-row UMMA tile
    # on SM100, the (rows, K) WGMMA / ldmatrix tile on SM90 / SM120.
    e1_operand_rows: int | None
    # The register-direct peel's cross-warp partials (0 on SM100).
    peel_partials_bytes: int
    # Extra mbarriers: SM100's peel pipe (per output stage) plus its
    # peel_done pipe (2) and its acc pipe (2 per acc stage; 3 stages in
    # the rows == 64 direct orientation, 2 otherwise, see ``_kernel.py``).
    extra_mbarriers_per_out_stage: int
    extra_mbarriers: int
    extra_mbarriers_per_acc_stage: int
    # 1 KiB-aligned SharedStorage regions, worst-case pad each.
    aligned_regions: int


_SMEM_GEOMETRY: dict[Arch, _SmemGeometry] = {
    # SM120's regions plus the sNoise staging tile. sNoise, sAq, sAs, sF1,
    # sF2, sAp are 1 KiB-aligned.
    Arch.SM90: _SmemGeometry(
        aprime_stage_rows=None,
        noise_staging=True,
        e1_operand_rows=None,
        peel_partials_bytes=_PEEL_PARTIALS_BYTES,
        extra_mbarriers_per_out_stage=0,
        extra_mbarriers=0,
        extra_mbarriers_per_acc_stage=0,
        aligned_regions=6,
    ),
    # sNoise, sE1B, sAq, sAs, sF1, sF2, sAp are 1 KiB-aligned.
    Arch.SM100: _SmemGeometry(
        aprime_stage_rows=64,
        noise_staging=True,
        e1_operand_rows=64,
        peel_partials_bytes=0,
        extra_mbarriers_per_out_stage=2,
        extra_mbarriers=2,
        extra_mbarriers_per_acc_stage=2,
        aligned_regions=7,
    ),
    # sAq, sAs, sF1, sF2, sAp are 1 KiB-aligned; three warps publish partials.
    Arch.SM120: _SmemGeometry(
        aprime_stage_rows=None,
        noise_staging=False,
        e1_operand_rows=None,
        peel_partials_bytes=_PEEL_PARTIALS_BYTES,
        extra_mbarriers_per_out_stage=0,
        extra_mbarriers=0,
        extra_mbarriers_per_acc_stage=0,
        aligned_regions=5,
    ),
}


def _smem_bytes(k: int, config: NoisyQuantConfig, arch: Arch) -> int:
    """Upper-bound the family's kernel SharedStorage for one configuration.

    Mirrors the ``SharedStorage`` of ``_kernel.py`` (SM100), ``_kernel_sm90.py``
    or ``_kernel_sm120.py`` term by term, with alignment counted at its worst
    case so the estimate only over-reserves. The kernel's compile-time size
    assert remains the hard gate.
    """
    geometry = _SMEM_GEOMETRY[arch]
    rows, bk = config.noise_rows, config.noise_bk
    stages, out_stages = config.noise_stages, config.noise_out_stages
    factor_stages = config.noise_factor_stages or stages
    row_halves = rows // HALF_TILE_ROWS
    if config.noise_load_mode == NoiseLoadMode.RESIDENT:
        a_stage_count = row_halves * k // (bk * config.noise_ksplit)
    elif config.noise_load_mode == NoiseLoadMode.RING:
        a_stage_count = stages
        if arch is Arch.SM100 and rows == 64:
            # The direct orientation's half-tile ring is tile-aligned (see
            # ``_kernel.py``): depth rounded up to whole tiles.
            a_stage_count = row_halves * -(-stages // row_halves)
    else:
        a_stage_count = row_halves * stages
    # A is staged as its two blobs: one code byte per element plus one BF16
    # scale per BLOCK_SCALE_GROUP elements, i.e. 1.25 bytes/element instead of 2.
    a_bytes_per_row = bk + 2 * (bk // BLOCK_SCALE_GROUP)
    # factor/f2 pipes (2 each per stage), A ring, output pipe (2 per stage)
    # and the family's extra pipes.
    acc_stages = 3 if arch is Arch.SM100 and rows == 64 else 2
    mbarrier_count = (
        4 * factor_stages
        + 2 * a_stage_count
        + (2 + geometry.extra_mbarriers_per_out_stage) * out_stages
        + geometry.extra_mbarriers_per_acc_stage * acc_stages
        + geometry.extra_mbarriers
    )
    # sAlpha/sBeta/sStrip (4 bytes each), sCompletion (4 x i32), sE1 (f16 x rows x R).
    scalar_bytes = 3 * _F32_BYTES * rows + 16 + 2 * rows * R
    aprime_rows = geometry.aprime_stage_rows or rows
    e1_rows = geometry.e1_operand_rows or rows
    # SM100's rows == 64 direct orientation has no staging tile (its
    # ``sNoise`` is a 16-byte placeholder; see ``_kernel.py``).
    if arch is Arch.SM100 and rows == 64:
        noise_staging_bytes = 16
    elif geometry.noise_staging:
        noise_staging_bytes = _F32_BYTES * rows * (bk + _NOISE_SKEW_ELEMS)
    else:
        noise_staging_bytes = 0
    # SM100's k-slice cluster rendezvous: one f32 partial slot per k-slice
    # (16-byte aligned) and its mbarrier.
    if arch is Arch.SM100 and 1 < config.noise_ksplit <= _CLUSTER_KSPLIT_MAX:
        cluster_partial_bytes = _F32_BYTES * config.noise_ksplit * rows * R + 16 + _MBARRIER_BYTES
    else:
        cluster_partial_bytes = 0
    return (
        HALF_TILE_ROWS * a_bytes_per_row * a_stage_count
        + (_F1_BYTES_PER_COLUMN + _F2_BYTES_PER_COLUMN) * bk * factor_stages
        + aprime_rows * bk * out_stages
        + noise_staging_bytes
        + e1_rows * PACKED_NOISE_K
        + geometry.peel_partials_bytes
        + cluster_partial_bytes
        + _MBARRIER_BYTES * mbarrier_count
        + scalar_bytes
        + geometry.aligned_regions * 1024
    )


def _sm100_ctas_per_sm(
    k: int,
    config: NoisyQuantConfig,
    factor_stages: int,
    cluster_rendezvous: bool,
    tile_groups: int = 1,
) -> int:
    """Resident CTAs per SM the SM100 kernel's exact SharedStorage admits (0: none)."""
    kernel = _NoisyQuantSm100(
        config.noise_bk,
        config.noise_stages,
        config.noise_ksplit,
        out_stages=config.noise_out_stages,
        msg_base=_noise_base_words(_L_E1),
        load_mode=config.noise_load_mode,
        rows=config.noise_rows,
        factor_stages=factor_stages,
        cluster_rendezvous=cluster_rendezvous,
        tile_groups=tile_groups,
    )
    cta_bytes = kernel.shared_storage_type(k).size_in_bytes() + _CTA_SMEM_OVERHEAD_BYTES
    return (Arch.SM100.smem_capacity_bytes + _DRIVER_SMEM_PER_CTA_BYTES) // cta_bytes


@functools.cache
def _sm100_launch_shape(k: int, config: NoisyQuantConfig) -> tuple[int, bool]:
    """The factor ring depth and k-slice rendezvous a resolved SM100 ``config`` launches with.

    ksplit 2..``_CLUSTER_KSPLIT_MAX`` rendezvous over a k-slice cluster, and
    at ``noise_factor_stages=0`` the factor ring runs one stage ahead of the
    A ring. Neither changes the grid. Each
    falls back (to the global rendezvous, to the tied ring) where its shared
    memory would leave fewer resident CTAs per SM than the fallback keeps,
    counting at most ``_RESIDENT_CTAS_KEPT``.
    """

    def costs_residency(extended: tuple[int, bool], fallback: tuple[int, bool]) -> bool:
        kept = min(_sm100_ctas_per_sm(k, config, *fallback), _RESIDENT_CTAS_KEPT)
        return _sm100_ctas_per_sm(k, config, *extended) < kept

    tied = config.noise_factor_stages or config.noise_stages
    cluster = 1 < config.noise_ksplit <= _CLUSTER_KSPLIT_MAX
    if cluster and costs_residency((tied, True), (tied, False)):
        cluster = False
    if config.noise_factor_stages:
        return tied, cluster
    deeper = tied + 1
    if costs_residency((deeper, cluster), (tied, cluster)):
        return tied, cluster
    return deeper, cluster


@functools.cache
def _sm100_consumer_schedule(k: int, config: NoisyQuantConfig) -> tuple[int, bool, int]:
    """Overlap transposed consumers where the extra staging preserves residency."""
    factors, cluster = _sm100_launch_shape(k, config)
    if config.noise_rows == 64 or config.noise_ksplit > _CLUSTER_KSPLIT_MAX:
        return factors, cluster, 1
    required = min(_sm100_ctas_per_sm(k, config, factors, cluster), _RESIDENT_CTAS_KEPT)
    # If the derived +1 factor stage doesn't fit, try the tied ring. The
    # explicit record, row count, cluster mode, and k split stay unchanged.
    tied = config.noise_factor_stages or config.noise_stages
    for depth in (factors, tied):
        if _sm100_ctas_per_sm(k, config, depth, cluster, tile_groups=2) >= max(required, 1):
            return depth, cluster, 2
    return factors, cluster, 1


def _require_int_tunable(name: str, value: object, allowed: tuple[int, ...]) -> None:
    if type(value) is not int:
        raise ValueError(f"{name} must be an int, got {value!r} ({type(value).__name__})")
    if value not in allowed:
        raise ValueError(f"{name} must be {', '.join(map(str, allowed[:-1]))}, or {allowed[-1]}")


def _validate_noisy_quant_tunables(config: NoisyQuantConfig) -> None:
    """Reject tunable values the kernel has no code path for."""
    _require_int_tunable("noise_rows", config.noise_rows, (16, 32, 64))
    # bk == 64 would yield an M=64 noise UMMA whose interleaved TMEM fragment
    # has no t2r drain path.
    _require_int_tunable("noise_bk", config.noise_bk, (128, 256))
    _require_int_tunable("noise_stages", config.noise_stages, (2, 3, 4))
    _require_int_tunable("noise_factor_stages", config.noise_factor_stages, (0, 2, 3, 4, 5, 6))
    _require_int_tunable("noise_out_stages", config.noise_out_stages, (2, 3, 4))
    _require_int_tunable("noise_ksplit", config.noise_ksplit, (1, 2, 4, 8, 16, 32))
    if not isinstance(config.noise_load_mode, NoiseLoadMode):
        raise ValueError("noise_load_mode must be a NoiseLoadMode")


def _validate_noisy_quant_request(m: int, k: int, config: NoisyQuantConfig) -> None:
    """Reject tuning points the kernel cannot express, before resolution."""
    _validate_noisy_quant_tunables(config)
    if m <= 0:
        raise ValueError("m must be positive")
    if k % 512:
        raise ValueError("k must be divisible by 512")
    if m % config.noise_rows:
        raise ValueError("m must be divisible by noise_rows")
    if m >= 1 << 32:
        raise ValueError("row index does not fit the E1 message's u32 line index")


def resolve_noisy_quant_config(
    m: int, k: int, config: NoisyQuantConfig, arch: Arch | None = None
) -> NoisyQuantConfig:
    """Resolve internal layout constraints for one requested tuning point.

    The shared-memory fit is per architecture family (SM120 has ~99 KB per
    CTA against SM90's / SM100's ~227 KB); ``arch`` defaults to the current
    device's. The ksplit halves until it divides ``k`` and doubles until the
    tile fits; the load mode never changes, so a request that fits at no
    ``k``-dividing ksplit (e.g. ``RESIDENT`` at ``k = 15872 = 124 * 128``:
    ksplit 8 would fit but does not divide) raises.
    """
    _validate_noisy_quant_request(m, k, config)
    arch = arch_of() if arch is None else arch
    capacity = arch.smem_capacity_bytes
    if arch is not Arch.SM100 and config.noise_factor_stages not in (0, config.noise_stages):
        raise ValueError("noise_factor_stages must be 0 (or equal noise_stages) outside SM100")

    def fit(requested: NoisyQuantConfig) -> NoisyQuantConfig | None:
        """``requested`` at a ksplit that divides ``k`` and fits, or None."""
        ksplit = requested.noise_ksplit
        # Always ends dividing k: at ksplit == 1, bk (128 or 256) divides 512.
        while k % (requested.noise_bk * ksplit) and ksplit > 1:
            ksplit //= 2
        resolved = replace(requested, noise_ksplit=ksplit)
        while _smem_bytes(k, resolved, arch) > capacity and resolved.noise_ksplit < 32:
            resolved = replace(resolved, noise_ksplit=resolved.noise_ksplit * 2)
        if k % (resolved.noise_bk * resolved.noise_ksplit):
            return None
        if _smem_bytes(k, resolved, arch) > capacity:
            return None
        return resolved

    resolved = fit(config)
    if resolved is None:
        raise ValueError(
            "noisy_quant configuration exceeds shared memory capacity at every ksplit dividing k"
        )
    return resolved


def validate_noisy_quant_config(
    m: int, k: int, config: NoisyQuantConfig, arch: Arch | None = None
) -> None:
    """Reject tuning points the kernel cannot express or resolve to a fitting grid."""
    resolve_noisy_quant_config(m, k, config, arch)


def noisy_quant_config_kwargs(config: NoisyQuantConfig) -> dict:
    """Constructor kwargs as autotune records persist them."""
    return {
        "noise_rows": config.noise_rows,
        "noise_bk": config.noise_bk,
        "noise_stages": config.noise_stages,
        "noise_ksplit": config.noise_ksplit,
        "noise_out_stages": config.noise_out_stages,
        "noise_load_mode": str(config.noise_load_mode),
        "noise_factor_stages": config.noise_factor_stages,
    }


def noisy_quant_record_is_legal(m: int, k: int, kwargs: dict, arch: Arch | None = None) -> bool:
    """True when ``kwargs`` launch at ``(m, k)`` as written, not after ksplit rewrite.

    ``resolve_noisy_quant_config`` can halve ``noise_ksplit`` so ``bk * ksplit``
    divides ``k``, or raise it to fit the family's shared memory. A persisted
    record that would change is not the topology that was timed, so
    ``get_tuned`` must skip it for a farther identity-legal pin (or the
    library default).
    """
    try:
        requested = NoisyQuantConfig(**kwargs)
        return resolve_noisy_quant_config(m, k, requested, arch) == requested
    except (TypeError, ValueError):
        return False


def noisy_quant_workspace_shapes(
    m: int, k: int, config: NoisyQuantConfig | None = None, arch: Arch | None = None
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return caller-owned partial and counter workspace shapes.

    ``config=None`` sizes for the family's library default -- the same
    configuration ``noisy_quant(..., config=None)`` launches, so a caller
    that omits the config in both places cannot end up with a workspace
    sized for a different ``noise_ksplit``.
    """
    arch = arch_of() if arch is None else arch
    if config is None:
        config = default_noisy_quant_config(arch)
    resolved = resolve_noisy_quant_config(m, k, config, arch)
    partials = (resolved.noise_ksplit, m, R) if resolved.noise_ksplit > 1 else (1, 1, R)
    counters = (m // resolved.noise_rows,) if resolved.noise_ksplit > 1 else (1,)
    return partials, counters


def pack_noise_factor(f1: torch.Tensor) -> torch.Tensor:
    """Repack ``F1`` into the ``(k, PACKED_NOISE_K)`` int8 blob ``noisy_quant`` consumes.

    ``f1``: the (R, k) e4m3 factor from the commitment chain (same
    orientation as ``f2``). The blob is the transposed e4m3 codes
    themselves, zero-padded to the FP8 atom's K (``PACKED_NOISE_K``), and
    is TMA-staged directly as the noise MMA's F1 operand on every family
    (the tcgen05 UMMA's and the WGMMA's A operand on SM100 and SM90, the
    ``mma.sync`` B operand on SM120 -- the same K-major byte image). The zero padding is
    the reference's own atom-K zero-pad, so pad products are exact zeros.
    When ``R`` already equals the atom K there is no pad, and the blob is
    ``noise_lines``' ``(k, R)`` output viewed as int8 -- callers on the timed
    path may draw the lines straight into the blob instead of calling this.

    Any finite e4m3 code is a legal operand.
    """
    if f1.dtype != torch.float8_e4m3fn or f1.dim() != 2 or f1.shape[0] != R:
        raise ValueError(f"f1 must be ({R}, k) float8_e4m3fn, got {f1.dtype} {tuple(f1.shape)}")
    if not torch.isfinite(f1.float()).all():
        raise ValueError("f1 contains non-finite e4m3 codes")
    codes = f1.view(torch.int8).t().contiguous()
    if PACKED_NOISE_K == R:
        return codes
    pad = torch.zeros(codes.shape[0], PACKED_NOISE_K - R, dtype=codes.dtype, device=codes.device)
    return torch.cat([codes, pad], dim=1).contiguous()


def _scale_constants(device_capability: tuple[int, int]) -> tuple[float, float]:
    """BF16-valued ``delta * sqrt(R)`` and ``delta * sqrt(R) / NOISE_TARGET_NORM**2`` constants.

    ``delta`` is the committed device's noise fraction
    (``protocol_constants.delta_for_capability``), so each
    architecture derives its own alpha/beta from the same row norms,
    bit-exact against its reference.
    """
    delta = delta_for_capability(device_capability)
    delta_r = float(torch.tensor(delta * math.sqrt(R), dtype=torch.bfloat16))
    delta_over_std = float(
        torch.tensor(
            delta * math.sqrt(R) / (NOISE_TARGET_NORM * NOISE_TARGET_NORM),
            dtype=torch.bfloat16,
        )
    )
    return delta_r, delta_over_std


# Caller-facing buffer names of the A-side entry point, in the shared role
# order of ``_launch_prep`` (the B-side names live in ``noisy_quant_b``).
_A_SIDE_NAMES = (
    "codes",
    "scales",
    "c_a",
    "commit_stats",
    "f1_hl",
    "f2",
    "alpha",
    "beta",
    "e1",
    "a_prime",
    "a_peel",
    "af2_partials",
    "counters",
)


def _launch_prep(
    codes: torch.Tensor,
    scales: torch.Tensor,
    key: torch.Tensor,
    commit_stats: torch.Tensor,
    factor_hl: torch.Tensor,
    factor: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    e_lines: torch.Tensor,
    primed: torch.Tensor,
    peel: torch.Tensor,
    partials: torch.Tensor,
    counters: torch.Tensor,
    *,
    entry: str,
    names: tuple[str, ...],
    msg_base: tuple[int, ...],
    config: NoisyQuantConfig | None,
    nonce_tail_only: bool = False,
    row_base: int = 0,
    pad_only: bool = False,
    scatter: PadScatter | None = None,
) -> None:
    """Validated launch shared by the A- and B-side prep entry points.

    The two sides run the identical kernel on mirrored operands; only the
    caller-facing buffer ``names``, the noise key, and the E-line ``msg_base``
    (label and instance index) differ. The compile cache key includes
    ``msg_base`` and ``row_base``. The latter is an offset in physical rows
    of the global matrix, used only for noise-line addresses; buffer indexing
    stays local to this launch. ``config=None`` is the device family's library
    default. ``pad_only`` and ``scatter`` are the A-side pad-plane variant
    (see ``noisy_quant``).
    """
    _require_bool("nonce_tail_only", nonce_tail_only)
    _require_bool("pad_only", pad_only)
    if scatter is not None and not pad_only:
        raise ValueError("scatter requires pad_only")
    if codes.ndim != 2:
        raise ValueError(f"{names[0]} must be 2D")
    m, k = codes.shape
    device = codes.device
    arch = require_arch(entry, device, *_SUPPORTED_ARCHS)
    if config is None:
        config = default_noisy_quant_config(arch)
    resolved = resolve_noisy_quant_config(m, k, config, arch)
    partial_shape, counter_shape = noisy_quant_workspace_shapes(m, k, config, arch)
    device_capability = torch.cuda.get_device_capability(device)

    specs = (
        (codes, torch.int8, (m, k), 16),
        (scales, torch.bfloat16, (m, k // BLOCK_SCALE_GROUP), 16),
        (key, torch.uint8, (32,), 4),
        (commit_stats, torch.float32, (2 * (m * k // 512),), 16),
        (factor_hl, torch.int8, (k, PACKED_NOISE_K), 16),
        (factor, torch.float8_e4m3fn, (R, k), 16),
        (alpha, torch.bfloat16, (m,), 16),
        (beta, torch.bfloat16, (m,), 16),
        (e_lines, torch.float8_e4m3fn, (m, R), 16),
        (primed, torch.float8_e4m3fn, (m, k), 16),
        (peel, torch.bfloat16, (m, PEEL_COLS), 16),
        (partials, torch.float32, partial_shape, 16),
        (counters, torch.int32, counter_shape, 8),
    )
    for name, (tensor, dtype, shape, alignment) in zip(names, specs, strict=True):
        require_tensor(
            name,
            tensor,
            dtype=dtype,
            shape=shape,
            device=device,
            alignment=alignment,
            contiguous=tensor is not primed,
        )
    # A' may be a row-strided view (packed dispatch rows); only SM100 takes
    # the stride, as part of the compiled variant.
    primed_stride = primed.stride(0)
    if (
        primed.stride(1) != 1
        or primed_stride % 16
        or primed_stride < k
        or (arch is not Arch.SM100 and primed_stride != k)
    ):
        raise ValueError(f"{names[9]} rows must be unit-stride with a 16-byte-aligned row stride")
    if pad_only and (arch is not Arch.SM100 or resolved.noise_rows == 64):
        raise ValueError("pad_only is SM100-only, at noise_rows 16 or 32")

    tensors = (
        codes,
        scales,
        alpha,
        beta,
        e_lines.view(-1),
        factor_hl,
        factor,
        primed,
        peel,
        partials,
    )
    args = tuple(from_dlpack(t, assumed_align=16) for t in tensors)
    args += (
        from_dlpack(key.view(torch.uint32)),
        from_dlpack(commit_stats, assumed_align=16),
        from_dlpack(counters, assumed_align=8),
    )
    pad_args = (
        () if scatter is None else _pad_scatter_args(scatter, codes, scales, key, commit_stats)
    )
    stream = get_stream(device.index or 0)
    cache_key = (
        device_capability,
        m,
        k,
        resolved,
        msg_base,
        nonce_tail_only or pad_only,
        row_base,
        primed_stride,
        pad_only,
        scatter is not None,
    )

    def compile_variant():
        # Only the SM100 family decouples the factor ring (``resolve`` rejects
        # a differing depth elsewhere) and has a cluster rendezvous.
        family_kwargs = {}
        if arch is Arch.SM100:
            if nonce_tail_only or pad_only:
                factor_stages, cluster_rendezvous = _sm100_launch_shape(k, resolved)
                tile_groups = 1
            else:
                factor_stages, cluster_rendezvous, tile_groups = _sm100_consumer_schedule(
                    k, resolved
                )
            family_kwargs = {
                "factor_stages": factor_stages,
                "tile_groups": tile_groups,
                # A pad plane has no peel, so no k-slice rendezvous.
                "cluster_rendezvous": cluster_rendezvous and not pad_only,
                "pad_only": pad_only,
                "has_scatter": scatter is not None,
            }
        return cute.compile(
            _KERNELS[arch](
                resolved.noise_bk,
                resolved.noise_stages,
                resolved.noise_ksplit,
                out_stages=resolved.noise_out_stages,
                msg_base=msg_base,
                row_base=row_base,
                consts=_scale_constants(device_capability),
                load_mode=resolved.noise_load_mode,
                rows=resolved.noise_rows,
                nonce_tail_only=nonce_tail_only or pad_only,
                **family_kwargs,
            ),
            *args,
            stream,
            *pad_args,
        )

    compiled = get_or_compile(_compile_cache, cache_key, compile_variant)
    compiled(*args, stream, *pad_args)


def _pad_scatter_args(
    scatter: PadScatter,
    codes: torch.Tensor,
    scales: torch.Tensor,
    key: torch.Tensor,
    commit_stats: torch.Tensor,
) -> tuple:
    """The kernel's scatter operands: the record, its key and routing
    destinations, and u32 views of the launch's own last-row tails."""
    device = codes.device
    for name, tensor, words in (
        ("record", scatter.record, PAD_RECORD_WORDS),
        ("a_keys", scatter.a_keys, _PAD_ROUTING_WORD),
        ("routing", scatter.routing, _PAD_CODES_WORD - _PAD_ROUTING_WORD),
    ):
        require_tensor(
            f"scatter.{name}",
            tensor,
            dtype=torch.uint32,
            shape=(words,),
            device=device,
            alignment=4,
        )
    # Every CTA reads the key and the record while one CTA scatters the
    # record; the scatter's destinations must not alias them.
    require_disjoint_writes(
        [
            ("scatter.a_keys", scatter.a_keys),
            ("scatter.routing", scatter.routing),
            ("codes", codes),
            ("scales", scales),
            ("commit_stats", commit_stats),
        ],
        [("c_a", key), ("scatter.record", scatter.record)],
    )
    tails = (
        codes[-1, -_PAD_TAIL_CODES:].view(torch.uint32),
        scales[-1, -_PAD_TAIL_CODES // BLOCK_SCALE_GROUP :].view(torch.uint32),
        commit_stats[-2:].view(torch.uint32),
    )
    return tuple(from_dlpack(t, assumed_align=4) for t in (*scatter, *tails))


def noisy_quant(
    codes: torch.Tensor,
    scales: torch.Tensor,
    c_a: torch.Tensor,
    commit_stats: torch.Tensor,
    f1_hl: torch.Tensor,
    f2: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    e1: torch.Tensor,
    a_prime: torch.Tensor,
    a_peel: torch.Tensor,
    af2_partials: torch.Tensor,
    counters: torch.Tensor,
    *,
    config: NoisyQuantConfig | None = None,
    nonce_tail_only: bool = False,
    pad_only: bool = False,
    scatter: PadScatter | None = None,
) -> None:
    """Launch noising into caller-owned outputs and workspaces.

    ``codes`` and ``scales`` are the two committed block-scaled activation
    blobs -- the very bytes ``pre_quant`` wrote and ``tensor_hash_plus_stats``
    hashed -- so prep reads the protocol streams directly instead of a
    dequantized BF16 copy. ``c_a`` is A's 32-byte noise-line key
    (``Subkey("noise-line", noise seedA)``; the finalize kernel's ``a_keys``
    words ``[8, 16)``), under which the E1 rows are drawn in-kernel.
    ``f1_hl`` is the packed basis ``F_A`` and ``f2`` is B's ``F_B``; both are
    drawn under B's noise-line key (``LABEL_F1`` / ``LABEL_F2``), so they are
    job constants, unlike the per-nonce ``c_a``.

    ``nonce_tail_only`` compiles the nonce-tail variant, which reads A
    only in the CTA covering the nonce tail. Its caller contract, not
    validated: A is zero outside a fixed corner slice. Must be a real
    ``bool``: ``1`` is rejected so it cannot alias ``True`` in the
    compile-cache key.

    ``pad_only`` (SM100, ``noise_rows`` 16 or 32) launches a zero-pad plane:
    the nonce-tail variant (every code zero but the last row's nonce tail,
    whose stats are the only nonzero ones) without the peel (``a_peel`` is
    left untouched and the k-slice workspaces are not used). A', alpha, beta
    and E1 equal the full launch's bit for bit. ``scatter`` additionally
    copies a staged pad record into place first (see ``PadScatter``),
    replacing a separate scatter launch.
    """
    _launch_prep(
        codes,
        scales,
        c_a,
        commit_stats,
        f1_hl,
        f2,
        alpha,
        beta,
        e1,
        a_prime,
        a_peel,
        af2_partials,
        counters,
        entry="noisy_quant",
        names=_A_SIDE_NAMES,
        msg_base=_noise_base_words(_L_E1),
        config=config,
        nonce_tail_only=nonce_tail_only,
        pad_only=pad_only,
        scatter=scatter,
    )
