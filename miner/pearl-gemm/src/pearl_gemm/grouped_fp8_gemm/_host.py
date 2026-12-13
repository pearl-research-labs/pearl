"""Caller-owned host launch for the SM100 FP8 grouped GEMM (CuTe DSL)."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import cutlass
import cutlass.cute as cute
import torch
from quack.cute_dsl_utils import get_max_active_clusters

from .._utils._arch import Arch, require_arch
from .._utils._compile import make_fake_stream, make_fake_tensor, single_flight_compile
from .._utils._stream import get_stream
from .._utils._validation import require_disjoint_writes, require_tensor
from . import _kernel_blockwise
from ._kernel import TILE_LIST_CAP, GroupedGemmSm100
from ._schedule import _RAGGED_ROWS, CTA_TILE_M, SCHED_COUNTER_WORDS, SCHEDULERS

SCALE_GRANULARITY_MNK = (1, 128, 128)
# The kernel's shape and coordinate arithmetic is signed 32-bit (``Int32``
# ``n``, ``k``, ``m_indptr`` values, the stacked B row ``group * n`` and the
# persistent scheduler's tile counts, see ``_require_scheduler_geometry``),
# and the ragged A / C TMA views map global rows ``[0, _RAGGED_ROWS)`` only: a
# group ending past that extent would read zero-filled rows at negative
# descriptor coordinates instead of its operand. Both public wrappers reject
# such geometry before launch; the bound is checked on the host-known shapes,
# never by reading ``m_indptr``.
MAX_GROUPED_ROWS = _RAGGED_ROWS
_INT32_MAX = 2**31 - 1
_BLOCK_N = SCALE_GRANULARITY_MNK[1]
_BLOCK_K = SCALE_GRANULARITY_MNK[2]
# Average tokens per group (``cum_m / num_groups``) from which the automatic
# tile selection prefers the 2-CTA 256-wide full-K tile over the 1-SM 128-wide
# tile: the wide tile amortizes its per-tile cost only once a group spans a
# 256-row cluster tile and change.
WIDE_TILE_MIN_TOKENS_PER_GROUP = 160
# Average tokens per group up to which the 1-SM 128-wide full-K kernel runs a
# 64-row CTA tile. The host sees only the average (it never reads
# ``m_indptr``), and at threshold ``T`` a group stays within one 64-row tile
# up to ``_SMALL_TILE_M_ROWS / T`` times the average -- twice it here. Not a
# config knob; ``select_tile_m`` applies it from host-known shapes only.
SMALL_TILE_MAX_TOKENS_PER_GROUP = 32
_TILE_M_ROWS = 128
_SMALL_TILE_M_ROWS = 64
# Last-wave fill (fraction of the persistent grid's cluster slots) a wider N
# tile may lose relative to the narrower one and still be selected.
_PAIRED_TILE_FILL_LOSS_ALLOWANCE = 0.0
_WIDE_TILE_FILL_LOSS_ALLOWANCE = 0.05


def select_tile_m(mma_sm: int, tile_n: int, cum_m: int, num_groups: int) -> int:
    """CTA tile height for ``cum_m`` rows: 64 for small 1-SM 128-wide groups, else 128."""
    small = mma_sm == 1 and tile_n == 128 and cum_m <= SMALL_TILE_MAX_TOKENS_PER_GROUP * num_groups
    return _SMALL_TILE_M_ROWS if small else _TILE_M_ROWS


def _in_paired_band(mma_sm: int, cum_m: int, num_groups: int) -> bool:
    """The 1-SM tile between the 64-row regime and the 2-CTA crossover:
    above ``SMALL_TILE_MAX_TOKENS_PER_GROUP`` and below
    ``WIDE_TILE_MIN_TOKENS_PER_GROUP`` tokens per group on average, where the
    N pair's A multicast halves A's L2-to-SMEM traffic."""
    return (
        mma_sm == 1
        and SMALL_TILE_MAX_TOKENS_PER_GROUP * num_groups
        < cum_m
        < WIDE_TILE_MIN_TOKENS_PER_GROUP * num_groups
    )


def select_cluster_n(mma_sm: int, cum_m: int, num_groups: int) -> int:
    """Cluster extent along N for ``cum_m`` rows: 2 (the N-adjacent pair
    multicasts A) in the paired band of the 1-SM tile, else 1."""
    return 2 if _in_paired_band(mma_sm, cum_m, num_groups) else 1


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _device_index(device: torch.device | int | None) -> int:
    if isinstance(device, torch.device):
        device = device.index
    return torch.cuda.current_device() if device is None else device


def _last_wave_fill(cluster_tiles: int, clusters: int) -> float:
    """Fraction of the persistent grid's cluster slots that hold a tile."""
    return cluster_tiles / (clusters * math.ceil(cluster_tiles / clusters))


def select_tile_n(
    mma_sm: int,
    cluster_n: int,
    cum_m: int,
    num_groups: int,
    n: int | None,
    device: torch.device | int | None = None,
) -> int:
    """Tile width from ``n``: in the paired band of the 1-SM
    tile 256 instead of 128, in the 2-CTA regime 512 instead of 256, when
    ``n`` is a multiple of the wider width and the wider layout fills the
    persistent grid's last wave within the width's allowance of the narrower
    one; else the narrower width (also with ``n`` unknown, and 128 for every
    other tile).

    A wider tile halves A's fill per MAC but does not raise the MMA rate of a
    full wave, so it pays only where it costs (almost) no wave quantization.
    The tile count is estimated from the average rows per group, like every
    rule here. The grid is sized for ``device``'s SM count (the current
    device when omitted), which should be the device the config launches on."""
    if n is not None and (type(n) is not int or n <= 0):
        raise ValueError(f"n must be a positive int, got {n!r}")
    if _in_paired_band(mma_sm, cum_m, num_groups):
        # A group shorter than the CTA tile leaves part of every tile's rows
        # unused, and the wider N tile's extra B traffic is then amortised over
        # fewer active rows -- the wave-fill test cannot see this, since a
        # half-filled tile still counts as one tile. Widen only once the
        # average group fills the tile it is given.
        if cum_m < _TILE_M_ROWS * num_groups:
            return 128
        narrow, allowance = 128, _PAIRED_TILE_FILL_LOSS_ALLOWANCE
    elif mma_sm == 2 and cum_m >= WIDE_TILE_MIN_TOKENS_PER_GROUP * num_groups:
        narrow, allowance = 256, _WIDE_TILE_FILL_LOSS_ALLOWANCE
    else:
        return 128
    wide = 2 * narrow
    if n is None or n % wide:
        return narrow
    cluster_rows = _TILE_M_ROWS * mma_sm
    m_tiles = num_groups * math.ceil(cum_m / (num_groups * cluster_rows))
    clusters = _sm_count(_device_index(device)) // (mma_sm * cluster_n)

    def fill(tile_n: int) -> float:
        return _last_wave_fill(m_tiles * math.ceil(n / (cluster_n * tile_n)), clusters)

    return wide if fill(wide) >= fill(narrow) - allowance else narrow


def launch_tile_m(config, cum_m: int, num_groups: int) -> int:
    """The tile height a launch compiles for: the one ``auto`` pinned from the rows
    it was given, or -- for an explicitly constructed config -- the launch's own.

    The height is part of the compile-variant key, so a config built by ``auto``
    from a padded row bucket keeps one variant for every launch under that bucket
    (a caller that warms the bucket has warmed every launch); a launch-time
    decision would recompile inside the first launch that crossed
    ``SMALL_TILE_MAX_TOKENS_PER_GROUP``.
    """
    if config.tile_m is not None:
        return config.tile_m
    return select_tile_m(config.mma_sm, config.tile_n, cum_m, num_groups)


@dataclass(frozen=True)
class GroupedFp8GemmConfig:
    """Launch knobs for the SM100 grouped FP8 path."""

    scale_major_mode: str = "MN"
    mma_sm: int = 1
    # Chain all of K into one TMEM accumulator (mining accumulation order)
    # instead of restarting per 128-wide K tile and rescaling the partials.
    # The kernel then applies only the K-block-0 scales, so the result is the
    # blockwise product only when every scale is constant along K. The
    # blockwise order runs the 128x128 tile (``_kernel_blockwise``); every
    # other tile shape needs the full-K order.
    full_k_acc: bool = False
    # Persistent tile schedule: ``static`` (cluster ``c`` takes every
    # ``num_clusters``-th tile) or ``dynamic`` (tiles past the first are
    # claimed from a per-device global counter that the kernel resets, so
    # launches stay CUDA-graph replayable). The result does not depend on
    # which cluster computes a tile; concurrent launches on one device must
    # not share the counter, i.e. must be stream-ordered.
    scheduler: str = "static"
    # Per-CTA output tile width: 128, 256 (two 256-column TMEM stages), or 512
    # (2-CTA pair only, one accumulator stage, ``n % 512 == 0``).
    tile_n: int = 128
    # Cluster extent along N: CTAs sharing an M tile multicast A.
    cluster_n: int = 1
    # CTA tile height, pinned by ``auto`` from the rows it was given (see
    # ``launch_tile_m``); None on every explicitly constructed config. Not a
    # knob: set only by ``auto``, ignored by equality and repr. A config
    # derived with ``dataclasses.replace`` is an explicit config (the pin
    # resets and each launch decides the height); call ``auto`` again with the
    # changed knob to keep one compile variant per row bucket.
    tile_m: int | None = field(default=None, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.scale_major_mode not in ("MN", "K"):
            raise ValueError("scale_major_mode must be 'MN' or 'K'")
        # ``type is int``: ``True`` and ``1.0`` compare equal to 1 but are
        # not launch modes.
        if type(self.mma_sm) is not int or self.mma_sm not in (1, 2):
            raise ValueError("mma_sm must be 1 or 2")
        if self.scheduler not in SCHEDULERS:
            raise ValueError(f"scheduler must be one of {SCHEDULERS}")
        if type(self.tile_n) is not int or self.tile_n not in (128, 256, 512):
            raise ValueError("tile_n must be 128, 256 or 512")
        if type(self.cluster_n) is not int or self.cluster_n not in (1, 2):
            raise ValueError("cluster_n must be 1 or 2")
        if not self.full_k_acc:
            self._require_blockwise_shape()
        # The dynamic scheduler relays one claim leader -> peer through a DSMEM
        # mailbox, which spans a cluster of two (the M pair or the N pair); the
        # peers of a cluster of four would claim independently and diverge.
        if self.scheduler == "dynamic" and self.mma_sm * self.cluster_n > 2:
            raise ValueError("dynamic scheduling requires a cluster of at most two CTAs")
        if self.tile_n == 512 and self.mma_sm != 2:
            raise ValueError("tile_n=512 requires mma_sm=2")

    def _require_blockwise_shape(self) -> None:
        # Blockwise accumulation supports only tile_n=128 and cluster_n=1
        # under dynamic scheduling.
        if self.tile_n != 128:
            raise ValueError(f"tile_n={self.tile_n} requires full_k_acc=True")
        if self.scheduler == "dynamic" and self.cluster_n != 1:
            raise ValueError("dynamic scheduling requires cluster_n=1")

    @property
    def cluster_size(self) -> int:
        return self.mma_sm * self.cluster_n

    @property
    def cluster_tile_shape_mn(self) -> tuple[int, int]:
        """Output tile of one cluster at the pinned tile height (128 rows unpinned)."""
        return (self.tile_m or CTA_TILE_M) * self.mma_sm, self.tile_n * self.cluster_n

    @classmethod
    def auto(
        cls,
        cum_m: int,
        num_groups: int,
        *,
        n: int | None = None,
        device: torch.device | int | None = None,
        **knobs,
    ) -> GroupedFp8GemmConfig:
        """Tile shape from host-known quantities only (no device sync).

        The blockwise order (``full_k_acc=False``) runs the 1-SM 128x128 tile;
        explicit ``mma_sm`` / ``cluster_n`` knobs win. The full-K order: with an
        average of at least ``WIDE_TILE_MIN_TOKENS_PER_GROUP`` tokens per
        group, the 2-CTA tile ``mma_sm=2``, 256 wide or -- given the output
        width ``n`` -- 512 wide where that costs little wave quantization
        (``select_tile_n``); otherwise the 1-SM tile, 64 or 128 rows tall
        (``select_tile_m``, pinned on the config), which between the 64-row
        regime and the 2-CTA crossover runs as an N-adjacent cluster pair
        (``select_cluster_n``) and, given ``n``, is 256 wide where that costs
        no wave quantization. Explicit ``mma_sm`` / ``tile_n`` / ``cluster_n``
        knobs win. ``device`` (default: the current one) is the GPU the
        config will launch on; its SM count sizes the wave-fill estimate.
        """
        if not knobs.get("full_k_acc", False):
            knobs.setdefault("mma_sm", 1)
            knobs.setdefault("tile_n", 128)
            return cls(**knobs)
        wide = cum_m >= WIDE_TILE_MIN_TOKENS_PER_GROUP * num_groups
        mma_sm = knobs.setdefault("mma_sm", 2 if wide else 1)
        cluster_n = knobs.setdefault("cluster_n", select_cluster_n(mma_sm, cum_m, num_groups))
        knobs.setdefault("tile_n", select_tile_n(mma_sm, cluster_n, cum_m, num_groups, n, device))
        cfg = cls(**knobs)
        object.__setattr__(cfg, "tile_m", select_tile_m(cfg.mma_sm, cfg.tile_n, cum_m, num_groups))
        return cfg


def grouped_fp8_gemm_scale_shapes(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    *,
    scale_major_mode: str = "MN",
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """``(a_scale, b_scale)`` shapes for unit 1×128 / 128×128 scales."""
    if type(m) is not int or type(n) is not int or type(k) is not int:
        raise ValueError("m, n, k must be ints")
    if type(num_groups) is not int or num_groups <= 0:
        raise ValueError("num_groups must be a positive int")
    if m < 0 or n <= 0 or k <= 0:
        raise ValueError("m must be >= 0 and n, k must be > 0")
    if n % _BLOCK_N or k % _BLOCK_K:
        raise ValueError(f"n must be a multiple of {_BLOCK_N} and k of {_BLOCK_K}")
    if scale_major_mode == "MN":
        return (k // _BLOCK_K, m), (num_groups, k // _BLOCK_K, n // _BLOCK_N)
    if scale_major_mode == "K":
        return (m, k // _BLOCK_K), (num_groups, n // _BLOCK_N, k // _BLOCK_K)
    raise ValueError("scale_major_mode must be 'MN' or 'K'")


# Dynamic-scheduler counters, zero between (stream-ordered) launches: the
# kernel's last cluster resets them, so graph replays need no host memset.
_sched_counters: dict[int | None, torch.Tensor] = {}


def _sched_counter(device: torch.device) -> torch.Tensor:
    counter = _sched_counters.get(device.index)
    if counter is None:
        counter = torch.zeros(SCHED_COUNTER_WORDS, dtype=torch.int32, device=device)
        _sched_counters[device.index] = counter
    return counter


def _sym(divisibility: int = 1):
    return cute.sym_int64(divisibility=divisibility)


def _validate_group_order(
    group_order: torch.Tensor | None, num_groups: int, device: torch.device
) -> None:
    """Shape / dtype / device only: the values are the kernel's to clamp
    (``_clamp_group``), never the host's to read -- see ``_validate_indptr``."""
    if group_order is None:
        return
    require_tensor(
        "group_order",
        group_order,
        dtype=torch.int32,
        shape=(num_groups,),
        device=device,
        alignment=4,
    )


@single_flight_compile
def _compile_variant(
    capability: tuple,
    scale_major_k: bool,
    mma_sm: int,
    full_k_acc: bool,
    scheduler: str,
    has_group_order: bool,
    tile_n: int,
    cluster_n: int,
    tile_m: int,
    max_active_clusters: int,
):
    if full_k_acc:
        kernel = GroupedGemmSm100(
            scale_major_k=scale_major_k,
            mma_sm=mma_sm,
            scheduler=scheduler,
            has_group_order=has_group_order,
            tile_n=tile_n,
            cluster_n=cluster_n,
            tile_m=tile_m,
        )
    else:
        kernel = _kernel_blockwise.GroupedGemmSm100(
            scale_major_k=scale_major_k,
            mma_sm=mma_sm,
            scheduler=scheduler,
            has_group_order=has_group_order,
            cluster_n=cluster_n,
        )
    a_fake = make_fake_tensor(
        cutlass.Float8E4M3FN, (_sym(), _sym(16)), leading_dim=1, divisibility=16
    )
    b_fake = make_fake_tensor(
        cutlass.Float8E4M3FN, (_sym(), _sym(16)), leading_dim=1, divisibility=16
    )
    c_fake = make_fake_tensor(cutlass.BFloat16, (_sym(), _sym(8)), leading_dim=1, divisibility=8)
    sfa_fake = make_fake_tensor(cutlass.Float32, (_sym(), _sym()), leading_dim=1, divisibility=1)
    sfb_fake = make_fake_tensor(
        cutlass.Float32, (_sym(), _sym(), _sym()), leading_dim=2, divisibility=1
    )
    indptr_fake = make_fake_tensor(cutlass.Int32, (_sym(),), leading_dim=0, divisibility=1)
    sched_fake = (
        make_fake_tensor(cutlass.Int32, (SCHED_COUNTER_WORDS,), leading_dim=0, divisibility=1)
        if scheduler == "dynamic"
        else None
    )
    order_fake = (
        make_fake_tensor(cutlass.Int32, (_sym(),), leading_dim=0, divisibility=1)
        if has_group_order
        else None
    )
    return cute.compile(
        kernel,
        a_fake,
        b_fake,
        c_fake,
        sfa_fake,
        sfb_fake,
        indptr_fake,
        sched_fake,
        order_fake,
        max_active_clusters,
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def _launch(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    out: torch.Tensor,
    num_groups: int,
    n: int,
    k: int,
    config: GroupedFp8GemmConfig,
    capability: tuple,
    group_order: torch.Tensor | None,
) -> None:
    device = a.device
    max_active_clusters = get_max_active_clusters(config.cluster_size)
    compiled = _compile_variant(
        capability,
        config.scale_major_mode == "K",
        config.mma_sm,
        config.full_k_acc,
        config.scheduler,
        group_order is not None,
        config.tile_n,
        config.cluster_n,
        _launch_tile_m(config, a.shape[0], num_groups),
        max_active_clusters,
    )
    compiled(
        a,
        b.view(num_groups * n, k),
        out,
        a_scale,
        b_scale,
        m_indptr,
        _sched_counter(device) if config.scheduler == "dynamic" else None,
        group_order,
        get_stream(device.index or 0),
    )


def _launch_tile_m(config: GroupedFp8GemmConfig, cum_m: int, num_groups: int) -> int:
    """The CTA tile height a launch compiles: the blockwise order runs 128 rows."""
    return launch_tile_m(config, cum_m, num_groups) if config.full_k_acc else CTA_TILE_M


def _launch_cluster_tile_shape_mn(
    config: GroupedFp8GemmConfig, cum_m: int, num_groups: int
) -> tuple[int, int]:
    """The output tile of one cluster of the launch's compiled variant."""
    tile_m = _launch_tile_m(config, cum_m, num_groups)
    return tile_m * config.mma_sm, config.tile_n * config.cluster_n


def _problem_dims(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int, int, int]:
    # The shapes below size every other operand's ``require_tensor`` check, so
    # the two operands they come from get the same stable TypeError first.
    for name, tensor in (("a", a), ("b", b)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
    if a.ndim != 2:
        raise ValueError("a must be 2D (cum_m, k)")
    if b.ndim != 3:
        raise ValueError("b must be 3D (num_groups, n, k)")
    cum_m, k = a.shape
    num_groups, n, k_b = b.shape
    if k != k_b:
        raise ValueError(f"K mismatch: a has {k}, b has {k_b}")
    if n % 8:
        raise ValueError(f"n must be a multiple of 8, got {n}")
    if k % 16:
        raise ValueError(f"k must be a multiple of 16, got {k}")
    if cum_m > MAX_GROUPED_ROWS:
        raise ValueError(
            f"cum_m={cum_m} exceeds the {MAX_GROUPED_ROWS} rows the ragged TMA views address"
        )
    if k > _INT32_MAX or num_groups * n > _INT32_MAX:
        raise ValueError(
            f"k={k} and num_groups * n={num_groups * n} must fit the kernel's signed 32-bit "
            "shape arithmetic"
        )
    return cum_m, num_groups, n, k


def _require_scheduler_geometry(
    cum_m: int, num_groups: int, n: int, cluster_tile_shape_mn: tuple[int, int]
) -> None:
    """Reject geometry whose derived tile schedule overflows ``Int32``.

    The persistent scheduler counts tiles in signed 32-bit: ``n`` rounded up
    to the cluster tile, each group's ``m_tiles * n_tiles``, their prefix
    sums across groups, and a linear tile index that runs one cluster stride
    past the last tile (static advance or dynamic fetch) before the terminal
    ``linear_idx + 1``. Host-known shapes bound all of it without reading
    ``m_indptr``: a well-formed table has at most ``tiles_bound`` tiles (each
    group rounds up at most once) and ``num_clusters <= tiles_bound``, so
    ``2 * tiles_bound`` covers every intermediate. The wider launch-side
    tensor extents do not widen this arithmetic; past the bound the kernel
    would schedule the wrong tiles (rows stay clamped, never out of bounds).
    """
    cluster_tile_m, cluster_tile_n = cluster_tile_shape_mn
    n_rounded = n + cluster_tile_n - 1
    if n_rounded > _INT32_MAX:
        raise ValueError(
            f"n={n} rounded up to the {cluster_tile_n}-column cluster tile must fit the kernel's "
            "signed 32-bit scheduler arithmetic"
        )
    n_tiles = n_rounded // cluster_tile_n
    m_tiles_bound = (cum_m + cluster_tile_m - 1) // cluster_tile_m + num_groups
    tiles_bound = m_tiles_bound * n_tiles
    if 2 * tiles_bound > _INT32_MAX:
        raise ValueError(
            f"tile count bound {tiles_bound} (cum_m={cum_m}, num_groups={num_groups}, n={n}, "
            f"cluster tile {cluster_tile_m}x{cluster_tile_n}) leaves the kernel's signed 32-bit "
            "scheduler no headroom for its terminal tile index"
        )


def tile_list_fits(
    scheduler: str,
    cum_m: int,
    num_groups: int,
    n: int,
    cluster_tile_shape_mn: tuple[int, int],
    max_active_clusters: int,
) -> bool:
    """Whether a launch can take the precomputed tile list (``tile_list``).

    Static schedule only: cluster ``c`` runs linear tiles ``c, c + P, ...``,
    so with the kernel's grid (``min(max_active_clusters, tiles_bound)``
    clusters) and the same host-known tile bound as
    ``_require_scheduler_geometry``, a cluster has at most
    ``ceil(tiles_bound / P)`` tiles; they and the terminal entry must fit
    ``TILE_LIST_CAP``. Launches past it compile the tile-info ring.
    """
    if scheduler != "static":
        return False
    tiles_bound = _tiles_bound(cum_m, num_groups, n, cluster_tile_shape_mn)
    num_clusters = min(max_active_clusters, tiles_bound)
    if num_clusters <= 0:
        return False
    return -(-tiles_bound // num_clusters) + 1 <= TILE_LIST_CAP


def _tiles_bound(
    cum_m: int, num_groups: int, n: int, cluster_tile_shape_mn: tuple[int, int]
) -> int:
    """The kernel's host-known tile count bound (each group rounds up at most once)."""
    cluster_tile_m, cluster_tile_n = cluster_tile_shape_mn
    n_tiles = (n + cluster_tile_n - 1) // cluster_tile_n
    return ((cum_m + cluster_tile_m - 1) // cluster_tile_m + num_groups) * n_tiles


def launch_clusters(
    cum_m: int,
    num_groups: int,
    n: int,
    cluster_tile_shape_mn: tuple[int, int],
    max_active_clusters: int,
) -> int:
    """The clusters in the kernel's persistent grid: ``min(max_active_clusters, tiles_bound)``."""
    return min(max_active_clusters, _tiles_bound(cum_m, num_groups, n, cluster_tile_shape_mn))


def _validate_indptr(m_indptr: torch.Tensor, num_groups: int, device: torch.device) -> None:
    """Check shape, dtype and device only.

    The values are not read on the host: ``m_indptr`` comes from the caller's
    routing kernels moments before this launch, so a ``.cpu()`` here would
    stall the stream once per call. Memory safety is the kernel's
    (``GroupedGemmSm100._clamp_rows`` clamps every group into ``[0, cum_m)``);
    a malformed table yields unspecified rows, never an out-of-bounds access.
    """
    require_tensor(
        "m_indptr",
        m_indptr,
        dtype=torch.int32,
        shape=(num_groups + 1,),
        device=device,
        alignment=4,
    )


def grouped_fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    out: torch.Tensor,
    *,
    config: GroupedFp8GemmConfig | None = None,
    group_order: torch.Tensor | None = None,
) -> None:
    """``out[start:end] = a[start:end] @ b[e].T`` with 1x128 / 128x128 FP32 scales.

    Contract. Callers own every buffer. ``m_indptr`` holds exclusive prefix
    sums of tokens per group (a *group* is one expert's rows); no alignment
    is required, and only rows inside a group are written. ``out`` must not
    share bytes with any other operand. Every operand, ``m_indptr`` included,
    is read asynchronously on the current stream: do not modify it on any
    stream until the launch completes.

    No host sync. The host never reads ``m_indptr``'s values. The kernel
    clamps each group into ``[0, cum_m)``, so a malformed table yields
    unspecified rows, never an out-of-bounds access. ``cum_m`` is bounded by
    ``MAX_GROUPED_ROWS`` (the row extent of the ragged TMA views) and
    ``num_groups * n``, ``k`` and the selected config's tile schedule
    (``_require_scheduler_geometry``) by the kernel's signed 32-bit
    arithmetic; larger geometry is rejected here.

    ``group_order`` (optional ``(num_groups,)`` int32 permutation) sets the
    order the persistent schedule visits groups, for example largest first.

    ``config=None`` means ``GroupedFp8GemmConfig.auto(cum_m, num_groups)``:
    the blockwise order on the 1-SM 128x128 tile. The other tiles need
    ``full_k_acc``, which changes numerics, so it is never chosen implicitly.

    ``full_k_acc=True`` is a caller contract, not a checked property: every K
    tile chains into one accumulator and the kernel applies only the
    K-block-0 scales, so the result equals the blockwise product only when
    every scale is constant along K (the mining and per-tensor/per-row
    schemes). The scale tensors keep the blockwise shape and are not
    inspected -- a value check would be a device sync on every launch -- so
    K-varying scales under ``full_k_acc`` are silently wrong by construction.
    Callers with blockwise scales use the default order.
    """
    cum_m, num_groups, n, k = _problem_dims(a, b)
    device = a.device
    require_arch("grouped_fp8_gemm", device, Arch.SM100)
    capability = torch.cuda.get_device_capability(device)
    if config is None:
        config = GroupedFp8GemmConfig.auto(cum_m, num_groups, n=n, device=device)
    if config.tile_n == 512 and n % 512:
        raise ValueError(f"tile_n=512 requires n to be a multiple of 512, got n={n}")
    _require_scheduler_geometry(
        cum_m, num_groups, n, _launch_cluster_tile_shape_mn(config, cum_m, num_groups)
    )
    a_scale_shape, b_scale_shape = grouped_fp8_gemm_scale_shapes(
        cum_m, n, k, num_groups, scale_major_mode=config.scale_major_mode
    )
    require_tensor("a", a, dtype=torch.float8_e4m3fn, shape=(cum_m, k), device=device, alignment=16)
    require_tensor(
        "b",
        b,
        dtype=torch.float8_e4m3fn,
        shape=(num_groups, n, k),
        device=device,
        alignment=16,
    )
    require_tensor(
        "a_scale",
        a_scale,
        dtype=torch.float32,
        shape=a_scale_shape,
        device=device,
        alignment=16,
    )
    require_tensor(
        "b_scale",
        b_scale,
        dtype=torch.float32,
        shape=b_scale_shape,
        device=device,
        alignment=16,
    )
    require_tensor(
        "out",
        out,
        dtype=torch.bfloat16,
        shape=(cum_m, n),
        device=device,
        alignment=16,
    )
    _validate_indptr(m_indptr, num_groups, device)
    _validate_group_order(group_order, num_groups, device)
    require_disjoint_writes(
        [("out", out)],
        [
            ("a", a),
            ("b", b),
            ("a_scale", a_scale),
            ("b_scale", b_scale),
            ("m_indptr", m_indptr),
            ("group_order", group_order),
        ],
    )
    _launch(
        a, b, a_scale, b_scale, m_indptr, out, num_groups, n, k, config, capability, group_order
    )
