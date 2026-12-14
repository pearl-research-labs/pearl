"""Host-side tile selection and launch checks for the SM100 grouped mining
GEMM (``GroupedGemmSm100``), shared by ``grouped_mixed_gemm``'s host launch."""

from __future__ import annotations

import cutlass.cute as cute
import torch

from .._utils._validation import require_tensor
from ._kernel import TILE_LIST_CAP
from ._schedule import _RAGGED_ROWS

# The FP8 MoE block-scale granularity (1x128 activation / 128x128 weight scales).
SCALE_GRANULARITY_MNK = (1, 128, 128)
# The kernel's shape and coordinate arithmetic is signed 32-bit (``Int32``
# ``n``, ``k``, ``m_indptr`` values, the stacked B row ``group * n`` and the
# persistent scheduler's tile counts, see ``_require_scheduler_geometry``),
# and the ragged A / C TMA views map global rows ``[0, _RAGGED_ROWS)`` only: a
# group ending past that extent would read zero-filled rows at negative
# descriptor coordinates instead of its operand. ``grouped_mixed_gemm`` rejects
# such geometry before launch; the bound is checked on the host-known shapes,
# never by reading ``m_indptr``.
MAX_GROUPED_ROWS = _RAGGED_ROWS
_INT32_MAX = 2**31 - 1
# Average tokens per group (``cum_m / num_groups``) from which the automatic
# tile selection prefers the 2-CTA 256-wide tile over the 1-SM 128-wide
# tile: the wide tile amortizes its per-tile cost only once a group spans a
# 256-row cluster tile and change.
WIDE_TILE_MIN_TOKENS_PER_GROUP = 160
# Average tokens per group up to which the 1-SM 128-wide kernel runs a
# 64-row CTA tile. The host sees only the average (it never reads
# ``m_indptr``), and at threshold ``T`` a group stays within one 64-row tile
# up to ``_SMALL_TILE_M_ROWS / T`` times the average -- twice it here. Not a
# config knob; ``select_tile_m`` applies it from host-known shapes only.
SMALL_TILE_MAX_TOKENS_PER_GROUP = 32
_TILE_M_ROWS = 128
_SMALL_TILE_M_ROWS = 64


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


def _sym(divisibility: int = 1):
    return cute.sym_int64(divisibility=divisibility)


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
    past the last tile before the terminal ``linear_idx + 1``. Host-known
    shapes bound all of it without reading ``m_indptr``: a well-formed table has at most ``tiles_bound`` tiles (each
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
    cum_m: int,
    num_groups: int,
    n: int,
    cluster_tile_shape_mn: tuple[int, int],
    max_active_clusters: int,
) -> bool:
    """Whether a launch can take the precomputed tile list (``tile_list``).

    Cluster ``c`` runs linear tiles ``c, c + P, ...``, so with the kernel's grid (``min(max_active_clusters, tiles_bound)``
    clusters) and the same host-known tile bound as
    ``_require_scheduler_geometry``, a cluster has at most
    ``ceil(tiles_bound / P)`` tiles; they and the terminal entry must fit
    ``TILE_LIST_CAP``. Launches past it compile the tile-info ring.
    """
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
