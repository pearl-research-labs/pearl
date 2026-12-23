"""Compile-time configuration of the MoE mining grouped GEMM."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .._utils._arch import Arch, arch_of
from ..grouped_fp8_gemm._host import (
    _SMALL_TILE_M_ROWS,
    _TILE_M_ROWS,
    WIDE_TILE_MIN_TOKENS_PER_GROUP,
    select_cluster_n,
    select_tile_m,
)
from ..grouped_fp8_gemm._schedule import CTA_TILE_M
from ..mixed_gemm._lottery import (
    DEFAULT_LTILE_COLS,
    DEFAULT_LTILE_ROWS,
    SUPPORTED_LTILE_COLS,
    SUPPORTED_LTILE_ROWS,
)


@dataclass(frozen=True)
class GroupedMixedGemmConfig:
    """Compile-time knobs of the MoE mining kernel.

    SM100: ``mma_sm`` / ``tile_n`` select the UMMA shape and the per-CTA tile
    width (``tile_m`` x ``tile_n`` per CTA, the 2-CTA pair covering 256 rows);
    SM120 has no CTA pairs (``mma_sm=1``). SM90 runs ``tile_n=128``;
    ``mma_sm=2`` selects the 256-row tile, one CTA with two consumer
    warpgroups. Every arch runs the static persistent schedule in expert
    order.
    The lottery observables are the same for every tile shape: the lottery
    lattice is expert-local and in ``ltile_rows x ltile_cols`` units, and hit
    records report lottery-tile coordinates.

    ``tile_m`` (CTA tile height) and ``cluster_n`` (cluster N extent) are
    SM100 pins: None lets each launch pick them from its own rows
    (``grouped_fp8_gemm._host.launch_tile_m``, :func:`launch_cluster_n`).
    Neither changes any observable, but both are compile-variant keys, so
    :meth:`auto` pins them once per row bucket and a launch whose rows are
    only known on the device (a segmented launch over constant expert blocks)
    pins them itself. Only the pins ``auto`` can choose are accepted: the
    64-row tile on the 1-SM 128-wide tile, the N pair (``cluster_n=2``) on
    the 1-SM tile.
    """

    ltile_rows: int = DEFAULT_LTILE_ROWS
    ltile_cols: int = DEFAULT_LTILE_COLS
    mma_sm: int = 1
    tile_n: int = 128
    tile_m: int | None = None
    cluster_n: int | None = None

    def __post_init__(self) -> None:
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
        small = self.mma_sm == 1 and self.tile_n == 128
        if self.tile_m is not None and self.tile_m not in (
            (_SMALL_TILE_M_ROWS, _TILE_M_ROWS) if small else (_TILE_M_ROWS,)
        ):
            raise ValueError(
                f"tile_m={self.tile_m!r} is no tile height of mma_sm={self.mma_sm}, "
                f"tile_n={self.tile_n}"
            )
        if self.cluster_n is not None and self.cluster_n not in (
            (1, 2) if self.mma_sm == 1 else (1,)
        ):
            raise ValueError(f"cluster_n={self.cluster_n!r}: 1, or 2 on the 1-SM tile")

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

        SM100: the 2-CTA 256-wide tile from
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
        mma_sm = knobs.pop("mma_sm", 2 if wide else 1)
        default_tile_n = 256 if wide and arch is Arch.SM100 else 128
        if n is not None and default_tile_n > n:
            default_tile_n = 128
        tile_n = knobs.pop("tile_n", default_tile_n)
        if arch is Arch.SM100:
            # Only the SM100 kernel has the 64-row tile and the N-adjacent
            # cluster pair; SM90/SM120 compile their own fixed tile shape.
            knobs["tile_m"] = select_tile_m(mma_sm, tile_n, cum_m, num_groups)
            knobs["cluster_n"] = select_cluster_n(mma_sm, cum_m, num_groups)
        return cls(mma_sm=mma_sm, tile_n=tile_n, **knobs)


def launch_cluster_n(config: GroupedMixedGemmConfig, cum_m: int, num_groups: int) -> int:
    """The cluster N extent a launch compiles for: the pinned one, or -- unpinned --
    the launch's own (``select_cluster_n``)."""
    if config.cluster_n is not None:
        return config.cluster_n
    return select_cluster_n(config.mma_sm, cum_m, num_groups)


def supports_a_rows(
    config: GroupedMixedGemmConfig, cum_m: int, num_groups: int, arch: Arch
) -> bool:
    """Whether a launch of ``config`` over ``cum_m`` rows can read A by index
    (``ASide.rows``), or drop the lottery of an :class:`Unmined` serve: an SM100
    tile (2-CTA or 1-SM) without the N cluster pair, whose A multicast has no
    gather form and whose publish token pairs the two ranks' lottery.
    ``dataclasses.replace(config, cluster_n=1)`` is the same tile unpaired (any
    cluster extent computes the same bytes)."""
    return arch is Arch.SM100 and launch_cluster_n(config, cum_m, num_groups) == 1
