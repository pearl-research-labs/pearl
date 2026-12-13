"""SM100 FP8 grouped GEMM (CuTe DSL grouped kernel, scales constant along K)."""

from ._host import (
    MAX_GROUPED_ROWS,
    SCALE_GRANULARITY_MNK,
    SMALL_TILE_MAX_TOKENS_PER_GROUP,
    WIDE_TILE_MIN_TOKENS_PER_GROUP,
    GroupedFp8GemmConfig,
    grouped_fp8_gemm,
    grouped_fp8_gemm_scale_shapes,
    select_cluster_n,
    select_tile_m,
    select_tile_n,
)

__all__ = [
    "MAX_GROUPED_ROWS",
    "SCALE_GRANULARITY_MNK",
    "SMALL_TILE_MAX_TOKENS_PER_GROUP",
    "WIDE_TILE_MIN_TOKENS_PER_GROUP",
    "GroupedFp8GemmConfig",
    "grouped_fp8_gemm",
    "grouped_fp8_gemm_scale_shapes",
    "select_cluster_n",
    "select_tile_m",
    "select_tile_n",
]
