"""MoE mining grouped GEMM (SM90, SM100 and SM120): FP8 grouped mainloop with the
Pearl lottery, peel, unscale and first-hit publish fused in (the grouped
``mixed_gemm``)."""

from ..grouped_fp8_gemm._kernel import (
    ROUTE_FLAG_WORDS,
    ROUTE_ROWS,
    ROUTE_TOP_K,
    SEGMENT_WORDS,
    early_done_word,
    peel_flag_words,
    stored_ready_words,
    tables_ready_word,
)
from ._host import (
    GemmRoute,
    GroupedMixedGemmConfig,
    grouped_mixed_gemm,
    interleave_gate_up,
    launch_cluster_n,
    supports_a_rows,
    supports_grouped_mixed_gemm,
    supports_unmined_output,
    unpaired_config,
)

# The most gathered rows one route launch routes (its 512-row variant).
ROUTE_MAX_ROWS = ROUTE_ROWS[-1]

__all__ = [
    "GemmRoute",
    "ROUTE_FLAG_WORDS",
    "ROUTE_MAX_ROWS",
    "ROUTE_TOP_K",
    "SEGMENT_WORDS",
    "GroupedMixedGemmConfig",
    "early_done_word",
    "grouped_mixed_gemm",
    "interleave_gate_up",
    "launch_cluster_n",
    "peel_flag_words",
    "stored_ready_words",
    "supports_a_rows",
    "supports_grouped_mixed_gemm",
    "supports_unmined_output",
    "tables_ready_word",
    "unpaired_config",
]
