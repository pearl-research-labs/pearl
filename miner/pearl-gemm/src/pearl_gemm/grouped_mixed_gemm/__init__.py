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
from ._config import GroupedMixedGemmConfig, launch_cluster_n, supports_a_rows
from ._host import grouped_mixed_gemm, interleave_gate_up, supports_grouped_mixed_gemm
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

# The most gathered rows one route launch routes (its 512-row variant).
ROUTE_MAX_ROWS = ROUTE_ROWS[-1]

__all__ = [
    "ASide",
    "BSide",
    "Combine",
    "GemmRoute",
    "Groups",
    "GroupedMixedGemmConfig",
    "Lottery",
    "PeelRoutedRows",
    "PeelRows",
    "Prologue",
    "ROUTE_FLAG_WORDS",
    "ROUTE_MAX_ROWS",
    "ROUTE_TOP_K",
    "SEGMENT_WORDS",
    "SwiGLU",
    "Unmined",
    "early_done_word",
    "grouped_mixed_gemm",
    "interleave_gate_up",
    "launch_cluster_n",
    "peel_flag_words",
    "stored_ready_words",
    "supports_a_rows",
    "supports_grouped_mixed_gemm",
    "tables_ready_word",
]
