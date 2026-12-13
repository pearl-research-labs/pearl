"""Default launch bounds and buckets for mining in CUDA graphs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GraphReplayConfig:
    # The padded row counts a captured launch (mined or B' served) records at.
    buckets: tuple[int, ...] = (
        64,
        128,
        256,
        384,
        512,
        768,
        1024,
        2048,
        3072,
        4096,
        6144,
        8192,
        16384,
        32768,
    )
    # The decode MoE LPS launches of FULL graphs.
    moe_min_tokens: int = 64
    moe_max_bucket: int = 512
    # MoE launches over their gathered real rows (prefill).
    moe_rows_min_tokens: int = 8192
    moe_rows_max_bucket: int = 32768
    # Dense layers (o_proj) mine only in prefill-size captures; decode graphs
    # serve them from B'.
    dense_min_tokens: int = 2048
    dense_max_bucket: int = 4096
    # The MTP layer's floor; above moe_max_bucket, so the drafter never mines
    # at decode.
    mtp_min_tokens: int = 1024
    # Per-step graph completions in flight.
    completion_inflight_limit: int = 2


GRAPH_REPLAY = GraphReplayConfig()
