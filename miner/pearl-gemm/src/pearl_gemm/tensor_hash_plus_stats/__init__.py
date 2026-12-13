"""Raw tensor hashing and the block-scaled commitment-plus-stats operation."""

from ._decode_host import tensor_hash_decode_commit_eligible, tensor_hash_decode_commit_leaf
from ._decode_route import route_workspace_words as tensor_hash_decode_route_workspace_words
from ._host import (
    TensorHashConfig,
    get_tensor_hash_plus_stats_config,
    tensor_hash,
    tensor_hash_plus_stats,
    tensor_hash_plus_stats_b,
    tensor_hash_plus_stats_record_is_legal,
    tensor_hash_scratchpad_bytes,
    tensor_hash_workspace_bytes,
    tensor_hash_workspace_split,
)
from ._prefix_hash import tensor_hash_prefix, tensor_hash_prefix_scratchpad_bytes

__all__ = [
    "TensorHashConfig",
    "get_tensor_hash_plus_stats_config",
    "tensor_hash",
    "tensor_hash_decode_commit_eligible",
    "tensor_hash_decode_commit_leaf",
    "tensor_hash_decode_route_workspace_words",
    "tensor_hash_plus_stats",
    "tensor_hash_plus_stats_b",
    "tensor_hash_plus_stats_record_is_legal",
    "tensor_hash_prefix",
    "tensor_hash_prefix_scratchpad_bytes",
    "tensor_hash_scratchpad_bytes",
    "tensor_hash_workspace_bytes",
    "tensor_hash_workspace_split",
]
