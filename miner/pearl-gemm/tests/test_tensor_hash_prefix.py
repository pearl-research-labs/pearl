"""``tensor_hash_prefix`` against the protocol's routing commitment ``HR``."""

import pytest
import torch
from miner_base.commitment import commit_routing
from miner_base.protocol import hash_id_for_leaf

from pearl_gemm import tensor_hash_prefix, tensor_hash_prefix_scratchpad_bytes

_KEY = bytes(range(7, 39))


def _root(data: torch.Tensor, count: torch.Tensor, chunk_size: int) -> bytes:
    roots = torch.empty(
        tensor_hash_prefix_scratchpad_bytes(data.numel(), chunk_size),
        dtype=torch.uint8,
        device="cuda",
    )
    root = torch.empty(32, dtype=torch.uint8, device="cuda")
    key = torch.tensor(list(_KEY), dtype=torch.uint8, device="cuda")
    tensor_hash_prefix(data, count, key, root, roots, chunk_size=chunk_size)
    return bytes(root.cpu().tolist())


def _reference(data: torch.Tensor, words: int, chunk_size: int) -> bytes:
    routing = data[:words].cpu().view(torch.uint32).tolist() or [0]
    return bytes(commit_routing(routing, _KEY, hash_id_for_leaf(chunk_size)).root)


@pytest.mark.parametrize("chunk_size", [128, 1024])
@pytest.mark.parametrize("capacity", [1, 33, 5000, 300_000])
def test_prefix_root_matches_the_routing_commitment(chunk_size, capacity):
    """Prefixes of one word, at and past a leaf boundary, past one 1024-leaf
    group, and of the whole buffer match ``commit_routing``; a larger count
    clamps."""
    torch.manual_seed(capacity)
    data = torch.randint(-(2**31), 2**31 - 1, (capacity,), dtype=torch.int32, device="cuda")
    wpc = chunk_size // 4
    for words in sorted({1, wpc, wpc + 1, 3 * wpc + 5, 1024 * wpc + 1, capacity // 2, capacity}):
        words = min(max(words, 1), capacity)
        count = torch.tensor([words], dtype=torch.int32, device="cuda")
        assert _root(data, count, chunk_size) == _reference(data, words, chunk_size), words
    beyond = torch.tensor([capacity + 9], dtype=torch.int32, device="cuda")
    assert _root(data, beyond, chunk_size) == _reference(data, capacity, chunk_size)


def test_prefix_hash_rejects_unaligned_and_aliased_buffers():
    """An unaligned key, a workspace overlapping an input, and a root
    overlapping the workspace fail on the host before any launch."""
    chunk_size, capacity = 128, 64
    data = torch.zeros(capacity, dtype=torch.int32, device="cuda")
    count = torch.tensor([capacity], dtype=torch.int32, device="cuda")
    key = torch.tensor(list(_KEY), dtype=torch.uint8, device="cuda")
    root = torch.empty(32, dtype=torch.uint8, device="cuda")
    need = tensor_hash_prefix_scratchpad_bytes(capacity, chunk_size)
    roots = torch.empty(need, dtype=torch.uint8, device="cuda")
    unaligned_key = torch.empty(33, dtype=torch.uint8, device="cuda")[1:]
    unaligned_key.copy_(key)
    with pytest.raises(ValueError, match="key must be 4-byte aligned"):
        tensor_hash_prefix(data, count, unaligned_key, root, roots, chunk_size=chunk_size)
    unaligned_root = torch.empty(33, dtype=torch.uint8, device="cuda")[1:]
    with pytest.raises(ValueError, match="root must be 4-byte aligned"):
        tensor_hash_prefix(data, count, key, unaligned_root, roots, chunk_size=chunk_size)
    with pytest.raises(ValueError, match="roots is written and must not overlap data"):
        tensor_hash_prefix(data, count, key, root, data.view(torch.uint8), chunk_size=chunk_size)
    with pytest.raises(ValueError, match="roots is written and must not overlap root "):
        tensor_hash_prefix(data, count, key, roots[:32], roots, chunk_size=chunk_size)
    with pytest.raises(ValueError, match="chunk_size"):
        tensor_hash_prefix(data, count, key, root, roots, chunk_size=128.0)


def test_prefix_root_replays_under_a_cuda_graph_with_a_new_count():
    chunk_size, capacity = 128, 70_000
    data = torch.randint(-(2**31), 2**31 - 1, (capacity,), dtype=torch.int32, device="cuda")
    count = torch.tensor([5], dtype=torch.int32, device="cuda")
    roots = torch.empty(
        tensor_hash_prefix_scratchpad_bytes(capacity, chunk_size), dtype=torch.uint8, device="cuda"
    )
    root = torch.empty(32, dtype=torch.uint8, device="cuda")
    key = torch.tensor(list(_KEY), dtype=torch.uint8, device="cuda")
    tensor_hash_prefix(data, count, key, root, roots, chunk_size=chunk_size)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tensor_hash_prefix(data, count, key, root, roots, chunk_size=chunk_size)
    for words in (1, 40_000, capacity, 257):
        count.fill_(words)
        graph.replay()
        torch.cuda.synchronize()
        assert bytes(root.cpu().tolist()) == _reference(data, words, chunk_size), words


def test_prefix_hash_rejects_a_buffer_past_the_one_cta_final_fold():
    """The final fold is one 1024-thread CTA, so a buffer of more than 1024
    groups fails on the host."""
    from pearl_gemm.tensor_hash_plus_stats._prefix_hash import _GROUP_LEAVES

    chunk_size = 64
    capacity = _GROUP_LEAVES**2 * (chunk_size // 4) + 1
    data = torch.empty(capacity, dtype=torch.int32, device="cuda")
    count = torch.tensor([capacity], dtype=torch.int32, device="cuda")
    key = torch.tensor(list(_KEY), dtype=torch.uint8, device="cuda")
    root = torch.empty(32, dtype=torch.uint8, device="cuda")
    roots = torch.empty(32, dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="final fold"):
        tensor_hash_prefix(data, count, key, root, roots, chunk_size=chunk_size)
