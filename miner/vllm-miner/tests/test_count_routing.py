"""``count_routing``: the stable-sort routing table, bit for bit, and the
routing ``route_tokens`` commits with it (CUDA)."""

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.moe,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA routing kernels"),
]


def _sorted_table(ids: torch.Tensor, experts: int):
    columns = ids.shape[1]
    expert_of_slot, slots = torch.sort(ids.reshape(-1), stable=True)
    tokens = torch.div(slots, columns, rounding_mode="floor").to(torch.int32)
    arange = torch.arange(experts + 1, device=ids.device, dtype=expert_of_slot.dtype)
    m_indptr = torch.searchsorted(expert_of_slot, arange, out_int32=True)
    positions = torch.empty_like(slots, dtype=torch.int32)
    positions[slots] = torch.arange(slots.numel(), dtype=torch.int32, device=ids.device)
    return tokens, slots, m_indptr, m_indptr.diff(), positions


def _router(m: int, experts: int, global_experts: int, seed: int) -> torch.Tensor:
    """An EP rank's ``(m, 8)`` local ids: routes to other ranks' experts are
    the marker ``experts``."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    top = torch.rand(m, global_experts, device="cuda", generator=g).topk(8, dim=1).indices
    return torch.where(top < experts, top, torch.full_like(top, experts)).to(torch.int32)


@pytest.mark.parametrize("experts", [8, 32, 33, 64])
@pytest.mark.parametrize("m", [1, 7, 300, 4096, 16384])
def test_count_routing_is_the_stable_sort_table(experts, m):
    from vllm_miner._route_table import count_routing

    ids = _router(m, experts, max(256, experts), seed=m * 131 + experts)
    names = ("tokens", "slots", "m_indptr", "m_valid", "positions")
    for name, want, got in zip(
        names, _sorted_table(ids, experts), count_routing(ids, experts), strict=True
    ):
        assert want.dtype == got.dtype, name
        assert torch.equal(want, got), name


def test_count_routing_empty_table():
    from vllm_miner._route_table import count_routing

    ids = torch.empty(0, 8, dtype=torch.int32, device="cuda")
    tokens, slots, m_indptr, m_valid, positions = count_routing(ids, 32)
    assert tokens.numel() == slots.numel() == positions.numel() == 0
    assert m_indptr.tolist() == [0] * 33 and m_valid.tolist() == [0] * 32


@pytest.mark.parametrize("experts", [32, 65])
def test_route_tokens_commits_the_sort_routing(experts):
    """``route_tokens`` (counting up to 64 experts, sorting past) builds the
    clamped ids' stable-sort table, the marker routes (other ranks' experts)
    last, and commits ``HR`` over the routed prefix and ``HO`` over the
    offsets."""
    from vllm_miner.moe import _commit_u32, route_tokens

    ids = _router(2048, experts, 256, seed=7)
    ids[3, 0] = -5  # out of range: clamped onto expert 0
    ids[5, 1] = experts + 9  # out of range: clamped onto the marker
    key = torch.randint(0, 256, (32,), dtype=torch.uint8, device="cuda")
    routing = route_tokens(ids, experts, key)
    tokens, slots, m_indptr, m_valid, _ = _sorted_table(ids.clamp(0, experts), experts)
    assert torch.equal(routing.tokens, tokens) and torch.equal(routing.slots, slots)
    assert torch.equal(routing.m_indptr, m_indptr) and torch.equal(routing.m_valid, m_valid)
    routed = int(m_indptr[-1])
    assert 0 < routed < tokens.numel()
    want = torch.empty(64, dtype=torch.uint8, device="cuda")
    _commit_u32(tokens[:routed], key, want[:32])
    _commit_u32(m_indptr[1:], key, want[32:])
    assert torch.equal(routing.commitments, want)


@pytest.mark.parametrize("chunk_size", [256, 1024])
def test_route_tokens_commits_at_the_launch_leaf(chunk_size):
    """The routing roots follow the launch's A leaf: ``commit_routing`` /
    ``hash_offsets`` at that leaf, over the routed prefix."""
    from miner_base.commitment import commit_routing, hash_offsets
    from miner_base.protocol import hash_id_for_leaf
    from vllm_miner.moe import route_tokens

    ids = _router(300, 32, 256, seed=11)
    key = torch.randint(0, 256, (32,), dtype=torch.uint8, device="cuda")
    routing = route_tokens(ids, 32, key, chunk_size=chunk_size)
    hash_id = hash_id_for_leaf(chunk_size)
    key_bytes = bytes(key.cpu().tolist())
    routed = routing.tokens[: int(routing.m_indptr[-1])].tolist()
    hr = bytes(commit_routing(routed, key_bytes, hash_id).root)
    ho = hash_offsets(routing.m_indptr[1:].tolist(), key_bytes, hash_id)
    assert bytes(routing.commitments.cpu().tolist()) == hr + ho
