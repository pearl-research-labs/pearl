"""Regression tests: negative router ids in ``count_routing``, the combine's output device
check, and device keys of an index-less ``cuda`` device (CUDA)."""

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


@pytest.mark.parametrize("m", [1, 37, 512, 3000])
@pytest.mark.parametrize("experts", [4, 32, 64])
def test_negative_ids_are_dropped_routes(m, experts):
    """A -1 router id (a padding row's dropped route) groups with the dropped
    ids, last and in slot order, instead of indexing before its block's base."""
    from vllm_miner._route_table import count_routing

    g = torch.Generator(device="cuda").manual_seed(m * 131 + experts)
    ids = torch.randint(0, experts + 1, (m, 8), device="cuda", generator=g, dtype=torch.int32)
    ids[torch.rand(m, 8, device="cuda", generator=g) < 0.3] = -1
    ids[: max(1, m // 4)] = -1
    got = count_routing(ids, experts)
    want = _sorted_table(torch.where(ids < 0, experts, ids), experts)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    positions = got[4]
    assert int(positions.min()) >= 0 and int(positions.max()) < m * 8


@pytest.mark.parametrize("experts", [0, -1, 65])
def test_count_routing_rejects_expert_counts_out_of_range(experts):
    from vllm_miner._route_table import count_routing

    with pytest.raises(ValueError, match="experts"):
        count_routing(torch.zeros(4, 8, dtype=torch.int32, device="cuda"), experts)


def test_combine_rejects_out_on_another_device():
    from vllm_miner._moe_rows import combine_committed_rows

    rows = torch.zeros(16, 64, dtype=torch.bfloat16, device="cuda")
    position = torch.zeros(2, 8, dtype=torch.int32, device="cuda")
    weights = torch.zeros(2, 8, dtype=torch.float32, device="cuda")
    limit = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.empty(2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cuda"):
        combine_committed_rows(rows, position, weights, limit, 8, out=out)


def test_indexless_cuda_device_keys_the_current_device():
    """``torch.device("cuda")`` and ``cuda:<current>`` share one per-device entry."""
    from vllm_miner import dispatch_pack, lps

    index = torch.cuda.current_device()
    try:
        assert lps.const_blocks(torch.device("cuda"), 4) is lps.const_blocks(
            torch.device("cuda", index), 4
        )
        dispatch_pack.allocate_staging(torch.device("cuda"), 64, 8, 1)
        assert dispatch_pack.staged_rows(torch.device("cuda", index), 1, 1, 32) is not None
    finally:
        lps._CONST_BLOCKS.clear()
        lps._ROUTE_OVERFLOW.clear()
        dispatch_pack.reset()
