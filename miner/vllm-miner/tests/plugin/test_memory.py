from types import SimpleNamespace

import pytest
from pearl_gemm import R
from vllm_miner.plugin import memory


def test_peak_reservation_is_zero_without_cuda_graphs(monkeypatch):
    """Mining runs only in captured CUDA graphs: a worker that captures none
    (``--enforce-eager``) serves unmined and keeps nothing off the KV cache."""
    from vllm_miner.mining import credit as graph_replay

    state = SimpleNamespace(
        mineable=True,
        has_host_planes=False,
        n=16,
        k=8,
        experts=0,
        top_k=0,
        weight=SimpleNamespace(device="cuda:0"),
    )
    monkeypatch.setattr(graph_replay, "_captures_graphs", False)
    monkeypatch.setattr(memory, "all_states", lambda: [state])
    monkeypatch.setattr(memory, "miner_settings", lambda: SimpleNamespace(no_mining=False))
    monkeypatch.setattr(
        memory, "launch_bytes", lambda *_args: pytest.fail("eager serving sized a launch")
    )

    assert memory.estimate_peak_mining_bytes() == 0


def test_moe_launch_bytes_cover_the_gathered_operands():
    """An MoE launch gathers the noised A operands over ``m * top_k`` rows on
    top of the dense planes: the reservation grows by at least those copies,
    but not by the committed planes, which MoE hits do not snapshot."""
    m, k, experts, top_k = 64, 2048, 8, 2
    extra = memory._moe_launch_bytes(m, k, experts, top_k)
    cum_m = m * top_k
    gathered = cum_m * k + 2 * cum_m * 2 * R + 2 * cum_m  # A', A peel, alpha A
    assert extra >= gathered + 4 * cum_m  # + at least the routing table
    assert extra < gathered + cum_m * k  # no int8 codes copy


def test_peak_reservation_is_zero_when_mining_is_disabled(monkeypatch):
    monkeypatch.setattr(memory, "miner_settings", lambda: SimpleNamespace(no_mining=True))
    monkeypatch.setattr(
        memory,
        "all_states",
        lambda: [SimpleNamespace(mineable=True, has_host_planes=False)],
    )

    assert memory.estimate_peak_mining_bytes() == 0


def test_graph_replay_reserves_one_launch_at_the_dense_capture_cap(monkeypatch):
    """When mining in CUDA graphs the mined launches live in the graph pool and replay
    one at a time: one launch at the largest captured dense bucket, and a hit
    signal sized for that bucket."""
    from vllm_miner.mining import credit as graph_replay

    state = SimpleNamespace(
        mineable=True,
        has_host_planes=False,
        n=16,
        k=8,
        experts=0,
        top_k=0,
        weight=SimpleNamespace(device="cuda:0"),
    )
    launches = []
    monkeypatch.setattr(graph_replay, "enabled", lambda: True)
    monkeypatch.setattr(memory, "all_states", lambda: [state])
    monkeypatch.setattr(memory, "miner_settings", lambda: SimpleNamespace(no_mining=False))
    monkeypatch.setattr(memory, "max_mineable_k", lambda: 8)
    monkeypatch.setattr(memory, "launch_bytes", lambda m, *_args: launches.append(m) or m)
    monkeypatch.setattr(memory, "_FRAGMENTATION_FACTOR", 1.0)
    monkeypatch.setattr(memory, "_RESERVE_ALIGNMENT", 1)

    signal_payload = 4096 * 8 + 2 * 4096 * 1
    assert memory.estimate_peak_mining_bytes() == 4 + 2 * signal_payload + 4096 + 1
    assert launches == [2048, 3072, 4096]

    # A layer CPU B serves (host planes kept) adds the device staging of one result slot.
    from vllm_miner.b_side.cpu_service import slot_bytes

    without = memory.estimate_peak_mining_bytes()
    state.has_host_planes = True
    assert memory.estimate_peak_mining_bytes() == without + slot_bytes(state.n, state.k)


def _lps_state(name, n, k, layer_id):
    import torch

    return SimpleNamespace(
        mineable=True,
        has_host_planes=False,
        layer_name=name,
        layer_id=layer_id,
        n=n,
        k=k,
        experts=32,
        top_k=8,
        lottery_n=n // 32,
        weight=SimpleNamespace(device=torch.device("cuda", 0)),
    )


def test_lps_reserve_shares_a_workspace_per_shape_and_adds_the_down_launch(monkeypatch):
    """Captured decode LPS launches reserve one workspace per device and layer
    shape (layers of one shape share it) plus the largest launch of each kind;
    a linked w2 state adds its own workspace over every gate/up launch row and
    its down launch. Layers that record no LPS launch reserve nothing."""
    import torch
    from pearl_gemm import default_noisy_quant_config
    from vllm_miner.mining import credit as graph_replay
    from vllm_miner.moe import decode_pad as lps
    from vllm_miner.moe import decode_pad_down as w2_lps
    from vllm_miner.moe import pad_block as zero_pad

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (10, 0))
    monkeypatch.setattr(memory, "launch_bytes", lambda *_args: 0)
    monkeypatch.setattr(
        zero_pad, "_noisy_quant_config", lambda *_args: default_noisy_quant_config()
    )
    monkeypatch.setattr(lps, "supported", lambda state: bool(state.experts) and state.top_k == 8)
    monkeypatch.setattr(graph_replay, "enabled", lambda: True)
    monkeypatch.setattr(w2_lps, "_DOWNS", {})
    up = _lps_state("model.layers.3.mlp.experts", 32 * 4096, 6144, 1)
    other = _lps_state("model.layers.4.mlp.experts", 32 * 4096, 6144, 2)
    down = _lps_state("model.layers.3.mlp.experts.w2", 32 * 6144, 2048, 3)
    w2_lps.link(up, down)
    w2_lps.link(other, _lps_state("model.layers.4.mlp.experts.w2", 32 * 6144, 2048, 4))
    one = lps.lps_reserve_bytes([up])
    t = lps.PAD_ROWS
    up_bytes = zero_pad.ZeroPadWorkspace.nbytes(
        max(lps.DECODE_BUCKETS), t, up.k, up.experts, up.weight.device, (up.k + 128) // 4
    )
    assert one > up_bytes
    assert lps.lps_reserve_bytes([up, other]) == one
    capacity = max(lps.DECODE_BUCKETS) * 8 + 32 * lps.PAD_ROWS
    with_down = lps.lps_reserve_bytes([up, down])
    down_bytes = zero_pad.ZeroPadWorkspace.nbytes(
        capacity, t, down.k, down.experts, down.weight.device, (down.k + 128) // 4
    )
    assert with_down - one >= down_bytes
    top2 = SimpleNamespace(**{**vars(up), "top_k": 2})
    assert lps.lps_reserve_bytes([top2]) == 0
    # A top-8 gate/up layer with no linked down state.
    unlinked = _lps_state("model.layers.5.mlp.experts", 32 * 4096, 6144, 5)
    assert lps.lps_reserve_bytes([unlinked]) == 0
    assert lps.lps_reserve_bytes([up, unlinked]) == one
    monkeypatch.setattr(graph_replay, "enabled", lambda: False)
    assert lps.lps_reserve_bytes([up, down]) == 0


def _graph_state(name: str, experts: int, layer_id: int):
    return SimpleNamespace(
        layer_id=layer_id,
        layer_name=name,
        mineable=True,
        has_host_planes=False,
        experts=experts,
        top_k=8 if experts else 0,
        n=32 * 4096 if experts else 6144,
        k=6144 if experts else 16384,
        weight=SimpleNamespace(device="cuda:0"),
    )


def test_graph_reserve_charges_only_mining_buckets_missing_from_profile(monkeypatch):
    """When mining in CUDA graphs the reserve charges the LPS reserve and, per
    kind, the launch and tail at the largest bucket the profile run did not
    observe: a partially sampled profile cannot remove unobserved memory."""
    from vllm_miner.mining import credit as graph_replay
    from vllm_miner.moe import decode_pad as lps
    from vllm_miner.moe import decode_pad_down as w2_lps

    moe = _graph_state("model.layers.3.mlp.experts", 32, layer_id=2)
    dense = _graph_state("model.layers.3.self_attn.o_proj", 0, layer_id=1)
    graph_replay.reset()
    monkeypatch.setattr(graph_replay, "_captures_graphs", True)
    monkeypatch.setattr(graph_replay, "miner_settings", lambda: SimpleNamespace(no_mining=False))
    monkeypatch.setattr(w2_lps, "linked_down", lambda up: object() if up is moe else None)
    monkeypatch.setattr(memory, "all_states", lambda: [moe, dense])
    monkeypatch.setattr(memory, "miner_settings", lambda: SimpleNamespace(no_mining=False))
    monkeypatch.setattr(memory, "max_mineable_k", lambda: 8)
    monkeypatch.setattr(memory, "launch_bytes", lambda m, *_args: m)
    monkeypatch.setattr(memory, "_moe_rows_tail_bytes", lambda m, *_args: 10 * m)
    monkeypatch.setattr(memory, "_FRAGMENTATION_FACTOR", 1.0)
    monkeypatch.setattr(memory, "_RESERVE_ALIGNMENT", 1)
    monkeypatch.setattr(lps, "lps_reserve_bytes", lambda _states: 5)
    if hasattr(memory, "_moe_graph_bytes"):
        monkeypatch.setattr(memory, "_moe_graph_bytes", lambda _states: 0)
    signal = 4096 * 8 + 2 * 4096 * (8 // 8)
    fixed = (4 + signal) + signal + 1 + 5
    assert memory.estimate_peak_mining_bytes() == fixed + 32768 + 10 * 32768
    monkeypatch.setattr(graph_replay, "_profiled_launches", frozenset({(moe.layer_id, 32768)}))
    assert memory.estimate_peak_mining_bytes() == fixed + 16384 + 10 * 16384
    all_covered = frozenset(
        (state.layer_id, bucket)
        for state in (moe, dense)
        for bucket in graph_replay.layer_buckets(state)
    )
    monkeypatch.setattr(graph_replay, "_profiled_launches", all_covered)
    assert memory.estimate_peak_mining_bytes() == fixed
    graph_replay.reset()
