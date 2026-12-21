"""Conservative post-profile GPU memory reservation for bounded mining work."""

import math

from ..layer_state import all_states, device_config_name
from ..mining import credit as graph_replay
from ..mining.lottery import expert_n, max_mineable_k
from ..settings import miner_settings

_MIB = 1024**2
_RESERVE_ALIGNMENT = 256 * _MIB
_FRAGMENTATION_FACTOR = 1.10


def _moe_launch_bytes(m: int, k: int, experts: int, top_k: int) -> int:
    from pearl_gemm import R, TensorHashConfig, tensor_hash_scratchpad_bytes

    cum_m = m * top_k
    chunk = TensorHashConfig().chunk_size

    def committed(values: int) -> int:
        payload = -(-4 * values // chunk) * chunk
        return payload + tensor_hash_scratchpad_bytes(payload, TensorHashConfig())

    return sum(
        (
            cum_m * k,  # gathered FP8 A prime
            2 * cum_m * 2 * R,  # gathered BF16 A peel
            2 * cum_m,  # gathered BF16 alpha A
            16 * cum_m,  # sorted expert ids and slots (int64)
            4 * cum_m,  # tokens (Rflat)
            4 * (experts + 1) + 4 * experts + 64,  # m_indptr, m_valid, HR || HO
            committed(cum_m) + committed(experts),
        )
    )


def _moe_rows_tail_bytes(m: int, n: int, k: int, experts: int, top_k: int) -> int:
    """The tail of a captured gathered-row launch (``fp8_moe._down_tail``)
    over its ``m * top_k`` routes: the activation (BF16, an unfused gate/up's; a fused launch
    emits smaller FP8 SwiGLU rows), the B2' down projection's quantized operands and output
    (``w2_lps.serve_down``). The combine writes the layer output in place."""
    from pearl_gemm import R

    slots = m * top_k
    inter = n // experts // 2
    return sum(
        (
            2 * slots * inter,  # activation output
            slots * inter + 2 * slots * 2 * R + 2 * slots,  # B2' A prime, A peel, alpha A
            2 * slots * k,  # down projection output
        )
    )


def launch_bytes(m: int, n: int, k: int, device, experts: int = 0, top_k: int = 0) -> int:
    from miner_base.protocol import local_device
    from pearl_gemm import R, pre_quant_output_shapes, tensor_hash_workspace_bytes

    from ..mining.pipeline import _configs

    lottery_n = expert_n(n, experts)
    _, commit, _, _ = _configs(
        device_config_name(device), m, lottery_n, k, device=local_device(device)
    )
    codes_shape, scales_shape = pre_quant_output_shapes(m, k)
    moe = _moe_launch_bytes(m, k, experts, top_k) if experts else 0
    output_rows = m * top_k if experts else m

    return moe + sum(
        (
            2 * m * k,  # BF16 A
            math.prod(codes_shape),  # int8 codes
            2 * math.prod(scales_shape),  # BF16 scales
            64,  # roots
            tensor_hash_workspace_bytes(m, k, commit),
            96,  # A keys
            4 * 2 * (m * k // 512),  # hash statistics
            4 * m,  # alpha/beta A
            m * R,  # FP8 E1
            m * k,  # FP8 A prime
            2 * m * 2 * R,  # BF16 A peel
            2 * output_rows * lottery_n,  # BF16 output
        )
    )


def _moe_graph_bytes(states) -> int:
    """Captured MoE launches' persistent buffers (``graph_replay.prime_moe_launches``):
    one ``MoeFreezeSlot`` per device, sized by the allocator's own capacity
    rule, plus one int64 tile counter per MoE layer."""
    from pearl_gemm import MoeFreezeSlot

    by_device: dict = {}
    for state in states:
        if state.experts:
            by_device.setdefault(state.weight.device, []).append(state)
    total = 0
    for device_states in by_device.values():
        capacity = graph_replay.moe_slot_capacity(device_states)
        if capacity is not None:
            total += MoeFreezeSlot.device_bytes(*capacity)
        total += 8 * len(device_states)
    return total


def _raw_peak_mining_bytes() -> int:
    states = [state for state in all_states() if state.mineable]
    # Mining runs only in captured CUDA graphs: eager serving reserves nothing.
    if miner_settings().no_mining or not graph_replay.enabled() or not states:
        return 0

    signal_k = max_mineable_k()
    signal_m = graph_replay.hit_signal_rows()
    signal_payload = signal_m * signal_k + 2 * signal_m * (signal_k // 8)
    signal_bytes = 4 + signal_payload
    owned_hit_bytes = signal_payload

    profiled = graph_replay.profiled_launches()
    # A profiled launch and its tail live in vLLM's graph pool. Keep the
    # conservative reserve for every layer/bucket the profile did not record.
    unprofiled = [
        (state, m)
        for state in states
        for m in graph_replay.layer_buckets(state)
        if not profiled or (state.layer_id, m) not in profiled
    ]
    max_launch = max(
        (
            launch_bytes(m, state.n, state.k, state.weight.device, state.experts, state.top_k)
            for state, m in unprofiled
        ),
        default=0,
    )
    moe_tail = max(
        (
            _moe_rows_tail_bytes(m, state.n, state.k, state.experts, state.top_k)
            for state, m in unprofiled
            if state.experts
        ),
        default=0,
    )
    # Every captured mining launch lives in the framework's graph pool and
    # replays one at a time.
    from ..b_side.cpu_service import staging_bytes
    from ..moe.decode_pad import lps_reserve_bytes

    return (
        # CPU B uploads each prepared B into one device staging off the serving stream.
        staging_bytes(states)
        + signal_bytes
        + owned_hit_bytes
        + max_launch
        + moe_tail
        + lps_reserve_bytes(states)
        + _moe_graph_bytes(states)
    )


def estimate_peak_mining_bytes() -> int:
    """Bytes vLLM must keep off the KV cache for hit signal + overlapping launch workspaces."""
    raw = _raw_peak_mining_bytes()
    if raw == 0:
        return 0
    with_margin = math.ceil(raw * _FRAGMENTATION_FACTOR) + _RESERVE_ALIGNMENT
    return math.ceil(with_margin / _RESERVE_ALIGNMENT) * _RESERVE_ALIGNMENT
