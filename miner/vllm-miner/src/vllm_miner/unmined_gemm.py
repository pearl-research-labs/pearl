"""Unmined forwards from the published B': ``mixed_gemm`` / ``grouped_mixed_gemm`` with an
A peel that cancels B's noise, so the output is ``x @ W^T`` in the FP8 error class with no
weight copy. ``record_hits=False`` with zero keys: nothing is latched or published.
"""

from typing import TYPE_CHECKING

import torch

from .act_quant import quantize_per_token_into
from .graph_config import GRAPH_REPLAY
from .pipeline import (
    _configs,
    fallback_ready,
    hit_signal_for,
    lottery_tile,
    pick_bucket,
    serve_tile_rows,
)
from .state import LayerState, device_config_name

if TYPE_CHECKING:
    from .moe import MoeRouting


def unmined_dense_forward(
    state: LayerState, x2d: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """``x2d @ W^T (+ bias)`` from the layer's published B' (bf16 out)."""
    largest = max(GRAPH_REPLAY.buckets)
    m = x2d.shape[0]
    if m <= largest:
        return _launch(state, x2d, bias)
    # Wider than every bucket: full largest-bucket slices write straight into
    # the output; only the tail goes through its own padded buffer.
    assert state.buffers is not None
    out = torch.empty(m, state.n, dtype=torch.bfloat16, device=x2d.device)
    for start in range(0, m, largest):
        rows = out[start : start + largest]
        if rows.shape[0] == largest:
            _launch(state, x2d[start : start + largest], bias, out=rows)
        else:
            rows.copy_(_launch(state, x2d[start:], bias))
    return out


def _launch(
    state: LayerState,
    x2d: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """One bucket-padded launch into ``out`` ((bucket, n) bf16, allocated when
    None); returns its first ``m`` rows."""
    from pearl_gemm import mixed_gemm
    from pearl_gemm.activation_peel import activation_peel

    buffers, workspace = state.buffers, state.unmined_workspace
    assert buffers is not None and workspace is not None
    m, k = x2d.shape
    device = x2d.device
    # mixed_gemm compiles one kernel per row count, so a launch pads to the
    # bucket warmup compiled; compiling inside a capture is not possible.
    bucket = pick_bucket(m)
    assert bucket is not None
    if torch.cuda.is_current_stream_capturing() and not fallback_ready(bucket, state):
        raise RuntimeError(
            f"B' fallback for {state.layer_name}: bucket {bucket} was not compiled before capture"
        )
    gemm_config = _configs(
        device_config_name(device), bucket, state.n, k, device=state.committed_device
    )[3]

    a_prime = torch.empty(bucket, k, dtype=torch.float8_e4m3fn, device=device)
    x_scale = quantize_per_token_into(x2d.contiguous(), a_prime)
    a_peel = torch.empty(bucket, 2 * buffers.f2.shape[0], dtype=torch.bfloat16, device=device)
    alpha_a = torch.empty(bucket, dtype=torch.bfloat16, device=device)
    activation_peel(a_prime, buffers.f2, x_scale, a_peel, alpha_a, workspace.counters, m)
    # The committed planes are read only by a hit snapshot, which
    # record_hits=False never takes: alias them onto A' (same byte sizes).
    a_codes = a_prime.view(torch.int8)
    a_scales = a_prime.view(torch.uint8).view(-1)[: bucket * k // 4].view(torch.bfloat16)
    if out is None:
        out = torch.empty(bucket, state.n, dtype=torch.bfloat16, device=device)
    mixed_gemm(
        a_prime,
        buffers.b_prime,
        a_peel,
        buffers.b_peel,
        alpha_a,
        buffers.inv_alpha_b,
        workspace.zeros,
        workspace.zeros,
        out,
        hit_signal_for(device),
        a_codes,
        a_scales.view(bucket, k // 8),
        workspace.zeros,
        config=gemm_config,
        layer_id=state.layer_id,
        record_hits=False,
    )
    result = out[:m]
    if bias is not None:
        result.add_(bias)
    return result


def peel_unmined(
    state: LayerState, a_prime: torch.Tensor, x_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(a_peel, alpha_a)`` of per-token FP8 rows (``x_scale`` their scale) under this
    layer's noise factor F2, in one ``activation_peel`` launch. Every EP rank's F2 differs, so the
    serving rank peels the gathered rows itself."""
    from pearl_gemm.activation_peel import activation_peel

    buffers, workspace = state.buffers, state.unmined_workspace
    assert buffers is not None and workspace is not None
    m = a_prime.shape[0]
    a_peel = torch.empty(m, 2 * buffers.f2.shape[0], dtype=torch.bfloat16, device=a_prime.device)
    alpha_a = torch.empty(m, dtype=torch.bfloat16, device=a_prime.device)
    if m:
        activation_peel(a_prime, buffers.f2, x_scale, a_peel, alpha_a, workspace.counters, m)
    return a_peel, alpha_a


def unmined_grouped_config(state: LayerState, bucket: int, global_experts: int | None, arch):
    """The grouped GEMM config of an unmined MoE serve at ``bucket``: this rank's share of
    ``global_experts``' router slots sizes the tile (:func:`.pipeline.serve_tile_rows`)."""
    from pearl_gemm import GroupedMixedGemmConfig

    tile = lottery_tile(state)
    return GroupedMixedGemmConfig.auto(
        serve_tile_rows(bucket * state.top_k, state.experts, global_experts),
        state.experts,
        arch=arch,
        ltile_rows=tile.rows,
        ltile_cols=tile.cols,
    )


def unmined_grouped_gemm(
    state: LayerState,
    a_prime: torch.Tensor,
    a_peel: torch.Tensor,
    alpha_a: torch.Tensor,
    routing: "MoeRouting",
    out: torch.Tensor,
    config,
    arch,
    **kwargs,
) -> None:
    """``grouped_mixed_gemm`` of an unmined MoE serve from the published stacked B' into
    ``out`` (``(slots, n)`` bf16): zero key, threshold and seed bytes, so it records no hit.
    ``kwargs`` pass through to the launch."""
    from pearl_gemm import grouped_mixed_gemm
    from pearl_gemm.grouped_mixed_gemm import supports_unmined_output

    buffers, workspace = state.buffers, state.unmined_workspace
    assert buffers is not None and workspace is not None
    experts, n_e, k = state.experts, state.lottery_n, state.k
    zeros = workspace.zeros
    grouped_mixed_gemm(
        a_prime,
        buffers.b_prime.view(experts, n_e, k),
        a_peel,
        buffers.b_peel.view(experts, n_e, -1),
        alpha_a,
        buffers.inv_alpha_b.view(experts, n_e),
        zeros,
        zeros,
        out,
        routing.m_indptr,
        hit_signal_for(out.device),
        None,
        None,
        zeros,
        routing.m_valid,
        config=config,
        layer_id=state.layer_id,
        record_hits=False,
        lottery=not supports_unmined_output(config, out.shape[0], experts, arch),
        **kwargs,
    )


def unmined_moe_forward_quantized(
    state: LayerState,
    a_prime: torch.Tensor,
    a_peel: torch.Tensor,
    alpha_a: torch.Tensor,
    routing: "MoeRouting",
    bucket: int,
) -> torch.Tensor:
    """The MoE gate/up ``x_e @ w13_e^T`` of peeled per-token FP8 rows from the published
    stacked B', ``(slots, n_e)`` bf16 in ``routing``'s expert order (``(slots, n_e / 2)``
    SwiGLU for a fused-SwiGLU layer); rows past ``routing.m_indptr[-1]`` (dropped routes) stay
    unwritten. ``routing`` is uncommitted: nothing here is mined. ``bucket`` sizes the tile."""
    from pearl_gemm._utils._arch import arch_of
    from pearl_gemm.grouped_mixed_gemm import launch_cluster_n, supports_a_rows, unpaired_config

    from ._moe_rows import gather_committed_rows

    experts = state.experts
    device, slots = a_prime.device, routing.cum_m
    arch = arch_of(device)
    config = unmined_grouped_config(state, bucket, state.global_experts, arch)
    if config.mma_sm == 1 and launch_cluster_n(config, slots, experts) > 1:
        # The N pair's A multicast has no gather form: unpaired, the 1-SM tile reads A by
        # index instead of the gathered copy (the same bytes).
        config = unpaired_config(config)
    n = state.lottery_n // 2 if state.swiglu else state.lottery_n
    out = torch.empty(slots, n, dtype=torch.bfloat16, device=device)
    # Views into a packed dispatch buffer may start off the 16-byte boundary the A-side
    # loads need.
    a_prime, a_peel, alpha_a = (
        t.clone() if t.data_ptr() % 16 else t for t in (a_prime, a_peel, alpha_a)
    )
    index = None
    if supports_a_rows(config, slots, experts, arch):
        index = routing.tokens
    else:
        a_prime, a_peel, alpha_a = gather_committed_rows(
            routing.tokens, routing.m_indptr[-1:], a_prime, a_peel, alpha_a
        )
    unmined_grouped_gemm(
        state,
        a_prime,
        a_peel,
        alpha_a,
        routing,
        out,
        config,
        arch,
        swiglu=state.swiglu,
        a_rows=index,
    )
    return out
