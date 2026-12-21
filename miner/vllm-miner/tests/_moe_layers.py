"""Shared MoE test fixtures: vLLM MoE configs, a host-only ``PearlFp8MoEMethod``, mined
gate/up + down layer states on GPU, and the opened weights' FP32 MoE reference.

vLLM and ``vllm_miner`` are imported lazily, as the test modules did, so importing this
module touches no CUDA context."""

from dataclasses import replace
from types import SimpleNamespace

import torch

MOE_PREFIX = "model.layers.3.mlp.experts"


def moe_parallel(
    *, use_ep: bool, dp_size: int = 1, all2all_backend: str = "allgather_reducescatter"
):
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

    return FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=dp_size,
        ep_size=2 if use_ep else 1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=use_ep,
        all2all_backend=all2all_backend,
        enable_eplb=False,
    )


def moe_config(**overrides):
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        MoEActivation,
        RoutingMethodType,
    )

    base = FusedMoEConfig(
        num_experts=64,
        experts_per_token=8,
        hidden_dim=2048,
        intermediate_size=1024,
        num_local_experts=64,
        num_logical_experts=64,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=moe_parallel(use_ep=False),
        in_dtype=torch.bfloat16,
    )
    return replace(base, **overrides)


def new_method(**overrides):
    """A ``PearlFp8MoEMethod`` with the fields its host-side paths read (its constructor
    needs a device and a loaded delegate)."""
    from vllm_miner.moe.method import PearlFp8MoEMethod

    method = object.__new__(PearlFp8MoEMethod)
    fields = {
        "prefix": MOE_PREFIX,
        "moe": moe_config(moe_parallel_config=moe_parallel(use_ep=True, dp_size=2)),
        "_state": None,
        "_w2_state": None,
        "_released": False,
        "_unmineable": None,
        "_local_ids": None,
        "_local_ids_source": None,
        "_lps_id_map": None,
        "_lps_id_maps": [],
        "_lps_row_words": None,
        "_fuses_swiglu": True,
        "block_quant": True,
        "weight_block_size": [128, 128],
        "weight_scale_refine": None,
        "moe_block_shape": [128, 128],
        "weight_scale_name": "weight_scale_inv",
        "quant_config": SimpleNamespace(activation_scheme="dynamic"),
    }
    fields.update(overrides)
    for name, value in fields.items():
        setattr(method, name, value)
    return method


def bare_method(monkeypatch, *, capability=(10, 0), mineable_shape=True, **overrides):
    """:func:`new_method` on a patched device capability."""
    from vllm_miner.moe import decode_pad as lps
    from vllm_miner.moe import method as fp8_moe

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: capability)
    monkeypatch.setattr(fp8_moe, "can_mine_layer", lambda *_args: mineable_shape)
    # The LPS warm-up's id-map registry (lps.set_id_map) keys real layer states.
    monkeypatch.setattr(lps, "set_id_map", lambda *_args: None)
    return new_method(**overrides)


def sm100() -> bool:
    if not torch.cuda.is_available():
        return False
    from pearl_gemm._utils._arch import Arch, arch_of

    return arch_of(torch.device("cuda")) is Arch.SM100


def make_moe_layer(
    prefix: str,
    *,
    seed: int,
    experts: int,
    hidden: int,
    inter: int,
    top_k: int = 8,
    scale: float = 1.5,
    swiglu: bool = False,
    global_experts: int | None = None,
):
    """A mined MoE layer's gate/up and down states on GPU from ``torch.manual_seed(seed)``
    weights times ``scale``: serving from B', registered, prepared for a job no tile wins and
    linked. ``swiglu`` commits the gate/up rows interleaved. Undo with :func:`drop_moe_layer`."""
    from _mining_jobs import mining_job
    from vllm_miner.b_side.prepare import prepare_layer
    from vllm_miner.layer_state import create_layer_state, register_state
    from vllm_miner.moe import decode_pad_down as w2_lps

    torch.manual_seed(seed)
    w13 = (torch.randn(experts * 2 * inter, hidden, dtype=torch.bfloat16) * scale).cuda()
    w2 = (torch.randn(experts * hidden, inter, dtype=torch.bfloat16) * scale).cuda()
    common = {"experts": experts, "top_k": top_k, "serve_from_published_weights": True}
    if global_experts is not None:
        common["global_experts"] = global_experts
    up = create_layer_state(prefix, w13, swiglu=swiglu, **common)
    down = create_layer_state(w2_lps.down_name(prefix), w2, **common)
    for state in (up, down):
        register_state(state)
        assert prepare_layer(state, mining_job()) is not None
    w2_lps.link(up, down)
    return up, down


def drop_moe_layer(up, down) -> None:
    from vllm_miner.layer_state import unregister_state

    for state in (up, down):
        unregister_state(state)


def open_moe_weights(up, down, *, swiglu: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The states' opened weights on the host, in checkpoint order: ``w13`` as
    ``(experts, 2 * inter, hidden)`` (gate rows, then up rows; ``swiglu`` undoes the committed
    interleave) and ``w2`` as ``(experts, hidden, inter)``."""
    from miner_base.prequant import PrequantMatrix

    experts = up.experts
    w13 = PrequantMatrix(up.weight_cpu, up.weight_scale_cpu).open().float()
    w2 = PrequantMatrix(down.weight_cpu, down.weight_scale_cpu).open().float()
    hidden, inter = w13.shape[1], w2.shape[1]
    w13 = w13.view(experts, 2 * inter, hidden)
    if swiglu:
        from pearl_gemm.grouped_mixed_gemm import interleave_gate_up

        order = interleave_gate_up(torch.arange(2 * inter).view(1, 2 * inter, 1)).view(-1)
        w13 = w13[:, order.argsort()]
    return w13, w2.view(experts, hidden, inter)


def moe_reference(w13, w2, x, local_ids, weights, *, quant=None) -> torch.Tensor:
    """The FP32 MoE of ``x``'s routes to local experts (``local_ids`` past the last expert, or
    negative, route nowhere) on ``x``'s device, from :func:`open_moe_weights`' weights. ``quant``
    passes every GEMM operand through it (a stock FP8 MoE's operand rounding)."""
    quant = quant or (lambda rows: rows)
    experts, hidden, inter = w2.shape
    out = torch.zeros(x.shape[0], hidden, device=x.device)
    x = quant(x.float())
    for expert in range(experts):
        token, slot = (local_ids == expert).nonzero(as_tuple=True)
        if token.numel() == 0:
            continue
        gate_up = x[token] @ quant(w13[expert].to(x.device)).T
        hidden_rows = quant(torch.nn.functional.silu(gate_up[:, :inter]) * gate_up[:, inter:])
        down = hidden_rows @ quant(w2[expert].to(x.device)).T
        out.index_add_(0, token, weights[token, slot, None] * down)
    return out
