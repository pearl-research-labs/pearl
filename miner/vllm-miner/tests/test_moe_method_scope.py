"""``PearlMoEMethod`` scope: which ``FusedMoEConfig`` deployments mine and
which keep the engine's own MoE method (host-only, no CUDA context)."""

from dataclasses import replace

import pytest
import torch
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    MoEActivation,
    RoutingMethodType,
)


def _parallel(
    *, use_ep: bool, dp_size: int = 1, all2all_backend: str = "allgather_reducescatter"
) -> FusedMoEParallelConfig:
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


def _moe_config(**overrides) -> FusedMoEConfig:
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
        moe_parallel_config=_parallel(use_ep=False),
        in_dtype=torch.bfloat16,
    )
    return replace(base, **overrides)


def test_bf16_silu_tp_only_layer_is_admitted():
    from vllm_miner.vllm_pearl_config import moe_config_unsupported_reason

    assert moe_config_unsupported_reason(_moe_config()) is None


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"moe_parallel_config": _parallel(use_ep=True)}, "expert parallelism"),
        ({"has_bias": True}, "expert biases"),
        ({"is_lora_enabled": True}, "LoRA experts"),
        ({"swiglu_limit": 7.0}, "swiglu gate parameters"),
        ({"swiglu_alpha": 1.702}, "swiglu gate parameters"),
        ({"activation": MoEActivation.SILU_NO_MUL}, "activation silu_no_mul"),
    ],
    ids=["ep", "bias", "lora", "swiglu-limit", "swiglu-alpha", "non-act-and-mul"],
)
def test_out_of_scope_deployments_are_declined_by_the_reason_predicate(overrides, reason):
    """The reason is decided from the config alone (dispatch is covered below)."""
    from vllm_miner.vllm_pearl_config import moe_config_unsupported_reason

    assert moe_config_unsupported_reason(_moe_config(**overrides)) == reason


class _FakeRoutedExperts:
    """Stands in for ``RoutedExperts`` at the dispatch boundary: the config
    decides, so only ``moe_config`` (and the router-weight flag) are read."""

    def __init__(self, moe_config: FusedMoEConfig) -> None:
        self.moe_config = moe_config
        self.apply_router_weight_on_input = False


def _dispatch(monkeypatch, moe_config: FusedMoEConfig, prefix: str = "model.layers.0.mlp.experts"):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm_miner import vllm_pearl_config as vpc

    monkeypatch.setattr(vpc, "RoutedExperts", _FakeRoutedExperts)
    layer = _FakeRoutedExperts(moe_config)
    # ``PearlMoEMethod`` is a vLLM ``CustomOp``: constructing it needs the
    # engine config context, as it would inside ``get_quant_method``.
    with set_current_vllm_config(VllmConfig()):
        return vpc.PearlConfig().get_quant_method(layer, prefix)


def test_ep_deployment_keeps_the_engine_method_and_backend_at_dispatch(monkeypatch):
    """An EP layer on a FlashInfer backend is declined at dispatch:
    ``get_quant_method`` returns None (vLLM keeps its own unquantized method),
    no ``PearlMoEMethod`` is constructed and the backend is untouched."""
    from vllm_miner import vllm_pearl_config as vpc

    constructed = []
    real_method = vpc.PearlMoEMethod

    class RecordingMethod(real_method):
        def __init__(self, moe, prefix):
            constructed.append(prefix)
            super().__init__(moe, prefix)

    monkeypatch.setattr(vpc, "PearlMoEMethod", RecordingMethod)
    moe = _moe_config(moe_parallel_config=_parallel(use_ep=True))
    moe.moe_backend = "flashinfer_cutlass"

    assert _dispatch(monkeypatch, moe) is None
    assert constructed == []
    assert moe.moe_backend == "flashinfer_cutlass"


def test_router_weights_on_the_input_keep_the_engine_method(monkeypatch):
    moe = _moe_config()

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm_miner import vllm_pearl_config as vpc

    monkeypatch.setattr(vpc, "RoutedExperts", _FakeRoutedExperts)
    layer = _FakeRoutedExperts(moe)
    layer.apply_router_weight_on_input = True
    with set_current_vllm_config(VllmConfig()):
        assert vpc.PearlConfig().get_quant_method(layer, "model.layers.0.mlp.experts") is None


def test_ignored_mineable_experts_stay_on_triton_pearl_method(monkeypatch):
    """An ignored but mineable expert layer still takes PearlMoEMethod so
    every expert layer of the model runs on the Triton backend."""
    from vllm_miner import vllm_pearl_config as vpc
    from vllm_miner.settings import RuntimeSettings

    settings = RuntimeSettings(ignored_layers=("model.layers.1.mlp.experts",))
    monkeypatch.setattr(vpc, "runtime_settings", lambda: settings)
    moe = _moe_config()
    moe.moe_backend = "flashinfer_cutlass"
    method = _dispatch(monkeypatch, moe, prefix="model.layers.1.mlp.experts")
    assert isinstance(method, vpc.PearlMoEMethod)
    assert moe.moe_backend == "triton"


def test_admitted_deployment_gets_pearl_method_with_triton_backend(monkeypatch):
    """Control for the dispatch test: the admitted BF16 TP-only layer is
    served by ``PearlMoEMethod``, which forces the Triton backend."""
    from vllm_miner import vllm_pearl_config as vpc

    moe = _moe_config()
    moe.moe_backend = "flashinfer_cutlass"

    method = _dispatch(monkeypatch, moe)
    assert isinstance(method, vpc.PearlMoEMethod)
    assert moe.moe_backend == "triton"


def _fp8_source_method():
    """A bare checkpoint ``Fp8MoEMethod``: dispatch only checks its type."""
    from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod

    return object.__new__(Fp8MoEMethod)


def _fp8_dispatch(
    monkeypatch, moe_config, source_method, prefix="model.layers.0.mlp.experts", *, graphs=True
):
    """``PearlConfig`` over a block-FP8 checkpoint, with ``PearlFp8MoEMethod`` recorded instead
    of constructed (its constructor needs the device)."""
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm_miner import fp8_moe, graph_replay
    from vllm_miner import vllm_pearl_config as vpc

    monkeypatch.setattr(graph_replay, "detect_graph_capture", lambda: None)
    monkeypatch.setattr(graph_replay, "_captures_graphs", graphs)

    class RecordingFp8Method:
        def __init__(self, quant_config, layer, prefix):
            self.prefix = prefix

    monkeypatch.setattr(vpc, "RoutedExperts", _FakeRoutedExperts)
    monkeypatch.setattr(fp8_moe, "PearlFp8MoEMethod", RecordingFp8Method)
    source = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    layer = _FakeRoutedExperts(moe_config)
    method = vpc.PearlConfig(source_config=source)._non_linear_method(layer, prefix, source_method)
    return method, RecordingFp8Method


@pytest.mark.parametrize(
    "parallel",
    [_parallel(use_ep=False), _parallel(use_ep=True), _parallel(use_ep=True, dp_size=2)],
    ids=["tp", "tp-ep", "dp-ep-allgather"],
)
def test_admitted_block_fp8_experts_get_the_fp8_mining_method(monkeypatch, parallel):
    """When mining in CUDA graphs, block-FP8 experts are encoded under expert parallelism too
    (gathered, rank-local stacks)."""
    method, mining_cls = _fp8_dispatch(
        monkeypatch, _moe_config(moe_parallel_config=parallel), _fp8_source_method()
    )
    assert isinstance(method, mining_cls)


@pytest.mark.parametrize(
    ("parallel", "reason"),
    [
        (_parallel(use_ep=False, dp_size=2), "data parallelism without expert parallelism"),
        (_parallel(use_ep=True, dp_size=2, all2all_backend="naive"), "all2all backend 'naive'"),
    ],
    ids=["dp-no-ep", "dp-ep-naive"],
)
def test_out_of_scope_fp8_parallelism_keeps_the_checkpoint_method(monkeypatch, parallel, reason):
    from vllm_miner.fp8_moe import _parallel_unsupported_reason

    assert _parallel_unsupported_reason(parallel).startswith(reason)
    source = _fp8_source_method()
    method, _ = _fp8_dispatch(monkeypatch, _moe_config(moe_parallel_config=parallel), source)
    assert method is source


def test_bf16_experts_still_decline_expert_parallelism():
    """Lifting the EP refusal is block-FP8 only: the BF16 method keeps it."""
    from vllm_miner.vllm_pearl_config import (
        moe_config_unsupported_reason,
        moe_kernel_unsupported_reason,
    )

    moe = _moe_config(moe_parallel_config=_parallel(use_ep=True))
    assert moe_config_unsupported_reason(moe) == "expert parallelism"
    assert moe_kernel_unsupported_reason(moe) is None


def test_ignored_block_fp8_experts_keep_the_checkpoint_method(monkeypatch):
    """Ignored block-FP8 experts stay on the delegate: no backend re-selection, BF16 dequant
    or FP10 encode."""
    from vllm_miner import vllm_pearl_config as vpc
    from vllm_miner.settings import RuntimeSettings

    settings = RuntimeSettings(ignored_layers=("model.layers.1.mlp.experts",))
    monkeypatch.setattr(vpc, "runtime_settings", lambda: settings)
    source = _fp8_source_method()
    method, _ = _fp8_dispatch(monkeypatch, _moe_config(), source, "model.layers.1.mlp.experts")
    assert method is source


def test_zero_expert_block_fp8_models_keep_the_checkpoint_method(monkeypatch):
    """LongCat-Flash's zero-expert picks reach the routed experts as expert 0 at weight 0,
    so real rows repeat an expert: such layers must not mine."""
    from vllm_miner import fp8_moe

    monkeypatch.setattr(fp8_moe, "_has_zero_experts", lambda: True)
    source = _fp8_source_method()
    method, _ = _fp8_dispatch(monkeypatch, _moe_config(), source)
    assert method is source


def test_eager_serving_keeps_the_block_fp8_checkpoint_method(monkeypatch):
    """Block-FP8 experts serve from B' only when mining in CUDA graphs: an eager worker keeps
    the delegate."""
    source = _fp8_source_method()
    method, _ = _fp8_dispatch(monkeypatch, _moe_config(), source)
    assert method is not source
    method, _ = _fp8_dispatch(monkeypatch, _moe_config(), source, graphs=False)
    assert method is source
