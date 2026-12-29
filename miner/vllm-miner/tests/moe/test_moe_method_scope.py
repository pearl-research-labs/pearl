"""MoE dispatch scope: which ``FusedMoEConfig`` deployments take ``PearlFp8MoEMethod`` and
which keep the engine's or checkpoint's own MoE method; and ``PearlFp8MoEMethod``'s scope,
local ids and the group's release vote (host-only, no CUDA context)."""

from types import SimpleNamespace

import pytest
import torch
from _moe_layers import MOE_PREFIX, bare_method
from _moe_layers import moe_config as _moe_config
from _moe_layers import moe_parallel as _parallel
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    MoEActivation,
)

pytestmark = pytest.mark.no_runtime


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"has_bias": True}, "expert biases"),
        ({"is_lora_enabled": True}, "LoRA experts"),
        ({"swiglu_limit": 7.0}, "swiglu gate parameters"),
        ({"swiglu_alpha": 1.702}, "swiglu gate parameters"),
        ({"activation": MoEActivation.SILU_NO_MUL}, "activation silu_no_mul"),
    ],
    ids=["bias", "lora", "swiglu-limit", "swiglu-alpha", "non-act-and-mul"],
)
def test_out_of_scope_expert_kernels_are_declined_by_the_reason_predicate(overrides, reason):
    """The reason is decided from the config alone; expert parallelism is the caller's."""
    from vllm_miner.plugin.quant_method import moe_kernel_unsupported_reason

    assert moe_kernel_unsupported_reason(_moe_config()) is None
    assert moe_kernel_unsupported_reason(_moe_config(**overrides)) == reason
    ep = _moe_config(moe_parallel_config=_parallel(use_ep=True))
    assert moe_kernel_unsupported_reason(ep) is None


class _FakeRoutedExperts:
    """Stands in for ``RoutedExperts`` at the dispatch boundary: the config
    decides, so only ``moe_config`` (and the router-weight flag) are read."""

    def __init__(self, moe_config: FusedMoEConfig) -> None:
        self.moe_config = moe_config
        self.apply_router_weight_on_input = False


@pytest.mark.parametrize(
    "parallel", [_parallel(use_ep=False), _parallel(use_ep=True)], ids=["tp", "ep"]
)
@pytest.mark.parametrize("ignored", [False, True], ids=["mined", "ignored"])
def test_unquantized_experts_keep_the_engine_method_and_backend(monkeypatch, parallel, ignored):
    """BF16 routed experts are not Pearl's: ``get_quant_method`` returns None (vLLM installs
    its own unquantized method) and the configured backend is untouched."""
    from vllm_miner.plugin import quant_method
    from vllm_miner.settings import RuntimeSettings

    prefix = "model.layers.1.mlp.experts"
    settings = RuntimeSettings(ignored_layers=(prefix,) if ignored else ())
    monkeypatch.setattr(quant_method, "runtime_settings", lambda: settings)
    monkeypatch.setattr(quant_method, "RoutedExperts", _FakeRoutedExperts)
    moe = _moe_config(moe_parallel_config=parallel)
    moe.moe_backend = "flashinfer_cutlass"
    assert quant_method.PearlConfig().get_quant_method(_FakeRoutedExperts(moe), prefix) is None
    assert moe.moe_backend == "flashinfer_cutlass"


def _fp8_source_method():
    """A bare checkpoint ``Fp8MoEMethod``: dispatch only checks its type."""
    from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod

    return object.__new__(Fp8MoEMethod)


def _fp8_dispatch(
    monkeypatch, moe_config, source_method, prefix="model.layers.0.mlp.experts", *, capturing=True
):
    """``PearlConfig`` over a block-FP8 checkpoint, with ``PearlFp8MoEMethod`` recorded instead
    of constructed (its constructor needs the device)."""
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm_miner.mining import graphs
    from vllm_miner.moe import fp8_method
    from vllm_miner.plugin import quant_method

    monkeypatch.setattr(graphs, "detect_graph_capture", lambda: None)
    monkeypatch.setattr(graphs, "_captures_graphs", capturing)

    class RecordingFp8Method:
        def __init__(self, quant_config, layer, prefix):
            self.prefix = prefix

    monkeypatch.setattr(quant_method, "RoutedExperts", _FakeRoutedExperts)
    monkeypatch.setattr(fp8_method, "PearlFp8MoEMethod", RecordingFp8Method)
    source = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    layer = _FakeRoutedExperts(moe_config)
    method = quant_method.PearlConfig(source_config=source)._non_linear_method(
        layer, prefix, source_method
    )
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
    from vllm_miner.moe.fp8_method import _parallel_unsupported_reason

    assert _parallel_unsupported_reason(parallel).startswith(reason)
    source = _fp8_source_method()
    method, _ = _fp8_dispatch(monkeypatch, _moe_config(moe_parallel_config=parallel), source)
    assert method is source


def test_ignored_block_fp8_experts_keep_the_checkpoint_method(monkeypatch):
    """Ignored block-FP8 experts stay on the delegate: no backend re-selection, BF16 dequant
    or FP10 encode."""
    from vllm_miner.plugin import quant_method
    from vllm_miner.settings import RuntimeSettings

    settings = RuntimeSettings(ignored_layers=("model.layers.1.mlp.experts",))
    monkeypatch.setattr(quant_method, "runtime_settings", lambda: settings)
    source = _fp8_source_method()
    method, _ = _fp8_dispatch(monkeypatch, _moe_config(), source, "model.layers.1.mlp.experts")
    assert method is source


def test_zero_expert_block_fp8_models_keep_the_checkpoint_method(monkeypatch):
    """LongCat-Flash's zero-expert picks reach the routed experts as expert 0 at weight 0,
    so real rows repeat an expert: such layers must not mine."""
    from vllm_miner.moe import fp8_method

    hf_config = SimpleNamespace(zero_expert_type="exp")
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=hf_config))
    monkeypatch.setattr(fp8_method, "get_current_vllm_config_or_none", lambda: vllm_config)
    source = _fp8_source_method()
    method, _ = _fp8_dispatch(monkeypatch, _moe_config(), source)
    assert method is source


def test_eager_serving_keeps_the_block_fp8_checkpoint_method(monkeypatch):
    """Block-FP8 experts serve from B' only when mining in CUDA graphs: an eager worker keeps
    the delegate."""
    source = _fp8_source_method()
    method, _ = _fp8_dispatch(monkeypatch, _moe_config(), source)
    assert method is not source
    method, _ = _fp8_dispatch(monkeypatch, _moe_config(), source, capturing=False)
    assert method is source


# --------------------------------------------------------------------------- #
# PearlFp8MoEMethod (host)
# --------------------------------------------------------------------------- #


def _layer(**fields):
    layer = SimpleNamespace(_expert_map=None, apply_router_weight_on_input=False)
    for name, value in fields.items():
        setattr(layer, name, value)
    return layer


def test_sm100_128x128_dynamic_block_fp8_is_admitted(monkeypatch):
    assert bare_method(monkeypatch)._static_unsupported_reason() is None


@pytest.mark.parametrize(
    ("capability", "overrides", "reason"),
    [
        ((9, 0), {}, "block-FP8 down-proj on sm90 (SM100 only)"),
        ((12, 0), {}, "block-FP8 down-proj on sm120 (SM100 only)"),
        ((10, 0), {"weight_block_size": [64, 128]}, "weight block size [64, 128]"),
        ((10, 0), {"block_quant": False, "weight_block_size": None}, "weight block size None"),
        (
            (10, 0),
            {"weight_scale_refine": (2, 1), "moe_block_shape": [64, 128]},
            "block scales refined to [64, 128]",
        ),
        (
            (10, 0),
            {"quant_config": SimpleNamespace(activation_scheme="static")},
            "static activation scales",
        ),
        ((10, 0), {"mineable_shape": False}, "shape (experts="),
    ],
    ids=["sm90", "sm120", "block-64", "per-tensor", "refined", "static-act", "shape"],
)
def test_out_of_scope_block_fp8_layers_are_declined(monkeypatch, capability, overrides, reason):
    method = bare_method(monkeypatch, capability=capability, **overrides)
    assert method._static_unsupported_reason().startswith(reason)


def test_a_down_projection_that_cannot_mine_is_declined(monkeypatch):
    """The gate/up and down states are created together: a layer whose down projection
    (k = the intermediate width) cannot mine keeps the delegate instead of failing state
    creation at load."""
    from vllm_miner.moe import fp8_method

    method = bare_method(monkeypatch)
    moe = method.moe
    inter = moe.intermediate_size_per_partition
    monkeypatch.setattr(fp8_method, "can_mine_layer", lambda n, k, device, experts=0: k != inter)
    assert method._static_unsupported_reason() == (
        f"down shape (experts={moe.num_local_experts}, n_e={moe.hidden_dim}, k={inter})"
    )


def test_load_time_declines_keep_the_delegate(monkeypatch):
    from vllm_miner.moe import fp8_method

    method = bare_method(monkeypatch, _unmineable="no modular block-FP8 backend")
    assert method._checkpoint_experts(_layer()) is None
    method = bare_method(monkeypatch)
    monkeypatch.setattr(fp8_method, "is_weights_pre_processed", lambda: True)
    assert method._checkpoint_experts(_layer()) is None


def test_reload_over_a_mined_state_raises(monkeypatch):
    """The pinned job evicted the planes the state was built from: a reload cannot refresh
    them in place, so it must not leave the previous checkpoint serving."""
    method = bare_method(monkeypatch, _state=object())
    with pytest.raises(RuntimeError, match="reloaded weights over a mined FP8 MoE state"):
        method._checkpoint_experts(_layer())


def test_expert_map_sends_other_ranks_and_graph_padding_to_the_dropped_id(monkeypatch):
    """Other ranks' experts (-1 in the map) and a -1 router id (CUDA-graph padding) both
    become the dropped-route id, never the last expert."""
    method = bare_method(monkeypatch, _state=SimpleNamespace(experts=2, weight=torch.empty(0)))
    expert_map = torch.tensor([-1, 0, -1, 1], dtype=torch.int32)
    method._map_local_ids(_layer(_expert_map=expert_map))
    topk_ids = torch.tensor([[1, 3], [-1, 0], [3, -1]])
    assert method._to_local(topk_ids).tolist() == [[0, 1], [2, 2], [1, 2]]
    # The captured decode pad launch routes through the same map, as int32.
    assert method._pad_id_map.dtype == torch.int32
    assert method._pad_id_map.tolist() == method._local_ids.tolist()


def test_a_replaced_expert_map_rebuilds_the_ids_outside_a_capture_only(monkeypatch):
    method = bare_method(monkeypatch, _state=SimpleNamespace(experts=2, weight=torch.empty(0)))
    layer = _layer(_expert_map=torch.tensor([0, 1, -1, -1], dtype=torch.int32))
    method._map_local_ids(layer)
    assert method._local_ids_current(layer)
    layer._expert_map = torch.tensor([-1, -1, 0, 1], dtype=torch.int32)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not method._local_ids_current(layer)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert method._local_ids_current(layer)
    assert method._local_ids.tolist() == [2, 2, 0, 1, 2]


@pytest.mark.parametrize(
    ("m", "sizes"),
    [
        (1, [1]),
        (32768, [32768]),
        (32769, [16385, 16384]),
        (70000, [23334, 23334, 23332]),
    ],
)
def test_the_unmined_serve_spans_at_most_the_largest_graph_bucket(m, sizes):
    """One span up to 32768 rows (the GLM-5.3 topology's 8 x 4096); past it near-equal spans,
    so no serve allocates a workspace wider than the largest bucket's."""
    from vllm_miner.moe.fp8_method import _serve_spans

    spans = _serve_spans(m)
    assert [s.stop - s.start for s in spans] == sizes
    assert spans[0].start == 0 and spans[-1].stop == m
    assert all(a.stop == b.start for a, b in zip(spans, spans[1:], strict=False))


@pytest.mark.parametrize(
    ("gathered", "sequence_parallel", "dropped"),
    [
        (300, False, True),
        (512, False, True),
        (256, False, False),
        (513, False, False),
        (300, True, False),
    ],
)
def test_padding_rows_route_nowhere_on_the_512_row_lps_route(
    monkeypatch, gathered, sequence_parallel, dropped
):
    """vLLM's padding rows (get_moe_padding_mask) route nowhere when the captured decode pad launch
    takes the 512-row route; on the 256-row route, past it, or under sequence parallelism
    (the mask does not index the rows), the ids are unchanged."""
    from vllm.model_executor.layers.fused_moe.router import base_router
    from vllm_miner.moe.fp8_method import _drop_padding_routes

    ids = torch.arange(24, dtype=torch.int32).view(6, 4)
    padding = torch.tensor([False, False, False, False, True, True])
    monkeypatch.setattr(base_router, "get_moe_padding_mask", lambda n: padding[:n])
    out = _drop_padding_routes(ids, gathered, sequence_parallel)
    if dropped:
        assert torch.equal(out[:4], ids[:4]) and bool((out[4:] == -1).all())
    else:
        assert out is ids
    monkeypatch.setattr(base_router, "get_moe_padding_mask", lambda n: None)
    assert _drop_padding_routes(ids, 300, False) is ids


def _release_layer() -> SimpleNamespace:
    def param(*shape):
        return torch.nn.Parameter(torch.ones(*shape), requires_grad=False)

    return _layer(
        w13_weight=param(4, 256, 512),
        w13_weight_scale_inv=param(4, 2, 4),
        w2_weight=param(4, 512, 128),
        w2_weight_scale_inv=param(4, 4, 1),
    )


@pytest.mark.parametrize(
    ("use_ep", "states", "published", "group_ok", "votes", "released"),
    [
        (True, True, True, True, [True], True),
        (True, True, True, False, [True], False),
        (True, True, False, True, [False], False),
        (True, False, True, True, [False], False),
        (False, True, True, True, [], True),
    ],
    ids=["group-ready", "peer-failed", "publish-failed", "no-state", "no-ep"],
)
def test_the_group_releases_the_delegate_only_when_every_rank_published(
    monkeypatch, use_ep, states, published, group_ok, votes, released
):
    """Each rank prepares and publishes both states' B' at load, then the EP group
    votes once on releasing the delegate (a rank without states still votes), so
    the group never splits between the B' serve and the delegate's dispatch.
    Without expert parallelism there is no vote."""
    from vllm_miner.b_side import prepare
    from vllm_miner.moe import ep_dispatch, fp8_method
    from vllm_miner.plugin import quant_method

    cast, staged, prepared, publishes = [], [], [], []

    def vote(flag, group):
        cast.append(flag)
        return flag and group_ok

    w13, w2 = (
        SimpleNamespace(name=name, k=512, weight=torch.empty(0)) if states else None
        for name in ("w13", "w2")
    )
    monkeypatch.setattr(quant_method, "publish_layer_at_load", lambda s: prepared.append(s.name))
    monkeypatch.setattr(
        prepare,
        "publish_serving_weights",
        lambda s: publishes.append(s.name) or published or s is not w2,
    )
    monkeypatch.setattr(fp8_method, "all_ranks_agree", vote)
    monkeypatch.setattr(fp8_method, "get_ep_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(fp8_method, "cuda_device_index", lambda _device: 0)
    monkeypatch.setattr(ep_dispatch, "warm", lambda *args: staged.append(("warm", args)))
    monkeypatch.setattr(
        ep_dispatch, "allocate_staging", lambda *args: staged.append(("stage", args[1:]))
    )
    moe = _moe_config(moe_parallel_config=_parallel(use_ep=use_ep, dp_size=2))
    method = bare_method(monkeypatch, moe=moe, _state=w13, _w2_state=w2)
    method.moe_kernel = object()
    layer = _release_layer()
    method._release_delegate(layer, method._publish_at_load())
    assert prepared == publishes == (["w13", "w2"] if states else [])
    assert cast == votes
    assert method._released is released
    assert (method.moe_kernel is None) is released
    for name in ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv"):
        assert (getattr(layer, name).numel() == 0) is released, name
    if use_ep:
        assert staged == ([("warm", (512, 8, 0)), ("stage", (512, 8, 2))] if released else [])


@pytest.mark.parametrize(
    "mineable,job", [(True, None), (False, "job")], ids=["no-job", "unmineable"]
)
def test_cpu_b_prepares_only_a_mineable_state_under_a_load_time_job(monkeypatch, mineable, job):
    """Load-time CPU B preparation needs a load-time job and a layer that can mine."""
    from vllm_miner.b_side import prepare
    from vllm_miner.plugin import quant_method

    prepared = []
    monkeypatch.setattr(prepare, "load_time_job", lambda: job)
    monkeypatch.setattr(prepare, "publish_at_load", lambda *args: prepared.append(args))
    state = SimpleNamespace(mineable=mineable, layer_name=MOE_PREFIX)
    quant_method.publish_layer_at_load(state)
    assert prepared == []


def test_an_unreleased_layer_serves_the_delegate(monkeypatch):
    from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod

    method = bare_method(monkeypatch)
    served = []
    monkeypatch.setattr(Fp8MoEMethod, "apply", lambda self, *args: served.append(args) or "fp8")
    assert method.apply(_layer(), "x", "w", "ids", None, None) == "fp8"
    assert len(served) == 1
