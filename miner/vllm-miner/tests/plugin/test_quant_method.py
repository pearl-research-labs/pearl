"""The ``pearl`` quantization method: source-scheme delegation, load-time FP10 encoding of
a linear layer, and the fallbacks that leave a layer on its source scheme."""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch


def test_local_shard_loading_defers_b_preparation_until_worker_readiness(monkeypatch):
    import vllm.distributed as distributed
    from vllm_miner.b_side import prepare
    from vllm_miner.plugin import quant_method

    state = SimpleNamespace(
        weight=torch.zeros(128, 512, dtype=torch.int8),
        weight_scale=torch.ones(128, dtype=torch.bfloat16),
        mineable=True,
        unmined_workspace=None,
    )
    layer = SimpleNamespace(
        weight=SimpleNamespace(data=torch.zeros(128, 512, dtype=torch.bfloat16)),
        register_parameter=lambda *_args: None,
        parameters=lambda recurse=False: iter([torch.zeros(1)]),
    )
    registered = []
    monkeypatch.setattr(
        distributed,
        "get_tensor_model_parallel_world_size",
        lambda: pytest.fail("local shard selection queried global TP topology"),
    )
    monkeypatch.setattr(quant_method, "can_mine_layer", lambda *_args: True)
    monkeypatch.setattr(quant_method, "create_layer_state", lambda *_args, **_kwargs: state)
    monkeypatch.setattr(quant_method, "register_state", registered.append)
    monkeypatch.setattr(
        prepare,
        "prepare_layer",
        lambda *_args: pytest.fail("layer loading started B preparation before readiness"),
    )
    monkeypatch.setattr(
        prepare,
        "prepare_mining",
        lambda *_args: pytest.fail("layer loading started B preparation before readiness"),
    )

    method = quant_method.PearlLinearMethod("model.layers.0.self_attn.qkv_proj")
    # create_weights() records the (n, k) the mineability gate and the encode
    # shape check key on; this layer is a stub, so mirror its weight shape.
    method._n, method._k = 128, 512
    method.process_weights_after_loading(layer)

    assert registered == [state]


def test_encoded_state_tensors_replace_the_bf16_weight_parameter(monkeypatch):
    # vLLM's replace_parameter copies into the loaded parameter's storage;
    # the layer must instead hold the state's own tensors (the data_ptr registry
    # keys on them) and drop every reference to the BF16 storage.
    from vllm_miner.plugin import quant_method

    n, k = 128, 512
    state = SimpleNamespace(
        weight=torch.ones(n, k, dtype=torch.int8),
        weight_scale=torch.ones(n, k // 8, dtype=torch.bfloat16),
        mineable=True,
        unmined_workspace=None,
    )
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight", torch.nn.Parameter(torch.zeros(n, k, dtype=torch.bfloat16), requires_grad=False)
    )
    bf16_weight = weakref.ref(layer.weight)
    bf16_storage = layer.weight.untyped_storage().data_ptr()
    monkeypatch.setattr(quant_method, "can_mine_layer", lambda *_args: True)
    monkeypatch.setattr(quant_method, "create_layer_state", lambda *_args, **_kwargs: state)
    monkeypatch.setattr(quant_method, "register_state", lambda *_args: None)

    method = quant_method.PearlLinearMethod("model.layers.0.self_attn.qkv_proj")
    method._n, method._k = n, k
    method.process_weights_after_loading(layer)
    gc.collect()

    assert layer.weight.dtype == torch.int8
    assert layer.weight.data_ptr() == state.weight.data_ptr()
    assert layer.weight_scale.data_ptr() == state.weight_scale.data_ptr()
    assert bf16_weight() is None
    assert all(p.untyped_storage().data_ptr() != bf16_storage for p in layer.parameters())


def test_encode_refuses_a_weight_that_does_not_match_the_gated_shape(monkeypatch):
    from vllm_miner.plugin import quant_method

    layer = SimpleNamespace(
        weight=SimpleNamespace(data=torch.zeros(128, 512, dtype=torch.bfloat16)),
        parameters=lambda recurse=False: iter([torch.zeros(1)]),
    )
    monkeypatch.setattr(quant_method, "can_mine_layer", lambda *_args: True)
    monkeypatch.setattr(
        quant_method,
        "create_layer_state",
        lambda *_args: pytest.fail("encoded a weight the mineability gate never vetted"),
    )

    method = quant_method.PearlLinearMethod("model.layers.0.mlp.down_proj")
    method._n, method._k = 128, 256  # disagrees with the layer's 512-wide weight

    with pytest.raises(ValueError, match="was gated as mineable"):
        method.process_weights_after_loading(layer)


def test_blocked_weight_probe_follows_the_delegate():
    from vllm_miner.plugin import quant_method

    # No delegate (plain BF16): must look unblocked to vLLM, and must not report
    # a misleading ``weight_block_size`` of None either.
    plain = quant_method.PearlConfig()
    assert not hasattr(plain, "weight_block_size")
    assert plain.has_blocked_weights() is False

    # fp8-style delegate: answers through ``weight_block_size``.
    blocked = quant_method.PearlConfig(source_config=SimpleNamespace(weight_block_size=[128, 128]))
    assert blocked.weight_block_size == [128, 128]
    assert blocked.has_blocked_weights() is True

    per_tensor = quant_method.PearlConfig(source_config=SimpleNamespace(weight_block_size=None))
    assert per_tensor.weight_block_size is None
    assert per_tensor.has_blocked_weights() is False

    # compressed-tensors-style delegate: answers only through the method, so the
    # attribute must stay absent for vLLM's hasattr-first probe to reach it.
    ct = quant_method.PearlConfig(source_config=SimpleNamespace(has_blocked_weights=lambda: True))
    assert not hasattr(ct, "weight_block_size")
    assert ct.has_blocked_weights() is True


def test_source_delegate_extends_rather_than_replaces_ignored_suffixes():
    from vllm_miner.plugin import quant_method

    inherited = tuple(quant_method.PearlConfig()._ignore_unexpected_suffixes)
    assert inherited  # vLLM ships KV-cache scale suffixes on the base config

    config = quant_method.PearlConfig(
        source_config=SimpleNamespace(_ignore_unexpected_suffixes=[".weight_shape"])
    )

    assert set(inherited) <= set(config._ignore_unexpected_suffixes)
    assert ".weight_shape" in config._ignore_unexpected_suffixes


def _packed_source_layer() -> torch.nn.Module:
    """A layer as a quantized delegate leaves it: packed weight, scales, and a
    kernel buffer, plus the layer-owned bias."""
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight", torch.nn.Parameter(torch.zeros(128, 512, dtype=torch.uint8), requires_grad=False)
    )
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(torch.ones(128, 1), requires_grad=False)
    )
    layer.register_parameter(
        "bias", torch.nn.Parameter(torch.zeros(128, dtype=torch.bfloat16), requires_grad=False)
    )
    layer.register_buffer("workspace", torch.zeros(4))
    return layer


def _fake_source_delegate(n: int) -> SimpleNamespace:
    return SimpleNamespace(
        process_weights_after_loading=lambda _layer: None,
        apply=lambda _layer, x, bias=None: torch.zeros(x.shape[0], n, dtype=torch.bfloat16),
    )


def test_failed_state_install_restores_the_dropped_source_tensors(monkeypatch):
    # The upcast path frees the packed source tensors before encoding, so a
    # failure while installing/registering must put them all back rather than
    # leaving a layer with no weights at all.
    from vllm_miner.plugin import quant_method

    layer = _packed_source_layer()
    packed = layer.weight
    scale = layer.weight_scale
    bias = layer.bias
    workspace = layer.workspace

    state = SimpleNamespace(
        weight=torch.zeros(128, 512, dtype=torch.int8),
        weight_scale=torch.ones(128, dtype=torch.bfloat16),
        mineable=True,
        unmined_workspace=None,
    )
    monkeypatch.setattr(quant_method, "can_mine_layer", lambda *_args: True)
    monkeypatch.setattr(quant_method, "create_layer_state", lambda *_args, **_kwargs: state)
    monkeypatch.setattr(quant_method, "unregister_state", lambda *_args: None)
    monkeypatch.setattr(
        quant_method,
        "register_state",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("registry rejected the state")),
    )

    method = quant_method.PearlLinearMethod(
        "model.layers.0.mlp.down_proj", source=_fake_source_delegate(128)
    )
    method._n, method._k = 128, 512

    with pytest.raises(RuntimeError, match="registry rejected"):
        method.process_weights_after_loading(layer)

    assert layer.weight is packed
    assert layer.weight_scale is scale
    assert layer.bias is bias
    assert layer.workspace is workspace
    assert method._state is None


def test_device_is_taken_from_the_weight_not_an_earlier_registered_param():
    # A delegate can register a scale/bias before the packed weight, and those
    # can live on a different device. _device must follow the weight (what the
    # delegate's apply reads and where reconstruct_bf16 must build its identity),
    # not whichever parameter happens to be registered first.
    from vllm_miner.plugin import quant_method

    layer = torch.nn.Module()
    # Registered first, on "meta" to stand in for a differently-placed param.
    layer.register_parameter(
        "input_scale", torch.nn.Parameter(torch.ones(1, device="meta"), requires_grad=False)
    )
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(torch.zeros(4, 6, dtype=torch.bfloat16), requires_grad=False),
    )

    method = quant_method.PearlLinearMethod("model.layers.0.mlp.down_proj")

    assert method._device(layer) == layer.weight.device


@pytest.mark.parametrize(
    "block_size", [[0, 128], [128, -1], [128], [128, 128, 128], "128", [128, 1.5], [128, True]]
)
def test_source_config_rejects_a_malformed_weight_block_size(block_size):
    # vLLM's from_config accepts these and only trips inside a kernel, long
    # after the delegate has allocated parameters from the bad block shape.
    from vllm_miner.plugin import quant_method

    with pytest.raises(ValueError, match="weight_block_size"):
        quant_method._build_source_config(
            {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": block_size}
        )


def test_source_config_builds_a_delegate_for_a_well_formed_fp8_checkpoint():
    from vllm_miner.plugin import quant_method

    config = quant_method._build_source_config(
        {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    )

    assert config is not None
    assert config.weight_block_size == [128, 128]
    # Plain BF16 checkpoints carry no quantization config at all.
    assert quant_method._build_source_config({}) is None


def test_source_config_refuses_an_undelegatable_quant_method():
    from vllm_miner.plugin import quant_method

    with pytest.raises(ValueError, match="could not be "):
        quant_method._build_source_config({"quant_method": "not-a-real-quant-method"})


def test_quantized_source_returning_unquantized_for_linearbase_is_rejected():
    # A quantized checkpoint's delegate that returns UnquantizedLinearMethod for
    # a LinearBase it did not claim (e.g. a fused target missing from
    # packed_modules_mapping) leaves a packed (uint8 + scales) weight under
    # layer.weight. Mining that as if it were BF16 would encode garbage; the
    # config must fail closed instead of wrapping a sourceless PearlLinearMethod.
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm_miner.plugin import quant_method

    monkeypatch_target = "vllm_miner.plugin.quant_method.is_layer_ignored"
    with pytest.MonkeyPatch().context() as mp:
        mp.setattr(monkeypatch_target, lambda *_a: False)
        config = quant_method.PearlConfig(
            source_config=SimpleNamespace(
                get_quant_method=lambda _layer, _prefix: UnquantizedLinearMethod(),
                packed_modules_mapping={},
                _ignore_unexpected_suffixes=(),
            )
        )
        layer = LinearBase(64, 64, disable_tp=True)  # a real LinearBase
        assert isinstance(layer, LinearBase)

        with pytest.raises(ValueError, match="refusing to mine a packed weight as BF16"):
            config.get_quant_method(layer, "model.layers.0.mlp.gate_up_proj")


def test_plain_bf16_source_returning_unquantized_still_mines():
    # The failure case above is gated on a quantized source being present: a
    # plain BF16 checkpoint (no source_config) returning UnquantizedLinearMethod
    # is the normal path and must still wrap a sourceless PearlLinearMethod.
    from vllm.model_executor.layers.linear import LinearBase
    from vllm_miner.plugin import quant_method

    monkeypatch_target = "vllm_miner.plugin.quant_method.is_layer_ignored"
    with pytest.MonkeyPatch().context() as mp:
        mp.setattr(monkeypatch_target, lambda *_a: False)
        config = quant_method.PearlConfig()  # source_config=None -> plain BF16
        layer = LinearBase(64, 64, disable_tp=True)
        assert isinstance(layer, LinearBase)

        method = config.get_quant_method(layer, "model.layers.0.mlp.gate_up_proj")

        assert isinstance(method, quant_method.PearlLinearMethod)
        assert method.source is None


def test_unmineable_local_shard_falls_through_without_mining_state(monkeypatch):
    from vllm_miner.plugin import quant_method

    fallthrough: list[object] = []
    layer = SimpleNamespace(
        weight=SimpleNamespace(data=torch.zeros(64, 512, dtype=torch.bfloat16)),
        parameters=lambda recurse=False: iter([torch.zeros(1)]),
    )
    monkeypatch.setattr(quant_method, "can_mine_layer", lambda *_args: False)
    monkeypatch.setattr(
        quant_method.UnquantizedLinearMethod,
        "process_weights_after_loading",
        lambda _self, value: fallthrough.append(value),
    )
    monkeypatch.setattr(
        quant_method,
        "create_layer_state",
        lambda *_args: pytest.fail("unmineable shard created mining state"),
    )
    monkeypatch.setattr(
        quant_method,
        "register_state",
        lambda *_args: pytest.fail("unmineable shard registered mining state"),
    )

    method = quant_method.PearlLinearMethod("model.layers.0.self_attn.qkv_proj")
    method._n, method._k = 64, 512
    method.process_weights_after_loading(layer)

    assert fallthrough == [layer]
    assert method._state is None
