"""MINER_PIN_MINING_JOB: a mined layer's committed planes re-encoded from its checkpoint rows
equal the load-time GPU-encoded planes bit for bit, and a source that does not keeps the host
planes; evicting the planes rewrites every parameter alias; and at startup vLLM's memory profile
sees the planes-free footprint, and a layer without its load-time B fails startup (host-only)."""

import json
from types import SimpleNamespace

import pytest
import torch
from miner_base.settings import MinerSettings
from safetensors.torch import save_file
from vllm_miner import settings as settings_module
from vllm_miner.b_side.proof_rows import (
    BlockFp8Rows,
    CheckpointExpertRows,
    CheckpointLinearRows,
    _requant_ue8m0_cpu,
    local_global_experts,
)
from vllm_miner.layer_state import LayerState, evict_resident_planes
from vllm_miner.plugin import quant_method, runtime
from vllm_miner.settings import RuntimeSettings

PREFIX = "model.layers.3.mlp.experts"
LINEAR = "model.layers.3.self_attn.o_proj"
GLOBAL_EXPERTS = [5, 2, 7, 0]  # an expert-parallel rank's local stack, in stack order
HALF, K, BLOCK = 256, 2048, 128

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _fp8_block(rows: int, cols: int, generator: torch.Generator):
    data = (torch.randn(rows, cols, generator=generator) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.rand(-(-rows // BLOCK), cols // BLOCK, generator=generator) * 1e-3 + 1e-5
    return data, scale


def _save_sharded(directory, tensors: dict[str, torch.Tensor]) -> None:
    names = sorted(tensors)
    weight_map = {}
    for shard, keys in (("a.safetensors", names[::2]), ("b.safetensors", names[1::2])):
        save_file({key: tensors[key] for key in keys}, str(directory / shard))
        weight_map.update(dict.fromkeys(keys, shard))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def _write_experts(directory, seed: int) -> torch.Tensor:
    """Eight BF16 checkpoint experts; returns the local stack as vLLM's ``_load_w13`` builds it."""
    generator = torch.Generator().manual_seed(seed)
    tensors = {
        f"{PREFIX}.{expert}.{proj}.weight": torch.randn(HALF, K, generator=generator).to(
            torch.bfloat16
        )
        for expert in range(8)
        for proj in ("gate_proj", "up_proj")
    }
    _save_sharded(directory, tensors)
    return torch.cat(
        [
            tensors[f"{PREFIX}.{e}.{p}.weight"]
            for e in GLOBAL_EXPERTS
            for p in ("gate_proj", "up_proj")
        ]
    )


@pytest.fixture
def pinned(monkeypatch):
    settings = MinerSettings(no_gateway=True, pin_mining_job=True)
    monkeypatch.setattr(settings_module, "_miner_settings", settings)


def _assert_regenerates_the_encoded_planes(layer_state, span: slice) -> None:
    codes, scales = layer_state.host_planes()
    assert torch.equal(codes, layer_state.weight.cpu())
    assert torch.equal(scales.view(torch.int16), layer_state.weight_scale.cpu().view(torch.int16))
    part_codes, part_scales = layer_state.host_planes(span)
    assert torch.equal(part_codes, codes[span])
    assert torch.equal(part_scales.view(torch.int16), scales[span].view(torch.int16))


@needs_cuda
@pytest.mark.parametrize("experts_seen", ["right", "swapped"])
def test_expert_rows_regenerate_the_committed_planes(tmp_path, experts_seen):
    from vllm_miner.layer_state import create_layer_state

    weight = _write_experts(tmp_path, seed=0).cuda()
    seen = GLOBAL_EXPERTS if experts_seen == "right" else GLOBAL_EXPERTS[::-1]
    source = CheckpointExpertRows(PREFIX, seen, 2 * HALF, str(tmp_path), None)
    layer_state = create_layer_state(
        PREFIX, weight, experts=len(GLOBAL_EXPERTS), top_k=2, plane_source=source
    )
    if experts_seen == "right":
        assert layer_state.weight_cpu is None and layer_state.plane_source is source
    else:
        # The load-time probe rejects a wrong expert mapping: the host planes stay.
        assert layer_state.plane_source is None and layer_state.weight_cpu is not None
    _assert_regenerates_the_encoded_planes(layer_state, slice(HALF - 3, 3 * HALF + 5))


def test_plane_sources_need_a_pinned_job_and_a_checkpoint(tmp_path, monkeypatch, pinned):
    """A pinned mining job with a readable checkpoint builds a plane source; no
    pinned job, ``no_mining`` or a missing checkpoint keeps the host planes; a
    programming error propagates."""
    monkeypatch.setattr(quant_method, "_checkpoint_location", lambda: (str(tmp_path), None))

    def make(model, revision):
        return CheckpointExpertRows(PREFIX, GLOBAL_EXPERTS, 2 * HALF, model, revision)

    assert quant_method._checkpoint_plane_source(make) is None  # no checkpoint yet
    _write_experts(tmp_path, seed=1)
    assert isinstance(quant_method._checkpoint_plane_source(make), CheckpointExpertRows)

    def broken(model, revision):
        raise TypeError("a programming error")

    with pytest.raises(TypeError):
        quant_method._checkpoint_plane_source(broken)
    for unpinned in (
        MinerSettings(no_gateway=True),
        MinerSettings(no_gateway=True, pin_mining_job=True, no_mining=True),
    ):
        monkeypatch.setattr(settings_module, "_miner_settings", unpinned)
        assert quant_method._checkpoint_plane_source(make) is None


def _dense_dequant(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    full = scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return (data.float() * full[: data.shape[0], : data.shape[1]]).to(torch.bfloat16)


@pytest.mark.parametrize(("n", "k"), [(256, 512), (300, 384)])
def test_block_fp8_rows_dequantize_exactly_in_any_row_slice(n, k):
    """Every row slice (partial block rows included) equals the whole weight dequantized
    with its block scales expanded densely: FP32 product, one rounding to BF16."""
    data, scale = _fp8_block(n, k, torch.Generator().manual_seed(n + k))
    expected = _dense_dequant(data, scale)
    rows = BlockFp8Rows(data, scale, BLOCK, BLOCK)
    assert rows.shape == (n, k)
    for span in (slice(0, n), slice(5, 133), slice(127, 129), slice(n - 3, n)):
        assert torch.equal(rows[span], expected[span])


def test_block_fp8_rows_validate_their_operands():
    data, scale = _fp8_block(256, 256, torch.Generator().manual_seed(2))
    with pytest.raises(ValueError, match="positive ints"):
        BlockFp8Rows(data, scale, 0, BLOCK)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        BlockFp8Rows(data.to(torch.bfloat16), scale, BLOCK, BLOCK)
    with pytest.raises(ValueError, match="does not tile"):
        BlockFp8Rows(data, scale[:1], BLOCK, BLOCK)
    with pytest.raises(ValueError, match="contiguous slices"):
        BlockFp8Rows(data, scale, BLOCK, BLOCK)[0:256:2]


class _Ue8m0Delegate:
    """A block-FP8 delegate that, like vLLM's DeepGEMM linear kernel on Blackwell, requantizes
    the loaded weight to UE8M0 block scales in place and serves the requantized weight."""

    weight_block_size = (BLOCK, BLOCK)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            requant_weight_ue8m0_inplace,
        )

        requant_weight_ue8m0_inplace(
            layer.weight.data, layer.weight_scale_inv.data, block_size=(BLOCK, BLOCK)
        )
        layer.deep_gemm_warmup_provider = SimpleNamespace(use_deep_gemm_e8m0=True)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias=None) -> torch.Tensor:
        served = _dense_dequant(layer.weight.data, layer.weight_scale_inv.data)
        return x @ served.t()


@needs_cuda
def test_linear_planes_of_a_ue8m0_delegate_regenerate_from_the_checkpoint(
    tmp_path, pinned, monkeypatch
):
    """PearlLinearMethod encodes the weight its DeepGEMM UE8M0 delegate requantized in place;
    its checkpoint plane source requantizes on the CPU to the same rows, so the load-time
    probe accepts it and the host planes are dropped. The layer leaves vLLM's DeepGEMM
    warm-up, which would run on the Pearl parameters."""
    from vllm_miner.layer_state import unregister_state

    monkeypatch.setattr(settings_module, "_settings", RuntimeSettings())
    monkeypatch.setattr(runtime, "_async_manager", None)  # no job to publish at load
    monkeypatch.setattr(quant_method, "_checkpoint_location", lambda: (str(tmp_path), None))
    n = 2 * HALF
    data, scale = _fp8_block(n, K, torch.Generator().manual_seed(4))
    _save_sharded(tmp_path, {f"{LINEAR}.weight": data, f"{LINEAR}.weight_scale_inv": scale})
    layer = torch.nn.Module()
    layer.register_parameter("weight", torch.nn.Parameter(data.cuda(), requires_grad=False))
    layer.register_parameter(
        "weight_scale_inv", torch.nn.Parameter(scale.cuda(), requires_grad=False)
    )
    method = quant_method.PearlLinearMethod(LINEAR, source=_Ue8m0Delegate())
    method._n, method._k = n, K

    method.process_weights_after_loading(layer)
    layer_state = method._state
    assert layer_state is not None
    try:
        assert not hasattr(layer, "deep_gemm_warmup_provider")
        assert layer_state.weight_cpu is None
        assert isinstance(layer_state.plane_source, CheckpointLinearRows)
        _assert_regenerates_the_encoded_planes(layer_state, slice(BLOCK - 3, 2 * BLOCK + 5))
        # The original block scales would not reproduce the served weight.
        plain = CheckpointLinearRows(LINEAR, n, K, (BLOCK, BLOCK), str(tmp_path), None)
        assert not torch.equal(plain(slice(0, n)), layer_state.plane_source(slice(0, n)))
    finally:
        unregister_state(layer_state)


def test_linear_rows_read_block_fp8_and_bf16_checkpoints(tmp_path):
    generator = torch.Generator().manual_seed(3)
    n = 3 * BLOCK + 40  # a partial last block row
    data, scale = _fp8_block(n, K, generator)
    bf16 = torch.randn(n, K, generator=generator).to(torch.bfloat16)
    fp8_dir, bf16_dir = tmp_path / "fp8", tmp_path / "bf16"
    fp8_dir.mkdir()
    bf16_dir.mkdir()
    _save_sharded(fp8_dir, {f"{LINEAR}.weight": data, f"{LINEAR}.weight_scale_inv": scale})
    save_file({f"{LINEAR}.weight": bf16}, str(bf16_dir / "model.safetensors"))

    fp8 = CheckpointLinearRows(LINEAR, n, K, (BLOCK, BLOCK), str(fp8_dir), None)
    plain = CheckpointLinearRows(LINEAR, n, K, None, str(bf16_dir), None)
    expected = BlockFp8Rows(data, scale, BLOCK, BLOCK)
    for rows in (slice(0, n), slice(BLOCK - 1, 2 * BLOCK + 1), slice(n - 7, n)):
        assert torch.equal(fp8(rows), expected[rows])
        assert torch.equal(plain(rows), bf16[rows])
    with pytest.raises(ValueError, match="in the checkpoint"):
        CheckpointLinearRows(LINEAR, n, 2 * K, None, str(bf16_dir), None)
    with pytest.raises(ValueError, match="stores no"):
        CheckpointLinearRows("model.missing", n, K, None, str(bf16_dir), None)


def test_ue8m0_rows_of_non_fp32_block_scales_are_refused(tmp_path):
    """A UE8M0 source requantizes FP32 block scales only: any other scale dtype raises
    instead of reading rows the requantized serving weight does not hold."""
    data, scale = _fp8_block(2 * BLOCK, K, torch.Generator().manual_seed(5))
    _save_sharded(
        tmp_path,
        {f"{LINEAR}.weight": data, f"{LINEAR}.weight_scale_inv": scale.to(torch.bfloat16)},
    )
    rows = CheckpointLinearRows(
        LINEAR, 2 * BLOCK, K, (BLOCK, BLOCK), str(tmp_path), None, ue8m0=True
    )
    with pytest.raises(ValueError, match="UE8M0 requantization needs FP32 scales"):
        rows(slice(0, BLOCK))


def test_local_global_experts_follows_the_expert_map():
    assert local_global_experts(None, 3) == [0, 1, 2]
    expert_map = torch.tensor([-1, 1, -1, 0, 2, -1])
    assert local_global_experts(expert_map, 3) == [3, 1, 4]
    with pytest.raises(ValueError, match="covers 3 of 4"):
        local_global_experts(expert_map, 4)


def _write_fp8_experts(directory, seed: int) -> dict[str, torch.Tensor]:
    """Eight block-FP8 checkpoint experts (gate/up/down with ``weight_scale_inv``)."""
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for expert in range(8):
        for proj, rows, cols in (
            ("gate_proj", HALF, K),
            ("up_proj", HALF, K),
            ("down_proj", K, HALF),
        ):
            data, scale = _fp8_block(rows, cols, generator)
            tensors[f"{PREFIX}.{expert}.{proj}.weight"] = data
            tensors[f"{PREFIX}.{expert}.{proj}.weight_scale_inv"] = scale
    _save_sharded(directory, tensors)
    return tensors


def _dequant(tensors, expert: int, proj: str, ue8m0: bool) -> torch.Tensor:
    data = tensors[f"{PREFIX}.{expert}.{proj}.weight"]
    scale = tensors[f"{PREFIX}.{expert}.{proj}.weight_scale_inv"]
    if ue8m0:
        data, scale = _requant_ue8m0_cpu(data, scale, (BLOCK, BLOCK))
    return BlockFp8Rows(data, scale, BLOCK, BLOCK)[0 : data.shape[0]]


@pytest.mark.parametrize("ue8m0", [False, True], ids=["fp32-scales", "ue8m0"])
def test_fp8_expert_rows_read_the_committed_order(tmp_path, ue8m0):
    """Block-FP8 expert stacks read in committed order: a fused-SwiGLU gate/up stack
    interleaved like ``interleave_gate_up``, a down-projection stack as stored; any row span
    is the same rows as the whole stack's."""
    from pearl_gemm.grouped_mixed_gemm import interleave_gate_up

    tensors = _write_fp8_experts(tmp_path, seed=4)
    common = {"block": (BLOCK, BLOCK), "ue8m0": ue8m0}
    gate_up = CheckpointExpertRows(
        PREFIX, GLOBAL_EXPERTS, 2 * HALF, str(tmp_path), None, interleave=16, **common
    )
    down = CheckpointExpertRows(
        PREFIX, GLOBAL_EXPERTS, K, str(tmp_path), None, projs=("down_proj",), **common
    )
    stacked = torch.stack(
        [
            torch.cat([_dequant(tensors, e, p, ue8m0) for p in ("gate_proj", "up_proj")])
            for e in GLOBAL_EXPERTS
        ]
    )
    committed = interleave_gate_up(stacked).flatten(0, 1)
    down_rows = torch.cat([_dequant(tensors, e, "down_proj", ue8m0) for e in GLOBAL_EXPERTS])
    for rows in (slice(0, committed.shape[0]), slice(HALF - 5, 3 * HALF + 9)):
        assert torch.equal(gate_up(rows), committed[rows])
    for rows in (slice(0, down_rows.shape[0]), slice(K - 3, K + 70)):
        assert torch.equal(down(rows), down_rows[rows])


@needs_cuda
def test_an_interleaved_fp8_expert_source_passes_the_load_probe(tmp_path):
    """``create_layer_state(swiglu=True)`` commits the interleaved gate/up of checkpoint-order
    rows; the interleaved checkpoint source regenerates its planes, so the host planes drop."""
    from vllm_miner.layer_state import create_layer_state, unregister_state

    tensors = _write_fp8_experts(tmp_path, seed=5)
    weight = torch.cat(
        [_dequant(tensors, e, p, False) for e in GLOBAL_EXPERTS for p in ("gate_proj", "up_proj")]
    )
    source = CheckpointExpertRows(
        PREFIX, GLOBAL_EXPERTS, 2 * HALF, str(tmp_path), None, block=(BLOCK, BLOCK), interleave=16
    )
    layer_state = create_layer_state(
        PREFIX,
        weight.cuda(),
        experts=len(GLOBAL_EXPERTS),
        top_k=2,
        swiglu=True,
        plane_source=source,
    )
    try:
        assert (
            layer_state.swiglu
            and layer_state.weight_cpu is None
            and layer_state.plane_source is source
        )
        _assert_regenerates_the_encoded_planes(layer_state, slice(HALF - 3, 3 * HALF + 5))
    finally:
        unregister_state(layer_state)


def test_eviction_keeps_every_parameter_alias_in_bounds():
    n, k = 64, 128
    weight = torch.ones(n, k, dtype=torch.int8)
    weight_scale = torch.ones(n, k // 8, dtype=torch.bfloat16)
    layer_state = LayerState(
        layer_name="layer",
        layer_id=0,
        weight=weight,
        weight_scale=weight_scale,
        weight_cpu=None,
        weight_scale_cpu=None,
        n=n,
        k=k,
        mineable=True,
        buffers=None,
        w_fp8=None,
        w_fp8_scale=None,
        plane_source=lambda rows: torch.zeros(rows.stop - rows.start, k),
    )
    params = [torch.nn.Parameter(t, requires_grad=False) for t in (weight, weight_scale)]
    layer_state.plane_aliases = params
    evict_resident_planes(layer_state)
    assert not layer_state.planes_resident
    for tensor in (layer_state.weight, layer_state.weight_scale, *params):
        storage = tensor.untyped_storage()
        assert tensor.stride() == (0, 0)
        assert storage.nbytes() == tensor.element_size()
        tensor.sum()  # every element maps to the one remaining element
    assert params[0].shape == (n, k) and params[1].shape == (n, k // 8)


def test_linear_rows_normalize_open_and_empty_slices(tmp_path):
    weight = torch.randn(64, 32).to(torch.bfloat16)
    save_file({"lin.weight": weight}, str(tmp_path / "model.safetensors"))
    rows = CheckpointLinearRows("lin", 64, 32, None, str(tmp_path), None)
    assert torch.equal(rows(slice(None)), weight)
    assert torch.equal(rows(slice(60, None)), weight[60:])
    assert rows(slice(5, 5)).shape == (0, 32)
    with pytest.raises(ValueError, match="contiguous"):
        rows(slice(0, 8, 2))


def test_ue8m0_requant_of_a_partial_block_matches_the_zero_padded_block():
    generator = torch.Generator().manual_seed(0)
    full = (torch.randn(256, 256, generator=generator) * 0.5).to(torch.float8_e4m3fn)
    full[200:] = 0
    scale = torch.rand(2, 2, generator=generator) * 1e-3 + 1e-5
    padded_data, padded_scale = _requant_ue8m0_cpu(full, scale, (128, 128))
    data, partial_scale = _requant_ue8m0_cpu(full[:200], scale, (128, 128))
    assert data.shape == (200, 256)
    assert torch.equal(data.view(torch.uint8), padded_data[:200].view(torch.uint8))
    assert torch.equal(partial_scale, padded_scale)


# --------------------------------------------------------------------------- #
# Pinned startup
# --------------------------------------------------------------------------- #


@pytest.fixture
def startup(monkeypatch):
    from vllm_miner import layer_state
    from vllm_miner.b_side import cpu_service
    from vllm_miner.plugin import runtime

    finished = []
    states = []
    monkeypatch.setattr(
        cpu_service, "finish_load_time_preparation", lambda: finished.append(True), raising=False
    )
    monkeypatch.setattr(layer_state, "all_states", lambda: states)

    def settings(pin: bool, no_mining: bool = False):
        monkeypatch.setattr(
            runtime,
            "miner_settings",
            lambda: SimpleNamespace(pin_mining_job=pin, cpu_b_only=False, no_mining=no_mining),
        )

    return runtime, settings, states, finished


def _state(name, *, published, mineable=True, experts=0, serves_from_published_weights=False):
    return SimpleNamespace(
        layer_name=name,
        mineable=mineable,
        job_ctx=object() if published else None,
        experts=experts,
        unmined_workspace=object() if serves_from_published_weights else None,
        b_prime_published=published,
    )


@pytest.mark.parametrize(("pin", "no_mining"), [(False, False), (True, True)])
def test_unpinned_or_unmined_startup_is_untouched(startup, pin, no_mining):
    runtime, settings, states, finished = startup
    settings(pin, no_mining)
    states.append(_state("a", published=False))
    runtime._finish_pinned_startup()
    assert finished == []


def test_a_pinned_startup_frees_the_load_time_buffers_and_names_an_unpublished_layer(
    startup, monkeypatch
):
    """Startup frees the load-time buffers; a mineable layer that published no B at load
    kept its planes and its delegate, so startup goes on and names it."""
    runtime, settings, states, finished = startup
    settings(True)
    states.extend(
        [
            _state("a", published=True),
            _state("b", published=False, mineable=False),
            _state("model.layers.3.mlp.experts", published=False),
        ]
    )
    warnings = []
    monkeypatch.setattr(runtime._LOGGER, "warning", warnings.append)
    runtime._finish_pinned_startup()
    assert finished == [True]
    assert len(warnings) == 1 and "model.layers.3.mlp.experts" in warnings[0]


def test_pinned_dense_fallback_warms_before_nested_profiling_capture(startup, monkeypatch):
    from vllm_miner.mining import gate, pipeline
    from vllm_miner.mining.gate import graph_setup_no_mining, mining_producer_admission_open
    from vllm_miner.plugin import memory

    runtime, settings, states, finished = startup
    settings(True)
    dense = _state("o_proj", published=True, serves_from_published_weights=True)
    states.extend(
        [
            dense,
            _state("unpublished", published=False, serves_from_published_weights=True),
            _state("experts", published=True, experts=32, serves_from_published_weights=True),
            _state("fp8_copy", published=True),
        ]
    )
    warmed = []

    def warm(layer_state):
        assert finished == [True]
        assert mining_producer_admission_open()
        warmed.append(layer_state)
        return True

    monkeypatch.setattr(pipeline, "warm_unmined_gemm", warm)
    monkeypatch.setattr(runtime, "mining_suspended_for_capture", lambda _: graph_setup_no_mining())
    monkeypatch.setattr(runtime, "_mining_recordable", lambda: False)
    monkeypatch.setattr(memory, "estimate_peak_mining_bytes", lambda: 0)

    def capture(_self, *, profile_only=False):
        assert profile_only and gate._process_global_depth > 0
        assert warmed == [dense]
        return 4096

    nested = runtime._make_capture_model_wrapper(capture)
    profile = runtime._make_memory_profile_wrapper(
        "determine_available_memory", reserve_mining_memory=True
    )
    assert profile(lambda runner: nested(runner, profile_only=True))(object()) == 4096


def test_pinned_mined_profile_warms_and_votes_before_the_capture_gate(startup, monkeypatch):
    import contextlib

    import torch
    from vllm import envs
    from vllm_miner.b_side import prepare
    from vllm_miner.mining import gate, graphs, pipeline
    from vllm_miner.mining.gate import graph_setup_no_mining
    from vllm_miner.plugin import memory

    runtime, settings, states, finished = startup
    settings(True)
    states.append(_state("o_proj", published=True, serves_from_published_weights=True))
    events = []

    def record(phase):
        assert finished == [True]
        assert gate._process_global_depth == 0
        events.append(phase)
        return True

    @contextlib.contextmanager
    def profiling_capture():
        assert gate._process_global_depth > 0
        events.append("mined capture")
        yield

    monkeypatch.setattr(envs, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", True)
    monkeypatch.setattr(graphs, "enabled", lambda: True)
    monkeypatch.setattr(graphs, "profiling_capture", profiling_capture)
    monkeypatch.setattr(prepare, "current_job", object)
    monkeypatch.setattr(prepare, "prepare_mining", lambda _, **__: record("mining warmup"))
    monkeypatch.setattr(pipeline, "warm_unmined_gemm", lambda _: record("fallback warmup"))
    monkeypatch.setattr(pipeline, "reserve_hit_signals", lambda: record("hit prime"))
    monkeypatch.setattr(graphs, "prime_moe_launches", lambda _: record("MoE prime"))
    monkeypatch.setattr(runtime, "_mining_recordable", lambda: True)
    monkeypatch.setattr(
        runtime, "_all_ranks_ready_for_profiling", lambda ready: ready and record("vote")
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(runtime, "mining_suspended_for_capture", lambda _: graph_setup_no_mining())
    monkeypatch.setattr(memory, "estimate_peak_mining_bytes", lambda: 0)
    nested = runtime._make_capture_model_wrapper(lambda _self, *, profile_only: 4096)
    profile = runtime._make_memory_profile_wrapper(
        "determine_available_memory", reserve_mining_memory=True
    )
    assert profile(lambda runner: nested(runner, profile_only=True))(object()) == 4096
    assert not runtime._profile_mining_ready.get()
    # Every warm-up and prime precedes the ranks' vote, and the vote the mined capture.
    assert events[-2:] == ["vote", "mined capture"]
    assert set(events[:-2]) == {"fallback warmup", "mining warmup", "hit prime", "MoE prime"}
