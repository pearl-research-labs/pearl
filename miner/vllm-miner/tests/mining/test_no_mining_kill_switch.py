"""``MINER_NO_MINING`` must stop mining work, not just the launches that credit
hashes.

Startup preparation skips every layer (``prepare.prepare_mining``) --
otherwise an operator who disabled mining still pays the GPU B-preparation
chain and the kernel warmup launches per layer, none of which credit
anything. Serving mines only inside captured CUDA graphs, whose capture
window the switch never opens (``graphs.enabled``); an eager forward
never mines. Layers stay FP10-encoded and serve on the FP8 fallback either
way: encoding happens at load, before any of this.

The preparation test carries a positive control, because "mining did not
happen" is the assertion a broken guard chain satisfies for free.
"""

import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import vllm_miner.mining.gate as gcs
from miner_base.protocol import Device
from miner_base.settings import MinerSettings
from pearl_gateway.blockchain_utils.zk_certificate import CertificateVersion
from pearl_gateway.comm.dataclasses import MiningJob
from vllm_miner import settings
from vllm_miner.b_side import prepare
from vllm_miner.layer_state import (
    LayerState,
    lookup_state,
    register_state,
    unregister_state,
)
from vllm_miner.mining import graphs, linear_op, pipeline
from vllm_miner.settings import RuntimeSettings

_N, _K = 128, 1024
_HEADER = bytes(range(80))


@pytest.fixture(autouse=True)
def pinned_settings(monkeypatch):
    """Pin the GPU runtime settings this suite reasons about."""
    monkeypatch.setattr(settings, "_settings", RuntimeSettings())


@pytest.fixture
def layer():
    """A registered, mineable, FP10-encoded layer with no context published yet."""
    weight = torch.zeros(_N, _K, dtype=torch.int8)
    state = LayerState(
        layer_name="test.mined.layer",
        layer_id=1,
        weight=weight,
        weight_scale=torch.ones(_N, _K // 8, dtype=torch.bfloat16),
        weight_cpu=weight,
        weight_scale_cpu=torch.ones(_N, _K // 8, dtype=torch.bfloat16),
        n=_N,
        k=_K,
        mineable=True,
        buffers=SimpleNamespace(),
        w_fp8=torch.zeros(_N, _K, dtype=torch.float8_e4m3fn),
        w_fp8_scale=torch.ones(1, _N, dtype=torch.float32),
    )
    register_state(state)
    yield state
    unregister_state(state)


def test_registry_rejects_duplicate_owners_without_removing_original(layer):
    duplicate_id = SimpleNamespace(weight=layer.weight.clone(), layer_id=layer.layer_id)
    with pytest.raises(RuntimeError, match="layer id"):
        register_state(duplicate_id)
    unregister_state(duplicate_id)
    assert lookup_state(layer.weight) is layer

    duplicate_pointer = SimpleNamespace(weight=layer.weight, layer_id=layer.layer_id + 10_000)
    with pytest.raises(RuntimeError, match="weight pointer"):
        register_state(duplicate_pointer)
    unregister_state(duplicate_pointer)
    assert lookup_state(layer.weight) is layer


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_apply_linear_rejects_non_bf16_before_dispatch(monkeypatch, dtype):
    lookup = Mock(side_effect=AssertionError("invalid dtype reached state lookup"))
    monkeypatch.setattr(linear_op, "lookup_state", lookup)
    x = torch.zeros(2, 8, dtype=dtype)
    weight = torch.zeros(4, 8, dtype=torch.int8)

    with pytest.raises(TypeError, match="requires bfloat16"):
        linear_op._apply_linear_impl(x, weight, None)
    with pytest.raises(TypeError, match="requires bfloat16"):
        linear_op._apply_linear_fake(x, weight, None)

    lookup.assert_not_called()


def test_apply_linear_rejects_non_bf16_bias_before_dispatch(monkeypatch):
    lookup = Mock(side_effect=AssertionError("invalid bias reached state lookup"))
    monkeypatch.setattr(linear_op, "lookup_state", lookup)
    x = torch.zeros(2, 8, dtype=torch.bfloat16)
    weight = torch.zeros(4, 8, dtype=torch.int8)
    bias = torch.zeros(4, dtype=torch.float32)

    with pytest.raises(TypeError, match="requires bfloat16 bias"):
        linear_op._apply_linear_impl(x, weight, bias)
    with pytest.raises(TypeError, match="requires bfloat16 bias"):
        linear_op._apply_linear_fake(x, weight, bias)

    lookup.assert_not_called()


def test_apply_linear_bf16_fallback_contract(monkeypatch):
    x = torch.zeros(2, 8, dtype=torch.bfloat16)
    weight = torch.zeros(4, 8, dtype=torch.int8)
    state = SimpleNamespace(
        k=8,
        weight=weight,
        w_fp8=object(),
        w_fp8_scale=object(),
    )
    fallback = Mock(return_value=torch.zeros(2, 4, dtype=torch.bfloat16))
    monkeypatch.setattr(linear_op, "lookup_state", lambda _weight: state)
    monkeypatch.setattr(linear_op, "_try_mine", lambda *_args: None)
    monkeypatch.setattr(linear_op, "fp8_fallback_gemm", fallback)

    output = linear_op._apply_linear_impl(x, weight, None)

    assert output.dtype == torch.bfloat16
    assert tuple(output.shape) == (2, 4)
    assert fallback.call_args.args[-1] == torch.bfloat16


def test_eager_forward_serves_unmined(layer, monkeypatch):
    """Mining runs only inside captured CUDA graphs: an eager forward (every
    forward under ``--enforce-eager``) declines before the mining pipeline, with
    mining on and a published context. ``pick_bucket`` is the first thing past
    the captured guard chain, so it doubles as a reach detector; the positive
    control records the same forward in a capture window."""
    reached: list[int] = []

    def reach_detector(m_tokens: int) -> None:
        reached.append(m_tokens)
        return None  # no bucket: the caller falls back without touching the GPU

    monkeypatch.setattr(linear_op, "pick_bucket", reach_detector)
    monkeypatch.setattr(settings, "_miner_settings", MinerSettings(no_mining=False))
    layer.job_ctx = SimpleNamespace(job=object())
    m_tokens = graphs.mined_buckets("dense")[0]
    x2d = torch.zeros(m_tokens, _K, dtype=torch.bfloat16)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert linear_op._try_mine(layer, x2d, None) is None
    assert reached == [], "an eager forward entered the mining pipeline"

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(graphs, "in_capture_window", lambda: True)
    assert linear_op._try_mine(layer, x2d, None) is None  # no bucket: unmined path
    assert reached == [m_tokens], "the captured guard chain blocked for some other reason"


def test_hit_signal_allocates_normal_tensors_during_inference_mode(monkeypatch):
    """Model loading may run under InferenceMode, but the consumer mutates the
    persistent signal from a normal worker thread."""
    modes: list[bool] = []

    class FakeConfig:
        def __init__(self, max_m, max_k):
            self.max_m = max_m
            self.max_k = max_k

    class FakeSignal:
        def __init__(self, cfg, device):
            modes.append(torch.is_inference_mode_enabled())
            self.cfg = cfg
            self.device = device

    monkeypatch.setitem(
        sys.modules,
        "pearl_gemm",
        SimpleNamespace(HitSignal=FakeSignal, HitSignalConfig=FakeConfig),
    )
    monkeypatch.setattr(pipeline, "_HIT_SIGNALS", {})

    with torch.inference_mode():
        acquired = pipeline.hit_signal_for(torch.device("cuda:0"))

    assert isinstance(acquired, FakeSignal)
    # Hit-signal buffers size to the largest k any committed tile can prove
    # (max_mineable_k across the 4x128 and 16x32 tiles), not the 4x128 tile alone.
    from vllm_miner.mining.lottery import max_mineable_k

    assert acquired.cfg.max_k == max_mineable_k()
    assert modes == [False]

    class PrimedLookupMustNotLock:
        def __enter__(self):
            raise AssertionError("primed hit-signal lookup reacquired construction lock")

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(pipeline, "_hit_signal_lock", PrimedLookupMustNotLock())
    assert pipeline.hit_signal_for(torch.device("cuda:0")) is acquired


def test_hit_signal_concurrent_first_access_constructs_once(monkeypatch):
    constructions = []

    class FakeConfig:
        def __init__(self, max_m, max_k):
            self.max_m = max_m
            self.max_k = max_k

    class FakeSignal:
        def __init__(self, cfg, device):
            constructions.append(object())
            self.cfg = cfg
            self.device = device

    monkeypatch.setitem(
        sys.modules,
        "pearl_gemm",
        SimpleNamespace(HitSignal=FakeSignal, HitSignalConfig=FakeConfig),
    )
    monkeypatch.setattr(pipeline, "_HIT_SIGNALS", {})
    start = threading.Barrier(9)
    results = []

    def acquire():
        start.wait()
        results.append(pipeline.hit_signal_for(torch.device("cuda:0")))

    threads = [threading.Thread(target=acquire) for _ in range(8)]
    for thread in threads:
        thread.start()
    start.wait()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()

    assert len(constructions) == 1
    assert len({id(signal) for signal in results}) == 1


@pytest.mark.parametrize(
    ("interrupt", "expected_launches", "expected_ready"),
    [
        (None, 2, True),
        ("process-gate", 1, False),
    ],
)
def test_pipeline_warmup_reports_completion_or_stops(
    monkeypatch, interrupt, expected_launches, expected_ready
):
    launched: list[object] = []

    class FakeEvent:
        def record(self):
            pass

        def synchronize(self):
            pass

    def launch_once(*_args, **_kwargs):
        launched.append(object())
        if interrupt == "process-gate":
            gcs.close_mining_admission()

    monkeypatch.setattr(gcs, "_admission_closed", False)
    monkeypatch.setattr(graphs, "layer_buckets", lambda _state: (256, 512))
    monkeypatch.setattr(pipeline, "activation_commit_leaf", lambda *_args: None)
    monkeypatch.setattr(pipeline, "_ready_variants", set())
    monkeypatch.setattr(pipeline, "_failed_variants", set())
    monkeypatch.setattr(pipeline, "hit_signal_for", lambda _device: object())
    monkeypatch.setattr(pipeline, "_launch_stages", launch_once)
    monkeypatch.setattr(pipeline.torch, "zeros", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(pipeline.torch.cuda, "Event", FakeEvent)
    state = SimpleNamespace(
        weight=SimpleNamespace(device="cuda:0"),
        buffers=object(),
        n=_N,
        k=_K,
        experts=0,
        top_k=0,
        swiglu=False,
        committed_device=Device.BLACKWELL,
        layer_name="test.mined.layer",
        layer_id=1,
        unmined_workspace=None,
    )

    ready = pipeline.warmup_layer_variants(state)

    assert len(launched) == expected_launches
    assert ready is expected_ready


def test_no_mining_stops_b_preparation_and_warmup(layer, monkeypatch):
    job = MiningJob(
        incomplete_header_bytes=_HEADER,
        target=100,
        cert_version=CertificateVersion.PLAIN_FP8,
    )
    prepared: list[LayerState] = []
    warmed: list[str] = []

    def fake_prepare(state: LayerState, prepare_job: MiningJob) -> object:
        assert prepare_job is job
        prepared.append(state)
        return SimpleNamespace(job=prepare_job)

    def fake_warmup(state):
        warmed.append(state.layer_name)
        return True

    monkeypatch.setattr(prepare, "prepare_layer", fake_prepare)
    monkeypatch.setattr(prepare, "warmup_layer_variants", fake_warmup)

    monkeypatch.setattr(settings, "_miner_settings", MinerSettings(no_mining=True))
    assert prepare.prepare_mining(job) is False

    assert prepared == [], "MINER_NO_MINING did not stop B preparation"
    assert warmed == [], "MINER_NO_MINING did not stop kernel warmup"

    monkeypatch.setattr(settings, "_miner_settings", MinerSettings(no_mining=False))
    assert prepare.prepare_mining(job) is True

    assert prepared == [layer], "preparation was blocked for some reason other than the switch"
    assert warmed == [layer.layer_name]


def test_no_mining_warmup_starts_no_cpu_b_helper(layer, monkeypatch):
    """The worker's warmup hook prepares nothing under MINER_NO_MINING and starts no CPU B
    helper, which would pin host buffers and GPU staging the memory estimate leaves out.
    With mining on, the same hook does start it (positive control)."""
    from vllm_miner.plugin import runtime

    started: list[object] = []
    manager = object()
    monkeypatch.setattr(runtime, "try_get_async_manager", lambda: manager)
    monkeypatch.setattr(runtime, "start_cpu_b_service", started.append)
    monkeypatch.setattr(prepare, "prepare_layer", lambda state, job: SimpleNamespace(job=job))
    monkeypatch.setattr(prepare, "warmup_layer_variants", lambda state: True)
    monkeypatch.setattr(prepare, "current_job", lambda: None)

    monkeypatch.setattr(settings, "_miner_settings", MinerSettings(no_mining=True))
    assert runtime._prepare_mining() is False
    assert started == [], "MINER_NO_MINING still started the CPU B helper"

    monkeypatch.setattr(settings, "_miner_settings", MinerSettings(no_mining=False))
    monkeypatch.setattr(graphs, "enabled", lambda: True)
    runtime._prepare_mining()
    assert started == [manager]
