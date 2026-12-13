"""Teardown, reload-latch, capture-manifest, fail-closed publication, eviction and checkpoint-row
regressions (CPU)."""

import sys
import threading
from concurrent.futures import Future
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from vllm_miner import graph_hooks, graph_replay, job_prep, runtime
from vllm_miner.checkpoint_planes import CheckpointLinearRows, _requant_ue8m0_cpu
from vllm_miner.engine_lifecycle import _make_collective_rpc_wrapper, worker_refusal
from vllm_miner.state import LayerState, evict_resident_planes

# --- engine_lifecycle: a failed pause releases the reload latch ---------------------------------


def _engine(pause_future: Future):
    events = []
    engine = SimpleNamespace(model_executor=SimpleNamespace(is_sleeping=False))
    engine.is_scheduler_paused = lambda: False
    engine.pause_scheduler = lambda **kwargs: pause_future
    engine.resume_scheduler = lambda: events.append("resume")
    return engine, events


def _rpc(events):
    def original(_self, method, timeout=None, args=(), kwargs=None):
        if method is worker_refusal:
            return [None]
        events.append("reload")
        return ["ok"]

    return original


def test_a_failed_pause_releases_the_reload_latch():
    failed = Future()
    engine, events = _engine(failed)
    wrapped = _make_collective_rpc_wrapper(_rpc(events))

    pending = wrapped(engine, "reload_weights")
    failed.set_exception(RuntimeError("pause failed"))
    with pytest.raises(RuntimeError, match="pause failed"):
        pending.result()
    assert getattr(engine, "_pearl_reload_future", None) is None
    assert events == []

    engine.pause_scheduler = lambda **kwargs: None
    assert wrapped(engine, "reload_weights") == ["ok"]
    assert events == ["reload", "resume"]


def test_a_failed_reload_keeps_the_latch():
    paused = Future()
    engine, _ = _engine(paused)

    def failing(_self, method, *args):
        if method is worker_refusal:
            return [None]
        raise RuntimeError("reload failed")

    pending = _make_collective_rpc_wrapper(failing)(engine, "reload_weights")
    paused.set_result(None)
    with pytest.raises(RuntimeError, match="reload failed"):
        pending.result()
    assert engine._pearl_reload_future is pending


# --- graph_hooks: a capture never leaves launches in the thread's manifest ----------------------


def _manifest_length() -> int:
    return graph_replay.begin_capture_manifest()


def test_a_failed_capture_leaks_no_launches_into_the_next():
    owner = SimpleNamespace()
    before = _manifest_length()

    def failing(_owner):
        graph_replay.record_captured_launch(7, 3)
        raise RuntimeError("capture failed")

    with pytest.raises(RuntimeError, match="capture failed"):
        graph_hooks._capture(failing, owner, "d0", True, (), {})
    assert _manifest_length() == before

    def capturing(_owner):
        graph_replay.record_captured_launch(8, 5)
        return "graph"

    assert graph_hooks._capture(capturing, owner, "d1", True, (), {}) == "graph"
    assert graph_hooks._manifest(owner, "d1") == ((8, 5),)
    assert graph_hooks._manifest(owner, "d0") == ()
    assert _manifest_length() == before


# --- job_prep: a half-rewritten B'-serving layer fails every later step -------------------------


class _FailingLayer:
    layer_id = 0
    layer_name = "layer0"
    unmined_workspace = object()

    def __init__(self):
        self.mineable = True
        self.lock = threading.Lock()

    def disable_mining(self, reason):
        self.mineable = False


def test_a_failed_in_place_rewrite_fails_every_later_step(monkeypatch):
    lps = ModuleType("vllm_miner.lps")
    lps.admitted_layers = lambda states: set()
    monkeypatch.setitem(sys.modules, "vllm_miner.lps", lps)
    monkeypatch.setattr(job_prep, "_corruption_seen", False)
    monkeypatch.setattr(job_prep, "_published_job", None)
    layer = _FailingLayer()
    jobs = iter([object(), object()])
    monkeypatch.setattr(job_prep, "current_job", lambda: next(jobs))
    monkeypatch.setattr(job_prep, "all_states", lambda: [layer])
    monkeypatch.setattr(job_prep, "any_cpu_prepared_waiting", lambda: False)

    def upload_fails(state, job):
        raise RuntimeError("upload failed")

    monkeypatch.setattr(job_prep, "current_context", upload_fails)
    with pytest.raises(RuntimeError, match="partly rewritten"):
        job_prep.publish_live_job()
    assert not layer.mineable
    # The layer is no longer mineable, so the loop would skip it: the flag still fails the step.
    with pytest.raises(RuntimeError, match="partly rewritten"):
        job_prep.publish_live_job()
    # A runtime whose registered layers are all intact publishes again.
    monkeypatch.setattr(job_prep, "all_states", lambda: [])
    monkeypatch.setattr(job_prep, "current_job", lambda: None)
    job_prep.publish_live_job()


# --- runtime teardown: LPS caches and the retain pool are released ------------------------------


def test_teardown_resets_only_the_loaded_launch_modules(monkeypatch):
    resets = []
    for name in ("lps", "zero_pad", "dispatch_pack"):
        module = ModuleType(f"vllm_miner.{name}")
        module.reset = lambda name=name: resets.append(name)
        monkeypatch.setitem(sys.modules, f"vllm_miner.{name}", module)
    monkeypatch.delitem(sys.modules, "vllm_miner.w2_lps", raising=False)
    runtime._reset_loaded_launch_caches()
    assert resets == ["lps", "zero_pad", "dispatch_pack"]


def test_teardown_joins_the_retain_pool(monkeypatch):
    monkeypatch.setattr(job_prep, "_retain_pool", None)
    released = threading.Event()
    pool = job_prep.ThreadPoolExecutor(max_workers=1)
    pool.submit(released.wait, 5.0)
    monkeypatch.setattr(job_prep, "_retain_pool", pool)
    threading.Timer(0.05, released.set).start()
    job_prep.shutdown_retain_pool()
    assert job_prep._retain_pool is None
    assert released.is_set()
    job_prep.shutdown_retain_pool()


# --- state: eviction rewrites the registered parameters' metadata -------------------------------


def test_eviction_keeps_every_parameter_alias_in_bounds():
    n, k = 64, 128
    weight = torch.ones(n, k, dtype=torch.int8)
    weight_scale = torch.ones(n, k // 8, dtype=torch.bfloat16)
    state = LayerState(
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
    state.plane_aliases = params
    evict_resident_planes(state)
    assert not state.planes_resident
    for tensor in (state.weight, state.weight_scale, *params):
        storage = tensor.untyped_storage()
        assert tensor.stride() == (0, 0)
        assert storage.nbytes() == tensor.element_size()
        tensor.sum()  # every element maps to the one remaining element
    assert params[0].shape == (n, k) and params[1].shape == (n, k // 8)


# --- checkpoint_planes: slice normalization and partial UE8M0 blocks ----------------------------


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
