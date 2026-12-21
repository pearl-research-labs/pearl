import contextlib
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from miner_base.settings import MinerSettings
from vllm_miner.plugin import runtime


def test_init_async_manager_honors_env_rpc_transport(monkeypatch):
    from vllm_miner import settings as settings_module

    manager = Mock()
    manager.started = True
    constructor = Mock(return_value=manager)
    monkeypatch.setattr(runtime, "AsyncLoopManager", constructor)
    monkeypatch.setattr(runtime, "_async_manager", None)
    monkeypatch.setattr(runtime, "_runtime_poisoned", False)
    monkeypatch.setattr(settings_module, "_miner_settings", None)
    monkeypatch.setenv("MINER_RPC_TRANSPORT", "tcp")
    monkeypatch.setenv("MINER_RPC_HOST", "gateway.internal")
    monkeypatch.setenv("MINER_RPC_PORT", "18445")

    runtime.init_async_manager()

    rpc_config, settings = constructor.call_args.args
    assert rpc_config.transport == "tcp"
    assert rpc_config.host == "gateway.internal"
    assert rpc_config.port == 18445
    manager.start.assert_called_once_with()
    assert settings_module.miner_settings() is settings


def test_concurrent_initializers_publish_exactly_one_manager(monkeypatch):
    entered_start = threading.Event()
    second_attempting_lock = threading.Event()
    release_start = threading.Event()
    manager = Mock(started=False)

    class ObservedLifecycleLock:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._count_lock = threading.Lock()
            self._attempts = 0

        def __enter__(self):
            with self._count_lock:
                self._attempts += 1
                if self._attempts == 2:
                    second_attempting_lock.set()
            self._lock.acquire()
            return self

        def __exit__(self, *_exc_info) -> None:
            self._lock.release()

    def start() -> None:
        entered_start.set()
        assert release_start.wait(timeout=5)
        manager.started = True

    manager.start.side_effect = start
    constructor = Mock(return_value=manager)
    monkeypatch.setattr(runtime, "AsyncLoopManager", constructor)
    monkeypatch.setattr(runtime, "_lifecycle_lock", ObservedLifecycleLock())
    monkeypatch.setattr(runtime, "_async_manager", None)
    monkeypatch.setattr(runtime, "_runtime_poisoned", False)
    monkeypatch.setattr(runtime, "_runtime_startup_disabled", False)

    errors: list[BaseException] = []

    def initialize() -> None:
        try:
            runtime.init_async_manager(MinerSettings(no_gateway=True))
        except BaseException as exc:
            errors.append(exc)

    first = threading.Thread(target=initialize)
    second = threading.Thread(target=initialize)
    first.start()
    assert entered_start.wait(timeout=5)
    second.start()
    assert second_attempting_lock.wait(timeout=5), "second initializer never attempted startup"
    assert constructor.call_count == 1
    release_start.set()
    first.join(timeout=5)
    second.join(timeout=5)

    assert not errors
    assert not first.is_alive() and not second.is_alive()
    assert constructor.call_count == 1
    manager.start.assert_called_once_with()
    assert runtime._async_manager is manager


def test_init_replaces_a_cleanly_stopped_runtime_for_wake(monkeypatch):
    stopped = Mock(started=False)
    replacement = Mock(started=True)
    constructor = Mock(return_value=replacement)
    monkeypatch.setattr(runtime, "_async_manager", stopped)
    monkeypatch.setattr(runtime, "_runtime_poisoned", False)
    monkeypatch.setattr(runtime, "AsyncLoopManager", constructor)

    runtime.init_async_manager()

    assert runtime._async_manager is replacement
    replacement.start.assert_called_once_with()


@pytest.mark.parametrize(
    ("producer_idle", "continuation_idle", "expected"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_gpu_runtime_release_waits_for_memory_safety(
    monkeypatch, producer_idle, continuation_idle, expected
):
    now = [100.0]
    producer_timeout = []
    continuation_timeout = []

    def wait_for_producers(timeout):
        producer_timeout.append(timeout)
        now[0] += 0.25
        return producer_idle

    def wait_for_continuations(timeout):
        continuation_timeout.append(timeout)
        return continuation_idle

    monkeypatch.setattr(runtime.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(runtime, "wait_for_mining_producers_idle", wait_for_producers)
    monkeypatch.setattr(
        "vllm_miner.mining.pipeline.wait_for_mining_continuations_idle",
        wait_for_continuations,
    )

    safe, error = runtime.wait_for_gpu_runtime_quiesced(1.0)

    assert safe is expected
    assert (error is None) is expected
    assert producer_timeout == [1.0]
    assert continuation_timeout == ([] if not producer_idle else [pytest.approx(0.75)])


def test_delete_state_poisons_when_safety_query_raises(monkeypatch):
    manager = Mock()
    monkeypatch.setattr(runtime, "_async_manager", manager)
    monkeypatch.setattr(runtime, "_runtime_poisoned", False)
    monkeypatch.setattr(
        runtime,
        "wait_for_gpu_runtime_quiesced",
        Mock(side_effect=RuntimeError("CUDA query failed")),
    )

    with pytest.raises(RuntimeError, match="CUDA query failed"):
        runtime.delete_state()

    manager.stop.assert_called_once_with(wait_for_submissions=False)
    assert runtime._async_manager is manager
    assert runtime._runtime_poisoned


def test_teardown_resets_only_the_loaded_launch_modules(monkeypatch):
    resets = []
    for name in ("decode_pad", "ep_dispatch"):
        module = ModuleType(f"vllm_miner.moe.{name}")
        module.reset = lambda name=name: resets.append(name)
        monkeypatch.setitem(sys.modules, f"vllm_miner.moe.{name}", module)
    monkeypatch.delitem(sys.modules, "vllm_miner.moe.decode_pad_down", raising=False)
    runtime._reset_loaded_launch_caches()
    assert resets == ["decode_pad", "ep_dispatch"]


# --- vLLM worker hooks -------------------------------------------------------------------------


@contextlib.contextmanager
def _capture_scope(_entry_point: str):
    from vllm_miner.mining.gate import graph_setup_no_mining

    with graph_setup_no_mining():
        yield


def _worker_class() -> type[object]:
    from vllm.v1.worker.gpu_worker import Worker

    return Worker


def _is_wrapped(cls: type[object], method_name: str) -> bool:
    return bool(getattr(getattr(cls, method_name), "_pearl_wrapped_once", False))


def _gate_raised() -> bool:
    from vllm_miner.mining import gate

    return gate._process_global_depth > 0


def test_profile_only_and_real_captures_both_run_under_the_capture_gate(monkeypatch):
    """vLLM's profile_cudagraph_memory re-enters capture_model(profile_only=True)
    under the memory-profile gate; the real capture raises it as well."""
    from vllm_miner.plugin import runtime

    events = []
    monkeypatch.setattr(runtime, "mining_suspended_for_capture", _capture_scope)

    def original(_self, *, profile_only=False):
        events.append(("capture", profile_only, _gate_raised()))
        return 7

    wrapped = runtime._make_capture_model_wrapper(original)
    assert wrapped(object(), profile_only=True) == 7
    assert events == [("capture", True, True)]
    assert wrapped(object()) == 7
    assert events == [("capture", True, True), ("capture", False, True)]


def test_worker_phase_hooks_gate_profiling_but_not_warmup(monkeypatch):
    from vllm_miner.mining.gate import gpu_mining_producer, open_mining_admission
    from vllm_miner.plugin import runtime

    observed: list[tuple[str, bool, bool]] = []
    open_mining_admission()

    def record(phase):
        def original(_self):
            with gpu_mining_producer() as admitted:
                observed.append((phase, _gate_raised(), admitted))
            return 0

        return original

    worker_cls = _worker_class()
    monkeypatch.setattr(worker_cls, "determine_available_memory", record("profile"))
    monkeypatch.setattr(worker_cls, "compile_or_warm_up_model", record("warmup"))
    monkeypatch.setattr(runtime, "mining_suspended_for_capture", _capture_scope)
    monkeypatch.setattr(runtime, "_prepare_mining", lambda: record("ready")(None))

    runtime._install_worker_hooks()
    worker = object.__new__(worker_cls)
    worker.determine_available_memory()
    worker.compile_or_warm_up_model()

    assert observed == [
        ("profile", True, False),
        ("warmup", False, True),
        ("ready", False, True),
    ]


def test_worker_hooks_wrap_the_runner_and_worker():
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm_miner.plugin.runtime import _install_worker_hooks

    _install_worker_hooks()

    for method_name in ("capture_model", "profile_cudagraph_memory", "profile_run"):
        assert _is_wrapped(GPUModelRunner, method_name), method_name
    for method_name in (
        "determine_available_memory",
        "compile_or_warm_up_model",
        "shutdown",
        "sleep",
        "wake_up",
        "reload_weights",
    ):
        assert _is_wrapped(_worker_class(), method_name), method_name


def test_worker_shutdown_runs_native_cleanup_after_admission_close_failure(monkeypatch):
    events = []
    from vllm_miner.plugin import runtime

    def fail_admission_close():
        events.append("close-admission")
        raise RuntimeError("close failed")

    monkeypatch.setattr(runtime, "close_mining_admission", fail_admission_close)
    monkeypatch.setattr(runtime, "delete_state", lambda: events.append("delete-state"))
    monkeypatch.setattr(runtime, "clear_state_registry", lambda: events.append("clear-registry"))
    wrapped = runtime._make_worker_shutdown_wrapper(
        lambda _self: events.append("native-shutdown") or "stopped"
    )

    with pytest.raises(RuntimeError, match="close failed"):
        wrapped(object())

    assert events == [
        "close-admission",
        "delete-state",
        "clear-registry",
        "native-shutdown",
    ]


def test_worker_shutdown_preserves_native_failure_after_mining_failure(monkeypatch):
    from vllm_miner.plugin import runtime

    events = []

    def fail_mining_cleanup():
        events.append("delete-state")
        raise RuntimeError("mining cleanup failed")

    def fail_native_cleanup(_self):
        events.append("native-shutdown")
        raise ValueError("native cleanup failed")

    monkeypatch.setattr(runtime, "delete_state", fail_mining_cleanup)
    monkeypatch.setattr(runtime, "clear_state_registry", lambda: events.append("clear-registry"))
    wrapped = runtime._make_worker_shutdown_wrapper(fail_native_cleanup)

    with pytest.raises(ValueError, match="native cleanup failed"):
        wrapped(object())

    assert events == ["delete-state", "clear-registry", "native-shutdown"]


def test_worker_memory_profile_wrapper_uses_the_hard_gate(monkeypatch):
    from vllm_miner.mining.gate import gpu_mining_producer
    from vllm_miner.plugin import runtime

    observed: list[tuple[bool, bool]] = []

    def original(_self):
        with gpu_mining_producer() as admitted:
            observed.append((_gate_raised(), admitted))
        return "profiled"

    monkeypatch.setattr(runtime, "mining_suspended_for_capture", _capture_scope)
    wrapped = runtime._make_profile_wrapper("determine_available_memory")(original)

    assert wrapped(object()) == "profiled"
    assert observed == [(True, False)]


@pytest.mark.parametrize(("available", "reserve", "expected"), [(1000, 400, 600), (100, 400, 0)])
def test_worker_memory_profile_reserves_bounded_mining_work(
    monkeypatch, available, reserve, expected
):
    from vllm_miner.plugin import runtime

    monkeypatch.setattr(runtime, "mining_suspended_for_capture", _capture_scope)
    monkeypatch.setattr(runtime, "estimate_peak_mining_bytes", lambda: reserve)
    wrapped = runtime._make_available_memory_wrapper(lambda _self: available)

    assert wrapped(object()) == expected


def test_capture_timeout_refuses_to_call_vllm_capture(monkeypatch):
    """A quiescence deadline is a capture-safety failure, not a warning."""
    import vllm_miner.mining.gate as gate
    from vllm_miner.plugin import runtime

    events: list[object] = []

    def never_idle(timeout: float) -> bool:
        events.append(("wait", timeout, _gate_raised()))
        return False

    def original(_self):
        events.append("capture")

    monkeypatch.setattr(gate, "_producer_permanently_suspended", False)
    monkeypatch.setattr(gate, "wait_for_mining_producers_idle", never_idle)

    wrapped = runtime._make_capture_model_wrapper(original)
    with pytest.raises(TimeoutError, match="vLLM CUDA-graph capture"):
        wrapped(object())

    assert events == [
        ("wait", 60.0, True),
    ]
    assert not _gate_raised()
    assert gate._producer_permanently_suspended
    with gate.gpu_mining_producer() as admitted:
        assert not admitted


def test_worker_warmup_wrapper_prepares_mining_after_warmup(monkeypatch):
    from vllm_miner.plugin.runtime import _make_worker_warmup_wrapper

    events: list[str] = []
    monkeypatch.setattr(
        "vllm_miner.plugin.runtime._prepare_mining", lambda: events.append("prepare")
    )

    def original(_self):
        events.append("warmup")
        return "done"

    wrapped = _make_worker_warmup_wrapper(original)
    assert wrapped(object()) == "done"
    assert events == ["warmup", "prepare"]


@pytest.mark.parametrize("mineable", [True, False])
def test_eager_worker_skips_mining_preparation(monkeypatch, mineable):
    """A worker that captures no CUDA graphs (``--enforce-eager``) never mines: its
    warm-up prepares no B and warms no kernel, logs that mining is disabled when it holds
    a mineable layer, and serving continues unmined."""
    from vllm_miner.b_side import prepare
    from vllm_miner.mining import graphs
    from vllm_miner.plugin import runtime

    warnings: list[str] = []
    monkeypatch.setattr(graphs, "_captures_graphs", False)
    monkeypatch.setattr(runtime, "miner_settings", lambda: SimpleNamespace(no_mining=False))
    monkeypatch.setattr(runtime, "all_states", lambda: [SimpleNamespace(mineable=mineable)])
    monkeypatch.setattr(
        prepare, "prepare_mining", lambda *_args: pytest.fail("eager worker prepared mining")
    )
    monkeypatch.setattr(runtime, "_LOGGER", SimpleNamespace(warning=warnings.append))

    assert runtime._prepare_mining() is False
    assert len(warnings) == int(mineable)
    assert all("Mining disabled" in message for message in warnings)


def test_graph_replay_capture_prepares_b_then_records_inside_the_window(monkeypatch):
    # Imported before hit_signal_for is patched: lps binds pipeline.hit_signal_for at import.
    import vllm_miner.moe.decode_pad  # noqa: F401
    from vllm_miner.mining import graphs
    from vllm_miner.plugin import runtime

    events = []
    monkeypatch.setattr(graphs, "enabled", lambda: True)
    monkeypatch.setattr(graphs, "_install_capture_end_hooks", lambda: None)
    monkeypatch.setattr("vllm_miner.mining.pipeline.hit_signal_for", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(runtime, "mining_suspended_for_capture", _capture_scope)
    monkeypatch.setattr(runtime, "_prepare_mining", lambda: events.append("prepare"))

    def original(_self, *, profile_only=False):
        events.append(("capture", profile_only, graphs.in_capture_window()))

    wrapped = runtime._make_capture_model_wrapper(original)
    wrapped(object(), profile_only=True)
    wrapped(object())
    # The memory-profile capture records the unmined path.
    assert events == [("capture", True, False), "prepare", ("capture", False, True)]
    assert not graphs.in_capture_window()
