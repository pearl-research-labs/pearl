"""Pearl ownership of vLLM worker sleep, wake-up and weight reload, and the engine-side
scheduler and cache boundary around checkpoint reloads and weight-rewrite refusals."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch
from vllm_miner.mining import gate
from vllm_miner.mining.gate import (
    gpu_mining_producer,
    mining_attempt,
    open_mining_admission,
    resume_mining_producers,
)
from vllm_miner.plugin import runtime
from vllm_miner.plugin.engine_sleep import (
    _make_collective_rpc_wrapper,
    _make_sleep_wrapper,
    worker_refusal,
)
from vllm_miner.settings import miner_settings, set_miner_settings

DEVICE = torch.device("cuda", 0)
_DISABLE_MINING = runtime.disable_mining_after_runtime_failure


@pytest.fixture
def owner(monkeypatch):
    pointers = {(1, "weight"): 101, (1, "buffers.b_prime"): 202}
    disabled = []
    monkeypatch.setattr(runtime, "_state_pointers", lambda: dict(pointers))
    monkeypatch.setattr(runtime, "wait_for_gpu_runtime_quiesced", lambda _timeout: (True, None))
    monkeypatch.setattr(runtime, "all_states", lambda: [])
    monkeypatch.setattr(runtime, "disable_mining_after_runtime_failure", disabled.append)
    yield runtime.PearlWorkerLifecycle(), pointers, disabled
    resume_mining_producers()


def _admitted() -> bool:
    with gpu_mining_producer() as admitted:
        return admitted


def test_level_one_sleep_holds_producers_until_every_tag_wakes(owner):
    lifecycle, _pointers, disabled = owner

    lifecycle.before_sleep(1)
    assert not _admitted()
    assert gate._producers_suspended
    lifecycle.after_wake(["weights"])
    assert not _admitted()
    lifecycle.after_wake(["kv_cache"])

    assert _admitted()
    assert not gate._producers_suspended
    assert disabled == []


def test_wake_without_tags_wakes_everything(owner):
    lifecycle, _pointers, _disabled = owner

    lifecycle.before_sleep(1)
    lifecycle.after_wake(None)

    assert _admitted()


def test_second_sleep_inside_an_open_interval_is_rejected(owner):
    lifecycle, _pointers, _disabled = owner

    lifecycle.before_sleep(1)
    with pytest.raises(RuntimeError, match="already open"):
        lifecycle.before_sleep(1)

    assert not _admitted()


def test_quiesce_timeout_disables_mining_and_keeps_producers_out(owner, monkeypatch):
    lifecycle, _pointers, disabled = owner
    monkeypatch.setattr(
        runtime,
        "wait_for_gpu_runtime_quiesced",
        lambda _timeout: (False, "mining GPU work did not quiesce"),
    )

    with pytest.raises(TimeoutError, match="did not quiesce"):
        lifecycle.before_sleep(1)

    assert not _admitted()
    assert disabled == ["vLLM sleep failed"]


def test_moved_storage_disables_mining_but_wake_up_succeeds(owner):
    lifecycle, pointers, disabled = owner

    lifecycle.before_sleep(1)
    pointers[(1, "buffers.b_prime")] = 303
    lifecycle.after_wake(["weights"])
    lifecycle.after_wake(["kv_cache"])

    assert not _admitted()
    assert len(disabled) == 1 and "buffers.b_prime" in disabled[0]


def test_failed_lifecycle_passes_later_intervals_through(owner):
    lifecycle, _pointers, disabled = owner

    lifecycle.fail("vLLM sleep failed")
    lifecycle.before_sleep(1)
    lifecycle.after_wake(None)

    assert disabled == ["vLLM sleep failed"]


def test_a_stray_wake_and_an_unsupported_level_leave_admission_open(owner):
    lifecycle, _pointers, disabled = owner

    lifecycle.after_wake(None)
    with pytest.raises(ValueError, match="sleep level 3"):
        lifecycle.before_sleep(3)

    assert _admitted()
    assert disabled == []


@pytest.mark.parametrize("registered", [False, True], ids=["no_state", "state"])
def test_weight_rewrites_are_refused_only_while_a_state_is_registered(
    owner, monkeypatch, registered
):
    lifecycle, _pointers, disabled = owner
    monkeypatch.setattr(runtime, "all_states", lambda: [object()] if registered else [])

    if registered:
        with pytest.raises(RuntimeError, match="rewrites weights"):
            lifecycle.before_sleep(2)
        with pytest.raises(RuntimeError, match="rewrites weights"):
            runtime.refuse_weight_rewrite("reload_weights")
        assert _admitted()
    else:
        lifecycle.before_sleep(2)
        lifecycle.after_wake(None)
        runtime.refuse_weight_rewrite("reload_weights")
    assert disabled == []


@pytest.fixture
def fresh_breaker(monkeypatch):
    monkeypatch.setattr(gate, "_BREAKER", gate.DeviceCircuitBreaker())


@pytest.mark.parametrize("trip", ["oom", "disabled"])
def test_a_tripped_device_breaker_survives_a_sleep_interval(owner, fresh_breaker, trip):
    lifecycle, _pointers, disabled = owner
    if trip == "oom":
        gate.report_device_oom(DEVICE)
    else:
        gate.disable_device_mining(DEVICE, "kernel fault")

    lifecycle.before_sleep(1)
    lifecycle.after_wake(None)

    # Process admission reopens; the device breaker still keeps this GPU out.
    assert _admitted()
    assert not mining_attempt(DEVICE)
    assert disabled == []


@pytest.fixture
def real_runtime_failure(monkeypatch):
    """Route lifecycle failures to the real runtime kill switch and undo it afterwards."""
    settings = miner_settings()
    monkeypatch.setattr(runtime, "_runtime_startup_disabled", False)
    monkeypatch.setattr(runtime, "disable_mining_after_runtime_failure", _DISABLE_MINING)
    yield
    set_miner_settings(settings)
    open_mining_admission()


def test_runtime_failure_inside_the_interval_keeps_mining_off_after_wake(
    owner, fresh_breaker, real_runtime_failure
):
    lifecycle, _pointers, _disabled = owner

    lifecycle.before_sleep(1)
    with mining_attempt(DEVICE) as attempt:
        assert attempt
        runtime.disable_mining_after_runtime_failure("mined launch failed")
    lifecycle.after_wake(None)

    assert miner_settings().no_mining
    assert not _admitted()


# --- engine_lifecycle ---------------------------------------------------------------------------


def _engine(*, paused: bool, sleeping: bool = False, pause_result=None):
    events = []
    engine = SimpleNamespace(model_executor=SimpleNamespace(is_sleeping=sleeping))
    engine.is_scheduler_paused = lambda: paused
    engine.pause_scheduler = lambda **kwargs: events.append(("pause", kwargs)) or pause_result
    engine.resume_scheduler = lambda: events.append("resume")
    return engine, events


def _rpc(events, result=("ok",), refusals=(None, None)):
    """An executor RPC: the refusal probe answers per worker; reload records itself."""

    def original(_self, method, timeout=None, args=(), kwargs=None):
        if method is worker_refusal:
            return list(refusals)
        events.append(("rpc", method, timeout, args, kwargs))
        return list(result)

    return original


def _fail(_self, method, *_args):
    if method is worker_refusal:
        return [None]
    raise RuntimeError("reload failed")


def test_idle_standalone_reload_pauses_clears_cache_and_resumes():
    engine, events = _engine(paused=False)
    wrapped = _make_collective_rpc_wrapper(_rpc(events))

    assert wrapped(engine, "reload_weights", 9.0, (1,), {"x": 2}) == ["ok"]
    assert events == [
        ("pause", {"mode": "abort", "clear_cache": True}),
        ("rpc", "reload_weights", 9.0, (1,), {"x": 2}),
        "resume",
    ]


def test_a_refused_reload_fails_before_any_request_is_aborted():
    engine, events = _engine(paused=False)
    wrapped = _make_collective_rpc_wrapper(_rpc(events, refusals=(None, "Pearl refuses")))

    with pytest.raises(RuntimeError, match="Pearl refuses"):
        wrapped(engine, "reload_weights")
    assert events == []


def test_active_reload_waits_asynchronously_for_engine_idle():
    pause_future = Future()
    engine, events = _engine(paused=False, pause_result=pause_future)
    wrapped = _make_collective_rpc_wrapper(_rpc(events))

    reload_result = wrapped(engine, "reload_weights")
    assert isinstance(reload_result, Future)
    assert not reload_result.done()
    assert not reload_result.cancel()
    assert not reload_result.cancelled()
    assert not any(event[0] == "rpc" for event in events if isinstance(event, tuple))
    with pytest.raises(RuntimeError, match="already waiting"):
        wrapped(engine, "reload_weights")

    pause_future.set_result(None)

    assert reload_result.result() == ["ok"]
    assert events[-1] == "resume" and events[-2][0] == "rpc"
    assert not hasattr(engine, "_pearl_reload_future")


@pytest.mark.parametrize("deferred", [False, True], ids=["idle", "deferred"])
def test_reload_failure_leaves_scheduler_paused(deferred):
    """A deferred failure also stays latched on the engine."""
    pause_future = Future() if deferred else None
    engine, events = _engine(paused=False, pause_result=pause_future)
    wrapped = _make_collective_rpc_wrapper(_fail)

    if deferred:
        reload_result = wrapped(engine, "reload_weights")
        pause_future.set_result(None)
        with pytest.raises(RuntimeError, match="reload failed"):
            reload_result.result()
        assert engine._pearl_reload_future is reload_result
    else:
        with pytest.raises(RuntimeError, match="reload failed"):
            wrapped(engine, "reload_weights")
    assert "resume" not in events


def test_level_zero_pause_is_cleared_but_preserved_after_reload():
    engine, events = _engine(paused=True)
    wrapped = _make_collective_rpc_wrapper(_rpc(events))

    assert wrapped(engine, "reload_weights") == ["ok"]
    assert events == [
        ("pause", {"mode": "abort", "clear_cache": True}),
        ("rpc", "reload_weights", None, (), None),
    ]


def test_deep_sleep_reload_preserves_external_scheduler_pause():
    engine, events = _engine(paused=True, sleeping=True)
    wrapped = _make_collective_rpc_wrapper(_rpc(events))

    assert wrapped(engine, "reload_weights") == ["ok"]
    assert events == [("rpc", "reload_weights", None, (), None)]


@pytest.mark.parametrize("refusal", [None, "Pearl refuses"], ids=["allowed", "refused"])
def test_a_level_two_sleep_is_refused_before_the_engine_pauses(refusal):
    events = []

    class Engine:
        def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
            events.append(("probe", args))
            return [None, refusal]

    def sleep(_self, level=1, *args, **kwargs):
        events.append(("sleep", level, args, kwargs))

    wrapped = _make_sleep_wrapper(sleep)
    wrapped(Engine(), 1, mode="wait")
    assert events == [("sleep", 1, (), {"mode": "wait"})]
    events.clear()
    if refusal is None:
        wrapped(Engine(), 2)
        assert events == [("probe", ("sleep(level=2)",)), ("sleep", 2, (), {})]
    else:
        with pytest.raises(RuntimeError, match=refusal):
            wrapped(Engine(), 2)
        assert events == [("probe", ("sleep(level=2)",))]


def test_a_failed_pause_releases_the_reload_latch():
    failed = Future()
    engine, events = _engine(paused=False, pause_result=failed)
    wrapped = _make_collective_rpc_wrapper(_rpc(events, refusals=(None,)))

    pending = wrapped(engine, "reload_weights")
    failed.set_exception(RuntimeError("pause failed"))
    with pytest.raises(RuntimeError, match="pause failed"):
        pending.result()
    assert getattr(engine, "_pearl_reload_future", None) is None
    assert all(event[0] == "pause" for event in events)  # no reload, no resume

    events.clear()
    engine.pause_scheduler = lambda **kwargs: None
    assert wrapped(engine, "reload_weights") == ["ok"]
    assert events == [("rpc", "reload_weights", None, (), None), "resume"]


# --- worker hooks ------------------------------------------------------------------------------


def _worker_class() -> type[object]:
    from vllm.v1.worker.gpu_worker import Worker

    return Worker


class _RecordingLifecycle:
    def __init__(self, events: list) -> None:
        self.events = events

    def before_sleep(self, level):
        self.events.append(("before-sleep", level))

    def after_wake(self, tags):
        self.events.append(("after-wake", tags))

    def fail(self, operation):
        self.events.append(("fail", operation))


def _patch_worker_lifecycle(monkeypatch, events, *, sleep=None, wake=None):
    from vllm_miner.plugin import runtime

    worker_cls = _worker_class()
    monkeypatch.setattr(
        worker_cls,
        "sleep",
        sleep or (lambda _self, level=1: events.append(("sleep", level)) or "slept"),
    )
    monkeypatch.setattr(
        worker_cls,
        "wake_up",
        wake or (lambda _self, tags=None: events.append(("wake", tags)) or "woke"),
    )
    monkeypatch.setattr(
        worker_cls,
        "reload_weights",
        lambda _self, *args, **kwargs: events.append(("reload", args, kwargs)) or "loaded",
    )
    monkeypatch.setattr(runtime, "_SLEEP", _RecordingLifecycle(events))
    monkeypatch.setattr(runtime, "refuse_weight_rewrite", lambda op: events.append(("refuse?", op)))
    return object.__new__(worker_cls)


def test_worker_sleep_wake_reload_hooks_use_the_lifecycle_owner(monkeypatch):
    from vllm_miner.plugin import runtime

    events = []
    worker = _patch_worker_lifecycle(monkeypatch, events)
    runtime._install_worker_hooks()

    assert worker.sleep(level=1) == "slept"
    assert worker.wake_up(tags=["weights"]) == "woke"
    assert worker.reload_weights(None, None, True) == "loaded"

    assert events == [
        ("before-sleep", 1),
        ("sleep", 1),
        ("wake", ["weights"]),
        ("after-wake", ["weights"]),
        ("refuse?", "reload_weights"),
        ("reload", (None, None, True), {}),
    ]


def test_native_sleep_and_wake_failures_fail_the_lifecycle(monkeypatch):
    from vllm_miner.plugin import runtime

    events = []

    def fail_native(*_args, **_kwargs):
        raise RuntimeError("cumem failure")

    worker = _patch_worker_lifecycle(monkeypatch, events, sleep=fail_native, wake=fail_native)
    runtime._install_worker_hooks()

    with pytest.raises(RuntimeError, match="cumem failure"):
        worker.sleep(level=1)
    with pytest.raises(RuntimeError, match="cumem failure"):
        worker.wake_up()

    assert events == [
        ("before-sleep", 1),
        ("fail", "vLLM sleep failed"),
        ("fail", "vLLM wake_up failed"),
    ]
