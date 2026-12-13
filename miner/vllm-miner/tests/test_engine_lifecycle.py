"""Engine-side scheduler and cache boundary around checkpoint reloads and
weight-rewrite refusals."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from vllm_miner.engine_lifecycle import (
    _make_collective_rpc_wrapper,
    _make_sleep_wrapper,
    worker_refusal,
)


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
