"""Regression tests: the step completion and hit sweep roll their accounting back on a
failure, the zero-pad record worker restarts after one, and the capture-end hook wraps
``CUDAGraph.capture_end`` once (no GPU work)."""

import collections
import threading
from types import SimpleNamespace

import pytest
import torch
from vllm_miner import graph_replay, pipeline, zero_pad


@pytest.fixture(autouse=True)
def async_manager():
    """These tests need no GPU runtime (overrides the conftest fixture)."""
    yield None


@pytest.fixture(autouse=True)
def _reset_graph_replay():
    graph_replay.reset()
    yield
    graph_replay.reset()


class _Signal:
    def doorbell(self) -> bool:
        return False


@pytest.fixture
def host(monkeypatch):
    job = object()
    manager = SimpleNamespace(get_mining_job=lambda: job)
    monkeypatch.setattr(pipeline, "try_get_async_manager", lambda: manager)
    monkeypatch.setattr(pipeline, "_ensure_completion_worker_started", lambda: None)
    monkeypatch.setattr(pipeline, "cuda_device_index", lambda _device: 0)
    monkeypatch.setattr(pipeline, "_HIT_SIGNALS", {0: _Signal()})
    monkeypatch.setattr(pipeline, "_COMPLETION_LEASES", pipeline.LeasePool("completion"))
    monkeypatch.setattr(pipeline, "_hit_sweep_active", set())
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None))
    return SimpleNamespace(job=job)


def test_step_completion_setup_failure_requeues_mined_replays(host, monkeypatch):
    graph_replay.add_replay_credit(42, host.job)
    graph_replay.note_mined_replays(3)

    def fail(_job):
        raise RuntimeError("drain failed")

    monkeypatch.setattr(graph_replay, "drain_moe_tile_rows", fail)
    with pytest.raises(RuntimeError, match="drain failed"):
        pipeline.graph_replay_step_completion("cuda:0")
    assert graph_replay.take_mined_replays() == 3
    assert graph_replay.take_replay_credit(host.job) == 42
    assert pipeline._COMPLETION_LEASES.held() == 0


def test_hit_sweep_thread_start_failure_rolls_back(host, monkeypatch):
    def refuse(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    with pytest.raises(RuntimeError, match="new thread"):
        pipeline._schedule_graph_hit_sweep("cuda:0")
    assert pipeline.completions_idle()
    assert pipeline._hit_sweep_active == set()


def test_hit_sweep_survives_a_base_exception(host, monkeypatch):
    class Panic(BaseException):
        """Stands in for PyO3's PanicException."""

    def panic(_signal):
        raise Panic("panicked")

    monkeypatch.setattr(torch.cuda, "set_device", lambda _index: None)
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None, synchronize=lambda: None)
    )
    monkeypatch.setattr(pipeline, "_sweep_hit_signal", panic)
    pipeline._schedule_graph_hit_sweep("cuda:0")
    assert pipeline.wait_for_mining_continuations_idle(10.0)
    assert pipeline._hit_sweep_active == set()


def _stager(records):
    stager = zero_pad.ZeroPadStager.__new__(zero_pad.ZeroPadStager)
    stager.device, stager.t, stager.k = "cpu", 256, 512
    stager._lock = threading.Condition()
    stager._worker = None
    stager._closed = False
    stager._ring = collections.deque()
    stager._states = [SimpleNamespace(job_ctx=None)]
    stager._staged_step = 0
    stager._generation = 0
    stager._records = records
    return stager


def test_zero_pad_worker_restarts_after_a_failure():
    calls = []

    def records(ctxs, step):
        calls.append(step)
        if len(calls) == 1:
            raise RuntimeError("record commit failed")
        return [bytes(zero_pad._REC)] * len(ctxs)

    stager = _stager(records)
    stager.prefetch()
    first = stager._worker
    first.join(10.0)
    assert not first.is_alive() and stager._worker is None
    stager.prefetch()
    with stager._lock:
        assert stager._lock.wait_for(lambda: len(stager._ring) >= zero_pad.RING, 10.0)
    stager.close()
    assert len(calls) > 1


def test_capture_end_hook_wraps_once(monkeypatch):
    ended = []

    def original(self):
        ended.append(self)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_end", original)
    graph_replay._install_capture_end_hooks()
    wrapped = torch.cuda.CUDAGraph.capture_end
    graph_replay._install_capture_end_hooks()
    assert torch.cuda.CUDAGraph.capture_end is wrapped
    assert wrapped.__wrapped__ is original and wrapped.__name__ == "original"
    wrapped("g")
    assert ended == ["g"]
