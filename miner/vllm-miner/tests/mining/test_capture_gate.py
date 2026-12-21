"""The capture gate must refuse new mining GPU work and let capture wait for
work already in flight. Pure host logic: no GPU needed."""

import threading
from collections import deque
from types import SimpleNamespace

import pytest
import torch
import vllm_miner.mining.gate as gcs
from vllm_miner.mining import credit as graph_replay
from vllm_miner.mining import linear_op, pipeline
from vllm_miner.mining.gate import (
    gpu_mining_producer,
    graph_setup_no_mining,
    wait_for_mining_producers_idle,
)


def _gate_raised() -> bool:
    return gcs._process_global_depth > 0


def test_gate_refuses_producers_while_raised():
    with gpu_mining_producer() as admitted:
        assert admitted  # open by default

    with graph_setup_no_mining():
        assert _gate_raised()
        with gpu_mining_producer() as admitted:
            assert not admitted  # refused: capture owns the GPU

    with gpu_mining_producer() as admitted:
        assert admitted  # released


def test_graph_setup_no_mining_context_is_reentrant():
    assert not _gate_raised()
    with graph_setup_no_mining():
        assert _gate_raised()
        with graph_setup_no_mining():
            assert _gate_raised()
        assert _gate_raised()
    assert not _gate_raised()


def test_shared_capture_scope_gates_before_wait_and_holds_through_capture(monkeypatch):
    events = []

    def wait(timeout):
        events.append(("wait", timeout, _gate_raised()))
        return True

    monkeypatch.setattr(gcs, "wait_for_mining_producers_idle", wait)
    with gcs.mining_suspended_for_capture("lazy-vision", timeout=7.0):
        events.append(("capture", _gate_raised()))

    assert events == [("wait", 7.0, True), ("capture", True)]
    assert not _gate_raised()


def test_shared_capture_scope_timeout_retains_durable_gate(_open_admission, monkeypatch):
    monkeypatch.setattr(gcs, "wait_for_mining_producers_idle", lambda _timeout: False)

    with (
        pytest.raises(TimeoutError, match="vLLM CUDA-graph capture"),
        gcs.mining_suspended_for_capture("lazy-vision"),
    ):
        pytest.fail("capture began before mining quiesced")

    assert not _gate_raised()
    assert gcs._producer_permanently_suspended
    with gpu_mining_producer() as admitted:
        assert not admitted


def test_shared_capture_scope_exception_retains_durable_gate(_open_admission, monkeypatch):
    monkeypatch.setattr(gcs, "wait_for_mining_producers_idle", lambda _timeout: True)

    with (
        pytest.raises(RuntimeError, match="partial capture"),
        gcs.mining_suspended_for_capture("decode"),
    ):
        raise RuntimeError("partial capture")

    assert not _gate_raised()
    assert gcs._producer_permanently_suspended
    with gpu_mining_producer() as admitted:
        assert not admitted


def test_capture_waits_for_inflight_producer():
    entered = threading.Event()
    release = threading.Event()
    admitted_seen: list[bool] = []

    def producer():
        with gpu_mining_producer() as admitted:
            admitted_seen.append(admitted)
            entered.set()
            release.wait(timeout=5)

    thread = threading.Thread(target=producer)
    thread.start()
    try:
        assert entered.wait(timeout=5)
        with graph_setup_no_mining():
            # The producer started before the gate: capture must not proceed.
            assert not wait_for_mining_producers_idle(0.2)
            release.set()
            assert wait_for_mining_producers_idle(5)
    finally:
        release.set()
        thread.join(timeout=5)
    assert admitted_seen == [True]


def test_producer_slot_released_on_exception():
    with pytest.raises(RuntimeError, match="boom"), gpu_mining_producer() as admitted:
        assert admitted
        raise RuntimeError("boom")
    assert wait_for_mining_producers_idle(0.1)


class _FakeEvent:
    def __init__(self, done: bool = False):
        self.done = done
        self.queries = 0

    def query(self) -> bool:
        self.queries += 1
        return self.done


@pytest.fixture
def _open_admission(monkeypatch):
    """close_mining_admission is sticky by design; isolate it per test."""
    monkeypatch.setattr(gcs, "_admission_closed", False)
    monkeypatch.setattr(gcs, "_process_global_depth", 0)
    monkeypatch.setattr(gcs, "_producer_permanently_suspended", False)
    monkeypatch.setattr(gcs, "_pending_completions", deque())


def test_pending_completion_blocks_idle(_open_admission):
    event = _FakeEvent()
    gcs.register_mining_completion(event)
    assert not gcs.wait_for_mining_producers_idle(timeout=0.05)
    event.done = True
    assert gcs.wait_for_mining_producers_idle(timeout=1.0)


def test_completion_poll_does_not_oversleep_timeout(_open_admission, monkeypatch):
    event = _FakeEvent()
    gcs.register_mining_completion(event)
    clock = [100.0]
    sleeps: list[float] = []
    monkeypatch.setattr(gcs.time, "monotonic", lambda: clock[0])

    def advance(duration: float) -> None:
        sleeps.append(duration)
        clock[0] += duration

    monkeypatch.setattr(gcs.time, "sleep", advance)

    assert not gcs.wait_for_mining_producers_idle(timeout=0.003)
    assert sum(sleeps) == pytest.approx(0.003)
    assert max(sleeps) < gcs._COMPLETION_POLL_S


def test_registration_reclaims_completed_work_without_growing(_open_admission):
    """The registry must not accumulate CUDA event handles for the life of the
    process between captures."""
    for _ in range(500):
        gcs.register_mining_completion(_FakeEvent(done=True))
    assert len(gcs._pending_completions) == 0


def test_closed_admission_refuses_producers(_open_admission):
    with gpu_mining_producer() as admitted:
        assert admitted
    gcs.close_mining_admission()
    with gpu_mining_producer() as admitted:
        assert not admitted
    # Sticky: still closed for the next producer.
    with gpu_mining_producer() as admitted:
        assert not admitted


def test_closed_admission_still_waits_out_registered_work(_open_admission):
    event = _FakeEvent()
    gcs.register_mining_completion(event)
    gcs.close_mining_admission()
    assert not gcs.wait_for_mining_producers_idle(timeout=0.05)
    event.done = True
    assert gcs.wait_for_mining_producers_idle(timeout=1.0)


def test_a_new_runtime_lifecycle_reopens_admission(_open_admission):
    """Terminality is per-lifecycle: a drained-and-stopped runtime must not
    leave the process unable to mine (in-process restart, per-test fixtures)."""
    gcs.close_mining_admission()
    with gpu_mining_producer() as admitted:
        assert not admitted
    gcs.open_mining_admission()
    with gpu_mining_producer() as admitted:
        assert admitted


def test_registration_does_not_rescan_an_unfinished_backlog(_open_admission):
    """A backlog that has not completed must not be re-queried by every later
    registration (the front-reclaim bound)."""
    pending = [_FakeEvent() for _ in range(400)]
    for event in pending:
        gcs.register_mining_completion(event)
    queries_before = sum(e.queries for e in pending)
    for _ in range(50):
        gcs.register_mining_completion(_FakeEvent())
    rescans = sum(e.queries for e in pending) - queries_before
    assert rescans <= 50, f"registration rescanned the backlog ({rescans} queries)"


def test_waiters_see_idle_even_when_a_lagging_event_is_at_the_front(_open_admission):
    """Two streams retire out of order; the idle checks do a full sweep so a
    slow event at the front cannot mask real quiescence."""
    slow, fast = _FakeEvent(), _FakeEvent(done=True)
    gcs.register_mining_completion(slow)
    gcs.register_mining_completion(fast)
    assert not gcs.wait_for_mining_producers_idle(timeout=0.05)
    slow.done = True
    assert gcs.wait_for_mining_producers_idle(timeout=1.0)


def test_gate_depth_is_visible_across_threads(_open_admission):
    """Capture applies process-wide: the framework raises the gate on the worker
    thread while producers may run on other threads."""
    seen = []
    with graph_setup_no_mining():
        t = threading.Thread(target=lambda: seen.append(_gate_raised()))
        t.start()
        t.join()
    assert seen == [True]


def test_capture_window_admits_captured_launches_while_the_gate_holds(monkeypatch):
    """Mining in CUDA graphs keeps the gate's default: during capture_model the eager
    producers stay refused, and only launches the capture window admits
    record (into the graph, not onto the GPU)."""
    # Imported before hit_signal_for is patched: lps binds pipeline.hit_signal_for at import.
    import vllm_miner.moe.decode_pad  # noqa: F401

    monkeypatch.setattr(graph_replay, "_captures_graphs", True)
    monkeypatch.setattr(graph_replay, "miner_settings", lambda: SimpleNamespace(no_mining=False))
    monkeypatch.setattr(graph_replay, "_install_capture_end_hooks", lambda: None)
    monkeypatch.setattr(pipeline, "hit_signal_for", lambda _device: None)
    monkeypatch.setattr(pipeline, "variant_ready", lambda *_args: True)
    monkeypatch.setattr(gcs, "wait_for_mining_producers_idle", lambda _timeout: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    state = SimpleNamespace(
        layer_id=3,
        layer_name="model.layers.3.self_attn.o_proj",
        mineable=True,
        experts=0,
        n=6144,
        k=16384,
        job_ctx=SimpleNamespace(job=object()),
        lock=threading.Lock(),
    )
    with gcs.mining_suspended_for_capture("capture_model"), graph_replay.capture_window():
        with gpu_mining_producer() as admitted:
            assert not admitted
        assert linear_op._captured_admission(state, 4096) == (4096, state.job_ctx)
    assert linear_op._captured_admission(state, 4096) is None
