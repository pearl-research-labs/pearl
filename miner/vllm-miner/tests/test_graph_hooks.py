"""vLLM graph-owner seams: per-graph manifests at capture, credit at replay."""

import enum
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
from vllm_miner import graph_hooks, graph_replay, pipeline


@pytest.fixture(autouse=True)
def async_manager():
    """No GPU runtime needed (overrides the conftest fixture)."""
    yield None


class _Event:
    def record(self):
        pass

    def query(self):
        return True


@pytest.fixture
def seams(monkeypatch):
    # Imported before hit_signal_for is patched: lps binds pipeline.hit_signal_for at import.
    import vllm_miner.lps  # noqa: F401

    graph_replay.reset()
    job = object()
    monkeypatch.setattr(pipeline, "hit_signal_for", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(
        "vllm_miner.runtime.try_get_async_manager",
        lambda: SimpleNamespace(get_mining_job=lambda: job),
    )
    monkeypatch.setattr(
        pipeline, "replay_manifest_credit", lambda manifest, _job: sum(c for _, c in manifest)
    )
    yield job
    graph_replay.reset()


class _Owner:
    """A graph owner whose capture records the given launches."""

    def __init__(self, launches):
        self.launches = launches
        self.calls = []

    def capture(self, entry, args, kwargs):
        self.calls.append(("capture", entry.batch_descriptor, graph_replay.recording_full_graph()))
        for layer_id, credit in self.launches:
            graph_replay.record_captured_launch(layer_id, credit)

    def replay(self, entry, args, kwargs):
        self.calls.append(("replay", entry.batch_descriptor))
        return "out"


def _breakable(owner_cls=_Owner):
    capture = graph_hooks._make_breakable_capture_wrapper(owner_cls.capture)
    replay = graph_hooks._make_breakable_replay_wrapper(owner_cls.replay)
    return capture, replay


def test_breakable_replay_credits_the_graph_it_captured(seams):
    capture, replay = _breakable()
    owner = _Owner([(1, 10), (2, 20)])
    entry = SimpleNamespace(batch_descriptor="d2048")
    with graph_replay.capture_window():
        capture(owner, entry, (), {})
    # A breakable graph is PIECEWISE: its capture is not FULL.
    assert owner.calls == [("capture", "d2048", False)]

    assert replay(owner, entry, (), {}) == "out"
    assert replay(owner, entry, (), {}) == "out"
    assert graph_replay.take_replay_credit(seams) == 60
    assert graph_replay.take_mined_replays() == 2


@pytest.mark.parametrize(
    "setup",
    ["no-launches", "outside-window", "cleared", "recaptured-unmined", "recaptured-outside"],
)
def test_graphs_without_a_live_manifest_replay_unmined(seams, setup):
    """A graph replays unmined and uncredited when its capture recorded no launch
    or ran outside a capture window, or when it was cleared or recaptured
    without mining or outside a window."""
    capture, replay = _breakable()
    owner = _Owner([] if setup == "no-launches" else [(1, 10)])
    entry = SimpleNamespace(batch_descriptor="d2048")
    if setup != "outside-window":
        with graph_replay.capture_window():
            capture(owner, entry, (), {})
            if setup == "recaptured-unmined":
                owner.launches = []
                capture(owner, entry, (), {})
    if setup in ("outside-window", "recaptured-outside"):
        capture(owner, entry, (), {})
    if setup == "cleared":
        graph_hooks._make_clear_wrapper(lambda _self: None)(owner)
    replay(owner, entry, (), {})
    assert graph_replay.take_replay_credit(seams) == 0
    assert graph_replay.take_mined_replays() == 0


class _Mode(enum.Enum):
    FULL = 1
    PIECEWISE = 2


class _Desc(NamedTuple):
    """Hashable, like vLLM's batch descriptor."""

    cg_mode: _Mode
    num_tokens: int


def test_v2_manager_slices_the_manifest_per_capturing_forward(seams, monkeypatch):
    capturing = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: bool(capturing))
    full = _Desc(cg_mode=_Mode.FULL, num_tokens=2048)

    def create_forward_fn(desc, warmup=False):
        def forward(*_args):
            assert graph_replay.recording_full_graph()
            graph_replay.record_captured_launch(1, desc.num_tokens)

        return forward

    class Manager:
        def capture(self, create_forward_fn):
            create_forward_fn(full, warmup=True)()  # warmup: not capturing
            capturing.append(True)
            create_forward_fn(full)()
            capturing.clear()

        def run_fullgraph(self, desc):
            return "replayed"

    capture = graph_hooks._make_v2_capture_wrapper(Manager.capture)
    run = graph_hooks._make_v2_run_fullgraph_wrapper(Manager.run_fullgraph)
    manager = Manager()
    with graph_replay.capture_window():
        capture(manager, create_forward_fn)
    assert run(manager, full) == "replayed"
    assert graph_replay.take_replay_credit(seams) == 2048
    assert graph_replay.take_mined_replays() == 1

    # A recapture outside the window drops it.
    capture(manager, lambda desc, warmup=False: lambda *_args: None)
    run(manager, full)
    assert graph_replay.take_mined_replays() == 0


def test_encoder_budget_graphs_record_the_unmined_path(seams):
    seen = []
    wrapped = graph_hooks._make_encoder_wrapper(
        lambda _self: seen.append(graph_replay.in_capture_window())
    )
    with graph_replay.capture_window():
        wrapped(object())
    assert seen == [False]


def test_a_failed_replay_still_fences_and_records_no_credit(seams):
    def failing_replay(self, entry, args, kwargs):
        raise RuntimeError("replay failed")

    capture, _ = _breakable()
    replay = graph_hooks._make_breakable_replay_wrapper(failing_replay)
    owner = _Owner([(1, 10)])
    entry = SimpleNamespace(batch_descriptor="d2048")
    with graph_replay.capture_window():
        capture(owner, entry, (), {})
    with pytest.raises(RuntimeError, match="replay failed"):
        replay(owner, entry, (), {})
    assert graph_replay.take_replay_credit(seams) == 0
    from vllm_miner.capture import mining_gpu_work_idle

    assert mining_gpu_work_idle()


def test_hooks_install_on_the_vllm_owners():
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    graph_hooks.install_graph_hooks()
    for owner, name in (
        (CUDAGraphWrapper, "__call__"),
        (BreakableCUDAGraphWrapper, "_replay"),
        (CudaGraphManager, "run_fullgraph"),
        (CudaGraphManager, "release_graphs"),
    ):
        assert getattr(getattr(owner, name), "_pearl_wrapped_once", False), (owner, name)
