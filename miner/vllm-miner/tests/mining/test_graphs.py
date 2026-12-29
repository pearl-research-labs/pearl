"""Host-side mining in CUDA graphs: capture admission, manifests, replay credit, the per-step
completion and its rollback on failure, and vLLM's graph-owner seams (per-graph manifests at
capture, credit at replay). No GPU work; the GPU round trip is in test_runtime_gpu."""

import enum
import threading
from functools import partial
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
from vllm_miner.mining import gate, graph_hooks, graphs, linear_op, pipeline
from vllm_miner.moe import decode_pad, fp8_method

pytestmark = pytest.mark.no_runtime


@pytest.fixture(autouse=True)
def _reset_graph_replay():
    graphs.reset()
    yield
    graphs.reset()


@pytest.fixture
def graph_mode(monkeypatch):
    # Imported before hit_signal_for is patched: a capture's end hook imports lps, which
    # binds pipeline.hit_signal_for at import.
    import vllm_miner.moe.decode_pad  # noqa: F401

    monkeypatch.setattr(graphs, "_captures_graphs", True)
    monkeypatch.setattr(graphs, "miner_settings", lambda: SimpleNamespace(no_mining=False))
    monkeypatch.setattr(pipeline, "hit_signal_for", lambda _device: None)
    monkeypatch.setattr(graphs, "prime_moe_launches", lambda _signal: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


def _dense_state(layer_id: int = 7, *, mineable: bool = True, job: object = None, experts=0):
    ctx = None if job is None else SimpleNamespace(job=job)
    return SimpleNamespace(
        layer_id=layer_id,
        layer_name=f"layer.{layer_id}",
        mineable=mineable,
        experts=experts,
        n=6144,
        k=16384,
        job_ctx=ctx,
        lock=threading.Lock(),
    )


def test_graph_replay_is_on_only_for_capturing_mining_workers(monkeypatch):
    monkeypatch.setattr(graphs, "miner_settings", lambda: SimpleNamespace(no_mining=False))
    monkeypatch.setattr(graphs, "_captures_graphs", False)
    assert not graphs.enabled()
    monkeypatch.setattr(graphs, "_captures_graphs", True)
    assert graphs.enabled()
    monkeypatch.setattr(graphs, "miner_settings", lambda: SimpleNamespace(no_mining=True))
    assert not graphs.enabled()


def _vllm_config(method: str | None, num_hidden_layers: int = 78) -> SimpleNamespace:
    """The fields of GLM-5.3's engine config MTP detection reads (its config.json:
    num_hidden_layers 78, num_nextn_predict_layers 1; served with MTP 5)."""
    model = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            num_hidden_layers=num_hidden_layers, num_nextn_predict_layers=1
        )
    )
    spec = (
        None
        if method is None
        else SimpleNamespace(method=method, num_speculative_tokens=5, target_model_config=model)
    )
    return SimpleNamespace(model_config=model, speculative_config=spec)


def test_the_glm53_mtp_layer_resolves_to_78():
    assert graphs.mtp_first_layer(_vllm_config("mtp")) == 78
    assert graphs.mtp_first_layer(_vllm_config("eagle")) is None
    assert graphs.mtp_first_layer(_vllm_config(None)) is None


@pytest.fixture
def glm53_mtp(monkeypatch):
    """A worker serving GLM-5.3 with its MTP drafter (layer 78)."""
    monkeypatch.setattr(graphs, "_mtp_first_layer", graphs.mtp_first_layer(_vllm_config("mtp")))


def test_only_the_mtp_layers_are_draft_layers(glm53_mtp):
    drafter = "model.layers.78.mlp.experts"
    assert graphs.is_mtp_layer(drafter)
    assert graphs.is_mtp_layer(drafter + ".w2")
    assert graphs.is_mtp_layer("model.layers.78.self_attn.o_proj")
    assert not graphs.is_mtp_layer("model.layers.77.mlp.experts")
    assert not graphs.is_mtp_layer("model.layers.7.mlp.experts")


def test_the_mtp_layer_never_mines_at_decode(glm53_mtp, monkeypatch):
    """The drafter's decode pad floor (1024) is above the decode cap (512): it
    mines only through its gathered prefill rows. Without a drafter no layer
    takes the floor."""
    moe, mtp = "model.layers.3.mlp.experts", "model.layers.78.mlp.experts"
    assert graphs.mined_buckets("moe", moe) == (64, 128, 256, 384, 512)
    assert graphs.mined_buckets("moe", mtp) == graphs.mined_buckets("moe", mtp + ".w2")
    assert graphs.mined_buckets("moe", mtp) == ()
    assert graphs.mined_buckets("moe_rows", mtp) == (8192, 16384, 32768)
    monkeypatch.setattr(graphs, "_mtp_first_layer", None)
    assert graphs.mined_buckets("moe", mtp) == (64, 128, 256, 384, 512)


def test_the_mtp_layer_records_no_lps_launch(glm53_mtp, monkeypatch):
    """``decode_pad.supported`` keeps the drafter's layers out of the decode pad warm-up, the
    captured pad chain and the decode pad reserve."""
    from pearl_gemm._utils import _arch
    from vllm_miner.moe import decode_pad

    monkeypatch.setattr(_arch, "arch_of", lambda device: _arch.Arch.SM100)

    def state(name: str) -> SimpleNamespace:
        weight = SimpleNamespace(device=torch.device("cuda", 0))
        return SimpleNamespace(
            layer_name=name, experts=32, top_k=8, weight=weight, swiglu=True, lottery_n=4096
        )

    assert decode_pad.supported(state("model.layers.77.mlp.experts"))
    assert decode_pad.supported(state("model.layers.77.mlp.experts.w2"))
    assert not decode_pad.supported(state("model.layers.78.mlp.experts"))
    assert not decode_pad.supported(state("model.layers.78.mlp.experts.w2"))


@pytest.mark.parametrize(
    ("swiglu", "lottery_n", "admitted"),
    [(True, 4096, True), (False, 4096, False), (True, 6144, False), (True, 2816, False)],
    ids=["swiglu-2048", "other-activation", "width-3072", "width-1408"],
)
def test_decode_pad_admits_plain_swiglu_at_the_down_rows_width(
    monkeypatch, swiglu, lottery_n, admitted
):
    """``down_rows`` applies SwiGLU itself and covers one intermediate width (2048): a
    gate/up layer with another activation, a clamped SwiGLU or another width serves its
    decode unmined. A down state is judged on its own shape, as before."""
    from pearl_gemm._utils import _arch
    from vllm_miner.moe import decode_pad

    monkeypatch.setattr(_arch, "arch_of", lambda device: _arch.Arch.SM100)
    monkeypatch.setattr(graphs, "mined_buckets", lambda *_args: (64,))
    weight = SimpleNamespace(device=torch.device("cuda", 0))
    up = SimpleNamespace(
        layer_name="model.layers.3.mlp.experts",
        experts=32,
        top_k=8,
        weight=weight,
        swiglu=swiglu,
        lottery_n=lottery_n,
    )
    assert decode_pad.supported(up) is admitted
    down = SimpleNamespace(
        layer_name=up.layer_name + decode_pad.DOWN_SUFFIX, experts=32, top_k=8, weight=weight
    )
    assert decode_pad.supported(down)


def test_graph_mode_uses_the_graph_buckets(graph_mode):
    assert pipeline.pick_bucket(1) == 64
    assert pipeline.pick_bucket(2049) == 3072
    assert graphs.layer_buckets(_dense_state()) == (2048, 3072, 4096)
    assert graphs.hit_signal_rows() == 4096


def test_capture_window_is_thread_local_reentrant_and_suppressible(graph_mode):
    assert not graphs.in_capture_window()
    seen_elsewhere = []
    with graphs.capture_window():
        with graphs.capture_window():
            assert graphs.in_capture_window()
        assert graphs.in_capture_window()
        worker = threading.Thread(target=lambda: seen_elsewhere.append(graphs.in_capture_window()))
        worker.start()
        worker.join()
        with graphs.capture_window_suppressed():
            assert not graphs.in_capture_window()
        assert graphs.in_capture_window()
        assert graphs.recording_full_graph()
        with graphs.full_graph_capture(False):
            assert not graphs.recording_full_graph()
    assert not graphs.in_capture_window()
    assert seen_elsewhere == [False]


@pytest.mark.parametrize(
    "m_tokens,bucket",
    [(512, None), (2047, None), (2048, 2048), (3000, 3072), (4096, 4096), (4097, None)],
)
def test_dense_layer_mines_only_prefill_size_captures(graph_mode, monkeypatch, m_tokens, bucket):
    job = object()
    state = _dense_state(job=job)
    monkeypatch.setattr(linear_op, "variant_ready", lambda *_args: True)
    with graphs.capture_window(), graphs.full_graph_capture(False):
        admitted = linear_op._captured_admission(state, m_tokens)
    assert (None if admitted is None else admitted[0]) == bucket
    if bucket is not None:
        assert admitted[1] is state.job_ctx


def test_captured_admission_requires_window_context_and_compiled_variant(graph_mode, monkeypatch):
    job = object()
    monkeypatch.setattr(linear_op, "variant_ready", lambda *_args: True)
    assert linear_op._captured_admission(_dense_state(job=job), 2048) is None
    with graphs.capture_window():
        assert linear_op._captured_admission(_dense_state(job=None), 2048) is None
        assert linear_op._captured_admission(_dense_state(job=job, mineable=False), 2048) is None
        assert linear_op._captured_admission(_dense_state(job=job, experts=8), 2048) is None
        monkeypatch.setattr(linear_op, "variant_ready", lambda *_args: False)
        assert linear_op._captured_admission(_dense_state(job=job), 2048) is None


def _moe_state(name: str, layer_id: int) -> SimpleNamespace:
    state = _dense_state(layer_id, job=object(), experts=32)
    state.__dict__.update(
        layer_name=name,
        top_k=8,
        n=32 * 4096,
        k=6144,
        weight=SimpleNamespace(device=torch.device("cuda", 0)),
    )
    return state


def test_gathered_moe_rows_mine_only_in_prefill_row_captures(graph_mode, monkeypatch):
    """A B'-served MoE gate/up (its down state linked) warms and admits gathered
    rows in 8192-32768-row captures inside the miner's window, FULL or
    PIECEWISE; its down state warms none, and neither kind admits the other's
    layers. A launch records only into a primed slot on a capturing stream."""
    up = _moe_state("model.layers.3.mlp.experts", 2)
    down = _moe_state(decode_pad.down_name(up.layer_name), 4)
    dense = _dense_state(1, job=object())
    monkeypatch.setattr(linear_op, "variant_ready", lambda *_args: True)
    monkeypatch.setattr(decode_pad, "linked_down", lambda state: down if state is up else None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert graphs.layer_buckets(up) == (8192, 16384, 32768)
    assert graphs.layer_buckets(down) == ()

    def rows(state, m):
        admitted = linear_op.captured_moe_admission(state, m, rows=True)
        return None if admitted is None else admitted[0]

    for full in (True, False):
        with graphs.capture_window(), graphs.full_graph_capture(full):
            assert [rows(up, m) for m in (8191, 8192, 9000, 32768, 32769)] == [
                None, 8192, 16384, 32768, None
            ]  # fmt: skip
            assert fp8_method._prefill_rows_forward(8192)
            assert not fp8_method._prefill_rows_forward(8191)
            assert linear_op._captured_admission(dense, 2048)[0] == 2048
            assert linear_op._captured_admission(up, 2048) is None
            assert rows(dense, 8192) is None
    assert rows(up, 8192) is None  # outside the miner's window
    assert not fp8_method._prefill_rows_forward(8192)

    # Recording also needs a primed freeze slot and a capturing stream.
    from vllm_miner.mining.pipeline import MoeCapture

    with graphs.capture_window():
        assert not linear_op.moe_launch_admissible(up, 8192)
        primed = SimpleNamespace(slot=SimpleNamespace(fits=lambda *_args: True))
        monkeypatch.setattr(MoeCapture, "primed", classmethod(lambda *_args: primed))
        assert linear_op.moe_launch_admissible(up, 8192)
        assert not linear_op.moe_launch_admissible(up, 8191)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        assert not linear_op.moe_launch_admissible(up, 8192)
    monkeypatch.setattr(graphs, "_captures_graphs", False)
    assert graphs.layer_buckets(up) == ()


def test_profile_coverage_ignores_lps_and_discards_failed_capture(graph_mode, monkeypatch):
    import contextlib

    monkeypatch.setattr(graphs, "capture_window", contextlib.nullcontext)
    start = graphs.begin_capture_manifest()
    with graphs.profiling_capture():
        graphs.record_captured_launch(1, 7, bucket=4096)
        graphs.record_captured_launch(2, 0)
    assert graphs.profiled_launches() == {(1, 4096)}
    assert graphs.capture_manifest_since(start) == ()

    with pytest.raises(RuntimeError, match="profile failed"), graphs.profiling_capture():
        graphs.record_captured_launch(2, 0, bucket=32768)
        raise RuntimeError("profile failed")
    assert graphs.profiled_launches() == set()
    assert graphs.capture_manifest_since(start) == ()


def test_manifest_slices_one_graphs_launches():
    outer = graphs.begin_capture_manifest()
    graphs.record_captured_launch(1, 10)
    inner = graphs.begin_capture_manifest()
    graphs.record_captured_launch(2, 20)
    assert graphs.capture_manifest_since(inner) == ((2, 20),)
    assert graphs.capture_manifest_since(outer) == ((1, 10), (2, 20))


def test_replay_credit_counts_only_layers_published_for_the_job(monkeypatch):
    live, retired = object(), object()
    states = {
        1: _dense_state(1, job=live),
        2: _dense_state(2, job=retired),
        3: _dense_state(3, job=live, mineable=False),
    }

    def lookup(layer_id):
        if layer_id not in states:
            raise RuntimeError("unknown layer")
        return states[layer_id]

    monkeypatch.setattr(pipeline, "lookup_state_by_layer_id", lookup)
    manifest = ((1, 100), (2, 200), (3, 300), (4, 400), (1, 100))
    assert pipeline.replay_manifest_credit(manifest, live) == 200
    assert pipeline.replay_manifest_credit(manifest, retired) == 200
    assert pipeline.replay_manifest_credit(manifest, object()) == 0


def test_deferred_credit_drains_only_under_the_live_job():
    live, retired = object(), object()
    graphs.add_replay_credit(5, live)
    graphs.add_replay_credit(7, live)
    graphs.add_replay_credit(11, retired)
    graphs.add_replay_credit(0, live)
    graphs.add_replay_credit(13, None)
    assert graphs.take_replay_credit(live) == 12
    # The retired job's credit was dropped with the drain.
    assert graphs.take_replay_credit(retired) == 0
    graphs.add_replay_credit(3, live)
    assert graphs.take_replay_credit(None) == 0
    assert graphs.take_replay_credit(live) == 0


def test_deferred_credit_saturates(monkeypatch):
    job = object()
    monkeypatch.setattr(graphs, "_PENDING_REPLAY_CREDIT_CAP", 10)
    graphs.add_replay_credit(8, job)
    graphs.add_replay_credit(8, job)
    assert graphs.take_replay_credit(job) == 10


class _Manager:
    def __init__(self, job):
        self.job = job

    def get_mining_job(self):
        return self.job


class _Signal:
    def __init__(self, rings: bool = False):
        self.rings = rings

    def doorbell(self) -> bool:
        return self.rings


@pytest.fixture
def host(monkeypatch):
    """The step completion's host collaborators under a live job."""
    job = object()
    host = SimpleNamespace(job=job, manager=_Manager(job))
    monkeypatch.setattr(pipeline, "try_get_async_manager", lambda: host.manager)
    monkeypatch.setattr(pipeline, "_ensure_completion_worker_started", lambda: None)
    monkeypatch.setattr(pipeline, "cuda_device_index", lambda _device: 0)
    monkeypatch.setattr(pipeline, "_HIT_SIGNALS", {0: _Signal()})
    monkeypatch.setattr(pipeline, "_COMPLETION_LEASES", gate.LeasePool("completion"))
    monkeypatch.setattr(pipeline, "_hit_sweep_active", set())
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None))
    return host


@pytest.fixture
def step(host, monkeypatch):
    """The step completion's collaborators, recorded."""
    calls = SimpleNamespace(started=[], sweeps=[], job=host.job, manager=host.manager)
    monkeypatch.setattr(
        pipeline,
        "_start_launch_completion",
        calls.started.append,
    )
    monkeypatch.setattr(pipeline, "_schedule_graph_hit_sweep", calls.sweeps.append)
    return calls


def test_step_completion_is_free_when_nothing_replayed(step):
    pipeline.replay_step_completion("cuda:0")
    assert step.started == [] and step.sweeps == []


def test_step_completion_credits_the_live_job_and_checks_mined_replays(step, monkeypatch):
    graphs.add_replay_credit(42, step.job)
    graphs.note_mined_replays(2)
    checks = []
    monkeypatch.setattr(pipeline, "WINNER_LEASES", gate.LeasePool("winner-check"))
    monkeypatch.setattr(
        pipeline,
        "WinnerCheckCallback",
        lambda signal, leases, manager: checks.append(signal) or (lambda: None),
    )
    pipeline.replay_step_completion("cuda:0")
    (work,) = step.started
    # No MoE layer replayed: the step's credit is the dense manifest credit.
    assert work.credited_hashes() == 42
    assert len(checks) == 1
    assert graphs.take_mined_replays() == 0


def test_step_completion_requeues_credit_when_slots_are_busy(step, monkeypatch):
    for _ in range(graphs.COMPLETION_INFLIGHT_LIMIT):
        assert pipeline._COMPLETION_LEASES.try_acquire(graphs.COMPLETION_INFLIGHT_LIMIT)
    graphs.add_replay_credit(42, step.job)
    graphs.note_mined_replays()
    pipeline.replay_step_completion("cuda:0")
    assert step.started == []
    assert step.sweeps == ["cuda:0"]
    assert graphs.take_replay_credit(step.job) == 42


def test_step_completion_without_a_job_sweeps_a_pending_hit(step, monkeypatch):
    step.manager.job = None
    pipeline._HIT_SIGNALS[0].rings = True
    pipeline.replay_step_completion("cuda:0")
    assert step.started == []
    assert step.sweeps == ["cuda:0"]


def test_step_completion_setup_failure_requeues_mined_replays(host, monkeypatch):
    graphs.add_replay_credit(42, host.job)
    graphs.note_mined_replays(3)

    def fail(_job):
        raise RuntimeError("drain failed")

    monkeypatch.setattr(graphs, "drain_moe_tile_rows", fail)
    with pytest.raises(RuntimeError, match="drain failed"):
        pipeline.replay_step_completion("cuda:0")
    assert graphs.take_mined_replays() == 3
    assert graphs.take_replay_credit(host.job) == 42
    assert pipeline._COMPLETION_LEASES._held == 0


def test_hit_sweep_thread_start_failure_rolls_back(host, monkeypatch):
    def refuse(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    with pytest.raises(RuntimeError, match="new thread"):
        pipeline._schedule_graph_hit_sweep("cuda:0")
    assert pipeline.wait_for_mining_continuations_idle(0)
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


def test_hit_sweep_covers_work_enqueued_while_it_runs(host, monkeypatch):
    """A second step asks for a sweep while the first one runs. The running sweep waits
    for the second step's GPU work and inspects again, so a hit that work publishes after
    the first inspection is read without another serving step."""
    monkeypatch.setattr(pipeline, "_hit_sweep_latest", {})
    monkeypatch.setattr(torch.cuda, "set_device", lambda _index: None)
    first_done = threading.Event()
    created: list[object] = []

    def event():
        wait = first_done.wait if not created else (lambda: None)
        created.append(SimpleNamespace(record=lambda: None, synchronize=wait))
        return created[-1]

    monkeypatch.setattr(torch.cuda, "Event", event)
    signal = pipeline._HIT_SIGNALS[0]
    inspected: list[bool] = []

    def sweep(sig):
        inspected.append(sig.rings)
        # The second step's replay publishes its hit only after this first inspection.
        sig.rings = len(inspected) == 1

    monkeypatch.setattr(pipeline, "_sweep_hit_signal", sweep)
    pipeline._schedule_graph_hit_sweep("cuda:0")
    pipeline._schedule_graph_hit_sweep("cuda:0")
    first_done.set()
    assert pipeline.wait_for_mining_continuations_idle(10.0)
    assert inspected == [False, True]
    assert not signal.rings
    assert pipeline._hit_sweep_active == set() and pipeline._hit_sweep_latest == {}


def test_capture_end_hook_wraps_once(monkeypatch):
    ended = []

    def original(self):
        ended.append(self)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_end", original)
    graphs._install_capture_end_hooks()
    wrapped = torch.cuda.CUDAGraph.capture_end
    graphs._install_capture_end_hooks()
    assert torch.cuda.CUDAGraph.capture_end is wrapped
    assert wrapped.__wrapped__ is original and wrapped.__name__ == "original"
    wrapped("g")
    assert ended == ["g"]


# --------------------------------------------------------------------------- #
# graph_hooks: vLLM's graph-owner seams
# --------------------------------------------------------------------------- #


class _Event:
    def record(self):
        pass

    def query(self):
        return True


@pytest.fixture
def seams(monkeypatch):
    # Imported before hit_signal_for is patched: lps binds pipeline.hit_signal_for at import.
    import vllm_miner.moe.decode_pad  # noqa: F401

    graphs.reset()
    job = object()
    monkeypatch.setattr(pipeline, "hit_signal_for", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(
        graph_hooks, "try_get_async_manager", lambda: SimpleNamespace(get_mining_job=lambda: job)
    )
    monkeypatch.setattr(
        graph_hooks, "replay_manifest_credit", lambda manifest, _job: sum(c for _, c in manifest)
    )
    yield job
    graphs.reset()


class _Owner:
    """A graph owner whose capture records the given launches."""

    def __init__(self, launches):
        self.launches = launches
        self.calls = []

    def capture(self, entry, args, kwargs):
        self.calls.append(("capture", entry.batch_descriptor, graphs.recording_full_graph()))
        for layer_id, credit in self.launches:
            graphs.record_captured_launch(layer_id, credit)

    def replay(self, entry, args, kwargs):
        self.calls.append(("replay", entry.batch_descriptor))
        return "out"


def _breakable(owner_cls=_Owner):
    capture = partial(graph_hooks._breakable_capture, owner_cls.capture)
    replay = partial(graph_hooks._breakable_replay, owner_cls.replay)
    return capture, replay


def test_breakable_replay_credits_the_graph_it_captured(seams):
    capture, replay = _breakable()
    owner = _Owner([(1, 10), (2, 20)])
    entry = SimpleNamespace(batch_descriptor="d2048")
    with graphs.capture_window():
        capture(owner, entry, (), {})
    # A breakable graph is PIECEWISE: its capture is not FULL.
    assert owner.calls == [("capture", "d2048", False)]

    assert replay(owner, entry, (), {}) == "out"
    assert replay(owner, entry, (), {}) == "out"
    assert graphs.take_replay_credit(seams) == 60
    assert graphs.take_mined_replays() == 2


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
        with graphs.capture_window():
            capture(owner, entry, (), {})
            if setup == "recaptured-unmined":
                owner.launches = []
                capture(owner, entry, (), {})
    if setup in ("outside-window", "recaptured-outside"):
        capture(owner, entry, (), {})
    if setup == "cleared":
        partial(graph_hooks._clear_graphs, lambda _self: None)(owner)
    replay(owner, entry, (), {})
    assert graphs.take_replay_credit(seams) == 0
    assert graphs.take_mined_replays() == 0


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
            assert graphs.recording_full_graph()
            graphs.record_captured_launch(1, desc.num_tokens)

        return forward

    class Manager:
        def capture(self, create_forward_fn):
            create_forward_fn(full, warmup=True)()  # warmup: not capturing
            capturing.append(True)
            create_forward_fn(full)()
            capturing.clear()

        def run_fullgraph(self, desc):
            return "replayed"

    capture = partial(graph_hooks._v2_capture, Manager.capture)
    run = partial(graph_hooks._v2_run_fullgraph, Manager.run_fullgraph)
    manager = Manager()
    with graphs.capture_window():
        capture(manager, create_forward_fn)
    assert run(manager, full) == "replayed"
    assert graphs.take_replay_credit(seams) == 2048
    assert graphs.take_mined_replays() == 1

    # A recapture outside the window drops it.
    capture(manager, lambda desc, warmup=False: lambda *_args: None)
    run(manager, full)
    assert graphs.take_mined_replays() == 0


def test_encoder_budget_graphs_record_the_unmined_path(seams):
    seen = []
    wrapped = partial(
        graph_hooks._encoder_capture, lambda _self: seen.append(graphs.in_capture_window())
    )
    with graphs.capture_window():
        wrapped(object())
    assert seen == [False]


def test_a_failed_replay_still_fences_and_records_no_credit(seams):
    def failing_replay(self, entry, args, kwargs):
        raise RuntimeError("replay failed")

    capture, _ = _breakable()
    replay = partial(graph_hooks._breakable_replay, failing_replay)
    owner = _Owner([(1, 10)])
    entry = SimpleNamespace(batch_descriptor="d2048")
    with graphs.capture_window():
        capture(owner, entry, (), {})
    with pytest.raises(RuntimeError, match="replay failed"):
        replay(owner, entry, (), {})
    assert graphs.take_replay_credit(seams) == 0
    from vllm_miner.mining.gate import wait_for_mining_producers_idle

    assert wait_for_mining_producers_idle(0)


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


def _manifest_length() -> int:
    return graphs.begin_capture_manifest()


def test_a_failed_capture_leaks_no_launches_into_the_next():
    owner = SimpleNamespace()
    before = _manifest_length()

    def failing(_owner):
        graphs.record_captured_launch(7, 3)
        raise RuntimeError("capture failed")

    with pytest.raises(RuntimeError, match="capture failed"):
        graph_hooks._capture(failing, owner, "d0", True, (), {})
    assert _manifest_length() == before

    def capturing(_owner):
        graphs.record_captured_launch(8, 5)
        return "graph"

    assert graph_hooks._capture(capturing, owner, "d1", True, (), {}) == "graph"
    assert graph_hooks._manifest(owner, "d1") == ((8, 5),)
    assert graph_hooks._manifest(owner, "d0") == ()
    assert _manifest_length() == before
