"""Per-job B preparation of a mined layer (``vllm_miner.b_side.prepare``).

Target and proposed-header changes refresh the threshold and key A, retaining
B while its ancestor remains in the four-header window. Expiry or a reorg
reruns B preparation; an unchanged job does nothing.

Host logic only. The expensive GPU B-preparation collaborator is stubbed and
counted.
"""

import itertools
import sys
import threading
import time
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
import torch
from miner_base.protocol import Device, noise_seed_b
from pearl_gateway.blockchain_utils.zk_certificate import CertificateVersion
from pearl_gateway.comm.dataclasses import MiningJob
from vllm_miner import settings
from vllm_miner.b_side import prepare
from vllm_miner.b_side.prepare import (
    current_context,
    current_job,
    prepare_layer,
    prepare_mining,
    unpublish_contexts,
)
from vllm_miner.layer_state import (
    LayerBuffers,
    LayerState,
    register_state,
    unregister_state,
)
from vllm_miner.mining import gate, graphs
from vllm_miner.mining.lottery import (
    PACKED_NOISE_K,
    RANK,
    commitment_keys_for,
    mining_configuration,
    threshold_bytes_for,
)
from vllm_miner.settings import RuntimeSettings

_N, _K = 128, 2048
# Past the 4x64 tile's verifier limit (42496), so this shape commits the tall
# 16x32 tile instead of the preferred 4x64. Blackwell only: Hopper commits no
# tall tile, so this k is unmineable there.
_TALL_K = 58368
_DEVICES = pytest.mark.parametrize("device", list(Device), ids=lambda d: d.name.lower())
_HEADER = bytes(range(80))
_OTHER_HEADER = bytes(range(1, 81))
_PARENT = bytes(range(108))
_OTHER_PARENT = bytes(range(1, 109))
_LAYER_IDS = itertools.count(1)

_ALIASED_OPERANDS = (
    "key_a_dev",
    "seed_b_dev",
    "threshold_dev",
    "f1_hl",
    "f2",
    "e2",
    "beta_b",
    "b_prime",
    "b_peel",
    "alpha_b",
    "inv_alpha_b",
)


def _job(target: int = 100, header: bytes = _HEADER, parent: bytes = _PARENT) -> MiningJob:
    return MiningJob(
        incomplete_header_bytes=header,
        target=target,
        cert_version=CertificateVersion.PLAIN_FP8,
        ancestor_headers=[parent],
    )


def _buffers(k: int = _K) -> LayerBuffers:
    return LayerBuffers(
        b_prime=torch.zeros(_N, k, dtype=torch.float8_e4m3fn),
        b_peel=torch.zeros(_N, 2 * RANK, dtype=torch.bfloat16),
        alpha_b=torch.ones(_N, dtype=torch.bfloat16),
        beta_b=torch.zeros(_N, dtype=torch.bfloat16),
        inv_alpha_b=torch.ones(_N, dtype=torch.float32),
        e2=torch.zeros(_N, RANK, dtype=torch.float8_e4m3fn),
        f1=torch.zeros(RANK, k, dtype=torch.float8_e4m3fn),
        f1_hl=torch.zeros(k, PACKED_NOISE_K, dtype=torch.int8),
        f2=torch.zeros(RANK, k, dtype=torch.float8_e4m3fn),
        f2_hl=torch.zeros(k, PACKED_NOISE_K, dtype=torch.int8),
        noise_lines=torch.zeros(k, RANK, dtype=torch.float8_e4m3fn),
        root_codes=torch.zeros(32, dtype=torch.uint8),
        root_scales=torch.zeros(32, dtype=torch.uint8),
        tensor_hash_workspace=torch.zeros(1, dtype=torch.uint8),
        commit_stats=torch.zeros(2 * (_N * k // 512), dtype=torch.float32),
        gram=torch.zeros(1),
        commit_config=SimpleNamespace(chunk_size=1024),
        prepare_config=object(),
        key_a_dev=torch.zeros(32, dtype=torch.uint8),
        key_b_dev=torch.zeros(32, dtype=torch.uint8),
        seed_b_dev=torch.zeros(32, dtype=torch.uint8),
        noise_key_b_dev=torch.zeros(32, dtype=torch.uint8),
        threshold_dev=torch.zeros(32, dtype=torch.uint8),
    )


def _layer_state(k: int = _K) -> LayerState:
    """A registered mined layer with no published context yet (post-load state)."""
    weight = torch.zeros(_N, k, dtype=torch.int8)
    return LayerState(
        layer_name=f"test.mined.layer.{k}",
        layer_id=next(_LAYER_IDS),
        weight=weight,
        weight_scale=torch.ones(_N, k // 8, dtype=torch.bfloat16),
        weight_cpu=weight,
        weight_scale_cpu=torch.ones(_N, k // 8, dtype=torch.bfloat16),
        n=_N,
        k=k,
        mineable=True,
        buffers=_buffers(k),
        w_fp8=torch.zeros(_N, k, dtype=torch.float8_e4m3fn),
        w_fp8_scale=torch.ones(1, _N, dtype=torch.float32),
    )


pytestmark = pytest.mark.no_runtime


@pytest.fixture(autouse=True)
def host_only_runtime(monkeypatch):
    """No CUDA device to pin; kernel warmup is not part of the preparation decision."""
    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(prepare, "miner_settings", lambda: SimpleNamespace(no_mining=False))
    monkeypatch.setattr(settings, "_settings", RuntimeSettings())
    monkeypatch.setattr(prepare, "warmup_layer_variants", lambda _state: True)
    gate._BREAKER._states.clear()
    yield
    gate._BREAKER._states.clear()


@pytest.fixture
def device() -> Device:
    """The stub layers' committed device (their planes live on the host).
    Tests whose outcome depends on it parametrize it."""
    return Device.BLACKWELL


@pytest.fixture(autouse=True)
def _host_layers_commit_the_device(monkeypatch, device):
    monkeypatch.setattr(LayerState, "committed_device", property(lambda _state: device))


@pytest.fixture
def preps(monkeypatch) -> list[tuple[LayerState, bytes]]:
    """Stub the GPU B chain and record ``(layer, keyB)`` per full preparation.

    The stub derives ``seedB`` from the key the way the real chain does (over
    a fixed stand-in commitment), so seed assertions are meaningful.
    """
    recorded: list[tuple[LayerState, bytes]] = []

    def fake_prepare(state, key_a, key_b, p_b, buffers) -> bytes:
        recorded.append((state, key_b))
        buffers.key_a_dev.copy_(torch.frombuffer(bytearray(key_a), dtype=torch.uint8))
        seed_b = noise_seed_b(b"\x00" * 32, key_b, p_b)
        buffers.seed_b_dev.copy_(torch.frombuffer(bytearray(seed_b), dtype=torch.uint8))
        return seed_b

    monkeypatch.setattr(prepare, "_prepare_b_on_gpu", fake_prepare)
    return recorded


@pytest.fixture
def layer():
    state = _layer_state()
    register_state(state)
    yield state
    unregister_state(state)


def _threshold_words(state: LayerState) -> bytes:
    assert state.buffers is not None
    return bytes(state.buffers.threshold_dev.numpy())


@_DEVICES
def test_first_job_runs_the_b_chain_and_publishes_in_place(layer, preps, device):
    job = _job()
    ctx = current_context(layer, job)

    assert ctx is not None and layer.job_ctx is ctx
    assert [key for _, key in preps] == [commitment_keys_for(job)[1]]
    assert ctx.job is job and ctx.target == job.target
    assert ctx.config == mining_configuration(_K, _N, device=device)
    assert ctx.config.device is device
    assert ctx.seed_b == noise_seed_b(b"\x00" * 32, ctx.key_b, ctx.config.p_b(_N))
    assert ctx.b_proof.commit_leaf == layer.buffers.commit_config.chunk_size
    assert ctx.b_proof.ancestor_header == job.parent_header
    assert _threshold_words(layer) == threshold_bytes_for(job, _K, _N, device=device)
    assert bytes(layer.buffers.seed_b_dev.numpy()) == ctx.seed_b


@_DEVICES
@pytest.mark.parametrize("header", [_HEADER, _OTHER_HEADER], ids=["target", "header_and_target"])
def test_same_parent_reuses_b_and_refreshes_the_context(layer, preps, device, header):
    """Refresh key A and the threshold on the serving stream while retaining B."""
    first_job = _job(target=100)
    first = current_context(layer, first_job)
    second_job = _job(target=200, header=header)
    published = current_context(layer, second_job)

    assert len(preps) == 1, "a job with the same parent reran the B chain"
    assert published is not first and layer.job_ctx is published
    assert published.job is second_job and published.target == 200
    assert (published.key_a, published.key_b) == commitment_keys_for(second_job)
    assert bytes(layer.buffers.key_a_dev.numpy()) == published.key_a
    assert published.key_b == first.key_b
    assert published.seed_b == first.seed_b
    assert published.b_proof is first.b_proof
    assert published.config.device is device
    assert _threshold_words(layer) == threshold_bytes_for(second_job, _K, _N, device=device)


def test_tall_shape_target_change_reuses_the_b_side(preps, device):
    """A wide-k layer commits the tall 16x32 tile, whose ``pB`` enters seedB.
    The fast path must compare the keys exactly as the full path derived them
    (n included) or a target-only change would re-prepare precisely the layers
    the tall tile made mineable."""
    state = _layer_state(_TALL_K)
    config = mining_configuration(_TALL_K, state.n, device=device)
    assert (config.tile_rows, config.tile_cols) == (16, 32)

    first = prepare_layer(state, _job(target=100))
    published = prepare_layer(state, _job(target=200))

    assert len(preps) == 1, "a target-only change re-prepared the tall B side"
    assert published.seed_b == first.seed_b
    assert _threshold_words(state) == threshold_bytes_for(
        _job(target=200), _TALL_K, _N, device=device
    )


@_DEVICES
def test_ancestor_window_reuses_b_until_it_expires(layer, preps, device):
    first = current_context(layer, _job())
    ancestors = [_PARENT]
    for depth in range(2, 6):
        ancestors.insert(0, bytes([depth]) * 108)
        job = replace(
            _job(target=100 + depth, header=bytes([depth]) * 76),
            ancestor_headers=ancestors[:4],
        )
        published = current_context(layer, job)
        assert published.job is job
        assert bytes(layer.buffers.key_a_dev.numpy()) == published.key_a
        assert _threshold_words(layer) == threshold_bytes_for(job, _K, _N, device=device)
        if depth <= 4:
            assert len(preps) == 1
            assert published.b_proof is first.b_proof
            assert published.seed_b == first.seed_b
            assert (published.key_a, published.key_b) == commitment_keys_for(job, _PARENT)
        else:
            assert len(preps) == 2
            assert published.b_proof.ancestor_header == job.parent_header
            assert published.seed_b != first.seed_b
            assert (published.key_a, published.key_b) == commitment_keys_for(job)


def test_reorg_away_from_the_ancestor_reruns_the_b_chain(layer, preps, device):
    first = current_context(layer, _job())
    # The replacement branch's window excludes the ancestor that keyed B.
    published = current_context(layer, _job(header=_OTHER_HEADER, parent=_OTHER_PARENT))

    assert len(preps) == 2
    assert (published.key_a, published.key_b) != (first.key_a, first.key_b)
    assert published.seed_b != first.seed_b
    assert _threshold_words(layer) == threshold_bytes_for(
        _job(header=_OTHER_HEADER), _K, _N, device=device
    )


def test_unchanged_job_is_a_noop(layer, preps):
    job = _job()
    ctx = current_context(layer, job)
    # Equal, not identical: a gateway reconnect republishes an equal job as a new object.
    again = current_context(layer, _job())

    assert again.job is not job and again.b_proof is ctx.b_proof
    assert (again.seed_b, again.key_b, again.key_a) == (ctx.seed_b, ctx.key_b, ctx.key_a)
    assert len(preps) == 1


def test_no_job_or_disabled_layer_yields_no_context(layer, preps):
    assert current_context(layer, None) is None
    layer.mineable = False
    assert current_context(layer, _job()) is None
    assert preps == []


def test_preparation_failure_publishes_nothing(layer, monkeypatch):
    def boom(*_args):
        raise RuntimeError("kernel failed")

    monkeypatch.setattr(prepare, "_prepare_b_on_gpu", boom)
    with pytest.raises(RuntimeError, match="kernel failed"):
        prepare_layer(layer, _job())
    assert layer.job_ctx is None


def test_layer_disabled_during_preparation_is_not_published(layer, monkeypatch):
    def disable_then_prepare(state, key_a, key_b, p_b, buffers) -> bytes:
        state.disable_mining("test")
        return b"\x11" * 32

    monkeypatch.setattr(prepare, "_prepare_b_on_gpu", disable_then_prepare)
    assert prepare_layer(layer, _job()) is None
    assert layer.job_ctx is None


def test_unpublish_forgets_every_registered_layer(layer, preps):
    current_context(layer, _job())
    other = _layer_state(_TALL_K)
    register_state(other)
    try:
        current_context(other, _job())
        unpublish_contexts()
        assert layer.job_ctx is None and other.job_ctx is None
        # The next launch prepares again from scratch.
        current_context(layer, _job())
        assert len(preps) == 3
    finally:
        unregister_state(other)


def test_teardown_keeps_an_evicted_layers_pinned_b_for_a_reinitialized_runtime(layer, preps):
    """An evicted layer's pinned context is its only B: runtime teardown keeps it, so a
    re-initialized runtime mines the pinned job (or a job on its ancestor) again instead of
    failing to rebuild B and disabling the layer."""
    layer.weight_cpu = layer.weight_scale_cpu = None
    layer.plane_source = lambda rows: torch.zeros(rows.stop - rows.start, _K)
    job = _job()
    ctx = prepare_layer(layer, job)
    assert ctx is not None and len(preps) == 1
    # Evicted (``evict_resident_planes``): one-element storage at the nominal shape.
    planes, layer.weight = layer.weight, torch.zeros(1, dtype=torch.int8).expand(_N, _K)
    try:
        assert not layer.planes_resident
        unpublish_contexts()
        assert layer.job_ctx is ctx
        assert current_context(layer, job) is ctx
        retargeted = current_context(layer, _job(target=7))
        assert retargeted is not None and retargeted.seed_b == ctx.seed_b
        assert len(preps) == 1 and layer.mineable
    finally:
        layer.weight = planes  # the registry's key


def test_current_job_is_none_without_a_runtime(monkeypatch):
    from vllm_miner.plugin import runtime

    monkeypatch.setattr(runtime, "_async_manager", None)
    assert current_job() is None
    monkeypatch.setattr(runtime, "_runtime_poisoned", True)
    assert current_job() is None


def test_load_time_job_waits_once_for_the_pinned_job(monkeypatch):
    """Load-time publication waits for a pinned job's first poll against one deadline shared
    by every layer, so later layers do not wait again; runtime teardown resets it. Unpinned
    miners never wait."""
    from miner_base.settings import MinerSettings
    from vllm_miner.plugin import runtime

    job = SimpleNamespace(name="pinned")
    timeouts: list[float] = []

    def no_job_yet(timeout: float) -> None:
        timeouts.append(timeout)

    manager = SimpleNamespace(wait_for_mining_job=no_job_yet)
    monkeypatch.setattr(runtime, "_async_manager", manager)
    monkeypatch.setattr(
        settings, "_miner_settings", MinerSettings(no_gateway=True, pin_mining_job=True)
    )
    monkeypatch.setattr(prepare, "_load_time_deadline", None)
    started = time.monotonic()
    assert prepare.load_time_job() is None
    assert started <= prepare._load_time_deadline - prepare.LOAD_TIME_JOB_TIMEOUT_S
    assert 0.0 < timeouts[0] <= prepare.LOAD_TIME_JOB_TIMEOUT_S

    prepare._load_time_deadline = time.monotonic()  # the shared deadline has passed
    assert prepare.load_time_job() is None
    assert timeouts[1] == 0.0

    unpublish_contexts()  # runtime teardown: a re-initialized runtime waits afresh
    assert prepare.load_time_job() is None
    assert 0.0 < timeouts[2] <= prepare.LOAD_TIME_JOB_TIMEOUT_S

    manager.wait_for_mining_job = lambda timeout: job
    assert prepare.load_time_job() is job
    monkeypatch.setattr(settings, "_miner_settings", MinerSettings(no_gateway=True))
    assert prepare.load_time_job() is None


def test_startup_preparation_warms_every_layer_and_is_ready_with_a_job(layer, preps, monkeypatch):
    warmed: list[LayerState] = []
    monkeypatch.setattr(prepare, "warmup_layer_variants", lambda s: warmed.append(s) or True)

    assert prepare_mining(None) is False
    assert warmed == [layer]
    assert layer.job_ctx is None and preps == []

    job = _job()
    assert prepare_mining(job) is True
    assert warmed == [layer, layer]
    assert layer.job_ctx is not None and layer.job_ctx.job is job


def test_keep_published_is_ready_on_the_b_a_layer_already_holds(layer, preps):
    """The memory profile of MINER_CPU_B_ONLY: the live job changed after load, and the
    launches to profile are those of the B each layer published then."""
    at_load = _job()
    assert prepare_mining(at_load) is True
    published, prepared = layer.job_ctx, len(preps)

    assert prepare_mining(_job(parent=b"\x07" * 32), keep_published=True) is True
    assert layer.job_ctx is published and len(preps) == prepared

    # A layer that published nothing still prepares for the live job.
    layer.job_ctx = None
    live = _job()
    assert prepare_mining(live, keep_published=True) is True
    assert layer.job_ctx.job is live


def test_startup_preparation_isolates_a_failing_layer(layer, monkeypatch):
    other = _layer_state(_TALL_K)
    register_state(other)
    try:

        def prepare_or_fail(state, key_a, key_b, p_b, buffers) -> bytes:
            if state is layer:
                raise RuntimeError("deterministic failure")
            return b"\x22" * 32

        monkeypatch.setattr(prepare, "_prepare_b_on_gpu", prepare_or_fail)
        assert prepare_mining(_job()) is False
        assert not layer.mineable and layer.disabled_reason is not None
        assert other.mineable and other.job_ctx is not None
    finally:
        unregister_state(other)


def test_startup_preparation_incomplete_warmup_disables_only_that_layer(layer, preps, monkeypatch):
    monkeypatch.setattr(prepare, "warmup_layer_variants", lambda state: False)
    assert prepare_mining(_job()) is False
    assert not layer.mineable
    assert preps == []


def test_kill_switch_skips_preparation(layer, preps, monkeypatch):
    monkeypatch.setattr(prepare, "miner_settings", lambda: SimpleNamespace(no_mining=True))
    assert prepare_mining(_job()) is False
    assert preps == [] and layer.job_ctx is None


@pytest.fixture
def live_job(monkeypatch):
    """Mining in CUDA graphs enabled, with a live job for :func:`prepare.publish_live_job`."""
    from vllm_miner.mining import graphs

    job = _job()
    monkeypatch.setattr(graphs, "enabled", lambda: True)
    monkeypatch.setattr(prepare, "current_job", lambda: job)
    monkeypatch.setattr(prepare, "_published_job", None)
    return job


def test_live_publication_skips_layers_no_graph_reads(layer, preps, live_job):
    """When mining in CUDA graphs only the layers captured graphs read are brought to
    the live job: a dense layer (its captured buckets) and a B'-serving layer,
    not an MoE layer, whose launches no graph records."""
    moe = _layer_state()
    moe.experts, moe.top_k = 8, 8
    served = _layer_state()
    served.experts, served.top_k = 8, 8
    served.unmined_workspace = object()
    for state in (moe, served):
        register_state(state)
    try:
        prepare.publish_live_job()
        assert {id(state) for state, _ in preps} == {id(layer), id(served)}
        assert moe.job_ctx is None
    finally:
        for state in (moe, served):
            unregister_state(state)


def _b_serving_layer(how: str, monkeypatch) -> LayerState:
    """A layer that serves from its published B': its unmined forwards, or (keeping an FP8
    copy for those) a mined launch recorded in a captured graph."""
    served = _layer_state()
    if how == "workspace":
        served.unmined_workspace = object()
    else:
        monkeypatch.setattr(graphs, "_graph_readers", {served.layer_id})
    return served


@pytest.mark.parametrize("how", ["workspace", "captured_launch"])
def test_failed_live_publication_of_a_published_weight_layer_fails_closed(
    layer, live_job, monkeypatch, how
):
    """A publication that fails after its first upload leaves a B'-serving
    layer's buffers from two jobs: the failure propagates instead of only
    disabling the layer's mining. A layer not served from B' (FP8 forwards, no
    captured launch) is disabled."""

    def upload_f2_then_fail(state, key_a, key_b, p_b, buffers) -> bytes:
        buffers.f2.fill_(1.0)
        raise RuntimeError("failed after the F2 upload")

    monkeypatch.setattr(prepare, "_prepare_b_on_gpu", upload_f2_then_fail)
    prepare.publish_live_job()
    assert not layer.mineable and layer.job_ctx is None

    served = _b_serving_layer(how, monkeypatch)
    register_state(served)
    try:
        monkeypatch.setattr(prepare, "current_job", lambda: _job(target=7))
        with pytest.raises(RuntimeError, match="partly rewritten") as raised:
            prepare.publish_live_job()
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert not served.mineable and served.job_ctx is None
        assert prepare._published_job is live_job
    finally:
        unregister_state(served)


@pytest.mark.parametrize("how", ["workspace", "captured_launch"])
def test_failed_warmup_rewrite_of_a_published_weight_layer_fails_closed(
    layer, preps, live_job, monkeypatch, how
):
    """Warmup preparation rewrites F2 before B': a failure in between leaves a published
    B'-serving layer's buffers from two jobs. Its mining is disabled and the next step
    fails, as for a failed live publication, instead of serving the mixed buffers. That
    includes a layer whose eager forwards use an FP8 copy but whose mined launch a
    captured graph replays (a first job that arrived after load, before capture)."""
    monkeypatch.setattr(prepare, "_corruption_seen", False)
    served = _b_serving_layer(how, monkeypatch)
    register_state(served)
    try:
        assert current_context(served, _job()) is not None
        assert served.b_prime_published

        def upload_f2_then_fail(state, key_a, key_b, p_b, buffers) -> bytes:
            buffers.f2.fill_(1.0)
            raise RuntimeError("failed after the F2 upload")

        monkeypatch.setattr(prepare, "_prepare_b_on_gpu", upload_f2_then_fail)
        assert prepare_mining(_job(parent=_OTHER_PARENT)) is False
        assert not served.mineable
        assert served.serving_weights_corrupted is not None
        # A layer not served from B' is only disabled.
        assert not layer.mineable and layer.serving_weights_corrupted is None
        with pytest.raises(RuntimeError, match="partly rewritten"):
            prepare.publish_live_job()
    finally:
        unregister_state(served)


def test_an_equal_job_published_anew_takes_over_the_context(layer, preps):
    """A gateway reconnect hands back an equal copy of the job: the layer keeps its B, and
    its context holds the new object, which replay credit matches by identity."""
    first = _job()
    ctx = current_context(layer, first)
    again = MiningJob.from_dict(first.to_dict())
    assert again == first and again is not first

    refreshed = current_context(layer, again)
    assert refreshed is not None and refreshed.job is again and layer.job_ctx is refreshed
    assert refreshed.seed_b == ctx.seed_b
    assert len(preps) == 1


def test_live_publication_refreshes_an_equal_job(layer, preps, live_job, monkeypatch):
    """The job retired during a gateway outage and an equal copy published after it: the
    live publication brings every layer to the new object without preparing B again."""
    prepare.publish_live_job()
    again = MiningJob.from_dict(live_job.to_dict())
    monkeypatch.setattr(prepare, "current_job", lambda: again)
    prepare.publish_live_job()
    assert layer.job_ctx is not None and layer.job_ctx.job is again
    assert prepare._published_job is again
    assert len(preps) == 1


def test_live_publication_brings_the_lps_layers_to_the_job(preps, live_job, monkeypatch):
    """An decode pad layer pair (gate/up linked to its down state) serves its decode
    forwards from B': both are published, and a failure fails closed."""
    from vllm_miner.moe import decode_pad

    monkeypatch.setattr(decode_pad, "supported", lambda state: state.experts > 0)
    monkeypatch.setattr(decode_pad, "_DOWNS", {})
    up, down = _layer_state(), _layer_state()
    down.layer_name += decode_pad.DOWN_SUFFIX
    for state in (up, down):
        state.experts, state.top_k = 8, 8
        register_state(state)
    try:
        decode_pad.link(up, down)
        prepare.publish_live_job()
        assert {id(state) for state, _ in preps} == {id(up), id(down)}

        def fail(*_args):
            raise RuntimeError("kernel failed")

        monkeypatch.setattr(prepare, "_prepare_b_on_gpu", fail)
        monkeypatch.setattr(prepare, "current_job", lambda: _job(parent=_OTHER_PARENT))
        with pytest.raises(RuntimeError, match="partly rewritten"):
            prepare.publish_live_job()
    finally:
        for state in (up, down):
            unregister_state(state)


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
    decode_pad = ModuleType("vllm_miner.moe.decode_pad")
    decode_pad.admitted_layers = lambda states: set()
    monkeypatch.setitem(sys.modules, "vllm_miner.moe.decode_pad", decode_pad)
    monkeypatch.setattr(prepare, "_corruption_seen", False)
    monkeypatch.setattr(prepare, "_published_job", None)
    layer = _FailingLayer()
    jobs = iter([object(), object()])
    monkeypatch.setattr(prepare, "current_job", lambda: next(jobs))
    monkeypatch.setattr(prepare, "all_states", lambda: [layer])
    monkeypatch.setattr(prepare, "any_cpu_prepared_waiting", lambda: False)

    def upload_fails(state, job):
        raise RuntimeError("upload failed")

    monkeypatch.setattr(prepare, "current_context", upload_fails)
    with pytest.raises(RuntimeError, match="partly rewritten"):
        prepare.publish_live_job()
    assert not layer.mineable
    # The layer is no longer mineable, so the loop would skip it: the flag still fails the step.
    with pytest.raises(RuntimeError, match="partly rewritten"):
        prepare.publish_live_job()
    # A runtime whose registered layers are all intact publishes again.
    monkeypatch.setattr(prepare, "all_states", lambda: [])
    monkeypatch.setattr(prepare, "current_job", lambda: None)
    prepare.publish_live_job()


def test_teardown_joins_the_retain_pool(monkeypatch):
    monkeypatch.setattr(prepare, "_retain_pool", None)
    released = threading.Event()
    pool = prepare.ThreadPoolExecutor(max_workers=1)
    pool.submit(released.wait, 5.0)
    monkeypatch.setattr(prepare, "_retain_pool", pool)
    threading.Timer(0.05, released.set).start()
    prepare.shutdown_retain_pool()
    assert prepare._retain_pool is None
    assert released.is_set()
    prepare.shutdown_retain_pool()


def test_cpu_b_only_threshold_follows_the_ancestor_through_a_reorg(layer, preps, device):
    """MINER_CPU_B_ONLY: while the published B's ancestor is expired and CPU B has not
    delivered the next B, the layer publishes nothing and its threshold is zero; it comes
    back with the ancestor (also on the exact job published before) and goes again when
    the ancestor expires a second time."""
    from vllm_miner.layer_state import evict_resident_planes

    def threshold() -> bytes:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return bytes(layer.buffers.threshold_dev.cpu().tolist())

    published = _job()
    assert prepare.current_context(layer, published) is not None
    live = threshold()
    assert live != bytes(32)
    evict_resident_planes(layer)
    assert not layer.planes_resident and layer.has_host_planes
    expired = _job(header=_OTHER_HEADER, parent=b"\x09" * len(_PARENT))
    assert not expired.keeps_ancestor(_PARENT)
    valid = _job(header=_OTHER_HEADER)

    assert prepare.current_context(layer, expired) is None
    assert threshold() == bytes(32)
    # Back to the exact job the context was published for.
    assert prepare.current_context(layer, published) is not None
    assert threshold() == live
    assert prepare.current_context(layer, expired) is None
    assert threshold() == bytes(32)
    # Back to another job that keeps the ancestor.
    ctx = prepare.current_context(layer, valid)
    assert ctx is not None and ctx.job == valid
    assert threshold() == live
    assert prepare.current_context(layer, expired) is None
    assert threshold() == bytes(32)
    assert len(preps) == 1
