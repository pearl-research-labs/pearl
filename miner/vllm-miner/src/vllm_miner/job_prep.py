"""Per-job B-side preparation: in place, synchronous, on the caller's stream."""

import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from miner_base.commitment import RetainedPlanarCommitment, retain_planes
from miner_base.protocol import noise_line_key, noise_seed_b, operand_digest
from miner_utils import get_logger
from pearl_gateway.comm.dataclasses import MiningJob

from . import graph_replay
from .capture import mining_attempt
from .cpu_b import (
    SLOT_TENSORS,
    CpuPrepared,
    any_cpu_prepared_waiting,
    configured_cpus,
    cpu_prepared_waiting,
    discard_cpu_prepared,
    prepare_at_load,
    take_cpu_prepared,
)
from .mining_config import commitment_keys_for, mining_configuration, threshold_bytes_for
from .settings import miner_settings, pinned_regeneration, runtime_settings
from .state import (
    BProofContext,
    JobContext,
    LayerBuffers,
    LayerState,
    all_states,
    evict_resident_planes,
    install_fp8_fallback,
)

if TYPE_CHECKING:
    from .b_prepare_cpu import CpuBContext

_LOGGER = get_logger(__name__)
# Seconds load-time publication waits, in all, for the first job's poll.
LOAD_TIME_JOB_TIMEOUT_S = 60.0
# When load-time publication stops waiting for the first job: set by the first wait.
_load_time_deadline: float | None = None
# Retains a GPU-prepared B's subtree values off the serving thread (``_retain_resident_planes``).
_retain_pool: ThreadPoolExecutor | None = None
# The job every mining layer was last brought to by :func:`publish_live_job`.
_published_job: MiningJob | None = None
# Whether any B'-serving layer's in-place rewrite ever failed part-way (``LayerState.
# serving_weights_corrupted``): a cheap gate for the per-step check of registered layers.
_corruption_seen = False


def _as_bytes_tensor(payload: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8)


def _prepare_b_on_gpu(
    state: LayerState, key_a: bytes, key_b: bytes, p_b: bytes, buffers: LayerBuffers
) -> bytes:
    """Run B-side commit, noise lines, and noisy quantization into ``buffers``."""
    if not state.planes_resident:
        raise RuntimeError(
            f"{state.layer_name}: GPU planes were evicted; B cannot be rebuilt for a job on "
            "another ancestor than the pinned job's"
        )
    from pearl_gemm import (
        LABEL_F1,
        LABEL_F2,
        noise_lines,
        noisy_quant_b,
        noisy_quant_b_workspace_shapes,
        pack_noise_factor,
        tensor_hash_plus_stats_b,
    )

    buffers.key_a_dev.copy_(_as_bytes_tensor(key_a))
    buffers.key_b_dev.copy_(_as_bytes_tensor(key_b))
    tensor_hash_plus_stats_b(
        state.weight,
        state.weight_scale,
        buffers.key_b_dev,
        buffers.root_codes,
        buffers.root_scales,
        buffers.tensor_hash_workspace,
        buffers.commit_stats,
        config=buffers.commit_config,
    )
    hash_b = operand_digest(
        [bytes(buffers.root_codes.cpu()), bytes(buffers.root_scales.cpu())], key_b
    )
    seed_b = noise_seed_b(hash_b, key_b, p_b)

    buffers.seed_b_dev.copy_(_as_bytes_tensor(seed_b))
    buffers.noise_key_b_dev.copy_(_as_bytes_tensor(noise_line_key(seed_b)))
    for label, factor, packed in (
        (LABEL_F1, buffers.f1, buffers.f1_hl),
        (LABEL_F2, buffers.f2, buffers.f2_hl),
    ):
        noise_lines(buffers.noise_key_b_dev, label, buffers.noise_lines)
        factor.copy_(buffers.noise_lines.t())
        packed.copy_(pack_noise_factor(factor))

    # The k-slice rendezvous workspaces (zeroed counters; the kernel leaves
    # them zeroed). B preparation runs once per job, so they are not kept.
    n, k = state.weight.shape
    partial_shape, counter_shape, _ = noisy_quant_b_workspace_shapes(n, k, buffers.prepare_config)
    device = buffers.b_prime.device
    noisy_quant_b(
        state.weight,
        state.weight_scale,
        buffers.noise_key_b_dev,
        buffers.commit_stats,
        buffers.f2_hl,
        buffers.f1,
        buffers.alpha_b,
        buffers.beta_b,
        buffers.e2,
        buffers.b_prime,
        buffers.b_peel,
        torch.empty(partial_shape, dtype=torch.float32, device=device),
        torch.zeros(counter_shape, dtype=torch.int32, device=device),
        buffers.gram,
        config=buffers.prepare_config,
    )
    buffers.inv_alpha_b.copy_(torch.reciprocal(buffers.alpha_b.float()))
    return seed_b


def _publish(state: LayerState, ctx: JobContext) -> bool:
    with state.lock:
        state.b_prime_published = True
        if not state.mineable:
            return False
        state.job_ctx = ctx
    return True


def _publish_cpu_prepared(
    state: LayerState, job: MiningJob, ready: CpuPrepared, threshold: torch.Tensor
) -> JobContext | None:
    buffers = state.buffers
    assert buffers is not None
    prepared = ready.prepared
    key_a, _ = commitment_keys_for(job, prepared.b_proof.ancestor_header)
    uploaded = torch.cuda.Event()
    try:
        _upload(buffers, prepared, key_a, threshold)
    finally:
        uploaded.record()
        ready.uploaded(uploaded)
    return _publish_prepared(state, job, prepared, key_a)


def _upload(
    buffers: LayerBuffers, prepared: "CpuBContext", key_a: bytes, threshold: torch.Tensor
) -> None:
    """Enqueue a CPU-prepared B's uploads (from its pinned slot) on the current stream."""
    for name in SLOT_TENSORS:
        getattr(buffers, name).copy_(getattr(prepared, name), non_blocking=True)
    buffers.key_a_dev.copy_(_as_bytes_tensor(key_a))
    buffers.key_b_dev.copy_(_as_bytes_tensor(prepared.key_b))
    buffers.seed_b_dev.copy_(_as_bytes_tensor(prepared.seed_b))
    buffers.noise_key_b_dev.copy_(_as_bytes_tensor(noise_line_key(prepared.seed_b)))
    buffers.threshold_dev.copy_(threshold)


def _publish_prepared(
    state: LayerState, job: MiningJob, prepared: "CpuBContext", key_a: bytes
) -> JobContext | None:
    ctx = JobContext(
        job=job,
        config=prepared.config,
        key_a=key_a,
        key_b=prepared.key_b,
        seed_b=prepared.seed_b,
        target=job.target,
        b_proof=prepared.b_proof,
    )
    if not _publish(state, ctx):
        return None
    _LOGGER.debug(f"{state.layer_name}: published CPU-prepared B")
    return ctx


def prepare_layer(state: LayerState, job: MiningJob) -> JobContext | None:
    """Update this layer's steady B buffers for ``job`` and publish the new JobContext."""
    assert state.buffers is not None
    buffers = state.buffers
    torch.cuda.set_device(state.weight.device)
    started = time.monotonic()

    device = state.committed_device
    threshold = _as_bytes_tensor(threshold_bytes_for(job, state.k, state.lottery_n, device=device))
    with state.lock:
        current = state.job_ctx

    ready = take_cpu_prepared(
        state, job, None if current is None else current.b_proof.ancestor_header
    )
    if ready is not None:
        return _publish_cpu_prepared(state, job, ready, threshold)

    if current is not None and job.keeps_ancestor(current.b_proof.ancestor_header):
        key_a, _ = commitment_keys_for(job, current.b_proof.ancestor_header)
        if current.key_a != key_a:
            buffers.key_a_dev.copy_(_as_bytes_tensor(key_a))
        buffers.threshold_dev.copy_(threshold)
        ctx = replace(current, job=job, key_a=key_a, target=job.target)
        if not _publish(state, ctx):
            return None
        _LOGGER.debug(f"{state.layer_name}: reused B (target={job.target})")
        return ctx

    key_a, key_b = commitment_keys_for(job)
    config = mining_configuration(state.k, state.n, state.experts, device=device)
    p_b = config.p_b(state.n)
    seed_b = _prepare_b_on_gpu(state, key_a, key_b, p_b, buffers)
    buffers.threshold_dev.copy_(threshold)
    leaf = buffers.commit_config.chunk_size
    ctx = JobContext(
        job=job,
        config=config,
        key_a=key_a,
        key_b=key_b,
        seed_b=seed_b,
        target=job.target,
        b_proof=BProofContext(
            key_b=key_b,
            ancestor_header=bytes(job.parent_header),
            seed_b=seed_b,
            p_b=p_b,
            codes=state.weight_cpu,
            scales=state.weight_scale_cpu,
            commit_leaf=leaf,
            retained=None if state.has_host_planes else _retain_resident_planes(state, key_b, leaf),
            regenerate=None if state.has_host_planes else state.host_planes,
        ),
    )
    if not _publish(state, ctx):
        return None
    _LOGGER.debug(
        f"prepared {state.layer_name} (n={state.n}, k={state.k}) in "
        f"{time.monotonic() - started:.3f}s"
    )
    return ctx


def _retain_resident_planes(
    state: LayerState, key_b: bytes, leaf: int
) -> "Future[RetainedPlanarCommitment]":
    """Retain subtree chaining values for still-resident GPU planes on a
    background thread when a layer has no host planes."""
    global _retain_pool
    if _retain_pool is None:
        _retain_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pearl-b-retain")
    return _retain_pool.submit(_retain_planes, state.weight, state.weight_scale, key_b, leaf)


def shutdown_retain_pool() -> None:
    """Runtime teardown: cancel queued plane retention and join the running one."""
    global _retain_pool
    pool, _retain_pool = _retain_pool, None
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)


def _retain_planes(
    codes: torch.Tensor, scales: torch.Tensor, key_b: bytes, leaf: int
) -> RetainedPlanarCommitment:
    threads, stream = torch.get_num_threads(), None
    if codes.is_cuda:
        cpus, threads = configured_cpus(codes.device)
        if cpus:
            # This thread only; the hash pool's workers inherit it.
            os.sched_setaffinity(0, cpus)
        stream = torch.cuda.Stream(codes.device)  # off the serving streams
    with torch.cuda.stream(stream):
        planes = [codes.cpu(), scales.cpu()]
    return retain_planes(planes, key_b, leaf, threads=threads)


def _first_job() -> MiningJob | None:
    """The first polled mining job, or None when none arrived. Every layer waits against one
    ``LOAD_TIME_JOB_TIMEOUT_S`` deadline from the first wait, so a gateway that sends no job
    delays the load only once."""
    from .runtime import try_get_async_manager

    try:
        manager = try_get_async_manager()
    except RuntimeError:
        return None
    if manager is None:
        return None
    global _load_time_deadline
    if _load_time_deadline is None:
        _load_time_deadline = time.monotonic() + LOAD_TIME_JOB_TIMEOUT_S
    return manager.wait_for_mining_job(max(0.0, _load_time_deadline - time.monotonic()))


def load_time_job() -> MiningJob | None:
    """The pinned job (``MINER_PIN_MINING_JOB``) for load-time publication, or None when not
    pinned or no job arrived."""
    return _first_job() if pinned_regeneration() else None


def publish_at_load(state: LayerState, job: MiningJob) -> JobContext | None:
    """``MINER_PIN_MINING_JOB``: synchronously prepare and publish ``state``'s
    B on the CPU at load, then evict GPU planes if a plane source can
    regenerate them."""
    if not state.mineable or state.buffers is None:
        return None
    torch.cuda.set_device(state.weight.device)
    prepared = prepare_at_load(state, job)
    if prepared is None:
        return None
    threshold = _as_bytes_tensor(
        threshold_bytes_for(job, state.k, state.lottery_n, device=state.committed_device)
    )
    key_a, _ = commitment_keys_for(job, prepared.b_proof.ancestor_header)
    _upload(state.buffers, prepared, key_a, threshold)
    # The pinned slot is reused by the next layer.
    torch.cuda.current_stream(state.weight.device).synchronize()
    ctx = _publish_prepared(state, job, prepared, key_a)
    if ctx is not None and not state.has_host_planes:
        evict_resident_planes(state)
    return ctx


def current_job() -> MiningJob | None:
    from .runtime import try_get_async_manager

    try:
        manager = try_get_async_manager()
    except RuntimeError:
        return None
    return None if manager is None else manager.get_mining_job()


def current_context(state: LayerState, job: MiningJob | None) -> JobContext | None:
    if job is None or not state.mineable:
        return None
    with state.lock:
        ctx = state.job_ctx
    if ctx is not None and ctx.job == job and not cpu_prepared_waiting(state):
        return ctx
    return prepare_layer(state, job)


def publish_serving_weights(state: LayerState) -> bool:
    """Publish a B'-serving layer's B and compile its variants before its first forward
    (vLLM's profile run and captures serve it from B'); whether it was published. Without a
    job, or when publication fails, it was not."""
    from .pipeline import warmup_layer_variants

    if state.b_prime_published:
        return True
    job = _first_job()
    if job is None:
        return False
    try:
        with mining_attempt(state.weight.device) as attempt:
            published = bool(attempt) and current_context(state, job) is not None
            published = published and warmup_layer_variants(state)
            attempt.mark_success(published)
    except Exception:
        _LOGGER.opt(exception=True).warning(f"{state.layer_name}: B' publication failed")
        return False
    return published


def publish_serving_weights_at_load(state: LayerState) -> None:
    """:func:`publish_serving_weights` for a dense layer, which serves from an FP8 weight copy
    instead when its B' cannot be published."""
    if not publish_serving_weights(state):
        _LOGGER.warning(f"{state.layer_name}: no B' published at load; serving its FP8 copy")
        install_fp8_fallback(state)


def publish_live_job() -> None:
    """Bring the steady B buffers that captured graphs read (B'-serving and graph-mined
    layers) to the live job, on the serving thread between two steps' replays.

    A failed publication disables that layer's mining. For a layer served from B' the
    rewrite is in place, so the failure is raised, and every later call raises too.
    """
    global _published_job, _corruption_seen
    if _corruption_seen:
        _raise_if_serving_weights_corrupted()
    job = current_job()
    if job is None or (job == _published_job and not any_cpu_prepared_waiting()):
        return
    from .lps import admitted_layers

    eager_buckets = runtime_settings().m_buckets
    states = all_states()
    lps_layers = admitted_layers(states)
    with graph_replay.graph_submission():
        for state in states:
            serves_from_published_weights = (
                state.unmined_workspace is not None or state.layer_id in lps_layers
            )
            if not state.mineable or not (
                serves_from_published_weights or graph_replay.layer_buckets(state, eager_buckets)
            ):
                continue
            try:
                current_context(state, job)
            except Exception as exc:
                reason = f"B publication failed ({type(exc).__name__})"
                state.disable_mining(reason)
                if serves_from_published_weights:
                    state.serving_weights_corrupted = (
                        f"{state.layer_name}: {reason} with its B' partly rewritten; "
                        "its graphs cannot serve it until the worker restarts"
                    )
                    _corruption_seen = True
                    raise RuntimeError(state.serving_weights_corrupted) from exc
    _published_job = job


def _raise_if_serving_weights_corrupted() -> None:
    """Fail the step while any registered layer serves half-rewritten B'."""
    for state in all_states():
        reason = getattr(state, "serving_weights_corrupted", None)
        if reason is not None:
            raise RuntimeError(reason)


def unpublish_contexts() -> None:
    """Runtime teardown: forget the published contexts, so a runtime re-initialized in this
    process prepares B for its own jobs. An evicted layer keeps its pinned context: it holds
    the layer's only B (the planes to rebuild one are gone), which stays valid for any job on
    the pinned job's ancestor."""
    global _load_time_deadline, _published_job
    _load_time_deadline = None  # a re-initialized runtime waits for its own first job
    for state in all_states():
        with state.lock:
            if state.planes_resident:
                state.job_ctx = None
    _published_job = None
    discard_cpu_prepared()


def prepare_mining(job: MiningJob | None) -> bool:
    """Compile configured variants and prepare B for ``job`` on the worker thread."""
    from .pipeline import warmup_layer_variants

    if miner_settings().no_mining:
        _LOGGER.warning(
            "MINER_NO_MINING is set: skipping B preparation and kernel warmup. "
            "Encoded layers serve on the FP8 fallback.",
        )
        return False
    states = [state for state in all_states() if state.mineable]
    if not states:
        return job is not None
    started = time.monotonic()
    ready = job is not None
    for state in states:
        try:
            with mining_attempt(state.weight.device) as attempt:
                if not attempt:
                    ready = False
                    continue
                if runtime_settings().warmup_compile and not warmup_layer_variants(state):
                    state.disable_mining("configured pipeline warmup could not become ready")
                    ready = False
                    continue
                if job is not None and current_context(state, job) is None:
                    ready = False
                    continue
                attempt.mark_success()
        except torch.cuda.OutOfMemoryError:
            _LOGGER.warning(f"mining preparation OOM on {state.layer_name}; device cooldown")
            ready = False
        except Exception as exc:
            state.disable_mining(f"mining preparation failed ({type(exc).__name__})")
            ready = False
    _LOGGER.info(
        f"Mining preparation of {len(states)} layer(s) took {time.monotonic() - started:.1f}s "
        f"(job_ready={job is not None}, all_ready={ready})"
    )
    return ready
