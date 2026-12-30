"""Per-job B-side preparation: bring a layer's steady B buffers to a job in place, on the
caller's stream (from the CPU B service's staging, by reusing a kept ancestor's B, or by
preparing B on the GPU), and publish its JobContext."""

import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace

import torch
from miner_base.commitment import RetainedPlanarCommitment, retain_planes
from miner_base.protocol import noise_line_key, noise_seed_b, operand_digest
from miner_utils import get_logger
from pearl_gateway.comm.dataclasses import MiningJob

from ..layer_state import (
    BProofContext,
    JobContext,
    LayerBuffers,
    LayerState,
    all_states,
    evict_resident_planes,
    install_fp8_fallback,
)
from ..mining import graphs
from ..mining.gate import mining_attempt
from ..mining.lottery import (
    JOB_B_UPLOADS,
    commitment_keys_for,
    mining_configuration,
    threshold_bytes_for,
)
from ..mining.pipeline import warmup_layer_variants
from ..plugin.runtime import try_get_async_manager
from ..settings import load_time_cpu_b, miner_settings
from .cpu_compute import CpuBContext
from .cpu_service import (
    CpuPrepared,
    any_cpu_prepared_waiting,
    configured_cpus,
    cpu_prepared_waiting,
    discard_cpu_prepared,
    prepare_at_load,
    take_cpu_prepared,
)

_LOGGER = get_logger(__name__)
# Seconds load-time publication waits, in all, for the first job.
LOAD_TIME_JOB_TIMEOUT_S = 60.0
_load_time_deadline: float | None = None  # set by the first wait
_retain_pool: ThreadPoolExecutor | None = None
# Layers whose B ancestor expired with no CPU-prepared B to replace it.
_awaiting_cpu_b: set[int] = set()
# The job every mining layer was last brought to by :func:`publish_live_job`.
_published_job: MiningJob | None = None
# Whether any layer's B' rewrite ever failed part-way: gates the per-step corruption check.
_corruption_seen = False


def _as_bytes_tensor(payload: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8)


_KEY_ROWS, _KEY_BYTES = 256, 32
_key_lock = threading.Lock()
_key_rows: torch.Tensor | None = None
_key_events: list[torch.cuda.Event | None] = [None] * _KEY_ROWS
_key_next = 0


def _enqueue_bytes(dst: torch.Tensor, payload: torch.Tensor) -> None:
    """Enqueue a 32-byte key or threshold upload on the current stream without waiting.

    A copy from pageable memory waits for everything enqueued before it on the stream (on
    the serving thread, the step still executing), so each payload goes through its own row
    of a pinned ring. A ring that wrapped onto a row whose copy is pending copies directly.
    """
    global _key_rows, _key_next
    if payload.numel() != _KEY_BYTES or not dst.is_cuda:
        dst.copy_(payload)
        return
    with _key_lock:
        if _key_rows is None:
            _key_rows = torch.empty((_KEY_ROWS, _KEY_BYTES), dtype=torch.uint8).pin_memory()
        row = _key_next
        event = _key_events[row]
        if event is not None and not event.query():
            dst.copy_(payload)
            return
        _key_next = (row + 1) % _KEY_ROWS
        source = _key_rows[row]
        source.copy_(payload)
        dst.copy_(source, non_blocking=True)
        if event is None:
            event = _key_events[row] = torch.cuda.Event()
        event.record()


def _prepare_b_on_gpu(
    state: LayerState, key_a: bytes, key_b: bytes, p_b: bytes, buffers: LayerBuffers
) -> bytes:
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

    # The k-slice rendezvous workspaces; once per job, so not kept.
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
    state: LayerState,
    job: MiningJob,
    prepared: CpuBContext,
    threshold: torch.Tensor,
    staged: CpuPrepared | None = None,
    *,
    wait: bool = False,
) -> JobContext | None:
    """Enqueue a CPU-prepared B's uploads on the current stream (``wait``: and wait for them),
    and publish it. A ``staged`` B's staging is released once its copies are enqueued."""
    buffers = state.buffers
    assert buffers is not None
    key_a, _ = commitment_keys_for(job, prepared.b_proof.ancestor_header)
    try:
        for name in JOB_B_UPLOADS:
            getattr(buffers, name).copy_(getattr(prepared, name), non_blocking=True)
        _enqueue_bytes(buffers.key_a_dev, _as_bytes_tensor(key_a))
        _enqueue_bytes(buffers.key_b_dev, _as_bytes_tensor(prepared.key_b))
        _enqueue_bytes(buffers.seed_b_dev, _as_bytes_tensor(prepared.seed_b))
        _enqueue_bytes(buffers.noise_key_b_dev, _as_bytes_tensor(noise_line_key(prepared.seed_b)))
        _enqueue_bytes(buffers.threshold_dev, threshold)
    finally:
        if staged is not None:
            uploaded = torch.cuda.Event()
            uploaded.record()
            staged.uploaded(uploaded)
    if wait:
        torch.cuda.current_stream().synchronize()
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
        _awaiting_cpu_b.discard(state.layer_id)
        return _publish_cpu_prepared(state, job, ready.prepared, threshold, ready)

    if current is not None and job.keeps_ancestor(current.b_proof.ancestor_header):
        key_a, _ = commitment_keys_for(job, current.b_proof.ancestor_header)
        if current.key_a != key_a:
            _enqueue_bytes(buffers.key_a_dev, _as_bytes_tensor(key_a))
        # Also restores a threshold zeroed while the ancestor was expired (a reorg back).
        _enqueue_bytes(buffers.threshold_dev, threshold)
        _awaiting_cpu_b.discard(state.layer_id)
        ctx = replace(current, job=job, key_a=key_a, target=job.target)
        if not _publish(state, ctx):
            return None
        _LOGGER.debug(f"{state.layer_name}: reused B (target={job.target})")
        return ctx

    if not state.planes_resident and state.has_host_planes:
        # MINER_CPU_B_ONLY: only CPU B can prepare this layer's next B, and it is not ready;
        # the layer does not mine until it is. Captured launches keep running on the expired
        # keys, so the threshold is zeroed: a stale hit cannot take the device's first-winner
        # slot from a valid layer. Publishing the next B uploads the threshold again.
        if state.layer_id not in _awaiting_cpu_b:
            _awaiting_cpu_b.add(state.layer_id)
            _enqueue_bytes(buffers.threshold_dev, torch.zeros(_KEY_BYTES, dtype=torch.uint8))
            _LOGGER.warning(
                f"{state.layer_name}: B ancestor expired before CPU B prepared the next B; "
                "not mining until it is ready"
            )
        return None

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
            retained=None if state.has_host_planes else _retain_planes(state, key_b, leaf),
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


def _retain_planes(
    state: LayerState, key_b: bytes, leaf: int
) -> "Future[RetainedPlanarCommitment]":
    """Retain the subtree chaining values of a layer without host planes from its GPU
    planes, on a background thread."""

    def retain(codes: torch.Tensor, scales: torch.Tensor) -> RetainedPlanarCommitment:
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

    global _retain_pool
    if _retain_pool is None:
        _retain_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pearl-b-retain")
    return _retain_pool.submit(retain, state.weight, state.weight_scale)


def shutdown_retain_pool() -> None:
    global _retain_pool
    pool, _retain_pool = _retain_pool, None
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)


def _first_job() -> MiningJob | None:
    """The first polled mining job, or None. Every layer waits against one deadline from the
    first wait, so a gateway that sends no job delays the load only once."""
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
    """The first job when B is published at load, else None."""
    return _first_job() if load_time_cpu_b() else None


def publish_at_load(state: LayerState, job: MiningJob) -> JobContext | None:
    """Prepare and publish ``state``'s B on the CPU at load, then evict the GPU planes
    (regenerable, or the CPU B service keeps preparing from the host planes)."""
    if not state.mineable or state.buffers is None:
        return None
    torch.cuda.set_device(state.weight.device)
    prepared = prepare_at_load(state, job)
    if prepared is None:
        return None
    threshold = _as_bytes_tensor(
        threshold_bytes_for(job, state.k, state.lottery_n, device=state.committed_device)
    )
    # The next layer reuses the pinned slot: wait for the uploads.
    ctx = _publish_cpu_prepared(state, job, prepared, threshold, wait=True)
    if ctx is not None and (not state.has_host_planes or miner_settings().cpu_b_only):
        evict_resident_planes(state)
    return ctx


def current_job() -> MiningJob | None:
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
        if ctx is not None and ctx.job == job and ctx.job is not job:
            # An equal job republished (a gateway reconnect): keep the prepared B, and hold
            # the object the manager now hands out, which replay credit matches by identity.
            ctx = state.job_ctx = replace(ctx, job=job)
    # A layer waiting for CPU B has a zeroed threshold: returning to its published job
    # goes through prepare_layer, which uploads the threshold again.
    waiting = cpu_prepared_waiting(state) or state.layer_id in _awaiting_cpu_b
    if ctx is not None and ctx.job == job and not waiting:
        return ctx
    return prepare_layer(state, job)


def publish_serving_weights(state: LayerState) -> bool:
    """Publish a B'-serving layer's B and compile its variants before its first forward
    (vLLM's profile run and captures serve it from B'); whether it was published."""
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
    if not publish_serving_weights(state):
        _LOGGER.warning(f"{state.layer_name}: no B' published at load; serving its FP8 copy")
        install_fp8_fallback(state)


def publish_live_job() -> None:
    """Bring the B buffers captured graphs read to the live job, between two steps' replays.

    A failed publication disables that layer's mining; for a layer served from B' (rewritten
    in place) it raises, now and on every later call.
    """
    global _published_job
    if _corruption_seen:
        # Fail the step while any registered layer serves half-rewritten B'.
        for state in all_states():
            if state.serving_weights_corrupted is not None:
                raise RuntimeError(state.serving_weights_corrupted)
    job = current_job()
    # By identity: an equal job published anew still refreshes each layer's job reference.
    if job is None or (job is _published_job and not any_cpu_prepared_waiting()):
        return
    from ..moe.decode_pad import admitted_layers

    states = all_states()
    pad_layers = admitted_layers(states)
    with graphs.graph_submission():
        for state in states:
            serves_from_published_weights = _serves_from_published_weights(state, pad_layers)
            if not state.mineable or not (
                serves_from_published_weights or graphs.layer_buckets(state)
            ):
                continue
            try:
                current_context(state, job)
            except Exception as exc:
                reason = f"B publication failed ({type(exc).__name__})"
                state.disable_mining(reason)
                if serves_from_published_weights:
                    raise RuntimeError(_mark_serving_weights_corrupted(state, reason)) from exc
    _published_job = job


def _serves_from_published_weights(state: LayerState, pad_layers: set[int]) -> bool:
    """Whether ``state`` serves from its published B' buffers, which B preparation rewrites:
    its unmined forwards, its decode pad launches, or a captured mined launch (replayed
    even once the layer stops mining, as with an FP8 fallback for its eager forwards)."""
    return (
        state.unmined_workspace is not None
        or state.layer_id in pad_layers
        or graphs.replays_read_b(state.layer_id)
    )


def _mark_serving_weights_corrupted(state: LayerState, reason: str) -> str:
    """Record that ``state``'s B' was left partly rewritten: every later
    :func:`publish_live_job` fails the step instead of serving it."""
    global _corruption_seen
    state.serving_weights_corrupted = (
        f"{state.layer_name}: {reason} with its B' partly rewritten; "
        "its graphs cannot serve it until the worker restarts"
    )
    _corruption_seen = True
    return state.serving_weights_corrupted


def unpublish_contexts() -> None:
    """Runtime teardown: forget the published contexts, so a re-initialized runtime prepares
    B for its own jobs. An evicted layer keeps its pinned context: it holds the layer's only
    B, valid for any job on the pinned job's ancestor."""
    global _load_time_deadline, _published_job
    _load_time_deadline = None
    for state in all_states():
        with state.lock:
            if state.planes_resident:
                state.job_ctx = None
    _published_job = None
    discard_cpu_prepared()


def _prepare_context(state: LayerState, job: MiningJob, pad_layers: set[int]) -> JobContext | None:
    """:func:`current_context` for a warmup preparation. A failure that may have rewritten a
    published B' it serves from (F2 is written before B') stops its serving, as in
    :func:`publish_live_job`."""
    published = state.b_prime_published
    try:
        return current_context(state, job)
    except Exception as exc:
        if published and _serves_from_published_weights(state, pad_layers):
            reason = f"B preparation failed ({type(exc).__name__})"
            state.disable_mining(reason)
            _mark_serving_weights_corrupted(state, reason)
        raise


def prepare_mining(job: MiningJob | None, *, keep_published: bool = False) -> bool:
    """Compile the variants and prepare B for ``job``. ``keep_published`` leaves a layer that
    has a published B on it, whatever its job."""
    if miner_settings().no_mining:
        _LOGGER.warning(
            "MINER_NO_MINING is set: skipping B preparation and kernel warmup. "
            "Encoded layers serve on the FP8 fallback.",
        )
        return False
    from ..moe.decode_pad import admitted_layers

    states = [state for state in all_states() if state.mineable]
    if not states:
        return job is not None
    pad_layers = admitted_layers(states)
    started = time.monotonic()
    ready = job is not None
    for state in states:
        try:
            with mining_attempt(state.weight.device) as attempt:
                if not attempt:
                    ready = False
                    continue
                if not warmup_layer_variants(state):
                    state.disable_mining("configured pipeline warmup could not become ready")
                    ready = False
                    continue
                kept = keep_published and state.job_ctx is not None
                if (
                    job is not None
                    and not kept
                    and _prepare_context(state, job, pad_layers) is None
                ):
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
