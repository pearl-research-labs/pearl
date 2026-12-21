"""The process's mining runtime (the AsyncLoopManager) and the vLLM worker hooks around it:
startup and teardown, memory profiling, graph capture, warm-up, shutdown, and sleep / wake.

Imported only once a CUDA worker has bound its device (see :mod:`.register`).
:mod:`..mining.pipeline`, :mod:`..b_side.prepare` and :mod:`..mining.graph_hooks` import
:func:`try_get_async_manager` from here, so this module imports them (and the MoE modules
that import them) inside its functions.
"""

import contextlib
import sys
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import fields

import torch
from miner_base.async_loop_manager import AsyncLoopManager
from miner_base.settings import MinerSettings
from miner_utils import get_logger
from pearl_gateway.config import MinerRpcConfig

from ..b_side.cpu_service import (
    finish_load_time_preparation,
    start_cpu_b_service,
    stop_cpu_b_service,
)
from ..layer_state import all_states, clear_state_registry
from ..mining import graphs
from ..mining.gate import (
    close_mining_admission,
    gpu_mining_producer,
    mining_suspended_for_capture,
    open_mining_admission,
    resume_mining_producers,
    suspend_mining_producers,
    wait_for_mining_producers_idle,
)
from ..settings import load_time_cpu_b, miner_settings, set_miner_settings
from . import wrap_callable_once
from .memory import estimate_peak_mining_bytes

_LOGGER = get_logger("vllm.pearl_miner")

_init_lock = threading.Lock()
_lifecycle_lock = threading.RLock()
_async_manager: AsyncLoopManager | None = None
_runtime_poisoned = False
_runtime_startup_disabled = False
# How long teardown and vLLM sleep wait for mining GPU work and its continuations.
_DRAIN_TIMEOUT_S = 60.0
_profile_mining_ready = ContextVar("pearl_profile_mining_ready", default=False)


def try_get_async_manager() -> AsyncLoopManager | None:
    if _runtime_poisoned:
        raise RuntimeError("GPU runtime is poisoned after an incomplete teardown")
    return _async_manager


def mining_disabled_by_runtime_failure() -> bool:
    return _runtime_startup_disabled


def disable_mining_after_runtime_failure(reason: str) -> None:
    global _runtime_startup_disabled
    with _lifecycle_lock:
        _runtime_startup_disabled = True
        set_miner_settings(miner_settings().model_copy(update={"no_mining": True}))
        close_mining_admission()
    _LOGGER.error(f"{reason}; process-local mining is disabled while serving continues")


def init_async_manager(settings: MinerSettings | None = None) -> None:
    global _async_manager
    with _lifecycle_lock:
        if _runtime_poisoned:
            raise RuntimeError("GPU runtime cannot restart after an incomplete teardown")
        if _runtime_startup_disabled:
            return
        if _async_manager is not None and _async_manager.started:
            return

        resolved = settings if settings is not None else MinerSettings()
        manager = AsyncLoopManager(MinerRpcConfig(), resolved, startup_fail_open=True)
        close_mining_admission()
        manager.start()
        _async_manager = manager
        set_miner_settings(resolved)
        open_mining_admission()
        _LOGGER.info(f"Mining state initialized, settings={resolved}")


def wait_for_gpu_runtime_quiesced(timeout: float) -> tuple[bool, str | None]:
    """Wait for mining GPU work, then its host continuations; ``(False, why)`` on timeout."""
    from ..mining.pipeline import wait_for_mining_continuations_idle

    deadline = time.monotonic() + timeout
    if not wait_for_mining_producers_idle(timeout):
        return False, "mining GPU work did not quiesce"
    remaining = max(0.0, deadline - time.monotonic())
    if not wait_for_mining_continuations_idle(remaining):
        return False, "mining host continuations did not quiesce"
    return True, None


def _reset_loaded_launch_caches() -> None:
    """Drop the workspaces, warm-up records and staging threads of whichever MoE launch
    modules this process loaded."""
    for name in ("decode_pad", "decode_pad_down", "ep_dispatch"):
        module = sys.modules.get(f"vllm_miner.moe.{name}")
        if module is not None:
            module.reset()


def delete_state() -> None:
    """Tear down the process-global GPU runtime in dependency order."""
    global _async_manager, _runtime_poisoned
    with _lifecycle_lock:
        from ..b_side.prepare import shutdown_retain_pool, unpublish_contexts

        manager = _async_manager
        if manager is not None:
            manager.abort_pending_submissions()
        close_mining_admission()
        failure: BaseException | None = None
        try:
            if manager is not None:
                safe, error = wait_for_gpu_runtime_quiesced(_DRAIN_TIMEOUT_S)
                if not safe:
                    raise RuntimeError(f"{error} during runtime teardown")
            stop_cpu_b_service()
            unpublish_contexts()
            shutdown_retain_pool()
            graphs.reset()
            _reset_loaded_launch_caches()
        except BaseException as exc:
            _runtime_poisoned = True
            failure = exc

        if manager is not None:
            try:
                manager.stop(wait_for_submissions=False)
            except BaseException:
                _runtime_poisoned = True
                if failure is None:
                    raise
                _LOGGER.opt(exception=True).error(
                    "Async manager teardown also failed after GPU runtime failure"
                )
        if failure is not None:
            raise failure
        _async_manager = None


def ensure_pearl_runtime_initialized() -> None:
    """Boot the mining runtime and vLLM hooks after the worker selects its CUDA device."""
    with _init_lock:
        # Registers pearl::apply_linear before model load, for vLLM AOT compile cache hits.
        from ..mining import linear_op  # noqa: F401
        from ..mining.graph_hooks import install_graph_hooks

        init_async_manager()
        _install_worker_hooks()
        install_graph_hooks()


def rollback_pearl_runtime_startup() -> bool:
    try:
        if try_get_async_manager() is not None:
            delete_state()
        clear_state_registry()
    except BaseException:
        _LOGGER.opt(exception=True).error("Pearl runtime startup rollback failed")
        return False
    return True


def all_ranks_agree(flag: bool, group: object = None) -> bool:
    """Whether ``flag`` holds on every rank of vLLM's process ``group`` (the world group by
    default): one MIN all-reduce on its CPU process group, never on the device (a vote may
    run inside a capture)."""
    if not torch.distributed.is_initialized():
        return flag
    if group is None:
        from vllm.distributed import get_world_group

        group = get_world_group()
    if group.world_size <= 1:
        return flag
    agreed = torch.tensor([flag], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(agreed, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    return bool(agreed.item())


def _mining_recordable() -> bool:
    """Whether every mineable layer can record its mining kernels in a capture: mining in
    CUDA graphs is on, each layer's B is published (``MINER_PIN_MINING_JOB`` publishes at
    load) and every capture variant is compiled. Otherwise layers record the unmined path."""
    if not graphs.enabled():
        return False
    from ..mining.pipeline import variant_ready
    from ..moe import decode_pad, decode_pad_down

    states = [state for state in all_states() if state.mineable]
    if not states or not all(
        state.job_ctx is not None
        and all(variant_ready(bucket, state) for bucket in graphs.layer_buckets(state))
        for state in states
    ):
        return False
    admitted = decode_pad.admitted_layers(states)
    return all(
        decode_pad_down.is_warm(state)
        for state in states
        if state.layer_id in admitted
        and not decode_pad_down.is_down_state(state)
        and not graphs.is_mtp_layer(state.layer_name)
    )


def _prepare_pinned_profile() -> bool:
    """Warm genuine mined launches while the outer capture gate is still open, so the
    profiling capture can record them; whether every rank did."""
    from vllm import envs

    if not load_time_cpu_b(miner_settings()) or not envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:
        return False
    ready = False
    if graphs.enabled():
        from ..b_side.prepare import current_job, prepare_mining
        from ..mining.pipeline import reserve_hit_signals

        try:
            with gpu_mining_producer() as admitted:
                states = [state for state in all_states() if state.mineable]
                job = current_job() if admitted and states else None
                if job is not None and all(state.job_ctx is not None for state in states):
                    # MINER_CPU_B_ONLY follows the live job, whose B may not be prepared yet.
                    # A mined launch takes the same memory under any job.
                    keep = miner_settings().cpu_b_only
                    ready = prepare_mining(job, keep_published=keep) and _mining_recordable()
                    if ready:
                        reserve_hit_signals()
                        graphs.prime_moe_launches(torch.device("cuda", torch.cuda.current_device()))
        except Exception:
            _LOGGER.opt(exception=True).warning(
                "Pinned mining could not warm before memory profiling"
            )
            ready = False
    ready = all_ranks_agree(ready)  # every DP/EP peer must choose the same path
    _LOGGER.info(
        "Pinned memory profiling: "
        + ("mined graphs" if ready else "unmined graphs with mining reserve")
    )
    return ready


def _finish_pinned_startup() -> None:
    """MINER_PIN_MINING_JOB or MINER_CPU_B_ONLY: every mineable layer published its B at
    load and its GPU planes were evicted, so vLLM sizes the KV cache from the planes-free
    footprint once the load-time CPU B buffers are freed."""
    if not load_time_cpu_b(miner_settings()):
        return
    from ..mining.pipeline import warm_unmined_gemm

    finish_load_time_preparation()
    states = all_states()
    # Pinned publication skips normal load-time warmup. vLLM can enter a
    # profiling capture before compile_or_warm_up_model, when the evicted
    # dense weights can only serve from B'. Warm those kernels on this side
    # of the outer memory-profile capture gate, after freeing CPU B scratch.
    dense_fallbacks = [
        state
        for state in states
        if not state.experts and state.unmined_workspace is not None and state.b_prime_published
    ]
    if dense_fallbacks:
        with gpu_mining_producer() as admitted:
            if not admitted:
                raise RuntimeError(
                    "Cannot warm pinned B' fallbacks while mining admission is closed"
                )
            for state in dense_fallbacks:
                if not warm_unmined_gemm(state):
                    raise RuntimeError(f"{state.layer_name}: pinned B' fallback warmup interrupted")

    unpublished = [state.layer_name for state in states if state.mineable and not state.job_ctx]
    if unpublished:
        # Their planes stay resident and their delegates serve: only the KV cache shrinks.
        _LOGGER.warning(
            f"B was not published at load for {len(unpublished)} layer(s) "
            f"(first: {unpublished[0]}); no mining job arrived in time?"
        )


def _prepare_mining() -> bool:
    from ..b_side.prepare import current_job, prepare_mining

    if not graphs.enabled() and not miner_settings().no_mining:
        # Mining runs only inside captured CUDA graphs: eager serving (--enforce-eager or
        # cudagraph_mode NONE) skips B preparation and kernel warmup and serves unmined.
        if any(state.mineable for state in all_states()):
            _LOGGER.warning(
                "Mining disabled: this worker captures no CUDA graphs (--enforce-eager or "
                "cudagraph_mode NONE), and mining runs only inside captured graphs. "
                "Serving continues unmined."
            )
        return False
    try:
        ready = prepare_mining(current_job())
    except Exception:
        _LOGGER.opt(exception=True).warning(
            "Initial mining preparation failed; serving continues on the FP8 fallback."
        )
        return False
    manager = try_get_async_manager()
    if manager is not None:
        try:
            start_cpu_b_service(manager)
        except Exception:
            _LOGGER.opt(exception=True).warning(
                "CPU B preparation failed to start; B stays on inline GPU preparation."
            )
    return ready


# --- Worker hooks -------------------------------------------------------------------------------


def _make_capture_model_wrapper(original: Callable) -> Callable:
    def capture_model_no_mining(self: object, *args: object, **kwargs: object) -> object:
        # vLLM's profile_cudagraph_memory runs a throwaway
        # capture_model(profile_only=True) inside the memory-profile wrapper.
        profile_only = bool(kwargs.get("profile_only"))
        entry_point = "capture_model[profiling]" if profile_only else "capture_model"
        mined = not profile_only and graphs.enabled()
        # During capture, each mining launch records the layer's live B.
        # Publish B and compile every captured variant before the first capture.
        if mined:
            from ..mining.pipeline import reserve_hit_signals

            _prepare_mining()
            reserve_hit_signals()
        # The profiling capture records the mined path where every layer could already
        # record it, so vLLM's graph-pool measurement holds the mined launches.
        window = (
            graphs.capture_window()
            if mined
            else graphs.profiling_capture()
            if profile_only and _profile_mining_ready.get()
            else contextlib.nullcontext()
        )
        with mining_suspended_for_capture(entry_point), window:
            return original(self, *args, **kwargs)

    return capture_model_no_mining


def _make_profile_wrapper(entry_point: str) -> Callable[[Callable], Callable]:
    """A profiling entry point runs under the capture gate; a failed graph-memory profile
    leaves no stale graph-pool measurement."""

    def make_wrapper(original: Callable) -> Callable:
        def profile_no_mining(self: object, *args: object, **kwargs: object) -> object:
            with mining_suspended_for_capture(entry_point):
                result = original(self, *args, **kwargs)
            if entry_point == "profile_cudagraph_memory" and not result:
                graphs.clear_profiled_launches()
            return result

        return profile_no_mining

    return make_wrapper


def _make_available_memory_wrapper(original: Callable) -> Callable:
    """``determine_available_memory`` profiles under the capture gate and reserves the
    bounded mining work out of the KV cache's share."""

    def profile_no_mining(self: object, *args: object, **kwargs: object) -> object:
        graphs.clear_profiled_launches()
        _finish_pinned_startup()
        token = _profile_mining_ready.set(_prepare_pinned_profile())
        try:
            with mining_suspended_for_capture("determine_available_memory"):
                result = original(self, *args, **kwargs)
                reserve = estimate_peak_mining_bytes()
                if reserve:
                    available = int(result)
                    result = max(0, available - reserve)
                    _LOGGER.info(
                        f"Reserved {reserve / 1024**3:.2f} GiB for bounded "
                        f"Pearl mining work; KV availability {available} -> {result} bytes"
                    )
                return result
        finally:
            _profile_mining_ready.reset(token)

    return profile_no_mining


def _make_worker_warmup_wrapper(original: Callable) -> Callable:
    def warmup_then_prepare_mining(self: object, *args: object, **kwargs: object) -> object:
        result = original(self, *args, **kwargs)
        _prepare_mining()
        return result

    return warmup_then_prepare_mining


def _teardown_worker_mining() -> BaseException | None:
    error: BaseException | None = None
    for step, label in (
        (close_mining_admission, "mining-admission closure"),
        (delete_state, "process-local runtime teardown"),
        (clear_state_registry, "state-registry cleanup"),
    ):
        try:
            step()
        except BaseException as exc:
            if error is None:
                error = exc
            else:
                _LOGGER.opt(exception=exc).error(f"Pearl {label} also failed")
    return error


def _make_worker_shutdown_wrapper(original: Callable) -> Callable:
    def shutdown_with_pearl(self: object, *args: object, **kwargs: object) -> object:
        mining_error = _teardown_worker_mining()
        if mining_error is not None:
            _LOGGER.opt(exception=mining_error).error(
                "Pearl worker teardown failed; continuing native vLLM shutdown"
            )
        result = original(self, *args, **kwargs)
        if mining_error is not None:
            raise mining_error
        return result

    return shutdown_with_pearl


def _make_worker_sleep_wrapper(original: Callable) -> Callable:
    def sleep_with_pearl(self: object, level: int = 1) -> object:
        _SLEEP.before_sleep(level)
        try:
            return original(self, level=level)
        except BaseException:
            _SLEEP.fail("vLLM sleep failed")
            raise

    return sleep_with_pearl


def _make_worker_wake_wrapper(original: Callable) -> Callable:
    def wake_with_pearl(self: object, tags: list[str] | None = None) -> object:
        try:
            result = original(self, tags=tags)
        except BaseException:
            _SLEEP.fail("vLLM wake_up failed")
            raise
        _SLEEP.after_wake(tags)
        return result

    return wake_with_pearl


def _make_worker_reload_wrapper(original: Callable) -> Callable:
    def reload_with_pearl(self: object, *args: object, **kwargs: object) -> object:
        refuse_weight_rewrite("reload_weights")
        return original(self, *args, **kwargs)

    return reload_with_pearl


def _install_worker_hooks() -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    wrap_callable_once(GPUModelRunner, "capture_model", _make_capture_model_wrapper)
    for entry_point in ("profile_cudagraph_memory", "profile_run"):
        wrap_callable_once(GPUModelRunner, entry_point, _make_profile_wrapper(entry_point))
    wrap_callable_once(Worker, "determine_available_memory", _make_available_memory_wrapper)
    wrap_callable_once(Worker, "compile_or_warm_up_model", _make_worker_warmup_wrapper)
    wrap_callable_once(Worker, "shutdown", _make_worker_shutdown_wrapper)
    wrap_callable_once(Worker, "sleep", _make_worker_sleep_wrapper)
    wrap_callable_once(Worker, "wake_up", _make_worker_wake_wrapper)
    wrap_callable_once(Worker, "reload_weights", _make_worker_reload_wrapper)


# --- Sleep, wake-up and weight reload -----------------------------------------------------------
#
# Level-1 sleep offloads vLLM's weights pool to host memory and maps it back at the same
# virtual addresses on wake-up. Every Pearl tensor a captured graph or a published job
# context reads (encoded planes, steady B buffers, the FP8 fallback) was allocated while the
# model loaded, so it comes back unchanged and the published contexts stay valid. That
# matters under a pinned job, where B is prepared once at load and cannot be prepared again.
# Pearl therefore only holds its producers across the interval and checks on wake-up that no
# address moved.
#
# Level-2 sleep and ``reload_weights`` rewrite vLLM's weights, while registered Pearl layers
# serve from the copies encoded at load. Both are refused while any Pearl state is
# registered; the engine checks workers before pausing (:mod:`.engine_sleep`), so a refused
# reload aborts no request.

_SLEEP_TAGS = frozenset({"weights", "kv_cache"})


def _state_pointers() -> dict[tuple[int, str], int]:
    """Address of every CUDA tensor of every registered Pearl state and its buffers."""
    pointers: dict[tuple[int, str], int] = {}
    for state in all_states():
        owners = [(state, "")]
        if state.buffers is not None:
            owners.append((state.buffers, "buffers."))
        for owner, prefix in owners:
            for descriptor in fields(owner):
                value = getattr(owner, descriptor.name)
                if isinstance(value, torch.Tensor) and value.is_cuda:
                    pointers[(state.layer_id, f"{prefix}{descriptor.name}")] = value.data_ptr()
    return pointers


def refuse_weight_rewrite(operation: str) -> None:
    """Reject a vLLM operation that rewrites the weights Pearl states were encoded from."""
    if all_states():
        raise RuntimeError(
            f"vLLM {operation} rewrites weights that Pearl mining states were encoded "
            "from; Pearl supports level-1 sleep only. Restart the worker to load new weights."
        )


class PearlWorkerLifecycle:
    """Hold mining producers across one vLLM sleep interval.

    A failure inside the interval disables mining for the process (serving
    continues natively) and keeps producers suspended, so no mining kernel ever
    runs against storage vLLM may have changed. Wake-up itself still succeeds:
    serving does not depend on Pearl's storage check.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sleeping_tags: set[str] = set()
        self._pointers: dict[tuple[int, str], int] = {}
        self._failed = False

    def before_sleep(self, level: int) -> None:
        if level == 2:
            refuse_weight_rewrite("sleep(level=2)")
        elif level != 1:
            raise ValueError(f"unsupported vLLM sleep level {level}; expected 1 or 2")
        with self._lock:
            if self._failed:
                return
            if self._sleeping_tags:
                raise RuntimeError("vLLM sleep while a Pearl sleep interval is already open")
            suspend_mining_producers(f"vLLM sleep(level={level})")
            self._sleeping_tags = set(_SLEEP_TAGS)
        quiesced, error = wait_for_gpu_runtime_quiesced(_DRAIN_TIMEOUT_S)
        if not quiesced:
            self.fail("vLLM sleep failed")
            raise TimeoutError(f"{error} before vLLM sleep")
        pointers = _state_pointers()
        with self._lock:
            self._pointers = pointers

    def after_wake(self, tags: list[str] | None) -> None:
        awakened = _SLEEP_TAGS if tags is None else set(tags)
        with self._lock:
            if self._failed or not self._sleeping_tags:
                return
            self._sleeping_tags -= awakened
            finished = not self._sleeping_tags
            expected = self._pointers
        if "weights" in awakened:
            after = _state_pointers()
            moved = sorted(
                key for key in expected.keys() | after.keys() if expected.get(key) != after.get(key)
            )
            if moved:
                self.fail(f"vLLM wake_up moved Pearl graph-visible storage (first: {moved[:4]})")
                return
        if finished:
            with self._lock:
                self._pointers = {}
            resume_mining_producers()
            _LOGGER.info("vLLM sleep interval closed; mining producers resumed")

    def fail(self, reason: str) -> None:
        with self._lock:
            if self._failed:
                return
            self._failed = True
        disable_mining_after_runtime_failure(reason)


_SLEEP = PearlWorkerLifecycle()
