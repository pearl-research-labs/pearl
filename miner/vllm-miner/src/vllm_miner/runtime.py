"""Process-global CUDA mining runtime: AsyncLoopManager lifecycle and vLLM worker hooks.

Kept separate from ``plugin.py`` so importing the plugin stays CUDA-free until
vLLM binds each worker's CUDA device.
"""

import contextlib
import sys
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar

from miner_base.async_loop_manager import AsyncLoopManager
from miner_base.settings import MinerSettings
from miner_utils import get_logger
from pearl_gateway.config import MinerRpcConfig

from . import graph_replay
from .capture import (
    close_mining_admission,
    gpu_mining_producer,
    in_suspend_mining_launches,
    mining_gpu_work_idle,
    mining_suspended_for_capture,
    open_mining_admission,
    resume_submissions_after_capture,
    suspend_mining_launches,
)
from .plugin import wrap_callable_once
from .settings import miner_settings, set_miner_settings

_LOGGER = get_logger("vllm.pearl_miner")

_init_lock = threading.Lock()
_lifecycle_lock = threading.RLock()
_async_manager: AsyncLoopManager | None = None
_runtime_poisoned = False
_runtime_startup_disabled = False
_GPU_RUNTIME_DRAIN_TIMEOUT_SECONDS = 60.0
_profile_mining_ready = ContextVar("pearl_profile_mining_ready", default=False)


# ---------------------------------------------------------------------------
# Process-global AsyncLoopManager lifecycle
# ---------------------------------------------------------------------------


def get_async_manager() -> AsyncLoopManager:
    if _runtime_poisoned:
        raise RuntimeError("GPU runtime is poisoned after an incomplete teardown")
    if _async_manager is None:
        raise RuntimeError("Async Loop Manager has not been initialized yet")
    return _async_manager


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
        from .pipeline import completions_idle

        manager.register_drain_predicate(mining_gpu_work_idle)
        manager.register_drain_predicate(completions_idle)
        manager.register_drain_barrier(close_mining_admission)
        manager.register_drain_release(open_mining_admission)

        close_mining_admission()
        manager.start()
        _async_manager = manager
        set_miner_settings(resolved)
        open_mining_admission()
        _LOGGER.info(f"Mining state initialized, settings={resolved}")


def wait_for_gpu_runtime_quiesced(timeout: float) -> tuple[bool, str | None]:
    """Wait for mining GPU work, then its host continuations; ``(False, why)`` on timeout."""
    from .capture import wait_for_mining_producers_idle
    from .pipeline import wait_for_mining_continuations_idle

    deadline = time.monotonic() + timeout
    if not wait_for_mining_producers_idle(timeout):
        return False, "mining GPU work did not quiesce"
    remaining = max(0.0, deadline - time.monotonic())
    if not wait_for_mining_continuations_idle(remaining):
        return False, "mining host continuations did not quiesce"
    return True, None


def _reset_loaded_launch_caches() -> None:
    """Drop the LPS, down-projection, zero-pad and dispatch workspaces, warm-up records and
    staging threads of whichever of those modules this process loaded."""
    for name in ("lps", "w2_lps", "zero_pad", "dispatch_pack"):
        module = sys.modules.get(f"{__package__}.{name}")
        if module is not None:
            module.reset()


def delete_state() -> None:
    """Tear down the process-global GPU runtime in dependency order."""
    global _async_manager, _runtime_poisoned
    with _lifecycle_lock:
        from .cpu_b import stop_cpu_b_service
        from .job_prep import shutdown_retain_pool, unpublish_contexts

        manager = _async_manager
        if manager is not None:
            manager.abort_pending_submissions()
        close_mining_admission()
        failure: BaseException | None = None
        try:
            if manager is not None:
                safe, error = wait_for_gpu_runtime_quiesced(_GPU_RUNTIME_DRAIN_TIMEOUT_SECONDS)
                if not safe:
                    raise RuntimeError(f"{error} during runtime teardown")
            stop_cpu_b_service()
            unpublish_contexts()
            shutdown_retain_pool()
            graph_replay.reset()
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


# ---------------------------------------------------------------------------
# vLLM worker/runner hooks
# ---------------------------------------------------------------------------


def ensure_pearl_runtime_initialized() -> None:
    """Boot the mining runtime and vLLM hooks after the worker selects its CUDA device."""
    with _init_lock:
        # Register pearl::apply_linear before model load for vLLM AOT compile cache hits.
        from . import linear_op  # noqa: F401
        from .graph_hooks import install_graph_hooks

        init_async_manager()
        _install_capture_phase_hook()
        _install_shutdown_hook()
        _install_worker_lifecycle_hooks()
        _install_serving_activity_hook()
        install_graph_hooks()


def rollback_pearl_runtime_startup() -> bool:
    from .state import clear_state_registry

    try:
        if try_get_async_manager() is not None:
            delete_state()
        clear_state_registry()
    except BaseException:
        _LOGGER.opt(exception=True).error("Pearl runtime startup rollback failed")
        return False
    return True


def _gpu_model_runner_class() -> type[object]:
    """vLLM's GPU model runner (V2, ``vllm/v1/worker/gpu/model_runner.py``)."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    return GPUModelRunner


def _make_capture_model_wrapper(original: object) -> object:
    def capture_model_no_mining(self: object, *args: object, **kwargs: object) -> object:
        # vLLM's profile_cudagraph_memory runs a throwaway
        # capture_model(profile_only=True) inside the memory-profile wrapper; the
        # one-shot submission suspension must outlive it until the real capture.
        profile_only = bool(kwargs.get("profile_only"))
        entry_point = "capture_model[profiling]" if profile_only else "capture_model"
        captured = False
        mined = not profile_only and graph_replay.enabled()
        # During capture, each mining launch records the layer's live B.
        # Publish B and compile every captured variant before the first capture.
        if mined:
            from .pipeline import reserve_hit_signals

            _prepare_mining()
            reserve_hit_signals()
        # The profiling capture records the mined path where every layer could already
        # record it, so vLLM's graph-pool measurement holds the mined launches.
        window = (
            graph_replay.capture_window()
            if mined
            else graph_replay.profiling_capture()
            if profile_only and _profile_mining_ready.get()
            else contextlib.nullcontext()
        )
        try:
            with mining_suspended_for_capture(entry_point):
                with window:
                    result = original(self, *args, **kwargs)
                captured = True
                return result
        finally:
            if captured and not profile_only:
                try:
                    resume_submissions_after_capture()
                except Exception:
                    _LOGGER.opt(exception=True).warning(
                        "Failed to resume winner checks after CUDA-graph capture."
                    )

    return capture_model_no_mining


def _mining_recordable() -> bool:
    """Check readiness to capture every mineable layer's mining kernels.

    Mining in CUDA graphs must be enabled, each layer's B must be published
    (``MINER_PIN_MINING_JOB`` publishes at load), and every capture variant
    must be compiled. Layers missing readiness record their unmined path.
    """
    if not graph_replay.enabled():
        return False
    from . import lps, w2_lps
    from .pipeline import variant_ready
    from .state import all_states

    states = [state for state in all_states() if state.mineable]
    if not states or not all(
        state.job_ctx is not None
        and all(variant_ready(bucket, state) for bucket in graph_replay.layer_buckets(state))
        for state in states
    ):
        return False
    admitted = lps.admitted_layers(states)
    return all(
        lps.is_warm(state) and w2_lps.is_warm(state)
        for state in states
        if state.layer_id in admitted
        and not w2_lps.is_down_state(state)
        and not graph_replay.is_mtp_layer(state.layer_name)
    )


def _all_ranks_ready_for_profiling(ready: bool) -> bool:
    """Use vLLM's CPU world group so every DP/EP peer chooses the same path."""
    import torch

    if not torch.distributed.is_initialized():
        return ready
    from vllm.distributed import get_world_group

    world = get_world_group()
    if world.world_size <= 1:
        return ready
    ready_on_all = torch.tensor([ready], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(
        ready_on_all, op=torch.distributed.ReduceOp.MIN, group=world.cpu_group
    )
    return bool(ready_on_all.item())


def _prepare_pinned_profile() -> bool:
    """Warm genuine mined launches while the outer capture gate is still open."""
    from vllm import envs

    if not miner_settings().pin_mining_job or not envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:
        return False
    ready = False
    if graph_replay.enabled():
        import torch

        from .job_prep import current_job, prepare_mining
        from .pipeline import reserve_hit_signals
        from .state import all_states

        try:
            with gpu_mining_producer() as admitted, suspend_mining_launches():
                states = [state for state in all_states() if state.mineable]
                job = current_job() if admitted and states else None
                if job is not None and all(state.job_ctx is not None for state in states):
                    ready = prepare_mining(job) and _mining_recordable()
                    if ready:
                        reserve_hit_signals()
                        graph_replay.prime_moe_launches(
                            torch.device("cuda", torch.cuda.current_device())
                        )
        except Exception:
            _LOGGER.opt(exception=True).warning(
                "Pinned mining could not warm before memory profiling"
            )
            ready = False
    ready = _all_ranks_ready_for_profiling(ready)
    _LOGGER.info(
        "Pinned memory profiling: "
        + ("mined graphs" if ready else "unmined graphs with mining reserve")
    )
    return ready


def _make_memory_profile_wrapper(
    entry_point: str, *, reserve_mining_memory: bool = False
) -> Callable[[object], object]:
    def make_wrapper(original: object) -> object:
        def profile_no_mining(self: object, *args: object, **kwargs: object) -> object:
            if not reserve_mining_memory:
                with mining_suspended_for_capture(entry_point):
                    result = original(self, *args, **kwargs)
                if entry_point == "profile_cudagraph_memory" and not result:
                    graph_replay.clear_profiled_launches()
                return result

            from .memory import estimate_peak_mining_bytes

            graph_replay.clear_profiled_launches()
            _finish_pinned_startup()
            token = _profile_mining_ready.set(_prepare_pinned_profile())
            try:
                with mining_suspended_for_capture(entry_point):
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

    return make_wrapper


def _finish_pinned_startup() -> None:
    """MINER_PIN_MINING_JOB: every mineable layer published its B at load and its GPU planes
    were evicted, so vLLM sizes the KV cache from the planes-free footprint once the load-time
    CPU B buffers are freed."""
    settings = miner_settings()
    if not settings.pin_mining_job or settings.no_mining:
        return
    from .cpu_b import finish_load_time_preparation
    from .pipeline import warm_unmined_gemm
    from .state import all_states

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
            f"MINER_PIN_MINING_JOB: B was not published at load for {len(unpublished)} "
            f"layer(s) (first: {unpublished[0]}); no mining job arrived in time?"
        )


def _prepare_mining() -> bool:
    from .cpu_b import start_cpu_b_service
    from .job_prep import current_job, prepare_mining

    if not graph_replay.enabled() and not miner_settings().no_mining:
        # Mining runs only inside captured CUDA graphs: eager serving (--enforce-eager or
        # cudagraph_mode NONE) skips B preparation and kernel warmup and serves unmined.
        from .state import all_states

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


def _make_worker_warmup_wrapper(original: object) -> object:
    def warmup_no_mining(self: object, *args: object, **kwargs: object) -> object:
        with suspend_mining_launches():
            result = original(self, *args, **kwargs)
            _prepare_mining()
            return result

    return warmup_no_mining


def _install_capture_phase_hook() -> None:
    runner_cls = _gpu_model_runner_class()
    wrap_callable_once(runner_cls, "capture_model", _make_capture_model_wrapper)
    for entry_point in ("profile_cudagraph_memory", "profile_run"):
        wrap_callable_once(runner_cls, entry_point, _make_memory_profile_wrapper(entry_point))

    try:
        from vllm.v1.worker.gpu_worker import Worker as gpu_worker_cls
    except ImportError:
        _LOGGER.opt(exception=True).warning(
            "Could not import the GPU worker; initialization forwards may mine."
        )
        return
    wrap_callable_once(
        gpu_worker_cls,
        "determine_available_memory",
        _make_memory_profile_wrapper("determine_available_memory", reserve_mining_memory=True),
    )
    wrap_callable_once(gpu_worker_cls, "compile_or_warm_up_model", _make_worker_warmup_wrapper)


def _teardown_worker_mining() -> BaseException | None:
    from .state import clear_state_registry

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


def _make_worker_shutdown_wrapper(original: object) -> object:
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


def _install_shutdown_hook() -> None:
    from vllm.v1.worker.gpu_worker import Worker as gpu_worker_cls

    wrap_callable_once(gpu_worker_cls, "shutdown", _make_worker_shutdown_wrapper)


def _make_worker_sleep_wrapper(original: object) -> object:
    def sleep_with_pearl(self: object, level: int = 1) -> object:
        from .lifecycle import worker_lifecycle

        owner = worker_lifecycle()
        owner.before_sleep(level)
        try:
            return original(self, level=level)
        except BaseException:
            owner.fail("vLLM sleep failed")
            raise

    return sleep_with_pearl


def _make_worker_wake_wrapper(original: object) -> object:
    def wake_with_pearl(self: object, tags: list[str] | None = None) -> object:
        from .lifecycle import worker_lifecycle

        owner = worker_lifecycle()
        try:
            result = original(self, tags=tags)
        except BaseException:
            owner.fail("vLLM wake_up failed")
            raise
        owner.after_wake(tags)
        return result

    return wake_with_pearl


def _make_worker_reload_wrapper(original: object) -> object:
    def reload_with_pearl(self: object, *args: object, **kwargs: object) -> object:
        from .lifecycle import refuse_weight_rewrite

        refuse_weight_rewrite("reload_weights")
        return original(self, *args, **kwargs)

    return reload_with_pearl


def _install_worker_lifecycle_hooks() -> None:
    from vllm.v1.worker.gpu_worker import Worker as gpu_worker_cls

    wrap_callable_once(gpu_worker_cls, "sleep", _make_worker_sleep_wrapper)
    wrap_callable_once(gpu_worker_cls, "wake_up", _make_worker_wake_wrapper)
    wrap_callable_once(gpu_worker_cls, "reload_weights", _make_worker_reload_wrapper)


def run_serving_step_completion() -> None:
    """Credit the step's replayed mined graphs and consume any hit.

    Runs after the runner's execute_model and again after sample_tokens, where
    drafter graphs replay. A failure, a native panic included (pyo3's
    ``PanicException`` is a ``BaseException``), is counted and logged and the
    serving step still returns its output.
    """
    import torch

    from . import zero_pad
    from .winners import record_hit_path_failure

    device = torch.device("cuda", torch.cuda.current_device())
    try:
        from .pipeline import graph_replay_step_completion

        graph_replay_step_completion(device)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        record_hit_path_failure("step_completion", exc)
    # Wake the pad-record workers at step end, before the host gap, so they
    # commit the next steps off the serving critical path.
    zero_pad.prefetch_replay(device)


def _install_serving_activity_hook() -> None:
    def make_activity_wrapper(original: object) -> object:
        def execute_model_with_activity(
            self: object, scheduler_output: object, *args: object, **kwargs: object
        ) -> object:
            # V2 routes profiling forwards through execute_model(dummy_run=True),
            # and vLLM runs warm-up steps through execute_model before
            # capture_model; neither is the first serving step.
            serving = not kwargs.get("dummy_run")
            if serving and not in_suspend_mining_launches():
                resume_submissions_after_capture()
            if not serving or not graph_replay.enabled():
                return original(self, scheduler_output, *args, **kwargs)
            from .job_prep import publish_live_job

            publish_live_job()
            result = original(self, scheduler_output, *args, **kwargs)
            run_serving_step_completion()
            return result

        return execute_model_with_activity

    def make_sample_wrapper(original: object) -> object:
        def sample_tokens_with_completion(self: object, *args: object, **kwargs: object) -> object:
            result = original(self, *args, **kwargs)
            if graph_replay.enabled():
                run_serving_step_completion()
            return result

        return sample_tokens_with_completion

    runner_cls = _gpu_model_runner_class()
    wrap_callable_once(runner_cls, "execute_model", make_activity_wrapper)
    wrap_callable_once(runner_cls, "sample_tokens", make_sample_wrapper)
