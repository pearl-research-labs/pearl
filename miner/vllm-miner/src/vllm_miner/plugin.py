"""CUDA-free vLLM plugin registration and deferred post-init_device worker hook."""

import functools
import threading
from collections.abc import Callable

from miner_base.settings import MinerSettings
from miner_utils import get_logger

_LOGGER = get_logger("vllm.pearl_miner")
_install_lock = threading.Lock()


def wrap_callable_once(
    owner: object, name: str, make_wrapper: Callable, *, require: bool = True
) -> None:
    """Replace ``owner.<name>`` with ``make_wrapper(original)`` at most once."""
    original = getattr(owner, name) if require else getattr(owner, name, None)
    if original is None or getattr(original, "_pearl_wrapped_once", False):
        return
    wrapper = functools.wraps(original)(make_wrapper(original))
    wrapper._pearl_wrapped_once = True
    setattr(owner, name, wrapper)


def _init_runtime_if_cuda(wrapper: object) -> None:
    vllm_config = getattr(wrapper, "vllm_config", None)
    device_config = getattr(vllm_config, "device_config", None)
    if getattr(device_config, "device_type", None) != "cuda":
        return
    # Lazy import so non-CUDA/API processes never initialize the CUDA runtime.
    from .runtime import (
        disable_mining_after_runtime_failure,
        ensure_pearl_runtime_initialized,
        mining_disabled_by_runtime_failure,
        rollback_pearl_runtime_startup,
    )

    try:
        ensure_pearl_runtime_initialized()
    except Exception as exc:
        if not rollback_pearl_runtime_startup():
            _LOGGER.opt(exception=True).error(
                "Pearl runtime startup could not roll back safely; vLLM worker init is aborted"
            )
            raise
        disable_mining_after_runtime_failure(f"Pearl runtime startup failed ({type(exc).__name__})")
    if mining_disabled_by_runtime_failure():
        _LOGGER.error("Pearl runtime startup rolled back; native vLLM serving continues")


def install_pearl_worker_runtime_hook() -> None:
    """Wrap ``WorkerWrapperBase.init_device`` to boot the mining runtime after device binding."""
    try:
        from vllm.v1.worker.worker_base import WorkerWrapperBase
    except ImportError:
        _LOGGER.opt(exception=True).warning(
            "Could not import WorkerWrapperBase; Pearl runtime will init lazily."
        )
        return

    def make_wrapper(original: object) -> object:
        def init_device_then_pearl_runtime(self: object, *args: object, **kwargs: object) -> object:
            result = original(self, *args, **kwargs)
            _init_runtime_if_cuda(self)
            return result

        return init_device_then_pearl_runtime

    with _install_lock:
        wrap_callable_once(WorkerWrapperBase, "init_device", make_wrapper)


def install_strict_cadence_scheduler() -> None:
    """Make ``StrictCadenceAsyncScheduler`` vLLM's default scheduler class.

    Wraps ``SchedulerConfig.get_scheduler_cls``, which the engine core calls once, after
    ``VllmConfig`` has settled async scheduling. A ``--scheduler-cls`` the user gave wins.
    """
    from vllm.config import SchedulerConfig

    def make_wrapper(original: Callable) -> Callable:
        def get_scheduler_cls(self: SchedulerConfig) -> type:
            if self.scheduler_cls is not None:
                _LOGGER.info(
                    f"Scheduler: --scheduler-cls {self.scheduler_cls} (user-given); "
                    "Pearl strict prefill cadence is off"
                )
                return original(self)
            if not self.async_scheduling:
                # The serving setup is async; there is no sync-scheduler variant.
                _LOGGER.warning(
                    "Scheduler: vLLM chose synchronous scheduling; "
                    "Pearl strict prefill cadence is off"
                )
                return original(self)
            from .scheduler import StrictCadenceAsyncScheduler

            _LOGGER.info(
                "Scheduler: Pearl StrictCadenceAsyncScheduler "
                f"(prefill_schedule_interval={self.prefill_schedule_interval})"
            )
            return StrictCadenceAsyncScheduler

        return get_scheduler_cls

    with _install_lock:
        wrap_callable_once(SchedulerConfig, "get_scheduler_cls", make_wrapper)


def register_pearl_miner_layer() -> None:
    """Register the Pearl quantization method, scheduler and engine reload boundary; defer
    CUDA runtime setup to init_device."""
    from .engine_lifecycle import install_engine_reload_boundary

    install_pearl_worker_runtime_hook()
    install_strict_cadence_scheduler()
    with _install_lock:
        install_engine_reload_boundary()
    if MinerSettings().register_quantization:
        from vllm.model_executor.layers.quantization import register_quantization_config

        from .vllm_pearl_config import PearlConfig

        register_quantization_config("pearl")(PearlConfig)
