"""CUDA-free vLLM plugin registration and deferred post-init_device worker hook."""

import os
import threading
from collections.abc import Callable

from miner_base.settings import MinerSettings
from miner_utils import get_logger

from . import wrap_callable_once
from .engine_sleep import install_engine_reload_boundary

_LOGGER = get_logger("vllm.pearl_miner")
_install_lock = threading.Lock()
# A FlashInfer CUTLASS compiler takes about 4.5 GiB.
_MEMORY_PER_COMPILE_JOB = 9 * 2**29


def limit_parallel_compiles() -> None:
    """Set ``MAX_JOBS``, unless the user did. vLLM compiles FlashInfer's missing
    mixture-of-experts kernels at engine startup, by default with one compiler per CPU,
    which can exhaust the memory. FlashInfer and torch extensions read ``MAX_JOBS``.

    The compiles get half of the memory limit (else of the machine's memory), assuming
    one vLLM server has it; several servers on an unlimited host must set ``MAX_JOBS``."""
    if "MAX_JOBS" in os.environ:
        return
    from vllm.utils.cpu_resource_utils import get_cgroup_memory_limit

    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    memory = min(memory, get_cgroup_memory_limit() or memory)
    jobs = max(1, min(len(os.sched_getaffinity(0)), memory // 2 // _MEMORY_PER_COMPILE_JOB))
    os.environ["MAX_JOBS"] = str(jobs)
    _LOGGER.info(
        f"MAX_JOBS={jobs} for kernel compiles, from the CPUs and memory; set it to override"
    )


def _init_runtime_if_cuda(wrapper: object) -> None:
    vllm_config = getattr(wrapper, "vllm_config", None)
    device_config = getattr(vllm_config, "device_config", None)
    if getattr(device_config, "device_type", None) != "cuda":
        return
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
    """Boot the mining runtime after ``WorkerWrapperBase.init_device`` binds the device."""
    try:
        from vllm.v1.worker.worker_base import WorkerWrapperBase
    except ImportError:
        _LOGGER.opt(exception=True).warning(
            "Could not import WorkerWrapperBase; Pearl runtime will init lazily."
        )
        return

    def init_device(original: Callable, self: object, *args: object, **kwargs: object) -> object:
        result = original(self, *args, **kwargs)
        _init_runtime_if_cuda(self)
        return result

    with _install_lock:
        wrap_callable_once(WorkerWrapperBase, "init_device", init_device)


def install_strict_cadence_scheduler() -> None:
    """Make ``StrictCadenceAsyncScheduler`` vLLM's default scheduler class.

    Wraps ``SchedulerConfig.get_scheduler_cls``, which the engine core calls once, after
    ``VllmConfig`` has settled async scheduling. A user-given ``--scheduler-cls`` wins.
    """
    from vllm.config import SchedulerConfig

    def get_scheduler_cls(original: Callable, self: SchedulerConfig) -> type:
        if self.scheduler_cls is not None:
            _LOGGER.info(
                f"Scheduler: --scheduler-cls {self.scheduler_cls} (user-given); "
                "Pearl strict prefill cadence is off"
            )
            return original(self)
        if not self.async_scheduling:
            # The serving setup is async; there is no sync-scheduler variant.
            _LOGGER.warning(
                "Scheduler: vLLM chose synchronous scheduling; Pearl strict prefill cadence is off"
            )
            return original(self)
        from .scheduler import StrictCadenceAsyncScheduler

        _LOGGER.info(
            "Scheduler: Pearl StrictCadenceAsyncScheduler "
            f"(prefill_schedule_interval={self.prefill_schedule_interval})"
        )
        return StrictCadenceAsyncScheduler

    with _install_lock:
        wrap_callable_once(SchedulerConfig, "get_scheduler_cls", get_scheduler_cls)


def register_pearl_miner_layer() -> None:
    """Register the Pearl quantization method, scheduler and engine reload boundary; defer
    CUDA runtime setup to init_device."""
    limit_parallel_compiles()
    install_pearl_worker_runtime_hook()
    install_strict_cadence_scheduler()
    with _install_lock:
        install_engine_reload_boundary()
    if MinerSettings().register_quantization:
        from vllm.model_executor.layers.quantization import register_quantization_config

        from .quant_method import PearlConfig

        register_quantization_config("pearl")(PearlConfig)
