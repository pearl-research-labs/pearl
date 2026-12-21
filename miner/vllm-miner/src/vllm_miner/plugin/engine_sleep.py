"""Engine-side scheduler and cache boundary around weight-reload RPCs.

A checkpoint reload pauses the scheduler (aborting running requests and clearing
the prefix cache), runs the reload once the engine is idle, and resumes
scheduling. A failed reload leaves scheduling paused, because the weights may be
half rewritten; the worker must be restarted. Workers refuse weight reload and
level-2 sleep while any Pearl state is registered
(:func:`.worker_sleep.refuse_weight_rewrite`), so the engine checks workers first
and fails before aborting requests. CUDA-free: installed in every process.
"""

from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from miner_utils import get_logger

from .register import wrap_callable_once

_LOGGER = get_logger(__name__)


class _ReloadFuture(Future[object]):
    """Server-owned reload work cannot be cancelled by a departing RPC waiter."""

    def cancel(self) -> bool:
        return False


def _is_reload_method(method: str | Callable[..., Any]) -> bool:
    return method == "reload_weights" or getattr(method, "__name__", None) == "reload_weights"


def worker_refusal(_worker: object, operation: str) -> str | None:
    """On a worker: why it refuses ``operation`` (a weight rewrite), or None."""
    from .worker_sleep import refuse_weight_rewrite

    try:
        refuse_weight_rewrite(operation)
    except RuntimeError as exc:
        return str(exc)
    return None


def _refuse_if_any_worker_does(self: object, original: Callable[..., object], operation: str):
    """Raise the first worker's refusal of ``operation``, before the engine pauses."""
    # The executor ships a callable RPC to its workers by cloudpickle;
    # VLLM_ALLOW_INSECURE_SERIALIZATION gates only the client-to-engine msgpack path.
    refusals = original(self, worker_refusal, None, (operation,), None)
    refusal = next(filter(None, refusals), None)
    if refusal is not None:
        raise RuntimeError(refusal)


def _run_reload(
    self: object,
    original: Callable[..., object],
    method: str | Callable[..., Any],
    timeout: float | None,
    args: tuple,
    kwargs: dict[str, Any] | None,
    *,
    resume_after: bool,
) -> object:
    try:
        result = original(self, method, timeout, args, kwargs)
        if resume_after:
            self.resume_scheduler()
    except BaseException:
        _LOGGER.exception(
            "Checkpoint reload failed; vLLM scheduling remains paused and the worker "
            "must be restarted."
        )
        raise
    return result


def _defer_reload_until_paused(
    self: object, pause_future: Future[object], run_reload: Callable[[], object]
) -> Future[object]:
    reload_future: Future[object] = _ReloadFuture()
    self._pearl_reload_future = reload_future

    def paused(future: Future[object]) -> None:
        try:
            future.result()
        except BaseException as exc:
            # The pause failed before the reload began: weights are untouched, so release
            # the latch and let a later reload retry.
            delattr(self, "_pearl_reload_future")
            reload_future.set_exception(exc)
            return
        try:
            result = run_reload()
        except BaseException as exc:
            # The latch stays set: the weights may be half rewritten.
            reload_future.set_exception(exc)
        else:
            delattr(self, "_pearl_reload_future")
            reload_future.set_result(result)

    pause_future.add_done_callback(paused)
    return reload_future


def _reload_with_boundary(
    self: object,
    original: Callable[..., object],
    method: str | Callable[..., Any],
    timeout: float | None,
    args: tuple,
    kwargs: dict[str, Any] | None,
) -> object:
    if getattr(self, "_pearl_reload_future", None) is not None:
        raise RuntimeError("a checkpoint reload is already waiting for vLLM to become idle")
    _refuse_if_any_worker_does(self, original, "reload_weights")

    scheduler_was_paused = self.is_scheduler_paused()
    executor_sleeping = bool(getattr(getattr(self, "model_executor", None), "is_sleeping", False))

    def run_reload() -> object:
        return _run_reload(
            self, original, method, timeout, args, kwargs, resume_after=not scheduler_was_paused
        )

    if scheduler_was_paused and executor_sleeping:
        # EngineCore.sleep already owns scheduler, request and KV quiescence.
        return run_reload()

    # An externally level-0-paused scheduler can still own live requests and caches:
    # abort and clear them too, but keep it paused afterwards.
    pause_future = self.pause_scheduler(mode="abort", clear_cache=True)
    if pause_future is None:
        return run_reload()
    # EngineCore's utility dispatch keeps the RPC pending on a Future result while the busy
    # loop drains the last step; the reload runs from the pause future's callback, never
    # blocking the thread that completes it.
    return _defer_reload_until_paused(self, pause_future, run_reload)


def _make_collective_rpc_wrapper(original: Callable[..., object]) -> Callable[..., object]:
    def collective_rpc_with_reload_boundary(
        self: object,
        method: str | Callable[..., Any],
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        if _is_reload_method(method):
            return _reload_with_boundary(self, original, method, timeout, args, kwargs)
        return original(self, method, timeout, args, kwargs)

    return collective_rpc_with_reload_boundary


def _make_sleep_wrapper(original: Callable[..., object]) -> Callable[..., object]:
    def sleep_refusing_weight_rewrites(
        self: object, level: int = 1, *args: object, **kwargs: object
    ) -> object:
        # EngineCore.sleep pauses (and aborts) before the workers see the level; a level
        # they refuse must fail first.
        if level >= 2:
            _refuse_if_any_worker_does(self, type(self).collective_rpc, f"sleep(level={level})")
        return original(self, level, *args, **kwargs)

    return sleep_refusing_weight_rewrites


def install_engine_reload_boundary() -> None:
    """Wrap ``EngineCore.collective_rpc`` and ``EngineCore.sleep`` (every process; touches
    no CUDA)."""
    from vllm.v1.engine.core import EngineCore

    wrap_callable_once(EngineCore, "collective_rpc", _make_collective_rpc_wrapper)
    wrap_callable_once(EngineCore, "sleep", _make_sleep_wrapper)
