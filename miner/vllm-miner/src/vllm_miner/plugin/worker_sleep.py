"""Pearl ownership of the vLLM worker's sleep, wake-up and weight reload.

Level-1 sleep offloads vLLM's weights pool to host memory and maps it back at the
same virtual addresses on wake-up. Every Pearl tensor a captured graph or a
published job context reads (encoded planes, steady B buffers, the FP8 fallback)
was allocated while the model loaded, so it comes back unchanged and the published
contexts stay valid. That matters under a pinned job, where B is prepared once at
load and cannot be prepared again. Pearl therefore only holds its producers across
the interval and checks on wake-up that no address moved.

Level-2 sleep and ``reload_weights`` rewrite vLLM's weights, while registered
Pearl layers serve from the copies encoded at load and do not re-encode in
place. Both are refused while any Pearl state is registered; the engine checks
workers before pausing (:mod:`.engine_sleep`) so a refused reload aborts no
request.
"""

import threading
from collections.abc import Iterator
from dataclasses import fields

import torch
from miner_utils import get_logger

from ..layer_state import all_states
from ..mining.gate import resume_mining_producers, suspend_mining_producers
from .runtime import disable_mining_after_runtime_failure, wait_for_gpu_runtime_quiesced

_LOGGER = get_logger(__name__)
_QUIESCE_TIMEOUT_S = 60.0
_SLEEP_TAGS = frozenset({"weights", "kv_cache"})


def _cuda_tensors(owner: object, prefix: str) -> Iterator[tuple[str, torch.Tensor]]:
    for descriptor in fields(owner):
        value = getattr(owner, descriptor.name)
        if isinstance(value, torch.Tensor) and value.is_cuda:
            yield f"{prefix}{descriptor.name}", value


def _state_pointers() -> dict[tuple[int, str], int]:
    """Address of every CUDA tensor of every registered Pearl state and its buffers."""
    pointers: dict[tuple[int, str], int] = {}
    for state in all_states():
        tensors = list(_cuda_tensors(state, ""))
        if state.buffers is not None:
            tensors += _cuda_tensors(state.buffers, "buffers.")
        for name, tensor in tensors:
            pointers[(state.layer_id, name)] = tensor.data_ptr()
    return pointers


def _moved_keys(
    before: dict[tuple[int, str], int], after: dict[tuple[int, str], int]
) -> list[tuple[int, str]]:
    return sorted(key for key in before.keys() | after.keys() if before.get(key) != after.get(key))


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
        quiesced, error = wait_for_gpu_runtime_quiesced(_QUIESCE_TIMEOUT_S)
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
            moved = _moved_keys(expected, _state_pointers())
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


_LIFECYCLE = PearlWorkerLifecycle()


def worker_lifecycle() -> PearlWorkerLifecycle:
    return _LIFECYCLE
