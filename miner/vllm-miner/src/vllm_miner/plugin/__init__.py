"""The vLLM side: plugin registration, the ``pearl`` quantization method, the
process runtime, memory reservation, scheduling, and sleep / weight reload.

Importing this package must stay CUDA-free (see :mod:`vllm_miner`)."""

import functools
from collections.abc import Callable


def wrap_callable_once(owner: object, name: str, hook: Callable) -> None:
    """Replace ``owner.<name>`` (once) with a wrapper calling ``hook(original, *args, **kwargs)``."""
    original = getattr(owner, name)
    if original is None or getattr(original, "_pearl_wrapped_once", False):
        return

    @functools.wraps(original)
    def wrapper(*args: object, **kwargs: object) -> object:
        return hook(original, *args, **kwargs)

    wrapper._pearl_wrapped_once = True
    setattr(owner, name, wrapper)
