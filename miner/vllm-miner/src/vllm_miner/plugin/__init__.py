"""The vLLM side: plugin registration, the ``pearl`` quantization method, the
process runtime, memory reservation, scheduling, and sleep / weight reload.

Importing this package must stay CUDA-free (see :mod:`vllm_miner`)."""

import functools
from collections.abc import Callable


def wrap_callable_once(owner: object, name: str, make_wrapper: Callable) -> None:
    """Replace ``owner.<name>`` with ``make_wrapper(original)`` at most once."""
    original = getattr(owner, name)
    if original is None or getattr(original, "_pearl_wrapped_once", False):
        return
    wrapper = functools.wraps(original)(make_wrapper(original))
    wrapper._pearl_wrapped_once = True
    setattr(owner, name, wrapper)
