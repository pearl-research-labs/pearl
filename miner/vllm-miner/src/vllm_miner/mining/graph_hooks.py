"""vLLM hooks that record each captured graph's mining launches and credit them on replay.

Wraps ``CUDAGraphWrapper``, ``BreakableCUDAGraphWrapper`` and the V2 ``CudaGraphManager``;
encoder budget graphs capture the unmined path. A missing seam fails installation.
"""

from collections.abc import Callable
from typing import Any

import torch
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.compilation.cuda_graph import CUDAGraphWrapper
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

from ..plugin.register import wrap_callable_once
from . import credit as graph_replay
from .gate import register_mining_completion

# Owner instance attribute: {descriptor: manifest}. Replaced on every
# (re)capture, even with an empty manifest, and dropped by a capture outside
# the window and with the owner's graphs (``clear_graphs``, V2
# ``release_graphs``), so a recapture that recorded no mining never replays
# its predecessor's credit.
_MANIFEST_ATTR = "_pearl_graph_manifests"


def install_graph_hooks() -> None:
    wrap_callable_once(CUDAGraphWrapper, "__call__", _make_call_wrapper)
    wrap_callable_once(CUDAGraphWrapper, "clear_graphs", _make_clear_wrapper)
    wrap_callable_once(BreakableCUDAGraphWrapper, "_capture", _make_breakable_capture_wrapper)
    wrap_callable_once(BreakableCUDAGraphWrapper, "_replay", _make_breakable_replay_wrapper)
    wrap_callable_once(BreakableCUDAGraphWrapper, "clear_graphs", _make_clear_wrapper)
    wrap_callable_once(CudaGraphManager, "capture", _make_v2_capture_wrapper)
    wrap_callable_once(CudaGraphManager, "run_fullgraph", _make_v2_run_fullgraph_wrapper)
    wrap_callable_once(CudaGraphManager, "release_graphs", _make_clear_wrapper)
    wrap_callable_once(EncoderCudaGraphManager, "_capture_budget_graph", _make_encoder_wrapper)


def _manifests(owner: Any) -> dict:
    return owner.__dict__.setdefault(_MANIFEST_ATTR, {})


def _manifest(owner: Any, descriptor: Any) -> graph_replay.Manifest:
    return owner.__dict__.get(_MANIFEST_ATTR, {}).get(descriptor, ())


def _dispatch_descriptor(wrapper: Any) -> Any | None:
    """The batch descriptor iff this call captures or replays (the wrapper's
    own dispatch check); otherwise it runs its runnable eagerly."""
    if not is_forward_context_available():
        return None
    context = get_forward_context()
    if context.cudagraph_runtime_mode != wrapper.runtime_mode:
        return None
    return context.batch_descriptor


def _make_call_wrapper(original: Any) -> Any:
    def call_with_mining_credit(self: Any, *args: Any, **kwargs: Any) -> Any:
        descriptor = _dispatch_descriptor(self)
        if descriptor is None:
            return original(self, *args, **kwargs)
        entry = self.concrete_cudagraph_entries.get(descriptor)
        if entry is None or entry.cudagraph is None:
            if not graph_replay.in_capture_window():
                _manifests(self).pop(descriptor, None)
                return original(self, *args, **kwargs)
            full = self.runtime_mode.name == "FULL"
            return _capture(original, self, descriptor, full, args, kwargs)
        return _replay(original, self, descriptor, args, kwargs)

    return call_with_mining_credit


def _make_clear_wrapper(original: Any) -> Any:
    def clear_with_manifests(self: Any, *args: Any, **kwargs: Any) -> Any:
        self.__dict__.pop(_MANIFEST_ATTR, None)
        return original(self, *args, **kwargs)

    return clear_with_manifests


def _make_breakable_capture_wrapper(original: Any) -> Any:
    def capture_with_manifest(self: Any, entry: Any, args: tuple, kwargs: dict) -> Any:
        if not graph_replay.in_capture_window():
            _manifests(self).pop(entry.batch_descriptor, None)
            return original(self, entry, args, kwargs)
        return _capture(original, self, entry.batch_descriptor, False, (entry, args, kwargs), {})

    return capture_with_manifest


def _make_breakable_replay_wrapper(original: Any) -> Any:
    def replay_with_credit(self: Any, entry: Any, args: tuple, kwargs: dict) -> Any:
        return _replay(original, self, entry.batch_descriptor, (entry, args, kwargs), {})

    return replay_with_credit


def _make_v2_capture_wrapper(original: Any) -> Any:
    def capture_with_manifests(self: Any, create_forward_fn: Any, *args: Any, **kwargs: Any) -> Any:
        mining = graph_replay.in_capture_window()
        factory = _manifest_forward_factory(create_forward_fn, _manifests(self), mining)
        return original(self, factory, *args, **kwargs)

    return capture_with_manifests


def _manifest_forward_factory(create_forward_fn: Any, manifests: dict, mining: bool) -> Any:
    """Slice the capture manifest per descriptor around each capturing forward
    (``mining``: inside the capture window; else drop the descriptor's manifest).

    Only the forward that runs while the stream captures owns a graph: the
    warmup run of the same forward records nothing, and PIECEWISE descriptors
    capture deeper, inside the hooked wrappers, so their forward is not yet
    capturing at this level.
    """

    def factory(desc: Any, *fargs: Any, **fkwargs: Any) -> Any:
        forward_fn = create_forward_fn(desc, *fargs, **fkwargs)

        def forward_with_manifest(*args: Any, **kwargs: Any) -> Any:
            if not torch.cuda.is_current_stream_capturing():
                return forward_fn(*args, **kwargs)
            if not mining:
                manifests.pop(desc, None)
                return forward_fn(*args, **kwargs)
            full = desc.cg_mode.name == "FULL"
            result, manifest = _record_capture(full, lambda: forward_fn(*args, **kwargs))
            manifests[desc] = manifest
            return result

        return forward_with_manifest

    return factory


def _make_v2_run_fullgraph_wrapper(original: Any) -> Any:
    def run_with_credit(self: Any, desc: Any, *args: Any, **kwargs: Any) -> Any:
        manifest = _manifest(self, desc)
        if not manifest:
            return original(self, desc, *args, **kwargs)
        return _run_mined_replay(manifest, lambda: original(self, desc, *args, **kwargs))

    return run_with_credit


def _make_encoder_wrapper(original: Any) -> Any:
    def capture_without_mining(self: Any, *args: Any, **kwargs: Any) -> Any:
        with graph_replay.capture_window_suppressed():
            return original(self, *args, **kwargs)

    return capture_without_mining


def _record_capture(full: bool, run: Callable[[], Any]) -> tuple[Any, graph_replay.Manifest]:
    """Run one capture and return its result with the launches it recorded. The
    thread's manifest is cut back to its starting length either way, so a failed
    capture leaks nothing into the next one and finished captures do not accumulate."""
    start = graph_replay.begin_capture_manifest()
    try:
        with graph_replay.full_graph_capture(full):
            result = run()
        return result, graph_replay.capture_manifest_since(start)
    finally:
        graph_replay.truncate_capture_manifest(start)


def _capture(
    original: Any, owner: Any, descriptor: Any, full: bool, args: tuple, kwargs: dict
) -> Any:
    result, manifest = _record_capture(full, lambda: original(owner, *args, **kwargs))
    _manifests(owner)[descriptor] = manifest
    return result


def _replay(original: Any, owner: Any, descriptor: Any, args: tuple, kwargs: dict) -> Any:
    manifest = _manifest(owner, descriptor)
    if not manifest:
        return original(owner, *args, **kwargs)
    return _run_mined_replay(manifest, lambda: original(owner, *args, **kwargs))


class _ReplayInflight:
    """Host-side ownership of one mined replay from before its enqueue, so a
    drain closing admission cannot pass between the enqueue and its fence."""

    def __init__(self) -> None:
        self._done = False

    def query(self) -> bool:
        return self._done


def _run_mined_replay(manifest: graph_replay.Manifest, replay: Any) -> Any:
    """Sample the job, stage the LPS pad records and enqueue the replay as one
    submission batch (a B publication cannot land between them), fence it,
    then record its credit. Staging gives every replayed pad launch a fresh
    nonce: a record replayed twice would mine the same plane twice."""
    from ..moe import pad_block as zero_pad
    from ..plugin.runtime import try_get_async_manager
    from .pipeline import replay_manifest_credit

    inflight = _ReplayInflight()
    register_mining_completion(inflight)
    try:
        with graph_replay.graph_submission():
            manager = try_get_async_manager()
            job = None if manager is None else manager.get_mining_job()
            credit = 0 if job is None else replay_manifest_credit(manifest, job)
            zero_pad.stage_replay(layers={layer_id for layer_id, _ in manifest})
            result = replay()
    finally:
        # Unconditional (also for a zero-credit or failed replay): drains wait
        # for the replayed mining kernels either way.
        event = torch.cuda.Event()
        event.record()
        register_mining_completion(event)
        inflight._done = True
    graph_replay.add_replay_credit(credit, job)
    graph_replay.note_mined_replays()
    return result
