"""Mining in CUDA graphs: the capture window, launch manifests and replay credit.

Captured launches append ``(layer_id, credit)`` to a manifest that the replay
hooks credit under the live job; captured MoE launches credit through device
tile counters and freeze hits into the device's ``MoeFreezeSlot`` instead.
The per-step completion (``pipeline.replay_step_completion``) drains both.
"""

import contextlib
import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from ..settings import miner_settings
from .gate import cuda_device_index

if TYPE_CHECKING:
    from pearl_gemm import HitSignal, MoeFreezeSlot

    from ..layer_state import LayerState

type LaunchKind = Literal["dense", "moe", "moe_rows"]
type Manifest = tuple[tuple[int, int], ...]

# The padded row counts a captured launch (mined or B' served) records at.
BUCKETS = (64, 128, 256, 384, 512, 768, 1024, 2048, 3072, 4096, 6144, 8192, 16384, 32768)
# The decode MoE decode pad launches of FULL graphs.
MOE_MIN_TOKENS = 64
MOE_MAX_BUCKET = 512
# MoE launches over their gathered real rows (prefill).
MOE_ROWS_MIN_TOKENS = 8192
MOE_ROWS_MAX_BUCKET = 32768
# Dense layers (o_proj) mine only in prefill-size captures; decode graphs serve them from B'.
DENSE_MIN_TOKENS = 2048
DENSE_MAX_BUCKET = 4096
# The MTP layer's floor; above MOE_MAX_BUCKET, so the drafter never mines at decode.
MTP_MIN_TOKENS = 1024
# Per-step graph completions in flight.
COMPLETION_INFLIGHT_LIMIT = 2

_local = threading.local()
_lock = threading.Lock()
# Whether this worker captures CUDA graphs (decided at weight loading, where
# vLLM's config is current; see :func:`detect_graph_capture`).
_captures_graphs = False
# The first decoder-layer index of the MTP drafter, None without one (decided
# with ``_captures_graphs``; see :func:`mtp_first_layer`).
_mtp_first_layer: int | None = None
_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)\.")
# Replay credit keyed by the identity of the job sampled at each replay's
# enqueue. Values are [credit, job]: the job reference keeps its id from being
# reused while credit is pending.
_pending_replay_credit: dict[int, list] = {}
# Mined-graph replays since the last per-step drain: the winner check is
# attached whenever this is nonzero, because a replay can publish its hit
# after the host-side doorbell poll.
_pending_mined_replays = 0
_submission_lock = threading.RLock()
_capture_end_hooks: list[Callable[[], None]] = []
# Dense and gathered-prefill launch buckets actually captured by the latest
# successful memory profile. The FULL sample can miss the decode pad decode graphs.
_profiled_launches: frozenset[tuple[int, int]] = frozenset()

# Saturating bound on deferred replay credit. Credit accumulates between steps
# only while the bounded completion slots stay busy, so hitting it means
# completions are stuck: the excess is dropped (fail-closed).
_PENDING_REPLAY_CREDIT_CAP = 1 << 50

# Captured MoE launches: per device, the freeze slot every launch's epilogue
# freezes a hit into; per MoE layer, its (1,) int64 tile-rows counter, views
# of one contiguous backing per device where they fit (one D2H per drain).
_moe_slots: dict[int, "MoeFreezeSlot"] = {}
_moe_tile_rows: dict[int, torch.Tensor] = {}
_moe_tile_rows_order: list[int] = []
_moe_tile_rows_views: list[torch.Tensor] = []
_moe_tile_rows_backing: torch.Tensor | None = None
# The jobs (``id``, None for no job) sampled by the mined replays since the
# last drain: the counters' rows credit only when exactly the live job is.
_moe_replay_tokens: set[int | None] = set()
# MoE layers some replay since the last drain enqueued while not live for its
# sampled job (:func:`taint_moe_layer`).
_moe_tainted_layers: set[int] = set()
# After a lifecycle reset the counters may hold rows of replays enqueued
# before it: the next drain credits nothing.
_drop_next_moe_drain = False


def detect_graph_capture() -> None:
    """Record whether this worker will capture CUDA graphs and which of its
    layers belong to an MTP drafter (call under vLLM's config)."""
    from vllm.config import get_current_vllm_config_or_none

    from .gate import will_capture_cuda_graphs

    global _captures_graphs, _mtp_first_layer
    _captures_graphs = will_capture_cuda_graphs()
    vllm_config = get_current_vllm_config_or_none()
    _mtp_first_layer = None if vllm_config is None else mtp_first_layer(vllm_config)


def enabled() -> bool:
    """Whether mining runs in captured graphs (and only there) on this worker."""
    return _captures_graphs and not miner_settings().no_mining


def mtp_first_layer(vllm_config) -> int | None:
    """The decoder-layer index of the first MTP draft layer, or None when the
    engine runs no MTP drafter.

    vLLM numbers an MTP drafter's layers after the target model's
    (``model.layers.<num_hidden_layers + i>``), so the first one is the
    target's ``num_hidden_layers``.
    """
    spec = vllm_config.speculative_config
    if spec is None or spec.method != "mtp":
        return None
    target = spec.target_model_config or vllm_config.model_config
    return int(target.hf_text_config.num_hidden_layers)


def is_mtp_layer(layer_name: str) -> bool:
    """Whether ``layer_name`` (a down state's ``.w2`` name included) is an MTP
    draft layer's."""
    if _mtp_first_layer is None:
        return False
    found = _LAYER_INDEX.search(layer_name)
    return found is not None and int(found.group(1)) >= _mtp_first_layer


def capture_bounds(kind: LaunchKind, layer_name: str = "") -> tuple[int, int]:
    """``(min_tokens, max_bucket)`` a capture of a ``kind`` launch of
    ``layer_name`` mines within. An MTP draft layer's decode pad launch has
    its own floor, above the decode ceiling: the drafter never mines at
    decode, only through its gathered prefill rows."""
    if kind == "dense":
        return DENSE_MIN_TOKENS, DENSE_MAX_BUCKET
    if kind == "moe_rows":
        return MOE_ROWS_MIN_TOKENS, MOE_ROWS_MAX_BUCKET
    mtp = is_mtp_layer(layer_name)
    floor = MTP_MIN_TOKENS if mtp else MOE_MIN_TOKENS
    return floor, MOE_MAX_BUCKET


def mined_buckets(kind: LaunchKind, layer_name: str = "") -> tuple[int, ...]:
    """The graph buckets a captured ``kind`` launch of ``layer_name`` mines at."""
    floor, ceiling = capture_bounds(kind, layer_name)
    return tuple(bucket for bucket in BUCKETS if floor <= bucket <= ceiling)


def layer_buckets(state: "LayerState") -> tuple[int, ...]:
    """The captured buckets ``state``'s mined launches run at: a dense layer's, or
    the gathered-row (prefill) launch of an MoE gate/up served from B' (its
    down state linked); none without mining in CUDA graphs. A down state mines
    no launch of its own; the decode pad launches are warmed by ``decode_pad``."""
    if not enabled():
        return ()
    if not state.experts:
        return mined_buckets("dense")
    from ..moe.decode_pad_down import linked_down

    return mined_buckets("moe_rows") if linked_down(state) is not None else ()


def hit_signal_rows() -> int:
    """Rows a dense hit payload can reach (the hit signal's capacity)."""
    return max(mined_buckets("dense"))


@contextlib.contextmanager
def capture_window() -> Iterator[None]:
    """Mark the enclosing vLLM capture as mining-recording.

    Thread-local and reentrant: only the capture thread's launches record
    mining, so a third-party capture elsewhere never bakes mining kernels into
    a graph this runtime does not credit. Primes the device's persistent
    buffers first, since nothing may be allocated outside the graph pool inside
    a capture: the hit signal and the MoE launch buffers
    (:func:`prime_moe_launches`).
    """
    from ..moe.decode_pad import forget_recorded

    device = torch.device("cuda", torch.cuda.current_device())
    _install_capture_end_hooks()
    on_capture_end(_join_pad_stream)
    # A capture that failed before its end hook left its layers recorded.
    forget_recorded(device)
    prime_moe_launches(device)
    _local.window_depth = getattr(_local, "window_depth", 0) + 1
    try:
        yield
    finally:
        _local.window_depth -= 1


def _join_pad_stream() -> None:
    """Join the deferred decode pad epilogues a capture left on the pad stream, so no
    capture ends with that stream unjoined (``decode_pad.join_pad_stream``)."""
    from ..moe.decode_pad import join_pad_stream

    join_pad_stream(torch.device("cuda", torch.cuda.current_device()))


def in_capture_window() -> bool:
    return getattr(_local, "window_depth", 0) > 0


@contextlib.contextmanager
def capture_window_suppressed() -> Iterator[None]:
    """Hide an open capture window for one nested capture whose graphs have no
    replay-credit seam (vLLM's encoder budget graphs): they record the unmined
    path instead of uncreditable mining kernels."""
    depth = getattr(_local, "window_depth", 0)
    _local.window_depth = 0
    try:
        yield
    finally:
        _local.window_depth = depth


@contextlib.contextmanager
def full_graph_capture(full: bool) -> Iterator[None]:
    """Mark the enclosing capture FULL (decode) or PIECEWISE (prefill)."""
    previous = getattr(_local, "recording_full_graph", None)
    _local.recording_full_graph = full
    try:
        yield
    finally:
        _local.recording_full_graph = previous


def recording_full_graph() -> bool:
    """Whether the current capture records a FULL graph; a bare
    :func:`capture_window` does unless :func:`full_graph_capture` says not.
    The decode MoE launch mines in FULL graphs only; prefill-size kinds also
    mine in the PIECEWISE graphs prefill steps replay."""
    full = getattr(_local, "recording_full_graph", None)
    return in_capture_window() if full is None else full


@contextlib.contextmanager
def profiling_capture() -> Iterator[None]:
    """Record the mined path during vLLM's throwaway capture for memory profiling."""
    global _profiled_launches
    manifest = getattr(_local, "capture_manifest", None)
    length = 0 if manifest is None else len(manifest)
    _local.profiling_launches = set()
    _profiled_launches = frozenset()
    try:
        with capture_window(), full_graph_capture(False):
            yield
        _profiled_launches = frozenset(_local.profiling_launches)
    finally:
        del _local.profiling_launches
        if manifest is None:
            with contextlib.suppress(AttributeError):
                del _local.capture_manifest
        else:
            del manifest[length:]


def clear_profiled_launches() -> None:
    """Discard the previous graph-pool measurement before a new profile."""
    global _profiled_launches
    _profiled_launches = frozenset()


def profiled_launches() -> frozenset[tuple[int, int]]:
    """Pairs of layer id and bucket covered by the profiled graph pool."""
    return _profiled_launches


def on_capture_end(hook: Callable[[], None]) -> None:
    """Run ``hook`` on the capturing thread just before every CUDA graph
    captured inside a window ends, e.g. to join a side stream a mined launch
    leaves forked so that no capture ends with that stream unjoined."""
    with _lock:
        if hook not in _capture_end_hooks:
            _capture_end_hooks.append(hook)


def _install_capture_end_hooks() -> None:
    """Wrap ``CUDAGraph.capture_end`` once per process to run the hooks; outside a
    capture window the wrapper only calls through."""
    from ..plugin.register import wrap_callable_once

    def make_wrapper(original: Callable) -> Callable:
        def capture_end(self: torch.cuda.CUDAGraph) -> None:
            if in_capture_window():
                for hook in tuple(_capture_end_hooks):
                    hook()
            original(self)

        return capture_end

    with _lock:
        wrap_callable_once(torch.cuda.CUDAGraph, "capture_end", make_wrapper)


@contextlib.contextmanager
def graph_submission() -> Iterator[None]:
    """Hold one host-side enqueue batch (a replay, a B publication) whole
    against the other threads' batches on the serving stream."""
    with _submission_lock:
        yield


def record_captured_launch(layer_id: int, credit: int, *, bucket: int | None = None) -> None:
    """Append one captured launch to the capture thread's manifest."""
    manifest = getattr(_local, "capture_manifest", None)
    if manifest is None:
        manifest = _local.capture_manifest = []
    manifest.append((layer_id, credit))
    profiled = getattr(_local, "profiling_launches", None)
    if profiled is not None and bucket is not None:
        profiled.add((layer_id, bucket))


def begin_capture_manifest() -> int:
    """Position marker; slice one graph's launches with :func:`capture_manifest_since`."""
    return len(getattr(_local, "capture_manifest", ()))


def capture_manifest_since(start: int) -> Manifest:
    """The ``(layer_id, credit)`` launches recorded since ``start``."""
    return tuple(getattr(_local, "capture_manifest", ())[start:])


def truncate_capture_manifest(start: int) -> None:
    """Drop the launches recorded since ``start`` from the capture thread's manifest."""
    manifest = getattr(_local, "capture_manifest", None)
    if manifest is not None:
        del manifest[start:]


def add_replay_credit(credit: int, job: object) -> None:
    """Record one mined replay's credit under the job sampled at its enqueue.

    Called for every mined replay, creditable or not: the sampled job also
    gates the MoE tile counters the replay advanced (:func:`drain_moe_tile_rows`).
    """
    with _lock:
        _moe_replay_tokens.add(None if job is None else id(job))
    if credit <= 0 or job is None:
        return
    with _lock:
        entry = _pending_replay_credit.get(id(job))
        if entry is None:
            _pending_replay_credit[id(job)] = [min(credit, _PENDING_REPLAY_CREDIT_CAP), job]
        else:
            entry[0] = min(entry[0] + credit, _PENDING_REPLAY_CREDIT_CAP)


def take_replay_credit(job: object) -> int:
    """Drain the live job's replay credit; credit of any other job drops."""
    with _lock:
        entry = _pending_replay_credit.pop(id(job), None) if job is not None else None
        _pending_replay_credit.clear()
    return 0 if entry is None or entry[1] is not job else entry[0]


def note_mined_replays(count: int = 1) -> None:
    global _pending_mined_replays
    with _lock:
        _pending_mined_replays += count


def take_mined_replays() -> int:
    global _pending_mined_replays
    with _lock:
        count, _pending_mined_replays = _pending_mined_replays, 0
    return count


# --- Captured MoE launches -------------------------------------------------


def captured_max_bucket() -> int:
    """The largest graph bucket a captured MoE launch records at: the decode
    decode pad launch's or the gathered-row launch's ceiling."""
    ceiling = max(MOE_MAX_BUCKET, MOE_ROWS_MAX_BUCKET)
    return max(bucket for bucket in BUCKETS if bucket <= ceiling)


def moe_slot_capacity(states) -> tuple[int, int, int, int] | None:
    """``MoeFreezeSlot`` capacities covering every captured launch of these MoE
    states: ``(max_rows, max_k, max_cum_m, max_experts)``, or None without
    any. An decode pad launch freezes its ``PAD_ROWS``-row pad plane over every
    local expert; a gathered-row launch its ``m_bucket`` rows over
    ``m_bucket * top_k`` routes."""
    from ..moe.decode_pad import PAD_ROWS

    states = list(states)
    if not states:
        return None
    max_m = captured_max_bucket()
    return (
        max(max_m, PAD_ROWS),
        max(state.k for state in states),
        max(max(max_m * state.top_k, PAD_ROWS * state.experts) for state in states),
        max(state.experts for state in states),
    )


def prime_moe_launches(device: torch.device) -> None:
    """Allocate the device's freeze slot and every MoE layer's tile counter,
    and load the epilogue kernel (pre-capture; nothing here may run inside
    one). Layers registered after the slot was sized are admitted to a
    capture only if they fit it (:class:`.pipeline.MoeCapture`). Without an
    MoE layer on ``device``, nothing (not even the hit signal) is touched."""
    if not enabled():
        return
    from ..layer_state import all_states

    global _moe_tile_rows_backing
    states = [s for s in all_states() if s.experts and s.weight.device == device]
    if not states:
        return
    from pearl_gemm import MoeFreezeSlot

    capacity = moe_slot_capacity(states)
    index = cuda_device_index(device)
    created = None
    # Primed from capture paths that may run under inference mode; the step
    # drain later zeroes the counters outside it.
    with _lock, torch.inference_mode(False):
        if capacity is not None and index not in _moe_slots:
            created = _moe_slots[index] = MoeFreezeSlot(*capacity, device)
        if not _moe_tile_rows:
            _moe_tile_rows_backing = None
            _moe_tile_rows_order.clear()
            _moe_tile_rows_views.clear()
        missing = [s for s in states if s.layer_id not in _moe_tile_rows]
        if missing and _moe_tile_rows_backing is None and not _moe_tile_rows:
            capacity_rows = max(256, len(missing))
            _moe_tile_rows_backing = torch.zeros(capacity_rows, dtype=torch.int64, device=device)
        for state in missing:
            backing = _moe_tile_rows_backing
            if (
                backing is not None
                and backing.device == device
                and len(_moe_tile_rows_order) < backing.numel()
            ):
                slot_index = len(_moe_tile_rows_order)
                view = backing[slot_index : slot_index + 1]
                _moe_tile_rows[state.layer_id] = view
                _moe_tile_rows_order.append(state.layer_id)
                _moe_tile_rows_views.append(view)
            else:
                _moe_tile_rows[state.layer_id] = torch.zeros(1, dtype=torch.int64, device=device)
    if created is not None:
        from .pipeline import hit_signal_for

        _warm_moe_epilogue(hit_signal_for(device), created)


def _warm_moe_epilogue(signal: "HitSignal", slot: "MoeFreezeSlot") -> None:
    """Compile and load the epilogue with a launch that owns no record (an
    all-zero ``pow_key``), so the first captured launch loads nothing."""
    from pearl_gemm import moe_launch_epilogue
    from pearl_gemm.pow import HIT_PAYLOAD_K_ALIGN

    device = signal.device

    def zeros(*shape, dtype):
        return torch.zeros(shape, dtype=dtype, device=device)

    with torch.inference_mode(False):
        moe_launch_epilogue(
            signal,
            zeros(32, dtype=torch.uint8),
            codes=zeros(1, HIT_PAYLOAD_K_ALIGN, dtype=torch.int8),
            scales=zeros(1, HIT_PAYLOAD_K_ALIGN // 8, dtype=torch.bfloat16),
            tokens=zeros(1, dtype=torch.int32),
            m_indptr=zeros(2, dtype=torch.int32),
            m_valid=zeros(1, dtype=torch.int32),
            commitments=zeros(64, dtype=torch.uint8),
            tile_rows=1,
            tile_rows_total=zeros(1, dtype=torch.int64),
            slot=slot,
        )
    torch.cuda.current_stream(device).synchronize()


def moe_freeze_slot(device: torch.device) -> "MoeFreezeSlot | None":
    index = cuda_device_index(device)
    with _lock:
        return _moe_slots.get(index)


def moe_tile_rows_counter(layer_id: int) -> torch.Tensor | None:
    with _lock:
        return _moe_tile_rows.get(layer_id)


def taint_moe_layer(layer_id: int) -> None:
    """A replay enqueued this MoE layer while it was not live for the sampled
    job: its counter's rows until the next drain credit nothing."""
    with _lock:
        _moe_tainted_layers.add(layer_id)


@dataclass(frozen=True)
class MoeTileRows:
    """One drain of the MoE tile counters: a pinned host copy readable once
    the drain's stream event completed."""

    layer_ids: tuple[int, ...]
    rows: torch.Tensor  # (len(layer_ids),) int64, pinned
    creditable: frozenset[int]  # the layers whose rows credit the drain's job


def drain_moe_tile_rows(job: object) -> MoeTileRows | None:
    """Copy the counters to the host and zero them, on the current (replay)
    stream; None when no mined replay ran since the last drain.

    The rows credit ``job`` only if every replay since the last drain sampled
    exactly that job, and only for layers no replay found unpublished for it
    (:func:`taint_moe_layer`); the rest drop here, fail-closed, like stale
    dense replay credit. The first drain after a lifecycle reset credits
    nothing. The provenance is cleared only once the copy and zero are
    enqueued, so a failure leaves the rows attached to their jobs.
    """
    global _drop_next_moe_drain
    with _lock:
        tokens = set(_moe_replay_tokens)
        tainted = set(_moe_tainted_layers)
        retired = _drop_next_moe_drain
        counters = dict(_moe_tile_rows)
        backing = _moe_tile_rows_backing
        contiguous = (
            backing is not None
            and len(counters) == len(_moe_tile_rows_order) > 0
            and all(
                counters.get(layer_id) is view
                for layer_id, view in zip(_moe_tile_rows_order, _moe_tile_rows_views, strict=True)
            )
        )
        layer_ids = tuple(_moe_tile_rows_order) if contiguous else tuple(counters)
    if not tokens or not counters:
        return None
    n = len(layer_ids)
    with torch.inference_mode(False):
        rows = torch.empty(n, dtype=torch.int64, pin_memory=True)
        if contiguous:
            assert backing is not None
            active = backing[:n]
            rows.copy_(active, non_blocking=True)
            active.zero_()
        else:
            rows.copy_(torch.cat([counters[layer_id] for layer_id in layer_ids]), non_blocking=True)
            torch._foreach_zero_([counters[layer_id] for layer_id in layer_ids])
    with _lock:
        _moe_replay_tokens.difference_update(tokens)
        _moe_tainted_layers.difference_update(tainted)
        if retired:
            _drop_next_moe_drain = False
    live = not retired and job is not None and tokens == {id(job)}
    creditable = frozenset(layer_ids) - tainted if live else frozenset()
    return MoeTileRows(layer_ids, rows, creditable)


def reset() -> None:
    """Drop all deferred replay accounting (runtime lifecycle boundary), so
    credit deferred by a previous run is never assigned to a later job. The
    MoE counters keep their buffers (captured graphs hold their addresses);
    the next drain drops whatever they hold."""
    global _pending_mined_replays, _drop_next_moe_drain
    clear_profiled_launches()
    with _lock:
        _pending_replay_credit.clear()
        _pending_mined_replays = 0
        _moe_replay_tokens.clear()
        _moe_tainted_layers.clear()
        _drop_next_moe_drain = bool(_moe_tile_rows)
