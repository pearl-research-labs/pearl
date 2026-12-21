"""Decode pad mining: decode MoE mining inside FULL CUDA graphs.

A mined decode MoE launch is one segmented ``grouped_mixed_gemm`` per layer: each routed
expert's real rows (served, not credited) followed by a zero-plus-nonce pad plane
(:mod:`.pad_block`) that is mined, credited and proved as the pad launch. The layer's down
projection rides on the same layout (:mod:`.decode_pad_down`).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from ..layer_state import LayerState
from ..mining import graphs
from ..mining.gate import cuda_device_index
from ..mining.pipeline import MoeCapture, hit_signal_for, lottery_tile
from . import pad_plane
from .pad_plane import PAD_ROWS, PaddedSource, PadLaunch

if TYPE_CHECKING:
    from pearl_gemm.grouped_mixed_gemm import GemmRoute

    from .decode_pad_down import CapturedDown

# The decode graph sizes whose FULL captures mine: the decode MoE bounds over
# the graph buckets (64 to 512; the largest is the in-GEMM route's
# ``ROUTE_MAX_ROWS``). An MTP drafter's floor (1024) is past them, so its
# layers record no decode pad launch (:func:`supported`).
DECODE_BUCKETS = graphs.mined_buckets("moe")

_lock = threading.Lock()
_PAD_STREAMS: dict[int, torch.cuda.Stream] = {}
# The down launch's pad chain: its own stream, so it runs beside the gate/up
# chain at the layer's start instead of after it (where it would contend with
# the routing the gate/up GEMM waits for).
_DOWN_PAD_STREAMS: dict[int, torch.cuda.Stream] = {}
# (device, gate/up layer id) of every decode pad launch the open capture recorded: a
# layer records one per graph (join_pad_stream, at the capture's end, clears
# the device's), since every launch of a replay reads the layer's one staged
# record -- a second would mine (and credit) the same pad plane again.
_RECORDED: set[tuple[int, int]] = set()
# gate/up layer id -> its router's global-to-local id map (the serving method's)
# and the packed dispatch rows' words its launches gather into (None: unpacked)
_ID_MAPS: dict[int, tuple[torch.Tensor, int | None]] = {}


@dataclass(frozen=True)
class PadLayout:
    """The device-built operands of one decode pad launch's segmented GEMM."""

    m_indptr: torch.Tensor  # (experts + 1,) int32: each expert's two segments
    m_valid: torch.Tensor  # (experts,) int32: rows per expert block
    store_rows: torch.Tensor  # (experts,) int32: the real rows (stored)
    pad_valid: torch.Tensor  # (experts,) int32: pad rows mined and credited
    segments: torch.Tensor  # segment table: header then two records per expert
    a_rows: torch.Tensor  # (capacity,) int32: row of [A'_real ; A'_pad]
    ordered: torch.Tensor  # (real slots,) int32: each real row's launch row


# device, experts -> the constant (m_indptr, m_valid) of one PAD_ROWS block per expert
_CONST_BLOCKS: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
# Per device: the int32 word the in-GEMM route's 512-row variant adds each route
# it drops to (an expert routing more than its block's rows keeps the first ones).
_ROUTE_OVERFLOW: dict[int, torch.Tensor] = {}


def const_blocks(device: torch.device, experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(m_indptr, m_valid)`` of a launch whose every expert block is
    :data:`PAD_ROWS` rows (at most that many gathered tokens), allocated once."""
    key = (cuda_device_index(device), experts)
    with _lock:
        found = _CONST_BLOCKS.get(key)
        if found is None:
            with torch.inference_mode(False):
                found = _CONST_BLOCKS[key] = (
                    torch.arange(
                        0, (experts + 1) * PAD_ROWS, PAD_ROWS, dtype=torch.int32, device=device
                    ),
                    torch.full((experts,), PAD_ROWS, dtype=torch.int32, device=device),
                )
                _ROUTE_OVERFLOW.setdefault(key[0], torch.zeros(1, dtype=torch.int32, device=device))
        return found


def _gemm_routed_layouts(
    topk_ids: torch.Tensor,
    experts: int,
    pad: PadLaunch,
    real_rows: int,
    id_map: torch.Tensor,
    down: CapturedDown,
    positions: torch.Tensor,
    real_indptr: torch.Tensor,
) -> tuple[PadLayout, PadLayout, GemmRoute]:
    """``(layout, down layout, route)`` of a launch whose GEMM routes its rows itself: the
    route kernel fills these tables on the device over the constant expert blocks, and writes
    each router slot's launch row into ``positions`` and the routed prefix into
    ``real_indptr``. The down layout shares the blocks, ``store_rows`` and ``pad_valid``."""
    from pearl_gemm.grouped_mixed_gemm import (
        ROUTE_MAX_ROWS,
        ROUTE_TOP_K,
        SEGMENT_WORDS,
        GemmRoute,
    )

    m_tokens, top_k = topk_ids.shape
    device = topk_ids.device
    assert topk_ids.dtype == torch.int32 and topk_ids.stride(1) == 1, "int32 router rows"
    assert id_map.dtype == torch.int32, "an int32 global-to-local id map"
    assert top_k == ROUTE_TOP_K, f"the in-GEMM route reads {ROUTE_TOP_K} columns"
    assert 0 < m_tokens <= ROUTE_MAX_ROWS, f"{m_tokens} tokens past the route's {ROUTE_MAX_ROWS}"
    m_indptr, m_valid = const_blocks(device, experts)
    overflow = None
    if m_tokens > PAD_ROWS:
        with _lock:
            overflow = _ROUTE_OVERFLOW[cuda_device_index(device)]
    i32 = {"dtype": torch.int32, "device": device}
    layout = PadLayout(
        m_indptr=m_indptr,
        m_valid=m_valid,
        store_rows=torch.empty(experts, **i32),
        pad_valid=torch.empty(experts, **i32),
        segments=torch.empty(experts + 1 + 2 * experts * SEGMENT_WORDS, **i32),
        a_rows=torch.empty(experts * PAD_ROWS, **i32),
        ordered=torch.empty(m_tokens * top_k, **i32),
    )
    d = replace(
        layout,
        segments=torch.empty_like(layout.segments),
        a_rows=torch.empty_like(layout.a_rows),
    )
    route = GemmRoute(
        ids=topk_ids,
        id_map=id_map,
        pad_key=pad.jackpot_key.view(torch.int32),
        down_key=down.pad.jackpot_key.view(torch.int32),
        real_rows=real_rows,
        down_real_rows=down.ws.source.real_rows,
        pad_valid=layout.pad_valid,
        down_segments=d.segments,
        down_a_rows=d.a_rows,
        down_positions=positions,
        ordered=layout.ordered,
        routed_indptr=real_indptr,
        overflow=overflow,
    )
    return layout, d, route


def layout_gemm(
    state: LayerState,
    a: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    layout: PadLayout,
    *,
    record_hits: bool,
    **kwargs,
) -> None:
    """The mined segmented ``grouped_mixed_gemm`` of ``state``'s B' over ``layout`` on the
    unpaired SM100 2-CTA tile (128-row CTAs, n 256, no N pair), from ``a = (A', A peel,
    alpha)``. Real rows peel as ``[0 | A' F2^T]``, and the zero-nonce plane's peel head is
    zero. ``kwargs`` pass through to the launch."""
    from pearl_gemm import GroupedMixedGemmConfig, grouped_mixed_gemm

    buffers = state.buffers
    assert buffers is not None
    experts, n_e, k = state.experts, state.lottery_n, state.k
    tile = lottery_tile(state)
    config = GroupedMixedGemmConfig.pinned(
        tile_m=128, cluster_n=1, mma_sm=2, tile_n=256, ltile_rows=tile.rows, ltile_cols=tile.cols
    )
    grouped_mixed_gemm(
        a[0],
        buffers.b_prime.view(experts, n_e, k),
        a[1],
        buffers.b_peel.view(experts, n_e, -1),
        a[2],
        buffers.inv_alpha_b.view(experts, n_e),
        buffers.key_a_dev,
        buffers.threshold_dev,
        out,
        layout.m_indptr,
        hit_signal_for(state.weight.device),
        buffers.seed_b_dev,
        layout.m_valid,
        config=config,
        layer_id=state.layer_id,
        record_hits=record_hits,
        segments=layout.segments,
        a_rows=layout.a_rows,
        store_rows=layout.store_rows,
        peel_zero_head=True,
        active_experts=True,
        f2=buffers.f2,
        **kwargs,
    )


@dataclass(frozen=True)
class GateUpLaunch:
    """One recorded decode pad launch."""

    out: torch.Tensor  # (capacity, n_e) bf16: real rows' outputs at their launch rows
    layout: PadLayout
    pad: PadLaunch
    real_indptr: torch.Tensor  # (experts + 1,) int32: the routed rows' prefix
    # Each router slot's launch row, past every launch row when dropped.
    positions: torch.Tensor
    # The layer's down launch laid out by this one (its expert blocks, real rows
    # at this launch's rows, its own pad key). The gate/up GEMM signals its
    # stored tiles for the down rows' early start.
    down: PadLayout


def mine_gate_up(
    state: LayerState,
    topk_ids: torch.Tensor,
    id_map: torch.Tensor,
    pad: PadLaunch,
    source: PaddedSource,
    x_scale: torch.Tensor,
    launch_flags: torch.Tensor,
    down: CapturedDown,
    *,
    record_hits: bool = True,
) -> GateUpLaunch:
    """The segmented mined GEMM over ``source``: the gathered tokens (``x_scale`` their
    per-token scale), routed through ``id_map`` and peeled by the GEMM, then each routed
    expert's block filled with pad-plane rows. ``down`` lays out the down launch beside it."""
    from .decode_pad_down import early_down_flags

    i32 = {"dtype": torch.int32, "device": topk_ids.device}
    positions = torch.empty(topk_ids.numel(), **i32)
    real_indptr = torch.empty(state.experts + 1, **i32)
    layout, down_layout, route = _gemm_routed_layouts(
        topk_ids, state.experts, pad, source.real_rows, id_map, down, positions, real_indptr
    )
    out = torch.empty(
        layout.a_rows.numel(), state.lottery_n, dtype=torch.bfloat16, device=source.a_prime.device
    )
    layout_gemm(
        state,
        (source.a_prime, source.a_peel, source.alpha),
        out,
        layout,
        record_hits=record_hits,
        x_scale=x_scale.reshape(-1),
        launch_flags=launch_flags,
        route=route,
        down_flags=early_down_flags(state, down),
    )
    return GateUpLaunch(out, layout, pad, real_indptr, positions, down_layout)


def fits_pad_launch(capture: MoeCapture, state: LayerState) -> bool:
    """Whether the capture's freeze slot holds a pad launch of ``state``."""
    return capture.slot.fits(PAD_ROWS, state.k, PAD_ROWS * state.experts, state.experts)


def record_launch_epilogue(
    state: LayerState,
    capture: MoeCapture,
    pad: PadLaunch,
    pad_valid: torch.Tensor,
    side: torch.cuda.Stream,
) -> None:
    """A captured decode pad launch's epilogue on the pad stream ``side``, after the current
    stream's work (the capture's end joins it: :func:`join_pad_stream`): credit the
    ``pad_valid`` mined pad rows, freeze ``pad`` on a hit under its key."""
    from pearl_gemm import moe_launch_epilogue

    side.wait_stream(torch.cuda.current_stream(side.device))
    pad_valid.record_stream(side)
    with torch.cuda.stream(side):
        moe_launch_epilogue(
            hit_signal_for(state.weight.device),
            pad.jackpot_key,
            codes=pad.codes,
            scales=pad.scales,
            tokens=pad.routing.tokens,
            m_indptr=pad.routing.m_indptr,
            m_valid=pad_valid,
            commitments=pad.routing.commitments,
            tile_rows=lottery_tile(state).rows,
            tile_rows_total=capture.tile_rows,
            slot=capture.slot,
        )
    # Credited from the tile counter at the step drain, not the manifest.
    graphs.record_captured_launch(state.layer_id, 0)


def supported(state: LayerState) -> bool:
    """Whether ``state`` records decode pad launches: a top-8 MoE layer (the in-GEMM
    route reads 8 columns) on SM100 (the segmented launch's 2-CTA indexed-A
    tile) whose decode bounds admit a graph bucket (not an MTP draft layer);
    other layers serve their decode forwards unmined."""
    from pearl_gemm._utils._arch import Arch, arch_of
    from pearl_gemm.grouped_mixed_gemm import ROUTE_TOP_K

    if not state.experts or state.top_k != ROUTE_TOP_K:
        return False
    if not graphs.mined_buckets("moe", state.layer_name):
        return False
    device = state.weight.device
    return device.type == "cuda" and arch_of(device) is Arch.SM100


def set_id_map(state: LayerState, id_map: torch.Tensor, row_words: int | None = None) -> None:
    """Record the ``(global experts + 1,)`` int32 id map the serving method
    routes ``state``'s launches through and the words of the packed dispatch
    rows it gathers into their source (None: it copies unpacked rows), for
    the pipeline warm-up (:func:`warm_layer`)."""
    with _lock:
        _ID_MAPS[state.layer_id] = (id_map, row_words)


def warm_layer(state: LayerState) -> None:
    """The pipeline warm-up's decode pad step for an MoE state, gate/up or down:
    :func:`.decode_pad_down.warm_down` of its gate/up layer once that layer's id map is
    known (it warms both launches, once both states hold a job)."""
    from . import decode_pad_down

    up = decode_pad_down.linked_up(state) if decode_pad_down.is_down_state(state) else state
    if up is None:
        return
    with _lock:
        found = _ID_MAPS.get(up.layer_id)
    if found is not None:
        decode_pad_down.warm_down(up, *found)


class CapturedGateUp:
    """An decode pad launch being recorded: the pad chain was forked onto the pad
    stream before the dispatch; :meth:`mine` records the launch after it."""

    def __init__(
        self,
        state: LayerState,
        capture: MoeCapture,
        ws: pad_plane.PadWorkspace,
        pad: PadLaunch,
        side: torch.cuda.Stream,
        down: CapturedDown,
        pad_ready: torch.cuda.Event,
    ) -> None:
        self.state, self.capture, self.ws, self.pad, self.side = state, capture, ws, pad, side
        # The layer's down launch, forked with this one, and the event after
        # this launch's own pad chain (the down launch's follows it).
        self.down = down
        self.pad_ready = pad_ready

    def stage_packed(self, m: int, words: int) -> torch.Tensor | None:
        """The launch source's first ``m`` rows as ``words``-word packed
        dispatch rows, for the dispatch to gather into (its codes then are the
        source's A' rows); None when the source's rows are not such rows or
        ``m`` passes them."""
        packed = self.ws.source.packed
        if packed is None or packed.shape[1] != words or m > self.ws.rows:
            return None
        return packed[:m]

    def mine(
        self,
        a_prime: torch.Tensor,
        x_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        id_map: torch.Tensor,
    ) -> GateUpLaunch | None:
        """The launch over the gathered unpeeled unmined rows (``x_scale`` their
        per-token scale; router ids through ``id_map``, which must outlive the
        graph), or None past the workspace's rows. The GEMM routes and peels
        the rows itself after the pad join. Rows already in the source
        (gathered into :meth:`stage_packed`) copy nothing. Its epilogue runs on
        the pad stream beside the down launch."""
        m = a_prime.shape[0]
        if m > self.ws.rows:
            return None
        real = self.ws.source.a_prime[:m]
        if real.data_ptr() != a_prime.data_ptr():
            real.copy_(a_prime)
        # The pad chain writes none of the real rows: only the GEMM (which
        # reads the pad's jackpot key) waits for it -- for this launch's chain
        # only; the down launch waits for its own.
        current = torch.cuda.current_stream(self.side.device)
        current.wait_event(self.pad_ready)
        if self.down.ready is not None:
            # Join the down pad chain before w13 so w13 -> down_rows -> w2 stays
            # on one uninterrupted PDL stream (the chain already completed
            # during the dispatch, beside this one).
            current.wait_event(self.down.ready)
            self.down.ready = None
        launch = mine_gate_up(
            self.state,
            topk_ids,
            id_map,
            self.pad,
            self.ws.source,
            x_scale,
            self.ws.launch_flags,
            self.down,
        )
        record_launch_epilogue(
            self.state, self.capture, self.pad, launch.layout.pad_valid, self.side
        )
        return launch

    def mine_down(self, launch: GateUpLaunch, topk_weights: torch.Tensor) -> torch.Tensor:
        """The layer's combined output through its mined down launch."""
        from .decode_pad_down import mine_down

        return mine_down(self.state, launch, self.down, topk_weights, self.side)


def _stream(streams: dict[int, torch.cuda.Stream], device: torch.device) -> torch.cuda.Stream:
    """The device's stream in ``streams``, created on first use."""
    index = cuda_device_index(device)
    with _lock:
        found = streams.get(index)
        if found is None:
            found = streams[index] = torch.cuda.Stream(device)
        return found


def fork_captured_pad(
    state: LayerState,
    capture: MoeCapture,
    real_rows: int,
    down_capture: MoeCapture,
    *,
    row_words: int | None = None,
) -> CapturedGateUp | None:
    """Record this layer's gate/up and down pad chains on the pad streams for a launch of
    ``real_rows`` gathered rows, or None when the capture records no decode pad launch (too many
    rows, unwarmed, a slot too small, or this layer already recorded in the capture).
    ``down_capture``: the down launch's; ``row_words``: the source rows are packed dispatch
    rows."""
    from .decode_pad_down import fork_down, is_warm, linked_down

    device = state.weight.device
    down_state = linked_down(state)
    if (
        real_rows > max(DECODE_BUCKETS)
        or down_state is None
        or not supported(state)
        or not is_warm(state)
        or not fits_pad_launch(capture, state)
        or not fits_pad_launch(down_capture, down_state)
    ):
        return None
    recorded = (cuda_device_index(device), state.layer_id)
    with _lock:
        if recorded in _RECORDED:
            return None
        _RECORDED.add(recorded)
    ws = pad_plane.workspace(state, max(DECODE_BUCKETS), row_words)
    current = torch.cuda.current_stream(device)
    side = _stream(_PAD_STREAMS, device)
    side.wait_stream(current)
    with torch.cuda.stream(side):
        pad = pad_plane.prepare_pad(ws, state)
        pad_ready = torch.cuda.Event()
        pad_ready.record(side)
    # The down launch joins its chain (CapturedDown.ready) before its GEMM.
    # Its chain rewrites the shared down workspace, whose previous plane the
    # previous layer's deferred down epilogue on the pad stream still reads.
    down_side = _stream(_DOWN_PAD_STREAMS, device)
    down_side.wait_stream(current)
    down_side.wait_stream(side)
    with torch.cuda.stream(down_side):
        down = fork_down(down_state, down_capture, real_rows)
    # Joined through the pad stream, whose next work (the gate/up epilogue)
    # follows the gate/up GEMM, long after this chain.
    side.wait_stream(down_side)
    return CapturedGateUp(state, capture, ws, pad, side, down, pad_ready)


def forget_recorded(device: torch.device) -> None:
    """Start a new graph's one-launch-per-layer bookkeeping on ``device``."""
    index = cuda_device_index(device)
    with _lock:
        _RECORDED.difference_update({key for key in _RECORDED if key[0] == index})


def join_pad_stream(device: torch.device) -> None:
    """Join the device's pad stream onto the current stream: the deferred join
    of the epilogues a capture left there, at the capture's end. During a
    capture, only a pad stream in that capture is joined: an event recorded
    outside it cannot be waited on inside it."""
    index = cuda_device_index(device)
    forget_recorded(device)
    with _lock:
        side = _PAD_STREAMS.get(index)
    if side is None:
        return
    current = torch.cuda.current_stream(device)
    if current.is_capturing():
        with torch.cuda.stream(side):
            if not torch.cuda.is_current_stream_capturing():
                return
    current.wait_stream(side)


def admitted_layers(states) -> set[int]:
    """The layer ids of ``states`` decode pad mining admits: when mining in CUDA graphs, a
    :func:`supported` gate/up state linked to its down projection
    (:func:`.decode_pad_down.link`) and that down state. A gate/up state with no linked down
    records no decode pad launch."""
    from ..mining import graphs
    from .decode_pad_down import is_down_state, linked_down

    if not graphs.enabled():
        return set()
    admitted = set()
    for state in states:
        if not supported(state) or is_down_state(state):
            continue
        down = linked_down(state)
        if down is not None and supported(down):
            admitted |= {state.layer_id, down.layer_id}
    return admitted


def pad_reserve_bytes(states) -> int:
    """Bytes decode pad allocates after vLLM's profile run for the layers it admits
    (:func:`admitted_layers`): the shared workspace per device and layer shape,
    the record staging, and one launch with its tail -- a w2 state's down
    launch beside its gate/up's, whose output it reads. A w2 state's workspace
    holds every launch row of the gate/up launch."""
    from pearl_gemm.grouped_mixed_gemm import SEGMENT_WORDS

    from ..plugin.memory import launch_bytes
    from .decode_pad_down import is_down_state, source_rows

    admitted = admitted_layers(states)
    if not admitted:
        return 0
    moe = [s for s in states if s.layer_id in admitted]
    rows, t = max(DECODE_BUCKETS), PAD_ROWS
    shapes = {
        (s.weight.device, source_rows(s) if is_down_state(s) else rows, s.k, s.experts) for s in moe
    }
    # Charge the maximum packed dispatch tail for the top-8 route.
    total = sum(
        pad_plane.PadWorkspace.nbytes(r, t, k, e, d, row_words=(k + 128) // 4)
        for d, r, k, e in shapes
    )
    total += len({(d, k) for d, _, k, _ in shapes}) * pad_plane.MAX_SLOTS * 256

    def launch(state: LayerState) -> int:
        slots = rows * state.top_k
        capacity = state.experts * t
        pad_chain = launch_bytes(t, state.n, state.k, state.weight.device)
        route = 4 * (2 * slots + 2 * (state.experts + 1))
        layout = 4 * (2 * capacity + slots) + 8 * (state.experts * 2 * SEGMENT_WORDS + 1)
        out = 2 * capacity * state.lottery_n
        if is_down_state(state):
            # Its layout rides on the gate/up's; its tail is the combine.
            return pad_chain + out + 2 * rows * state.lottery_n
        return pad_chain + route + layout + out

    ups = [launch(s) for s in moe if not is_down_state(s)]
    downs = [launch(s) for s in moe if is_down_state(s)]
    return total + max(ups, default=0) + max(downs, default=0)


def reset() -> None:
    """Drop every shared workspace and warm-up record (tests, teardown)."""
    from . import decode_pad_down

    with _lock:
        _ID_MAPS.clear()
        _RECORDED.clear()
    decode_pad_down.reset()
    pad_plane.reset()
