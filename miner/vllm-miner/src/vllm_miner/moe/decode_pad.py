"""Decode pad mining, and the MoE down projection on B2'.

A mined decode MoE layer records, inside a FULL CUDA graph, two segmented
``grouped_mixed_gemm`` launches: the gate/up launch, each routed expert's real rows (served,
not credited) followed by a zero-plus-nonce pad plane (:mod:`.pad_plane`) that is mined,
credited and proved; and the down launch on the same layout, whose GEMM reduces each token's
routes into the combined output. The down projection is its own layer state
(``<prefix>.w2``, B2' the stacked ``(experts * H, I)`` w2); outside a mined capture its rows
are served from B2' (:func:`serve_down`).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from ..act_quant import _FP8_MAX
from ..layer_state import LayerState
from ..mining import graphs
from ..mining.gate import cuda_device_index
from ..mining.pipeline import MoeCapture, hit_signal_for, lottery_tile
from ..serving import unmined_grouped_config, unmined_grouped_gemm
from . import pad_plane
from .pad_plane import PAD_ROWS, PaddedSource, PadLaunch
from .routing import MoeRouting, round_robin_topk_ids
from .row_kernels import sm_count

if TYPE_CHECKING:
    from pearl_gemm.grouped_mixed_gemm import Combine, GemmRoute, Prologue

# The decode graph sizes whose FULL captures mine (64 to 512; the largest is the in-GEMM
# route's ``ROUTE_MAX_ROWS``). An MTP drafter's floor (1024) is past them, so its layers
# record no decode pad launch (:func:`supported`).
DECODE_BUCKETS = graphs.mined_buckets("moe")
DOWN_SUFFIX = ".w2"

# The framework's dynamic per-token FP8 floor (vLLM: 1 / (fp8_max * 512)).
_MIN_SCALE = 1.0 / (_FP8_MAX * 512.0)
_PEEL_ROWS = 16
# From this many router slots the unmined serve peels in blocks: rows quantized
# first, then a (BM, I) x (I, R) e4m3 MMA per block reading F2 once per block.
_BLOCK_PEEL_SLOTS = 1024
_BLOCK_PEEL_ROWS = 64
_BLOCK_PEEL_K = 256
_NUM_WARPS = 8
# The quant pass's persistent grid: from 2 programs per SM, up to 16 per SM
# once a program would loop over more than 8 rows.
_MIN_PROGRAMS_PER_SM = 2
_MAX_PROGRAMS_PER_SM = 16
_ROWS_PER_PROGRAM = 8

_lock = threading.Lock()
_PAD_STREAMS: dict[int, torch.cuda.Stream] = {}
# The down launch's pad chain gets its own stream, so it runs beside the gate/up chain at
# the layer's start instead of after it (where it would contend with the routing the
# gate/up GEMM waits for).
_DOWN_PAD_STREAMS: dict[int, torch.cuda.Stream] = {}
# (device, gate/up layer id) of every decode pad launch the open capture recorded. A layer
# records one per graph (join_pad_stream clears the device's at the capture's end): every
# launch of a replay reads the layer's one staged record, so a second would mine (and
# credit) the same pad plane again.
_RECORDED: set[tuple[int, int]] = set()
# gate/up layer id -> the serving method's global-to-local id map and the packed dispatch
# rows' words its launches gather into (None: unpacked), for the warm-up
_ID_MAPS: dict[int, tuple[torch.Tensor, int | None]] = {}
# gate/up layer id -> its down state, and down layer id -> its gate/up state
_DOWNS: dict[int, LayerState] = {}
_UPS: dict[int, LayerState] = {}
# The shapes whose captured gate/up and down launches a warm-up compiled (_warm_key)
_WARMED: set[tuple[int, int, int, int, int, bool]] = set()
# device, experts -> the constant (m_indptr, m_valid) of one PAD_ROWS block per expert
_CONST_BLOCKS: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
# Per device: the int32 word the in-GEMM route's 512-row variant adds each route it drops
# to (an expert routing more than its block's rows keeps the first ones).
_ROUTE_OVERFLOW: dict[int, torch.Tensor] = {}


# --- Gate/up and down states ----------------------------------------------------------------


def is_down_state(state: LayerState) -> bool:
    """Whether ``state`` is an MoE layer's down-projection (w2) state."""
    return state.layer_name.endswith(DOWN_SUFFIX)


def down_name(prefix: str) -> str:
    return prefix + DOWN_SUFFIX


def link(up: LayerState, down: LayerState) -> None:
    """Record ``down`` as the down projection of the gate/up state ``up``."""
    with _lock:
        _DOWNS[up.layer_id] = down
        _UPS[down.layer_id] = up


def linked_down(up: LayerState) -> LayerState | None:
    with _lock:
        return _DOWNS.get(up.layer_id)


def supported(state: LayerState) -> bool:
    """Whether ``state`` records decode pad launches: a top-8 MoE layer (the in-GEMM route
    reads 8 columns) on SM100 (the segmented launch's 2-CTA indexed-A tile) whose decode
    bounds admit a graph bucket (not an MTP draft layer). Other layers serve their decode
    forwards unmined."""
    from pearl_gemm._utils._arch import Arch, arch_of
    from pearl_gemm.grouped_mixed_gemm import ROUTE_TOP_K

    if not state.experts or state.top_k != ROUTE_TOP_K:
        return False
    if not graphs.mined_buckets("moe", state.layer_name):
        return False
    device = state.weight.device
    return device.type == "cuda" and arch_of(device) is Arch.SM100


def source_rows(state: LayerState) -> int:
    """The down launch's source rows before its pad plane: every launch row of the largest
    decode bucket's gate/up launch."""
    return max(DECODE_BUCKETS) * state.top_k + state.experts * PAD_ROWS


# --- The gate/up launch ---------------------------------------------------------------------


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


@dataclass(frozen=True)
class GateUpLaunch:
    """One recorded gate/up launch."""

    out: torch.Tensor  # (capacity, n_e) bf16: real rows' outputs at their launch rows
    layout: PadLayout
    pad: PadLaunch
    real_indptr: torch.Tensor  # (experts + 1,) int32: the routed rows' prefix
    # Each router slot's launch row, past every launch row when dropped.
    positions: torch.Tensor
    # The down launch's layout: this launch's expert blocks, real rows at this launch's
    # rows, its own pad key.
    down: PadLayout


@dataclass
class CapturedDown:
    """A down launch's pad chain, forked with its gate/up's."""

    state: LayerState
    capture: MoeCapture | None  # None: an eager warm-up (no epilogue)
    ws: pad_plane.PadWorkspace
    # The pad plane, read from row ``ws.source.real_rows`` of the source.
    pad: PadLaunch
    # Pre-zeroed (tokens, H) bf16 output the down GEMM reduces the routes into.
    combined: torch.Tensor
    # Recorded on the down pad stream after this chain (None: joined already).
    ready: torch.cuda.Event | None = None


def const_blocks(device: torch.device, experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(m_indptr, m_valid)`` of a launch whose every expert block is :data:`PAD_ROWS`
    rows, allocated once."""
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
    route kernel fills the tables on the device over the constant expert blocks, writes each
    router slot's launch row into ``positions`` and the routed prefix into ``real_indptr``,
    and signals ``down``'s flags. The down layout shares the blocks, ``store_rows`` and
    ``pad_valid``."""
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
        down_flags=down.ws.launch_flags,
    )
    return layout, d, route


def layout_gemm(
    state: LayerState,
    a: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    out: torch.Tensor | Combine,
    layout: PadLayout,
    prologue: Prologue,
    *,
    record_hits: bool,
) -> None:
    """The mined segmented ``grouped_mixed_gemm`` of ``state``'s B' over ``layout`` on the
    unpaired SM100 2-CTA tile (128-row CTAs, n 256, no N pair), from ``a = (A', A peel,
    alpha)`` read by ``layout.a_rows``. ``prologue`` peels the real rows as ``[0 | A' F2^T]``
    in the launch (the zero-nonce plane's peel head is zero too)."""
    from pearl_gemm import GroupedMixedGemmConfig, grouped_mixed_gemm
    from pearl_gemm.grouped_mixed_gemm import ASide, BSide, Groups, Lottery

    buffers = state.buffers
    assert buffers is not None
    experts, n_e, k = state.experts, state.lottery_n, state.k
    tile = lottery_tile(state)
    config = GroupedMixedGemmConfig(
        ltile_rows=tile.rows, ltile_cols=tile.cols, mma_sm=2, tile_n=256, tile_m=128, cluster_n=1
    )
    grouped_mixed_gemm(
        ASide(*a, rows=layout.a_rows),
        BSide(
            buffers.b_prime.view(experts, n_e, k),
            buffers.b_peel.view(experts, n_e, -1),
            buffers.inv_alpha_b.view(experts, n_e),
        ),
        Groups(layout.m_indptr, layout.m_valid),
        out,
        Lottery(
            buffers.key_a_dev,
            buffers.threshold_dev,
            hit_signal_for(state.weight.device),
            buffers.seed_b_dev,
            layer_id=state.layer_id,
            record_hits=record_hits,
        ),
        config=config,
        segments=layout.segments,
        store_rows=layout.store_rows,
        prologue=prologue,
    )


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
    """The gate/up launch over ``source``: the gathered tokens (``x_scale`` their per-token
    scale), routed through ``id_map`` and peeled by the GEMM, then each routed expert's block
    filled with pad-plane rows. It lays out ``down``'s launch, and signals each expert's
    stored tiles and its tables through ``down.ws.launch_flags`` for an early ``down_rows``
    start."""
    from pearl_gemm.down_rows import down_rows_supports
    from pearl_gemm.grouped_mixed_gemm import PeelRows, Prologue

    i32 = {"dtype": torch.int32, "device": topk_ids.device}
    positions = torch.empty(topk_ids.numel(), **i32)
    real_indptr = torch.empty(state.experts + 1, **i32)
    layout, down_layout, route = _gemm_routed_layouts(
        topk_ids, state.experts, pad, source.real_rows, id_map, down, positions, real_indptr
    )
    out = torch.empty(
        layout.a_rows.numel(), state.lottery_n, dtype=torch.bfloat16, device=source.a_prime.device
    )
    buffers, down_buffers = state.buffers, down.state.buffers
    assert buffers is not None
    if down_buffers is None:
        raise RuntimeError(f"{down.state.layer_name} has no B2' mining state")
    down_source, f2 = down.ws.source, down_buffers.f2
    assert down_rows_supports(state.lottery_n // 2, f2.shape[0]), "the CuTe down rows cover (I, R)"
    assert all(
        t.is_contiguous() and t.data_ptr() % 16 == 0
        for t in (f2, down_source.a_prime, down_source.a_peel)
    ), "16-byte aligned contiguous down-row operands"
    layout_gemm(
        state,
        (source.a_prime, source.a_peel, source.alpha),
        out,
        layout,
        Prologue(launch_flags, peel=PeelRows(buffers.f2, x_scale.reshape(-1)), route=route),
        record_hits=record_hits,
    )
    return GateUpLaunch(out, layout, pad, real_indptr, positions, down_layout)


# --- The down launch ------------------------------------------------------------------------


def _down_launch(
    up: LayerState,
    launch: GateUpLaunch,
    down: CapturedDown,
    topk_weights: torch.Tensor,
    *,
    record_hits: bool,
) -> torch.Tensor:
    """The down GEMM over ``launch``'s gate/up output: the CuTe down rows read each routed
    slot where the gate/up launch stored it (folding its router weight into the row scale),
    and the GEMM peels them itself and reduces every token's routes into ``down.combined``."""
    from pearl_gemm.down_rows import (
        MAX_BLOCK_EXPERTS,
        DownRowsEarly,
        DownRowsFoldWeight,
        down_rows,
    )
    from pearl_gemm.grouped_fp8_gemm._kernel import SWIGLU_INTERLEAVE
    from pearl_gemm.grouped_mixed_gemm import (
        ROUTE_TOP_K,
        Combine,
        PeelRoutedRows,
        Prologue,
        early_done_word,
        stored_ready_words,
        tables_ready_word,
    )

    d = launch.down
    assert topk_weights.shape[1] == ROUTE_TOP_K
    state, source, flags = down.state, down.ws.source, down.ws.launch_flags
    buffers = state.buffers
    assert buffers is not None
    tword, dword = tables_ready_word(state.experts), early_done_word(state.experts)
    early = DownRowsEarly(
        stored=stored_ready_words(flags, state.experts),
        tables=flags[tword : tword + 1],
        store_rows=d.store_rows,
        done=flags[dword : dword + 1],
        w13_n_tiles=-(-up.lottery_n // 256),
    )
    if down.ready is not None:
        # Joined before down_rows (the chain completed during the all-gather)
        # so the down_rows -> w2 same-stream PDL edge stays intact.
        torch.cuda.current_stream(source.a_prime.device).wait_event(down.ready)
    down_rows(
        launch.out,
        launch.real_indptr[-1:],
        launch.layout.ordered,
        (source.a_prime, source.alpha),
        # A fused-SwiGLU gate/up's B' rows are committed interleaved
        # (``interleave_gate_up``): its gate and up columns alternate in blocks.
        interleave=SWIGLU_INTERLEAVE if up.swiglu else 0,
        pdl=True,
        early=early,
        # Constant blocks: each routed row's launch row follows from the prefix.
        blocks=launch.real_indptr if state.experts <= MAX_BLOCK_EXPERTS else None,
        fold_weight=DownRowsFoldWeight(
            launch.layout.a_rows,
            launch.positions.view(topk_weights.shape),
            topk_weights,
            down.ws.row_scale,
        ),
    )
    down.combined.record_stream(torch.cuda.current_stream(source.a_prime.device))
    layout_gemm(
        state,
        (source.a_prime, source.a_peel, down.ws.row_scale),
        # Each routed row's output is added into its token's row.
        Combine(down.combined, launch.layout.a_rows),
        d,
        # The routed rows' peel as the down GEMM's own F2 jobs, in ``ordered``
        # order; each tile waits only for its expert's rows.
        Prologue(flags, peel=PeelRoutedRows(buffers.f2, launch.layout.ordered, launch.real_indptr)),
        record_hits=record_hits,
    )
    return down.combined


# --- Recording in a capture -----------------------------------------------------------------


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
    """A captured launch's epilogue on the pad stream ``side``, after the current stream's
    work (the capture's end joins it: :func:`join_pad_stream`): credit the ``pad_valid``
    mined pad rows, freeze ``pad`` on a hit under its key."""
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


class CapturedGateUp:
    """A decode pad launch being recorded: the pad chains were forked onto the pad streams
    before the dispatch; :meth:`mine` and :meth:`mine_down` record the launches after it."""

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
        self.down = down
        # Recorded after this launch's own pad chain (the down launch's follows it).
        self.pad_ready = pad_ready

    def stage_packed(self, m: int, words: int) -> torch.Tensor | None:
        """The source's first ``m`` rows as ``words``-word packed dispatch rows for the
        dispatch to gather into (their codes are then the source's A' rows); None when the
        source's rows are not such rows or ``m`` passes them."""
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
        """The gate/up launch over the gathered unpeeled rows (``x_scale`` their per-token
        scale; router ids through ``id_map``, which must outlive the graph), or None past the
        workspace's rows. Rows already in the source (gathered into :meth:`stage_packed`)
        copy nothing. Its epilogue runs on the pad stream."""
        m = a_prime.shape[0]
        if m > self.ws.rows:
            return None
        real = self.ws.source.a_prime[:m]
        if real.data_ptr() != a_prime.data_ptr():
            real.copy_(a_prime)
        # The pad chain writes none of the real rows: only the GEMM (which reads the pad's
        # jackpot key) waits for it -- for this launch's chain only.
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
        """The layer's combined output through its down launch; the epilogue runs on the pad
        stream, joined at the capture's end."""
        down = self.down
        assert down.capture is not None
        out = _down_launch(self.state, launch, down, topk_weights, record_hits=True)
        record_launch_epilogue(down.state, down.capture, down.pad, launch.down.pad_valid, self.side)
        return out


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
    ``real_rows`` gathered rows, or None when the capture records no decode pad launch (too
    many rows, unwarmed, a slot too small, or this layer already recorded in the capture).
    ``down_capture``: the down launch's; ``row_words``: the source rows are packed dispatch
    rows."""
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
        down_ws = pad_plane.workspace(down_state, source_rows(down_state))
        down_pad = pad_plane.prepare_pad(down_ws, down_state)
        combined = torch.zeros(
            real_rows, down_state.lottery_n, dtype=torch.bfloat16, device=down_ws.codes.device
        )
        down_ready = torch.cuda.Event()
        down_ready.record()
        down = CapturedDown(down_state, down_capture, down_ws, down_pad, combined, down_ready)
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
    """Join the device's pad stream onto the current stream at the capture's end: the
    deferred join of the epilogues the capture left there. During a capture, only a pad
    stream in that capture is joined: an event recorded outside it cannot be waited on
    inside it."""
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


# --- Warm-up --------------------------------------------------------------------------------


def set_id_map(state: LayerState, id_map: torch.Tensor, row_words: int | None = None) -> None:
    """Record the ``(global experts + 1,)`` int32 id map the serving method routes
    ``state``'s launches through, and the words of the packed dispatch rows it gathers into
    (None: unpacked), for :func:`warm_layer`."""
    with _lock:
        _ID_MAPS[state.layer_id] = (id_map, row_words)


def _warm_key(up: LayerState, down: LayerState) -> tuple[int, int, int, int, int, bool]:
    """The shape of a compiled gate/up launch ``up`` and its down launch ``down``."""
    device = cuda_device_index(up.weight.device)
    return (device, up.k, down.k, up.experts, up.top_k, up.swiglu)


def is_warm(up: LayerState) -> bool:
    """Whether ``up``'s captured gate/up and down launches are compiled (:func:`warm_down`)."""
    state = linked_down(up)
    if state is None:
        return False
    with _lock:
        return _warm_key(up, state) in _WARMED


def warm_layer(state: LayerState) -> None:
    """The pipeline warm-up's decode pad step for an MoE state, gate/up or down:
    :func:`warm_down` of its gate/up layer once that layer's id map is known."""
    with _lock:
        up = _UPS.get(state.layer_id) if is_down_state(state) else state
        found = None if up is None else _ID_MAPS.get(up.layer_id)
    if found is not None:
        warm_down(up, *found)


def warm_down(up: LayerState, id_map: torch.Tensor, row_words: int | None = None) -> None:
    """Compile the gate/up state ``up``'s captured launches outside any capture, once both it
    and its down state hold a job: per decode bucket, one unrecorded gate/up launch laid out
    with its down launch and one unrecorded down launch. ``row_words``: the source rows are
    packed dispatch rows of that many words (:meth:`CapturedGateUp.stage_packed`)."""
    state = linked_down(up)
    # The down launch rides on the gate/up's layout: the expert blocks round to the lottery
    # tile rows, which must match.
    if state is None or not supported(up) or lottery_tile(up).rows != lottery_tile(state).rows:
        return
    device = up.weight.device
    if up.job_ctx is None or state.job_ctx is None or is_warm(up):
        return
    buckets = DECODE_BUCKETS
    up_ws = pad_plane.workspace(up, max(buckets), row_words)
    up_pad = pad_plane.prepare_pad(up_ws, up)
    ws = pad_plane.workspace(state, source_rows(state))
    pad = pad_plane.prepare_pad(ws, state)
    scale = torch.ones(max(buckets), dtype=torch.float32, device=device)
    for bucket in buckets:
        down = CapturedDown(
            state,
            None,
            ws,
            pad,
            torch.zeros(bucket, state.lottery_n, dtype=torch.bfloat16, device=device),
        )
        ids = round_robin_topk_ids(bucket, up.experts, up.top_k, device).int()
        launch = mine_gate_up(
            up,
            ids,
            id_map,
            up_pad,
            up_ws.source,
            scale[:bucket],
            up_ws.launch_flags,
            down,
            record_hits=False,
        )
        weights = torch.zeros(bucket, up.top_k, dtype=torch.float32, device=device)
        _down_launch(up, launch, down, weights, record_hits=False)
    torch.cuda.current_stream(device).synchronize()
    with _lock:
        _WARMED.add(_warm_key(up, state))


# --- The unmined down projection ------------------------------------------------------------


@triton.jit(do_not_specialize=["slots"])
def _down_rows_quant_kernel(
    x,
    x_stride,
    end_ptr,
    f2,
    a_prime,
    a_peel,
    alpha,
    slots,
    fp8_max,
    min_scale,
    x_scale,
    x_scale_stride,
    INTER: tl.constexpr,
    R: tl.constexpr,
    RC: tl.constexpr,
    PEEL: tl.constexpr,
    GROUP: tl.constexpr,
):
    """Rows ``s < end_ptr[0]`` of ``x`` as dynamic per-token FP8 codes, ``alpha = 1 / scale``
    and (``PEEL``) the B2' peel ``[0 | A' F2^T]``. ``GROUP``: ``x`` is FP8 codes with FP32
    group scales ``x_scale``, dequantized to bf16 in registers."""
    end = tl.minimum(tl.load(end_ptr), slots)
    cols = tl.arange(0, INTER)
    rc = tl.arange(0, RC)
    for s in range(tl.program_id(0), end, tl.num_programs(0)):
        r64 = s.to(tl.int64)
        if GROUP:
            group_scale = tl.load(x_scale + r64 * x_scale_stride + cols // GROUP)
            code = tl.load(x + r64 * x_stride + cols).to(tl.float32)
            h = (code * group_scale).to(tl.bfloat16).to(tl.float32)
        else:
            h = tl.load(x + r64 * x_stride + cols).to(tl.float32)
        scale = tl.maximum(tl.math.div_rn(tl.max(tl.abs(h), axis=0), fp8_max), min_scale)
        q = tl.math.div_rn(h, scale)
        q = tl.minimum(tl.maximum(q, -fp8_max), fp8_max).to(a_prime.dtype.element_ty)
        tl.store(a_prime + r64 * INTER + cols, q)
        if PEEL:
            qf = q.to(tl.float32)
            for c in tl.static_range(0, R, RC):
                f = tl.load(f2 + (c + rc)[:, None] * INTER + cols[None, :]).to(tl.float32)
                acc = tl.sum(qf[None, :] * f, axis=1)
                peel = a_peel + r64 * (2 * R) + c + rc
                tl.store(peel, tl.zeros((RC,), dtype=a_peel.dtype.element_ty))
                tl.store(peel + R, acc.to(a_peel.dtype.element_ty))
        tl.store(alpha + r64, (1.0 / scale).to(alpha.dtype.element_ty))


@triton.jit(do_not_specialize=["slots"])
def _down_rows_block_peel_kernel(
    end_ptr,
    f2,
    a_prime,
    a_peel,
    slots,
    INTER: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """The B2' peel ``[0 | A' F2^T]`` of ``BM`` already coded rows ``s < end_ptr[0]`` of
    ``a_prime`` per program, as one fp32-accumulated e4m3 MMA per ``BK`` slice."""
    end = tl.minimum(tl.load(end_ptr), slots)
    row0 = tl.program_id(0) * BM
    if row0 < end:
        rows = row0 + tl.arange(0, BM)
        live = rows < end
        rows64 = rows.to(tl.int64)
        rr = tl.arange(0, R)
        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k0 in range(0, INTER, BK):
            kk = k0 + tl.arange(0, BK)
            a = tl.load(
                a_prime + rows64[:, None] * INTER + kk[None, :], mask=live[:, None], other=0.0
            )
            f = tl.load(f2 + rr[:, None] * INTER + kk[None, :])
            acc = tl.dot(a, tl.trans(f), acc)
        peel = a_peel + rows64[:, None] * (2 * R) + rr[None, :]
        tl.store(peel, tl.zeros((BM, R), dtype=a_peel.dtype.element_ty), mask=live[:, None])
        tl.store(peel + R, acc.to(a_peel.dtype.element_ty), mask=live[:, None])


def _scale_group(x: torch.Tensor, x_scale: torch.Tensor | None) -> int:
    """The columns per FP32 scale of FP8 group-scaled rows ``x`` (0: bf16 rows)."""
    if x_scale is None:
        return 0
    if x_scale.stride(1) != 1:
        raise ValueError("down rows: FP8 group scales must be row-contiguous")
    group = x.shape[1] // x_scale.shape[1]
    if group * x_scale.shape[1] != x.shape[1] or x_scale.shape[0] != x.shape[0]:
        raise ValueError(f"down rows: {tuple(x_scale.shape)} group scales for {tuple(x.shape)}")
    return group


def quantize_down_rows(
    x: torch.Tensor,
    routed: torch.Tensor,
    f2: torch.Tensor,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    block_peel: bool = False,
    x_scale: torch.Tensor | None = None,
) -> None:
    """The B2' operands ``out = (a_prime, a_peel, alpha)`` of the first ``routed[0]`` rows
    of ``x`` (``(rows, I)`` bf16, I a power of two); ``f2`` is the w2 state's ``(R, I)`` F2.
    ``block_peel``: peel in MMA blocks (equal up to fp32 summation order). ``x_scale``: ``x``
    is FP8 codes with these ``(rows, I / g)`` FP32 group scales."""
    a_prime, a_peel, alpha = out
    inter = x.shape[1]
    group = _scale_group(x, x_scale)
    slots = x.shape[0]
    rank = f2.shape[0]
    if a_prime.shape[1] != inter or f2.shape[1] != inter:
        raise ValueError(f"down rows: {tuple(a_prime.shape)} vs {inter} columns")
    if inter & (inter - 1) or x.stride(1) != 1:
        raise ValueError(f"down rows need contiguous power-of-two rows, got {inter}")
    if not slots:
        return
    sms = sm_count(x.device)
    wanted = min(slots // _ROWS_PER_PROGRAM, _MAX_PROGRAMS_PER_SM * sms)
    programs = min(slots, max(_MIN_PROGRAMS_PER_SM * sms, wanted))
    _down_rows_quant_kernel[(programs,)](
        x,
        x.stride(0),
        routed,
        f2,
        a_prime,
        a_peel,
        alpha,
        slots,
        _FP8_MAX,
        _MIN_SCALE,
        x if x_scale is None else x_scale,
        0 if x_scale is None else x_scale.stride(0),
        INTER=inter,
        R=rank,
        RC=min(_PEEL_ROWS, rank),
        PEEL=not block_peel,
        GROUP=group,
        num_warps=_NUM_WARPS,
    )
    if block_peel:
        _down_rows_block_peel_kernel[(triton.cdiv(slots, _BLOCK_PEEL_ROWS),)](
            routed,
            f2,
            a_prime,
            a_peel,
            slots,
            INTER=inter,
            R=rank,
            BM=_BLOCK_PEEL_ROWS,
            BK=_BLOCK_PEEL_K,
            num_warps=4,
        )


def serve_down(
    state: LayerState,
    hidden: torch.Tensor,
    routing: MoeRouting,
    bucket: int,
    *,
    hidden_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """The unmined down projection of ``hidden`` (``(slots, I)`` in ``routing``'s expert
    order) from the w2 state's B2': ``(slots, H)`` bf16, rows past ``routing.m_indptr[-1]``
    unwritten. ``bucket`` sizes the tile; ``hidden_scale``: ``hidden`` is FP8 codes with
    these 1x128 group scales."""
    from pearl_gemm import R
    from pearl_gemm._utils._arch import arch_of

    buffers = state.buffers
    if buffers is None:
        raise RuntimeError(f"{state.layer_name} has no B2' serving state")
    slots, device = hidden.shape[0], hidden.device
    n_e, k = state.lottery_n, state.k
    a_prime = torch.empty(slots, k, dtype=torch.float8_e4m3fn, device=device)
    a_peel = torch.empty(slots, 2 * R, dtype=torch.bfloat16, device=device)
    alpha = torch.empty(slots, dtype=torch.bfloat16, device=device)
    quantize_down_rows(
        hidden,
        routing.m_indptr[-1:],
        buffers.f2,
        (a_prime, a_peel, alpha),
        block_peel=slots >= _BLOCK_PEEL_SLOTS,
        x_scale=hidden_scale,
    )
    out = torch.empty(slots, n_e, dtype=torch.bfloat16, device=device)
    arch = arch_of(device)
    config = unmined_grouped_config(state, bucket, arch)
    unmined_grouped_gemm(state, a_prime, a_peel, alpha, routing, out, config)
    return out


def warm_scaled_rows(state: LayerState) -> None:
    """Compile :func:`quantize_down_rows` for FP8 group-scaled input (a mined gate/up's FP8
    SwiGLU rows, :func:`serve_down`'s ``hidden_scale``) of the w2 state ``state``, with its
    row peel and its block peel, before any capture records it."""
    from pearl_gemm.grouped_fp8_gemm import SCALE_GRANULARITY_MNK

    buffers = state.buffers
    assert buffers is not None
    device, inter, group = state.weight.device, state.k, SCALE_GRANULARITY_MNK[2]
    for slots in (1, _BLOCK_PEEL_SLOTS):
        codes = torch.zeros(slots, inter, dtype=torch.float8_e4m3fn, device=device)
        scales = torch.ones(slots, inter // group, dtype=torch.float32, device=device)
        out = (
            torch.empty(slots, inter, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(slots, 2 * buffers.f2.shape[0], dtype=torch.bfloat16, device=device),
            torch.empty(slots, dtype=torch.bfloat16, device=device),
        )
        routed = torch.full((1,), slots, dtype=torch.int32, device=device)
        quantize_down_rows(
            codes,
            routed,
            buffers.f2,
            out,
            block_peel=slots >= _BLOCK_PEEL_SLOTS,
            x_scale=scales,
        )


# --- Admission and memory -------------------------------------------------------------------


def admitted_layers(states) -> set[int]:
    """The layer ids of ``states`` decode pad mining admits: when mining in CUDA graphs, a
    :func:`supported` gate/up state linked to a supported down state, and that down state."""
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
    """Bytes decode pad allocates after vLLM's profile run for the layers it admits: the
    shared workspace per device and layer shape (a down state's holds every launch row of
    its gate/up launch), the record staging, and one gate/up and one down launch with their
    tails."""
    from pearl_gemm.grouped_mixed_gemm import SEGMENT_WORDS

    from ..plugin.memory import launch_bytes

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
    total += len({(d, k) for d, _, k, _ in shapes}) * pad_plane.STAGING_BYTES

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
    """Drop every shared workspace, link and warm-up record (tests, teardown)."""
    with _lock:
        _ID_MAPS.clear()
        _RECORDED.clear()
        _WARMED.clear()
        _DOWNS.clear()
        _UPS.clear()
    pad_plane.reset()
