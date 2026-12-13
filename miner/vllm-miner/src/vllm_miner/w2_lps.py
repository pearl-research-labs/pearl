"""The MoE down projection on B2' and its zero-plus-nonce pad plane.

A mined MoE layer's down projection is its own layer state (``<prefix>.w2``): B2' is the
stacked ``(experts * H, I)`` w2, routed with the gate/up's routing. Outside a mined capture
its rows are served from B2' (:func:`serve_down`); inside a FULL decode capture it is an
LPS launch on the gate/up's layout (:class:`.lps.LpsLayout`), whose GEMM reduces each
token's routes into the combined output.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from . import lps, zero_pad
from ._moe_rows import sm_count
from .act_quant import _FP8_MAX
from .capture import cuda_device_index
from .moe import MoeRouting
from .pipeline import MoeCapture, hit_signal_for, lottery_tile
from .state import LayerState
from .unmined_gemm import unmined_grouped_config, unmined_grouped_gemm
from .zero_pad import PadLaunch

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
# GEMM launch knobs for captured decode down projections.
_DOWN_KNOBS = {"scheduler": "static"}

_lock = threading.Lock()
# gate/up layer id -> its down state, and down layer id -> its gate/up state
_DOWNS: dict[int, LayerState] = {}
_UPS: dict[int, LayerState] = {}
# (device, k, experts, top_k) whose captured down launch a warm-up compiled
_WARMED: set[tuple[int, int, int, int]] = set()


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


def linked_up(down: LayerState) -> LayerState | None:
    """The gate/up state whose down projection is ``down``."""
    with _lock:
        return _UPS.get(down.layer_id)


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
    """The B2' peel ``[0 | A' F2^T]`` of ``BM`` already coded rows
    ``s < end_ptr[0]`` of ``a_prime`` per program, as one fp32-accumulated
    e4m3 MMA per ``BK`` slice."""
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


def _quant_programs(slots: int, device: torch.device) -> int:
    sms = sm_count(device)
    wanted = min(slots // _ROWS_PER_PROGRAM, _MAX_PROGRAMS_PER_SM * sms)
    return min(slots, max(_MIN_PROGRAMS_PER_SM * sms, wanted))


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
    _down_rows_quant_kernel[(_quant_programs(slots, x.device),)](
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
    global_experts: int | None = None,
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
    config = unmined_grouped_config(state, bucket, global_experts, arch)
    unmined_grouped_gemm(state, a_prime, a_peel, alpha, routing, out, config, arch)
    return out


def warm_scaled_rows(state: LayerState) -> None:
    """Compile :func:`quantize_down_rows`' FP8 group-scaled input (a mined gate/up's
    FP8 SwiGLU rows, :func:`serve_down`'s ``hidden_scale``) of the w2 state ``state``,
    with its row peel and its block peel, before any capture records it."""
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


def down_config(tile_rows: int, tile_cols: int):
    """The captured down launch's GEMM: the unpaired 2-CTA tile at the served
    w2 knobs (:data:`_DOWN_KNOBS`)."""
    return lps.lps_config(tile_rows, tile_cols, **_DOWN_KNOBS)


def source_rows(state: LayerState) -> int:
    """The down launch's source rows before its pad plane: every launch row
    of the largest decode bucket's gate/up launch."""
    return max(lps.DECODE_BUCKETS) * state.top_k + state.experts * lps.PAD_ROWS


def shares_layout(up: LayerState, down: LayerState) -> bool:
    """Whether ``down``'s launch can ride on ``up``'s layout: both lottery
    tiles have the same rows (the expert blocks round to them)."""
    return lottery_tile(up).rows == lottery_tile(down).rows


def _warm_key(state: LayerState, swiglu: bool) -> tuple[int, int, int, int, bool]:
    """A compiled down launch's shape; ``swiglu``: its gate/up rows are interleaved."""
    return (cuda_device_index(state.weight.device), state.k, state.experts, state.top_k, swiglu)


def is_warm(up: LayerState) -> bool:
    """Whether ``up``'s captured down launch is compiled (:func:`warm_down`)."""
    state = linked_down(up)
    if state is None:
        return False
    with _lock:
        return _warm_key(state, up.swiglu) in _WARMED


@dataclass
class CapturedDown:
    """A down launch's pad chain, forked with its gate/up's."""

    state: LayerState
    capture: MoeCapture | None  # None: an eager warm-up (no epilogue)
    ws: zero_pad.ZeroPadWorkspace
    # The pad plane, read from row ``ws.source.real_rows`` of the source.
    pad: PadLaunch
    # Pre-zeroed (tokens, H) bf16 output the down GEMM reduces the routes into.
    combined: torch.Tensor
    # Recorded on the pad stream after this chain (None: joined already).
    ready: torch.cuda.Event | None = None


def fork_down(up: LayerState, capture: MoeCapture, tokens: int) -> CapturedDown | None:
    """Record ``up``'s down launch's pad chain on the current (pad) stream for
    ``tokens`` gathered tokens; None when the capture records no down launch."""
    state = linked_down(up)
    if state is None or not is_warm(up) or not lps.fits_pad_launch(capture, state):
        return None
    ws = zero_pad.workspace(state, source_rows(state), lps.PAD_ROWS)
    pad = zero_pad.prepare_pad(ws, state, lps.PAD_ROWS)
    combined = torch.zeros(tokens, state.lottery_n, dtype=torch.bfloat16, device=ws.codes.device)
    ready = torch.cuda.Event()
    ready.record()
    return CapturedDown(state, capture, ws, pad, combined, ready)


def early_down_flags(up: LayerState, down: CapturedDown) -> torch.Tensor:
    """``down.ws.launch_flags``, through which the gate/up launch signals each
    expert's stored tiles and its tables for an early ``down_rows`` start."""
    from pearl_gemm.down_rows import down_rows_supports

    buffers = down.state.buffers
    if buffers is None:
        raise RuntimeError(f"{down.state.layer_name} has no B2' mining state")
    source, f2 = down.ws.source, buffers.f2
    assert down_rows_supports(up.lottery_n // 2, f2.shape[0]), "the CuTe down rows cover (I, R)"
    assert all(
        t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (f2, source.a_prime, source.a_peel)
    ), "16-byte aligned contiguous down-row operands"
    return down.ws.launch_flags


def _down_launch(
    up: LayerState,
    launch: lps.LpsLaunch,
    down: CapturedDown,
    topk_weights: torch.Tensor,
    *,
    record_hits: bool,
) -> torch.Tensor:
    """The down GEMM over ``launch``'s gate/up output: the CuTe down rows read
    each routed slot where the gate/up launch stored it (folding its router
    weight into the row scale), and the GEMM peels them itself and reduces
    every token's routes into ``down.combined``."""
    from pearl_gemm import grouped_mixed_gemm
    from pearl_gemm.down_rows import (
        MAX_BLOCK_EXPERTS,
        DownRowsEarly,
        DownRowsFoldWeight,
        down_rows,
    )
    from pearl_gemm.grouped_fp8_gemm._kernel import SWIGLU_INTERLEAVE
    from pearl_gemm.grouped_mixed_gemm import (
        ROUTE_TOP_K,
        early_done_word,
        stored_ready_words,
        tables_ready_word,
    )

    d = launch.down
    assert d is not None and topk_weights.shape[1] == ROUTE_TOP_K
    state, source, flags = down.state, down.ws.source, down.ws.launch_flags
    buffers = state.buffers
    assert buffers is not None
    tile = lottery_tile(state)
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
        None,
        (source.a_prime, None, source.alpha),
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
    experts, n_e, k = state.experts, state.lottery_n, state.k
    down.combined.record_stream(torch.cuda.current_stream(source.a_prime.device))
    grouped_mixed_gemm(
        source.a_prime,
        buffers.b_prime.view(experts, n_e, k),
        source.a_peel,
        buffers.b_peel.view(experts, n_e, -1),
        down.ws.row_scale,
        buffers.inv_alpha_b.view(experts, n_e),
        buffers.key_a_dev,
        buffers.threshold_dev,
        down.combined,
        d.m_indptr,
        hit_signal_for(source.a_prime.device),
        None,
        None,
        buffers.seed_b_dev,
        d.m_valid,
        config=down_config(tile.rows, tile.cols),
        layer_id=state.layer_id,
        record_hits=record_hits,
        segments=d.segments,
        a_rows=d.a_rows,
        store_rows=d.store_rows,
        peel_zero_head=True,
        const_blocks=True,
        active_experts=True,
        # The routed rows' peel as the down GEMM's own F2 jobs, in ``ordered``
        # order; each tile waits only for its expert's rows.
        f2=buffers.f2,
        peel_order=launch.layout.ordered,
        peel_indptr=launch.real_indptr,
        launch_flags=flags,
        combine_tokens=launch.layout.a_rows,
    )
    return down.combined


def mine_down(
    up: LayerState,
    launch: lps.LpsLaunch,
    down: CapturedDown,
    topk_weights: torch.Tensor,
    side: torch.cuda.Stream,
) -> torch.Tensor:
    """Record ``launch``'s down launch, which reduces the routes into the
    layer's combined output; its epilogue runs on the pad stream ``side``,
    joined at the capture's end."""
    assert down.capture is not None and launch.down is not None
    out = _down_launch(up, launch, down, topk_weights, record_hits=True)
    pad_valid = launch.down.pad_valid
    side.wait_stream(torch.cuda.current_stream(out.device))
    pad_valid.record_stream(side)
    with torch.cuda.stream(side):
        lps.record_launch_epilogue(down.state, down.capture, down.pad, pad_valid)
    return out


def warm_down(up: LayerState, id_map: torch.Tensor, row_words: int | None = None) -> None:
    """Compile ``up``'s captured down launch outside any capture, once both it
    and its down state hold a job: per decode bucket, one gate/up launch laid
    out with its down launch and one unrecorded down launch."""
    from .moe import round_robin_topk_ids

    state = linked_down(up)
    if state is None or not shares_layout(up, state):
        return
    device = up.weight.device
    if up.job_ctx is None or state.job_ctx is None or is_warm(up):
        return
    buckets = lps.DECODE_BUCKETS
    up_ws = zero_pad.workspace(up, max(buckets), lps.PAD_ROWS, row_words)
    up_pad = zero_pad.prepare_pad(up_ws, up, lps.PAD_ROWS)
    ws = zero_pad.workspace(state, source_rows(state), lps.PAD_ROWS)
    pad = zero_pad.prepare_pad(ws, state, lps.PAD_ROWS)
    scale = torch.ones(max(buckets), dtype=torch.float32, device=device)
    signal = hit_signal_for(device)
    for bucket in buckets:
        down = CapturedDown(
            state,
            None,
            ws,
            pad,
            torch.zeros(bucket, state.lottery_n, dtype=torch.bfloat16, device=device),
        )
        ids = round_robin_topk_ids(bucket, up.experts, up.top_k, device).int()
        launch = lps.mine_lps_launch(
            up,
            ids,
            id_map,
            up_pad,
            signal,
            up_ws.source,
            scale[:bucket],
            up_ws.launch_flags,
            record_hits=False,
            down=down,
        )
        weights = torch.zeros(bucket, up.top_k, dtype=torch.float32, device=device)
        _down_launch(up, launch, down, weights, record_hits=False)
    torch.cuda.current_stream(device).synchronize()
    with _lock:
        _WARMED.add(_warm_key(state, up.swiglu))


def reset() -> None:
    """Drop every warm-up record and link (tests, teardown)."""
    with _lock:
        _WARMED.clear()
        _DOWNS.clear()
        _UPS.clear()
