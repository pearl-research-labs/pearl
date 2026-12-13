"""Row kernels of the mined MoE path that stop at the committed rows.

A launch's buffers hold every routing slot, ``cum_m = m * columns`` rows, but
only the first ``m_indptr[-1]`` are routed to a local expert: the rest are
dropped routes (expert parallelism), sorted last and neither mined nor served.
That count is only known on the device, so these kernels read it and leave the
later rows unwritten.
"""

from functools import cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

_GATHER_BLOCK = 2048
_GATHER_PROGRAMS_PER_SM = 256
_COMBINE_ROW_MIN_PROGRAMS_PER_SM = 4


@cache
def sm_count(device: torch.device) -> int:
    """The device's streaming multiprocessors."""
    return torch.cuda.get_device_properties(device).multi_processor_count


@triton.jit
def _gather_kernel(
    tokens,
    limit,
    a_src,
    a_dst,
    a_words,
    peel_src,
    peel_dst,
    peel_words,
    alpha_src,
    alpha_dst,
    HAS_PEEL: tl.constexpr,
    BLOCK: tl.constexpr,
    PEEL_BLOCK: tl.constexpr,
):
    for row in range(tl.program_id(0), tl.load(limit), tl.num_programs(0)):
        src = tl.load(tokens + row).to(tl.int64)
        dst = row.to(tl.int64)
        for start in tl.range(0, a_words, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < a_words
            values = tl.load(a_src + src * a_words + cols, mask=mask)
            tl.store(a_dst + dst * a_words + cols, values, mask=mask)
        if HAS_PEEL:
            cols = tl.arange(0, PEEL_BLOCK)
            mask = cols < peel_words
            values = tl.load(peel_src + src * peel_words + cols, mask=mask)
            tl.store(peel_dst + dst * peel_words + cols, values, mask=mask)
            tl.store(alpha_dst + dst, tl.load(alpha_src + src))


def gather_committed_rows(
    rows: torch.Tensor,
    limit: torch.Tensor,
    a_prime: torch.Tensor,
    a_peel: torch.Tensor | None,
    alpha_a: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Row ``i`` of each output is row ``rows[i]`` of its input, for
    ``i < limit[0]``; later rows are left unwritten. ``a_peel`` and
    ``alpha_a`` are both given or both None."""
    cum_m = rows.numel()
    device = a_prime.device
    a_words = a_prime.view(torch.int32)
    out_a = torch.empty(cum_m, a_words.shape[1], dtype=torch.int32, device=device)
    has_peel = a_peel is not None
    if has_peel:
        assert alpha_a is not None
        peel_words = a_peel.view(torch.int32)
        out_peel = torch.empty(cum_m, peel_words.shape[1], dtype=torch.int32, device=device)
        out_alpha = torch.empty(cum_m, dtype=alpha_a.dtype, device=device)
    else:
        peel_words = out_peel = alpha_a = out_alpha = out_a
    if cum_m:
        sms = sm_count(device)
        _gather_kernel[(min(cum_m, _GATHER_PROGRAMS_PER_SM * sms),)](
            rows,
            limit,
            a_words,
            out_a,
            a_words.shape[1],
            peel_words,
            out_peel,
            peel_words.shape[1] if has_peel else 0,
            alpha_a,
            out_alpha,
            HAS_PEEL=has_peel,
            BLOCK=_GATHER_BLOCK,
            PEEL_BLOCK=triton.next_power_of_2(max(peel_words.shape[1], 1)) if has_peel else 1,
            num_warps=4,
        )
    if not has_peel:
        return out_a.view(torch.float8_e4m3fn), None, None
    return out_a.view(torch.float8_e4m3fn), out_peel.view(a_peel.dtype), out_alpha


@triton.jit
def _combine_chunk(
    rows,
    position,
    weights,
    weights_stride,
    end,
    token,
    hidden,
    columns,
    cols,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
    SKIP: tl.constexpr,
):
    in_row = cols < hidden
    acc0 = tl.zeros((BLOCK,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        slot = tl.load(position + token * columns + j).to(tl.int64)
        # A dropped slot adds +-0 to a partial sum that is never -0, so
        # skipping it is exact; the branch serializes the row loads, though.
        if (not SKIP) or slot < end:
            weight = tl.load(weights + token * weights_stride + j).to(tl.bfloat16).to(tl.float32)
            value = tl.load(rows + slot * hidden + cols, mask=in_row & (slot < end), other=0.0)
            product = (value.to(tl.float32) * weight).to(tl.bfloat16).to(tl.float32)
            if j % 4 == 0:
                acc0 += product
            elif j % 4 == 1:
                acc1 += product
            elif j % 4 == 2:
                acc2 += product
            else:
                acc3 += product
    return ((acc0 + acc1) + acc2) + acc3


@triton.jit
def _combine_kernel(
    rows,
    position,
    weights,
    weights_stride,
    limit,
    out,
    hidden,
    columns,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNKS: tl.constexpr,
    SKIP_SPARSE: tl.constexpr,
    PDL: tl.constexpr = False,
):
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    token = tl.program_id(0).to(tl.int64)
    end = tl.load(limit)
    live = TOP_K
    if SKIP_SPARSE:
        live = 0
        for j in tl.static_range(TOP_K):
            live += (tl.load(position + token * columns + j) < end).to(tl.int32)
    for c in tl.static_range(CHUNKS):
        cols = (tl.program_id(1) * CHUNKS + c) * BLOCK + tl.arange(0, BLOCK)
        if live * 4 > TOP_K:
            total = _combine_chunk(
                rows,
                position,
                weights,
                weights_stride,
                end,
                token,
                hidden,
                columns,
                cols,
                TOP_K,
                BLOCK,
                False,
            )
        else:
            total = _combine_chunk(
                rows,
                position,
                weights,
                weights_stride,
                end,
                token,
                hidden,
                columns,
                cols,
                TOP_K,
                BLOCK,
                True,
            )
        tl.store(out + token * hidden + cols, total.to(out.dtype.element_ty), mask=cols < hidden)


def combine_committed_rows(
    rows: torch.Tensor,
    position: torch.Tensor,
    topk_weights: torch.Tensor,
    limit: torch.Tensor,
    columns: int,
    *,
    pdl: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[t] = sum_j bf16(rows[position[t, j]] * bf16(w[t, j]))`` over the
    router's ``top_k`` columns, a slot at or past ``limit[0]`` counting zero;
    ``pdl``: a programmatic dependent launch (it waits for its predecessor
    before reading); ``out``: a caller-owned contiguous ``(tokens, hidden)``
    output (allocated here when None).

    Bit-identical to ``(rows[position] * w.to(bf16)).sum(1)`` in torch: the
    products round to BF16 and accumulate in FP32 into four strided partial
    sums merged in order, which is torch's CUDA reduction over a dimension of
    this size. ``topk_weights`` rows may be strided."""
    if topk_weights.stride(1) != 1:
        topk_weights = topk_weights.contiguous()
    tokens, top_k = topk_weights.shape
    hidden = rows.shape[1]
    if out is None:
        out = torch.empty(tokens, hidden, dtype=rows.dtype, device=rows.device)
    elif (
        out.shape != (tokens, hidden)
        or out.dtype != rows.dtype
        or not out.is_contiguous()
        or out.get_device() != rows.get_device()
    ):
        raise ValueError(
            f"out must be a contiguous ({tokens}, {hidden}) {rows.dtype} tensor on {rows.device}"
        )
    if tokens:
        # A whole row per program amortizes the slot reads and skips a sparse
        # token's dropped slots; a decode batch needs the column split to
        # fill the device, and the live count only delays its loads.
        sms = sm_count(rows.device)
        whole_rows = tokens >= _COMBINE_ROW_MIN_PROGRAMS_PER_SM * sms
        block = 2048 if whole_rows else 1024
        chunks = triton.cdiv(hidden, block) if whole_rows else 1
        _combine_kernel[(tokens, triton.cdiv(hidden, block * chunks))](
            rows,
            position,
            topk_weights,
            topk_weights.stride(0),
            limit,
            out,
            hidden,
            columns,
            TOP_K=top_k,
            BLOCK=block,
            CHUNKS=chunks,
            SKIP_SPARSE=whole_rows,
            PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        )
    return out
