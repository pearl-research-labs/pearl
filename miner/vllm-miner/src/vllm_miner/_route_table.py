"""Routing-table kernels: the stable-sort routing table by counting.

An EP rank's few local experts are grouped by :func:`count_routing`: the same
table ``torch.sort(stable=True)`` builds, in three small kernels instead of
the sort's nine.
"""

import torch
import triton
import triton.language as tl

# Experts :func:`count_routing` takes (its blocks hold a slot-by-expert one-hot).
COUNT_ROUTING_MAX_EXPERTS = 64


@triton.jit
def _route_hist(ids, counts, totals, n, experts, ER: tl.constexpr, BLOCK: tl.constexpr):
    # counts[b, e]: block b's slots routed to expert e; column ER: its dropped slots
    # (ids < 0 or >= experts).
    b = tl.program_id(0)
    idx = b * BLOCK + tl.arange(0, BLOCK)
    live = idx < n
    e = tl.load(ids + idx, mask=live, other=experts).to(tl.int32)
    ex = tl.arange(0, ER)
    c = tl.sum((e[:, None] == ex[None, :]).to(tl.int32), axis=0)
    marker = tl.sum((live & ((e < 0) | (e >= experts))).to(tl.int32), axis=0)
    tl.store(counts + b * (ER + 1) + ex, c)
    tl.store(counts + b * (ER + 1) + ER, marker)
    tl.atomic_add(totals + ex, c, mask=ex < experts)
    tl.atomic_add(totals + ER, marker)


@triton.jit
def _route_scan(
    counts, totals, base, m_indptr, m_valid, nb, experts, ER: tl.constexpr, NBC: tl.constexpr
):
    # Program e (e == ER: the marker): its column's exclusive prefix over blocks, from its start.
    e = tl.program_id(0)
    ex = tl.arange(0, ER)
    tot = tl.load(totals + ex, mask=ex < experts, other=0)
    start = tl.sum(tl.where(ex < e, tot, 0), axis=0)
    if e < experts:
        tl.store(m_indptr + e, start)
        tl.store(m_valid + e, tl.load(totals + e))
    if e == ER:
        tl.store(m_indptr + experts, start)
    run = start
    for b0 in range(0, nb, NBC):
        rb = b0 + tl.arange(0, NBC)
        live = rb < nb
        c = tl.load(counts + rb * (ER + 1) + e, mask=live, other=0)
        tl.store(base + rb * (ER + 1) + e, run + tl.cumsum(c, axis=0) - c, mask=live)
        run += tl.sum(c, axis=0)


@triton.jit
def _route_scatter(
    ids, base, slots, tokens, positions, n, columns, experts, ER: tl.constexpr, BLOCK: tl.constexpr
):
    # A slot's row: its expert's block base plus its rank among the block's earlier slots.
    b = tl.program_id(0)
    idx = b * BLOCK + tl.arange(0, BLOCK)
    live = idx < n
    e = tl.load(ids + idx, mask=live, other=experts).to(tl.int32)
    real = (e >= 0) & (e < experts)
    onehot = (e[:, None] == tl.arange(0, ER)[None, :]).to(tl.int32)
    rank_real = tl.sum(tl.cumsum(onehot, axis=0) * onehot, axis=1) - 1
    rank_marker = tl.cumsum((live & ~real).to(tl.int32), axis=0) - 1
    col = tl.where(real, e, ER)
    pos = tl.load(base + b * (ER + 1) + col, mask=live, other=0)
    pos += tl.where(real, rank_real, rank_marker)
    tl.store(slots + pos, idx.to(tl.int64), mask=live)
    tl.store(tokens + pos, (idx // columns).to(tl.int32), mask=live)
    tl.store(positions + idx, pos, mask=live)


def count_routing(ids: torch.Tensor, experts: int):
    """``(tokens, slots, m_indptr, m_valid, positions)`` of CUDA ``ids``
    ``(m, columns)`` (``experts`` <= :data:`COUNT_ROUTING_MAX_EXPERTS`): the stable
    ``torch.sort`` grouping's table, bit for bit, with its inverse ``positions``.

    Three kernels: a per-block expert histogram (and the totals, integer atomics),
    one program per expert scanning its column into block bases, and the scatter.
    A slot's row is its expert's start, plus its earlier blocks' and its block's
    earlier slots of that expert, so each expert's rows keep ascending flat slot
    order, as the stable sort does. Dropped ids (negative or ``>= experts``)
    group last, in flat slot order.
    """
    if not 0 < experts <= COUNT_ROUTING_MAX_EXPERTS:
        raise ValueError(
            f"count_routing takes 1 to {COUNT_ROUTING_MAX_EXPERTS} experts, got {experts}"
        )
    m, columns = ids.shape
    n = m * columns
    er = triton.next_power_of_2(experts)
    block = max(64, 8192 // er)
    nb = triton.cdiv(n, block)
    device = ids.device
    i32 = {"dtype": torch.int32, "device": device}
    flat = ids.reshape(-1)
    counts = torch.empty(nb * (er + 1), **i32)
    totals = torch.zeros(er + 1, **i32)
    base = torch.empty(nb * (er + 1), **i32)
    m_indptr = torch.empty(experts + 1, **i32)
    m_valid = torch.empty(experts, **i32)
    slots = torch.empty(n, dtype=torch.int64, device=device)
    tokens = torch.empty(n, **i32)
    positions = torch.empty(n, **i32)
    if n:
        _route_hist[(nb,)](flat, counts, totals, n, experts, ER=er, BLOCK=block, num_warps=4)
        _route_scan[(er + 1,)](
            counts, totals, base, m_indptr, m_valid, nb, experts, ER=er, NBC=256, num_warps=4
        )
        _route_scatter[(nb,)](
            flat,
            base,
            slots,
            tokens,
            positions,
            n,
            columns,
            experts,
            ER=er,
            BLOCK=block,
            num_warps=4,
        )
    else:
        m_indptr.zero_()
        m_valid.zero_()
    return tokens, slots, m_indptr, m_valid, positions
