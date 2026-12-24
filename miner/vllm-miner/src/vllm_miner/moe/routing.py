"""MoE routing for the grouped mining launch: the canonical routing table
(``Rflat``, ``O``) built and committed on the device, never synchronizing with the host.

The activation is committed, seeded and noised once at its token addresses, like a dense
layer; only then are the noised rows gathered into expert order for ``grouped_mixed_gemm``.
The routing table enters the A-side seed through its keyed roots ``HR`` / ``HO``
(``miner_base.protocol.noise_seed_a``), so it is fixed before any A-side noise is learned.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from miner_base.protocol import COMMITMENT_CHUNK_SIZE

# Experts :func:`count_routing` takes (its blocks hold a slot-by-expert one-hot).
COUNT_ROUTING_MAX_EXPERTS = 64


@dataclass(frozen=True)
class MoeRouting:
    """One launch's canonical routing, on the layer's device.

    ``tokens`` is ``Rflat``: for each expert in order, the tokens it received in ascending
    token order (``(cum_m,)`` int32), also the grouped GEMM's row permutation.
    ``m_indptr`` (``(experts + 1,)`` int32) is the exclusive prefix of the per-expert counts
    ``m_valid`` (``m_indptr[1:]`` is the end offsets ``O``). Dropped routes are the rows past
    ``m_indptr[-1]``. ``commitments`` is ``HR || HO`` under ``keyA``.
    """

    experts: int
    top_k: int
    tokens: torch.Tensor
    m_indptr: torch.Tensor
    m_valid: torch.Tensor
    commitments: torch.Tensor
    # Each router slot's row in ``tokens`` order, when the routing kernel produced it.
    positions: torch.Tensor | None = None

    @property
    def cum_m(self) -> int:
        return self.tokens.shape[0]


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

    Three kernels instead of the sort's nine: a per-block expert histogram (and the totals,
    integer atomics), one program per expert scanning its column into block bases, and the
    scatter. A slot's row is its expert's start plus its earlier blocks' and its block's
    earlier slots of that expert, so each expert's rows keep ascending flat slot order.
    Dropped ids (negative or ``>= experts``) group last, in flat slot order.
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


def validate_moe_dims(experts: int, top_k: int) -> None:
    """``experts`` and ``top_k`` are positive exact ints (no bools, no floats)
    with ``top_k <= experts``: both become tensor extents downstream."""
    for name, value in (("experts", experts), ("top_k", top_k)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive int, got {value!r}")
    if top_k > experts:
        raise ValueError(f"top_k={top_k} exceeds experts={experts}")


def topk_ids_shape_error(topk_ids: torch.Tensor, m_tokens: int, top_k: int) -> str | None:
    """Why the router's table cannot route ``m_tokens`` rows with ``top_k``
    experts each (``None`` when it can): checked on the host only."""
    if not isinstance(topk_ids, torch.Tensor):
        return f"topk_ids must be a tensor, got {type(topk_ids).__name__}"
    if topk_ids.dim() != 2 or tuple(topk_ids.shape) != (m_tokens, top_k):
        return f"topk_ids must be ({m_tokens}, {top_k}), got {tuple(topk_ids.shape)}"
    if topk_ids.dtype not in (torch.int32, torch.int64):
        return f"topk_ids must be int32/int64, got {topk_ids.dtype}"
    return None


def _route(ids: torch.Tensor, experts: int, commitments: torch.Tensor) -> MoeRouting:
    """The routing table of ``(m_tokens, top_k)`` expert ids ``ids``: ids outside
    ``[0, experts)`` are dropped routes, grouped last. On CUDA up to
    :data:`COUNT_ROUTING_MAX_EXPERTS` experts by counting, else by a stable sort (whose
    negative ids would group first: only for clamped ids)."""
    device = ids.device
    positions = None
    if ids.is_cuda and experts <= COUNT_ROUTING_MAX_EXPERTS:
        # The same table as the stable sort below, in three small kernels.
        tokens, _, m_indptr, m_valid, positions = count_routing(ids, experts)
    else:
        expert_of_slot, slots = torch.sort(ids.reshape(-1), stable=True)
        tokens = torch.div(slots, ids.shape[1], rounding_mode="floor").to(torch.int32)
        # ``expert_of_slot`` is sorted, so each expert's end offset is where its
        # successor would be inserted; the output size is host-known (no sync).
        # Marker slots land past the last offset.
        m_indptr = torch.zeros(experts + 1, dtype=torch.int32, device=device)
        m_indptr[1:] = torch.searchsorted(
            expert_of_slot,
            torch.arange(experts, device=device, dtype=expert_of_slot.dtype),
            side="right",
        ).to(torch.int32)
        m_valid = m_indptr.diff()
    return MoeRouting(experts, ids.shape[1], tokens, m_indptr, m_valid, commitments, positions)


def route_tokens(
    topk_ids: torch.Tensor,
    experts: int,
    key_a_dev: torch.Tensor,
    *,
    chunk_size: int = COMMITMENT_CHUNK_SIZE,
) -> MoeRouting:
    """Canonicalize the router's ``(m_tokens, top_k)`` expert ids and commit them at
    ``chunk_size``-byte leaves (the launch's A-tree leaf).

    A stable sort of the token-major flat ids groups rows by expert and keeps each expert's
    tokens ascending: the canonical order, which ``grouped_mixed_gemm`` publishes lottery
    tiles in. Id ``experts`` is the dropped-route marker (another rank's expert): its slots
    group last and ``HR`` commits only the routed prefix ``tokens[:m_indptr[-1]]``.

    Never reads the device (a host read would stall the forward); the caller validated
    ``topk_ids`` on the host. Ids are clamped into ``[0, experts]`` on the device, so a
    malformed table misroutes or drops rows but cannot fault.
    """
    from pearl_gemm import (
        TensorHashConfig,
        tensor_hash,
        tensor_hash_prefix,
        tensor_hash_prefix_scratchpad_bytes,
        tensor_hash_scratchpad_bytes,
    )

    validate_moe_dims(experts, topk_ids.shape[1])
    device = topk_ids.device
    commitments = torch.empty(64, dtype=torch.uint8, device=device)
    routing = _route(topk_ids.clamp(0, experts), experts, commitments)
    # HR: the keyed root of Rflat's routed prefix (its device-known length m_indptr[-1]).
    tokens = routing.tokens
    scratch = tensor_hash_prefix_scratchpad_bytes(tokens.numel(), chunk_size)
    tensor_hash_prefix(
        tokens,
        routing.m_indptr[experts:],
        key_a_dev,
        commitments[:32],
        torch.empty(scratch, dtype=torch.uint8, device=device),
        chunk_size=chunk_size,
    )
    # HO: the keyed root of the u32 end offsets, zero-padded to whole leaves.
    config = TensorHashConfig(chunk_size=chunk_size)
    raw = experts * 4
    padded = -(-raw // config.chunk_size) * config.chunk_size
    payload = torch.nn.functional.pad(routing.m_indptr[1:].view(torch.uint8), (0, padded - raw))
    scratch = tensor_hash_scratchpad_bytes(padded, config)
    tensor_hash(
        payload,
        key_a_dev,
        commitments[32:],
        torch.empty(scratch, dtype=torch.uint8, device=device),
        config=config,
    )
    return routing


def route_local_tokens(topk_ids: torch.Tensor, experts: int) -> MoeRouting:
    """The uncommitted routing of an unmined serve over a rank's local experts: like
    :func:`route_tokens`, but ids ``>= experts`` (other ranks' experts) are dropped routes
    grouped last, past ``m_indptr[-1]``, instead of clamped onto an expert."""
    validate_moe_dims(experts, topk_ids.shape[1])
    if not topk_ids.is_cuda or experts > COUNT_ROUTING_MAX_EXPERTS:
        raise ValueError(
            f"dropped-route serving needs CUDA ids and at most {COUNT_ROUTING_MAX_EXPERTS} "
            f"local experts, got {experts} on {topk_ids.device}"
        )
    return _route(topk_ids, experts, torch.empty(0, dtype=torch.uint8, device=topk_ids.device))


def round_robin_topk_ids(
    m_tokens: int, experts: int, top_k: int, device: torch.device
) -> torch.Tensor:
    """A synthetic balanced routing (warmup / tests): token ``t`` takes experts
    ``t, t + 1, ..`` modulo ``experts``."""
    base = torch.arange(m_tokens, dtype=torch.int64, device=device).unsqueeze(1)
    return (base + torch.arange(top_k, device=device)) % experts


def round_robin_routing(
    m_tokens: int,
    experts: int,
    top_k: int,
    key_a_dev: torch.Tensor,
    *,
    chunk_size: int = COMMITMENT_CHUNK_SIZE,
) -> MoeRouting:
    """The committed round-robin routing of a synthetic (warmup) launch."""
    ids = round_robin_topk_ids(m_tokens, experts, top_k, key_a_dev.device)
    return route_tokens(ids, experts, key_a_dev, chunk_size=chunk_size)
