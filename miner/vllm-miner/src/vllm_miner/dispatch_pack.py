"""The unmined expert-parallel dispatch: each rank's per-token FP8 activations and router fields
in one packed all-gather.

A packed row is ``[codes | scale | weights | ids32]`` in int32 words, 16-byte aligned.
``pearl_gemm.quant_pack`` quantizes and packs a token's row bit for bit like vLLM's
``dynamic_per_token_scaled_fp8_quant``, so one all-gather of packed rows carries exactly what
the four grouped all-gathers of ``dispatch(extra_tensors=...)`` would, in one collective.
"""

import functools
from typing import Any

import torch
import triton
import triton.language as tl

from .capture import cuda_device_index

_ALIGN = 16
# Packed only while every rank dispatches at most this many tokens (the group's shared sizes
# decide); prefill and vLLM's profiling forward keep the grouped dispatch and its memory peak.
MAX_TOKENS = 512
# device index -> persistent (send, recv) int32 words, allocated outside any capture
_STAGING: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

DispatchedRows = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


# One program per packed row: its codes, scale, weights and ids, each contiguous.
@triton.jit
def _unpack_rows_kernel(
    packed,
    codes,
    scale,
    weights,
    ids,
    CODE_WORDS: tl.constexpr,
    WEIGHT_WORDS: tl.constexpr,
    TOP_K: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    CODE_P2: tl.constexpr,
    TAIL_P2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = packed + row * ROW_WORDS
    w = tl.arange(0, CODE_P2)
    live = w < CODE_WORDS
    tl.store(codes + row * CODE_WORDS + w, tl.load(base + w, mask=live), mask=live)
    t = tl.arange(0, TAIL_P2)
    tail = tl.load(base + CODE_WORDS + t, mask=t < ROW_WORDS - CODE_WORDS, other=0)
    tl.store(scale + row + t, tail, mask=t == 0)
    in_weights = (t >= 1) & (t < 1 + WEIGHT_WORDS)
    tl.store(weights + row * WEIGHT_WORDS + t - 1, tail, mask=in_weights)
    in_ids = (t >= 1 + WEIGHT_WORDS) & (t < 1 + WEIGHT_WORDS + TOP_K)
    tl.store(
        ids + row * TOP_K + t - 1 - WEIGHT_WORDS,
        tail.to(ids.dtype.element_ty),
        mask=in_ids,
    )


def row_words(hidden: int, top_k: int, weight_dtype: torch.dtype) -> int:
    """int32 words per packed row, 16-byte aligned."""
    weight_bytes = top_k * torch.empty(0, dtype=weight_dtype).element_size()
    return -(-(hidden + 4 + weight_bytes + 4 * top_k) // _ALIGN) * _ALIGN // 4


def packable(x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> bool:
    return (
        x.dtype == torch.bfloat16
        and x.shape[1] % 4 == 0
        and (weights.shape[1] * weights.element_size()) % 4 == 0
        and ids.dtype in (torch.int32, torch.int64)
    )


def quant_pack_rows(
    x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Each token's packed row of :func:`packable` operands, into ``out``."""
    from pearl_gemm.quant_pack import quant_pack_rows as pack

    return pack(x.contiguous(), weights, ids, out)


def unpack_rows(
    packed: torch.Tensor,
    hidden: int,
    top_k: int,
    weight_dtype: torch.dtype,
    ids_dtype: torch.dtype,
) -> DispatchedRows:
    """``(codes, scale, weights, ids)`` from gathered packed rows, each contiguous."""
    tokens, words = packed.shape
    device = packed.device
    codes = torch.empty(tokens, hidden, dtype=torch.uint8, device=device)
    scale = torch.empty(tokens, dtype=torch.float32, device=device)
    weights = torch.empty(tokens, top_k, dtype=weight_dtype, device=device)
    ids = torch.empty(tokens, top_k, dtype=ids_dtype, device=device)
    if tokens:
        _unpack_rows_kernel[(tokens,)](
            packed,
            codes.view(torch.int32),
            scale.view(torch.int32),
            weights.view(torch.int32),
            ids,
            CODE_WORDS=hidden // 4,
            WEIGHT_WORDS=top_k * weights.element_size() // 4,
            TOP_K=top_k,
            ROW_WORDS=words,
            CODE_P2=triton.next_power_of_2(hidden // 4),
            TAIL_P2=triton.next_power_of_2(words - hidden // 4),
            num_warps=4,
        )
    return codes, scale, weights, ids


def packed_views(
    packed: torch.Tensor, hidden: int, top_k: int, weight_dtype: torch.dtype
) -> DispatchedRows:
    """:func:`unpack_rows`' ``(codes, scale, weights, ids)`` as strided views of the packed
    rows (ids int32), no copy."""
    code_words = hidden // 4
    weight_words = top_k * torch.empty(0, dtype=weight_dtype).element_size() // 4
    tail = packed[:, code_words:]
    return (
        packed.view(torch.uint8)[:, :hidden],
        tail[:, 0].view(torch.float32),
        tail[:, 1 : 1 + weight_words].view(weight_dtype),
        tail[:, 1 + weight_words : 1 + weight_words + top_k],
    )


def staged_rows(
    device: torch.device, local: int, total: int, words: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(send, recv)`` row views of the device's staging, or None."""
    # Per forward: an explicit index skips cuda_device_index's device-type check.
    index = device.index
    found = _STAGING.get(cuda_device_index(device) if index is None else index)
    if found is None or local * words > found[0].numel() or total * words > found[1].numel():
        return None
    send, recv = found
    return send[: local * words].view(local, words), recv[: total * words].view(total, words)


def allocate_staging(device: torch.device, hidden: int, top_k: int, world: int) -> None:
    """The device's staging for :data:`MAX_TOKENS` tokens per rank (fp32 weights)."""
    words = MAX_TOKENS * row_words(hidden, top_k, torch.float32)
    found = _STAGING.get(cuda_device_index(device))
    if found is None or found[1].numel() < words * world:
        with torch.inference_mode(False):
            _STAGING[cuda_device_index(device)] = (
                torch.empty(words, dtype=torch.int32, device=device),
                torch.empty(words * world, dtype=torch.int32, device=device),
            )


def reset() -> None:
    """Drop every device's staging (teardown, tests)."""
    _STAGING.clear()


@functools.cache
def warm(hidden: int, top_k: int, device_index: int) -> None:
    """Compile the pack and unpack kernels for each weight and id dtype outside any capture."""
    device = torch.device("cuda", device_index)
    x = torch.zeros(1, hidden, dtype=torch.bfloat16, device=device)
    for weight_dtype in (torch.float32, torch.bfloat16):
        for ids_dtype in (torch.int32, torch.int64):
            weights = torch.zeros(1, top_k, dtype=weight_dtype, device=device)
            ids = torch.zeros(1, top_k, dtype=ids_dtype, device=device)
            out = torch.empty(
                1, row_words(hidden, top_k, weight_dtype), dtype=torch.int32, device=device
            )
            unpack_rows(
                quant_pack_rows(x, weights, ids, out), hidden, top_k, weight_dtype, ids_dtype
            )


def _gather_packed(
    group: Any,
    sizes: list[int],
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    into: Any,
) -> tuple[torch.Tensor, bool] | None:
    """Every rank's packed rows, gathered with vLLM's pynccl communicator into
    ``into(tokens, words)`` when it names rows (then ``True``), else the device's staging;
    None without the staging, the communicator or a CuTe kernel for this shape."""
    from pearl_gemm.quant_pack import quant_pack_supports

    comm = getattr(getattr(group, "device_communicator", None), "pynccl_comm", None)
    words = row_words(x.shape[1], weights.shape[1], weights.dtype)
    rows = staged_rows(x.device, x.shape[0], sum(sizes), words)
    if comm is None or getattr(comm, "disabled", True) or rows is None:
        return None
    send, recv = rows
    x = x.contiguous()
    if not quant_pack_supports(x, weights, ids, send):
        return None
    target = None if into is None else into(sum(sizes), words)
    if target is not None:
        recv = target
    quant_pack_rows(x, weights, ids, send)
    if all(size == sizes[0] for size in sizes):
        comm.all_gather(recv, send)
    else:
        comm.all_gatherv(recv, send, sizes=sizes)
    return recv, target is not None


def dispatch_unmined(
    ep: Any,
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    is_sequence_parallel: bool,
    into: Any = None,
) -> DispatchedRows:
    """The unmined EP dispatch of ``x``'s per-token FP8 quant: ``(codes, weights, ids,
    x_scale)`` over the EP group.

    Under vLLM's all-gather all-to-all and at most :data:`MAX_TOKENS` tokens per rank, one
    all-gather of packed rows: into ``into(tokens, words)`` when it names rows (an LPS launch's
    source), the four operands then strided views of them (ids int32); otherwise unpacked.
    Past those limits, the grouped dispatch of the same operands."""
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager

    manager = getattr(getattr(ep, "device_communicator", None), "all2all_manager", None)
    gathered = None
    if isinstance(manager, AgRsAll2AllManager) and packable(x, weights, ids):
        # vLLM's private AgRsAll2AllManager API: the communicator group its dispatch
        # gathers over and the per-rank token counts it uses.
        group = manager._get_comm_group(is_sequence_parallel)
        sizes = manager._get_sizes(x.shape[0], group)
        if max(sizes) <= MAX_TOKENS:
            gathered = _gather_packed(group, sizes, x, weights, ids, into)
    if gathered is not None:
        rows, in_place = gathered
        hidden, top_k = x.shape[1], weights.shape[1]
        if in_place:
            codes, scale, weights, ids = packed_views(rows, hidden, top_k, weights.dtype)
        else:
            codes, scale, weights, ids = unpack_rows(rows, hidden, top_k, weights.dtype, ids.dtype)
        return codes, weights, ids, scale
    from .act_quant import quantize_per_token

    a_prime, x_scale = quantize_per_token(x.contiguous())
    codes, weights, ids, (scale,) = ep.dispatch(
        a_prime.view(torch.uint8),
        weights,
        ids,
        is_sequence_parallel,
        extra_tensors=[x_scale.reshape(-1)],
    )
    return codes, weights, ids, scale
