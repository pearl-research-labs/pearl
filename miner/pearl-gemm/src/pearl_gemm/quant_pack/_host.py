"""Host launch of the 1-pass CuTe ``quant_pack_rows`` kernel.

The kernel addresses its operands by raw device pointers, so every operand's
dtype, shape, layout and alignment is validated here before its address is
passed.
"""

import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from .._utils._arch import Arch, arch_of
from .._utils._compile import make_fake_stream, single_flight_compile
from .._utils._stream import get_stream
from ._kernel import _quant_pack_launch

# Columns per warp: 32 lanes x 16 bf16 each.
_WARP_COLS = 512
_MAX_HIDDEN = 8192
# The tail (scale, weights, ids) is written by warp 0's lanes, one word each.
_MAX_TAIL_WORDS = 32


def _tail_words(weights: torch.Tensor) -> int:
    """Words after the codes: the scale, the weights and the int32 ids."""
    return 1 + weights.shape[1] * weights.element_size() // 4 + weights.shape[1]


def quant_pack_supports(
    x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> bool:
    """Whether ``quant_pack_rows`` accepts these operands on this device."""
    tensors = (x, weights, ids, out)
    if any(t.device.type != "cuda" or t.device != x.device for t in tensors):
        return False
    if arch_of(x.device) is not Arch.SM100:
        return False
    if any(t.ndim != 2 or not t.is_contiguous() for t in tensors):
        return False
    tokens, hidden = x.shape
    top_k = weights.shape[1]
    if any(t.shape[0] != tokens for t in tensors) or ids.shape[1] != top_k:
        return False
    if hidden == 0 or hidden % _WARP_COLS or hidden > _MAX_HIDDEN:
        return False
    pad = out.shape[1] - hidden // 4
    return (
        x.dtype == torch.bfloat16
        and x.data_ptr() % 16 == 0
        and out.dtype == torch.int32
        and out.data_ptr() % 16 == 0
        and out.shape[1] % 4 == 0
        and _tail_words(weights) <= pad <= _MAX_TAIL_WORDS
        and weights.dtype in (torch.float32, torch.bfloat16)
        and (top_k * weights.element_size()) % 4 == 0
        and weights.data_ptr() % 4 == 0
        and ids.dtype in (torch.int32, torch.int64)
        and ids.data_ptr() % ids.element_size() == 0
    )


@single_flight_compile
def _compile_variant(
    capability, hidden, code_words, weight_words, top_k, row_words, ids_i64, num_warps
):
    del capability  # keys the cache per device architecture
    z = Int64(0)
    return cute.compile(
        _quant_pack_launch,
        z,
        z,
        z,
        z,
        Int32(1),
        make_fake_stream(),
        hidden=hidden,
        code_words=code_words,
        weight_words=weight_words,
        top_k=top_k,
        row_words=row_words,
        ids_i64=ids_i64,
        num_warps=num_warps,
        options="--enable-tvm-ffi",
    )


def quant_pack_rows(
    x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Each token's row ``[codes | scale | weights | ids32]`` into ``out``.

    ``x`` is ``(tokens, hidden)`` bf16, quantized per token to FP8 codes as
    vLLM's ``dynamic_per_token_scaled_fp8_quant``; its fp32 scale, the
    ``(tokens, top_k)`` router ``weights`` and ``ids`` (as int32) follow, in
    ``out``'s ``(tokens, row_words)`` int32 rows (SM100, bit-exact).
    """
    if not quant_pack_supports(x, weights, ids, out):
        raise ValueError("quant_pack_rows: unsupported operands (see quant_pack_supports)")
    tokens, hidden = x.shape
    device = x.device
    top_k = weights.shape[1]
    if not tokens:
        return out
    compiled = _compile_variant(
        torch.cuda.get_device_capability(device),
        hidden,
        hidden // 4,
        top_k * weights.element_size() // 4,
        top_k,
        out.shape[1],
        ids.dtype == torch.int64,
        hidden // _WARP_COLS,
    )
    compiled(
        Int64(x.data_ptr()),
        Int64(weights.data_ptr()),
        Int64(ids.data_ptr()),
        Int64(out.data_ptr()),
        Int32(tokens),
        get_stream(device.index),
    )
    return out
