"""down_rows test helpers: the Triton reference (vLLM's ``silu_and_mul`` then
dynamic per-token FP8 quant, bit for bit) and a combine-weight fold."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from pearl_gemm.down_rows import DownRowsFoldWeight

_FP8_MAX = 448.0
_MIN_SCALE = 1.0 / (_FP8_MAX * 512.0)


@triton.jit(do_not_specialize=["slots"])
def _reference_kernel(
    x,
    x_stride,
    row_index,
    end_ptr,
    a_prime,
    scale_out,
    slots,
    fp8_max,
    min_scale,
    INTER: tl.constexpr,
    INTERLEAVE: tl.constexpr,
):
    end = tl.minimum(tl.load(end_ptr), slots)
    cols = tl.arange(0, INTER)
    if INTERLEAVE:
        gate_col = cols // INTERLEAVE * (2 * INTERLEAVE) + cols % INTERLEAVE
        up_col = gate_col + INTERLEAVE
    else:
        gate_col = cols
        up_col = cols + INTER
    for s in range(tl.program_id(0), end, tl.num_programs(0)):
        r64 = tl.load(row_index + s).to(tl.int64)
        gate = tl.load(x + r64 * x_stride + gate_col)
        up = tl.load(x + r64 * x_stride + up_col)
        g = gate.to(tl.float32)
        silu = (g / (1.0 + libdevice.exp(-g))).to(gate.dtype)
        h = (silu.to(tl.float32) * up.to(tl.float32)).to(gate.dtype).to(tl.float32)
        scale = tl.maximum(tl.math.div_rn(tl.max(tl.abs(h), axis=0), fp8_max), min_scale)
        q = tl.math.div_rn(h, scale)
        q = tl.minimum(tl.maximum(q, -fp8_max), fp8_max).to(a_prime.dtype.element_ty)
        tl.store(a_prime + r64 * INTER + cols, q)
        tl.store(scale_out + r64, scale)


def reference(x, routed, index, out, interleave):
    """Fill ``out``'s codes as down_rows does; return the per-row fp32 scales."""
    slots = index.numel()
    scale = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)
    _reference_kernel[(min(slots, max(296, min(slots // 8, 2368))),)](
        x, x.stride(0), index, routed, out[0], scale, slots,
        _FP8_MAX, _MIN_SCALE,
        INTER=x.shape[1] // 2, INTERLEAVE=interleave, num_warps=8,
    )  # fmt: skip
    return scale


def fold_weight(rows, routed_rows, weights=None, weights_stride=8):
    """Each routed row a top-k choice of its own token: rows ``8 t .. 8 t + 7``
    of ``routed_rows`` are token ``t``'s choices (the last token's unused
    choices point at no row)."""
    tokens = -(-routed_rows.numel() // 8)
    positions = torch.full((tokens * 8,), -1, dtype=torch.int32, device="cuda")
    positions[: routed_rows.numel()] = routed_rows
    w13_arows = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
    w13_arows[routed_rows.long()] = (
        torch.arange(routed_rows.numel(), device="cuda", dtype=torch.int32) // 8
    )
    if weights is None:
        g = torch.Generator(device="cuda").manual_seed(rows + routed_rows.numel())
        weights = torch.rand(tokens, weights_stride, device="cuda", generator=g)[:, :8]
    row_scale = torch.zeros(rows, dtype=torch.float32, device="cuda")
    return DownRowsFoldWeight(w13_arows, positions.view(tokens, 8), weights, row_scale)
