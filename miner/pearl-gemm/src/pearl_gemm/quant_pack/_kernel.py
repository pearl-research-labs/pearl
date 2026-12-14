"""1-pass per-token dynamic FP8 quant + row pack into ``[codes | scale | weights | ids32]``.

Bit-exact against vLLM's ``dynamic_per_token_scaled_fp8_quant`` for every bf16
input: the quant is ``_utils._ptx``'s split-reciprocal one. The row amax is
one ``redux.sync.max.u32`` per warp, then an integer max across warps (a
non-negative float orders as its bits).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cutlass_dsl import dsl_user_op

from .._utils._ptx import (
    RCP_SPLIT,
    asm_n,
    ld_global_u32,
    ld_global_v4,
    per_token_scale,
    quant4,
    st_global_u32,
    st_global_v4,
    st_shared_u32,
    warp_amax_bits,
)
from .._utils._stats_ops import _asm_f32, _asm_u32, abs_max_bf16x2


@dsl_user_op
def _ld_global_i64_to_u32(addr: Int64, loc=None) -> Uint32:
    return asm_n(
        "{\n\t.reg .s64 t;\n\tld.global.s64 t, [$1];\n\tcvt.u32.s64 $0, t;\n\t}",
        "=r,l",
        1,
        Uint32,
        addr,
        side_effects=True,
        loc=loc,
    )[0]


@dsl_user_op
def _ld_shared_u32(addr: Int32, loc=None) -> Uint32:
    return asm_n("ld.shared.b32 $0, [$1];", "=r,r", 1, Uint32, addr, side_effects=True, loc=loc)[0]


@cute.kernel
def _quant_pack_cute_kernel(  # noqa: C901 (one pass: quant, pack, tail words)
    x_addr: Int64,
    w_addr: Int64,
    ids_addr: Int64,
    out_addr: Int64,
    hidden: cutlass.Constexpr[int],
    code_words: cutlass.Constexpr[int],
    weight_words: cutlass.Constexpr[int],
    top_k: cutlass.Constexpr[int],
    row_words: cutlass.Constexpr[int],
    ids_i64: cutlass.Constexpr[bool],
    num_warps: cutlass.Constexpr[int],
):
    """One CTA per token: ``num_warps`` warps (384 threads at hidden=6144),
    each thread holding 16 consecutive bf16 columns in 8 registers across the
    amax reduction (1 pass over x, 2x LDG.128, 1x STG.128)."""
    tidx, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    r64 = Int64(row)

    smem = cutlass.utils.SmemAllocator()
    s_amax = smem.allocate_array(Uint32, num_warps, byte_alignment=16)
    amax_base = Int32(s_amax.toint())

    # 16 consecutive bf16 elements (32 bytes) per thread = 2 coalesced LDG.128
    x_row = x_addr + r64 * Int64(hidden * 2) + Int64(tidx * 32)
    a = ld_global_v4(x_row)
    b = ld_global_v4(x_row + Int64(16))

    # Overlap tail metadata loads (weights + ids) on warp 0 with amax.
    pad = cutlass.const_expr(row_words - code_words)
    tail_val = Uint32(0)
    if warp == 0:
        if (lane >= 1) & (lane < 1 + weight_words):
            tail_val = ld_global_u32(w_addr + (r64 * Int64(weight_words) + Int64(lane - 1)) * 4)
        if (lane >= 1 + weight_words) & (lane < 1 + weight_words + top_k):
            id_idx = r64 * Int64(top_k) + Int64(lane - 1 - weight_words)
            if cutlass.const_expr(ids_i64):
                tail_val = _ld_global_i64_to_u32(ids_addr + id_idx * 8)
            else:
                tail_val = ld_global_u32(ids_addr + id_idx * 4)

    # Exact bf16x2 abs-max in registers -> 1 redux.sync.max.u32 per warp.
    m = Uint32(0)
    for w in cutlass.range_constexpr(4):
        m = abs_max_bf16x2(m, a[w])
    for w in cutlass.range_constexpr(4):
        m = abs_max_bf16x2(m, b[w])
    amax_bits = warp_amax_bits(m)
    if lane == 0:
        st_shared_u32(amax_base + warp * 4, amax_bits)
    cute.arch.sync_threads()

    # Cross-warp u32 max (order-isomorphic to IEEE fmax on non-negative floats).
    best = _ld_shared_u32(amax_base)
    for w in cutlass.range_constexpr(1, num_warps):
        best = _asm_u32("max.u32 $0, $1, $2;", "=r,r,r", best, _ld_shared_u32(amax_base + w * 4))
    amax = _asm_f32("mov.b32 $0, $1;", "=f,r", best)
    scale = per_token_scale(amax)

    # 8+16 = 24-bit exact-split quant of all 16 elements -> 1 coalesced STG.128.
    r_hi, r_lo = asm_n(RCP_SPLIT, "=f,=f,f", 2, Float32, scale)
    c0 = quant4(a[0], a[1], r_hi, r_lo)
    c1 = quant4(a[2], a[3], r_hi, r_lo)
    c2 = quant4(b[0], b[1], r_hi, r_lo)
    c3 = quant4(b[2], b[3], r_hi, r_lo)

    out_row = out_addr + r64 * Int64(row_words * 4)
    st_global_v4(out_row + Int64(tidx * 16), c0, c1, c2, c3)

    if warp == 0:
        if lane == 0:
            tail_val = _asm_u32("mov.b32 $0, $1;", "=r,f", scale)
        if lane < pad:
            st_global_u32(out_row + Int64((code_words + lane) * 4), tail_val)


@cute.jit
def _quant_pack_launch(
    x_addr: Int64,
    w_addr: Int64,
    ids_addr: Int64,
    out_addr: Int64,
    tokens: Int32,
    stream,
    hidden: cutlass.Constexpr[int],
    code_words: cutlass.Constexpr[int],
    weight_words: cutlass.Constexpr[int],
    top_k: cutlass.Constexpr[int],
    row_words: cutlass.Constexpr[int],
    ids_i64: cutlass.Constexpr[bool],
    num_warps: cutlass.Constexpr[int],
):
    _quant_pack_cute_kernel(
        x_addr,
        w_addr,
        ids_addr,
        out_addr,
        hidden,
        code_words,
        weight_words,
        top_k,
        row_words,
        ids_i64,
        num_warps,
    ).launch(
        grid=[tokens, 1, 1],
        block=[num_warps * 32, 1, 1],
        smem=num_warps * 4 + 64,
        stream=stream,
    )
