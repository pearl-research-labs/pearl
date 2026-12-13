"""Block-scale INT8 quantization of BF16 activations into the committed blobs:
``(m, k)`` int8 codes and ``(m, k/8)`` BF16 scales, one thread per 16-element
unit (two scale groups) over a flat, coalesced 1D grid. Bit-exact against
``PrequantMatrix.encode`` for finite, non-denormal inputs:

    amax  = max(amax(|group|), 2^-100)             # all-zero groups get a floor
    scale = bf16_rtne(amax / 127)                  # never zero, fp32-normal
    code  = clamp(rne(x * rcp(scale)), -127, 127)  # x * reciprocal, not x / scale
"""

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from .._utils._ptx import GROUP_AMAX as _GROUP_AMAX
from .._utils._stats_ops import _asm_f32, _asm_u32
from ..protocol_constants import BLOCK_SCALE_GROUP

CHUNK_ELEMS = 512  # elements per packed block (and per (sumsq, absmax) pair)
UNIT_ELEMS = 2 * BLOCK_SCALE_GROUP  # elements per thread
_IN_WORDS = UNIT_ELEMS // 2  # bf16x2 words in per unit
_GROUP_WORDS = BLOCK_SCALE_GROUP // 2  # bf16x2 words per scale group
_CODE_WORDS = UNIT_ELEMS // 4  # int8x4 code words out per unit

# Two group amax -> packed bf16x2 scales (group 0 in the low half).
# 0f3C010204 = rn(1/127): a reachable amax / 127 lies >= ~2^-22 (relative)
# from any BF16 midpoint and the multiply errs < 2^-23, so the BF16 RTNE cast
# equals div.rn's.
_SCALE_PAIR = (
    "{\n\t"
    ".reg .f32 s0, s1;\n\t"
    "mul.rn.f32 s0, $1, 0f3C010204;\n\t"
    "mul.rn.f32 s1, $2, 0f3C010204;\n\t"
    "cvt.rn.bf16x2.f32 $0, s1, s0;\n\t"
    "}"
)

# One bf16 scale lane of a packed pair -> its fp32 reciprocal, rcp.rn-exact:
# an 8-bit-significand, fp32-normal scale's reciprocal sits >= ~2^-8 ulp from
# any fp32 midpoint, beyond one Newton step's ~2^-45 error.
_RCP_BODY = (
    ".reg .f32 s, r, e;\n\t"
    "mov.b32 s, t;\n\t"
    "rcp.approx.ftz.f32 r, s;\n\t"
    "neg.f32 e, s;\n\t"
    "fma.rn.f32 e, e, r, 0f3F800000;\n\t"
    "fma.rn.f32 $0, r, e, r;\n\t"
    "}"
)
_RCP_LO = "{\n\t.reg .b32 t;\n\tshl.b32 t, $1, 16;\n\t" + _RCP_BODY
_RCP_HI = "{\n\t.reg .b32 t;\n\tand.b32 t, $1, 0xFFFF0000;\n\t" + _RCP_BODY

# Two bf16x2 words ($1, $2 = elements 0-1, 2-3) and their group's reciprocal
# ($3) -> one int8x4 code word. ``mul.rn`` keeps the product from contracting
# into the add (the reference rounds twice); adding 0x4B400000 = 1.5 * 2^23
# rounds |p| < 127.5 to the nearest even integer, whose low byte is its int8.
_WIDEN_PAIR = (
    "shl.b32 a0, $1, 16;\n\t"
    "and.b32 a1, $1, 0xFFFF0000;\n\t"
    "shl.b32 b0, $2, 16;\n\t"
    "and.b32 b1, $2, 0xFFFF0000;\n\t"
)
_GATHER_BYTES = (
    "prmt.b32 a0, a0, a1, 0x0040;\n\t"
    "prmt.b32 b0, b0, b1, 0x0040;\n\t"
    "prmt.b32 $0, a0, b0, 0x5410;\n\t"
    "}"
)
_CODE_WORD_F32X2 = (
    "{\n\t"
    ".reg .b32 a0, a1, b0, b1;\n\t"
    ".reg .b64 xa, xb, ii, mm;\n\t" + _WIDEN_PAIR + "mov.b64 xa, {a0, a1};\n\t"
    "mov.b64 xb, {b0, b1};\n\t"
    "mov.b64 ii, {$3, $3};\n\t"
    "mov.b64 mm, 0x4B4000004B400000;\n\t"
    "mul.rn.f32x2 xa, xa, ii;\n\t"
    "mul.rn.f32x2 xb, xb, ii;\n\t"
    "add.rn.f32x2 xa, xa, mm;\n\t"
    "add.rn.f32x2 xb, xb, mm;\n\t"
    "mov.b64 {a0, a1}, xa;\n\t"
    "mov.b64 {b0, b1}, xb;\n\t" + _GATHER_BYTES
)
_CODE_WORD_SCALAR = (
    "{\n\t"
    ".reg .b32 a0, a1, b0, b1;\n\t"
    + _WIDEN_PAIR
    + "".join(
        f"mul.rn.f32 {r}, {r}, $3;\n\tadd.rn.f32 {r}, {r}, 0f4B400000;\n\t"
        for r in ("a0", "a1", "b0", "b1")
    )
    + _GATHER_BYTES
)


@cute.kernel
def _pre_quant_kernel(
    mA: cute.Tensor,  # BF16 activation as flat u32 words (m * k / 2)
    mCodes: cute.Tensor,  # codes blob as flat u32 words (m * k / 4)
    mScales: cute.Tensor,  # scales blob as flat u32 words (m * k / 16)
    num_units: Int64,  # m * k / 16
    threads_per_block: cutlass.Constexpr[int],
    paired_f32: cutlass.Constexpr[bool],  # f32x2 code chain (sm_100+)
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    # Unit offsets can exceed 2^31 words for large activations; keep them
    # 64-bit.
    unit = Int64(bidx) * threads_per_block + Int64(tidx)
    # Out-of-range threads of the last CTA re-read the final unit and skip
    # the stores: guarding the loads instead serializes the bounds check (a
    # constant-bank load) ahead of the pointer loads and LDGs.
    rIn = cute.make_rmem_tensor(_IN_WORDS, Uint32)
    cute.autovec_copy(cute.local_tile(mA, (_IN_WORDS,), (cutlass.min(unit, num_units - 1),)), rIn)

    amax = [
        _asm_f32(_GROUP_AMAX, "=f,r,r,r,r", *(rIn[_GROUP_WORDS * g + w] for w in range(4)))
        for g in range(2)
    ]
    scale_pair = _asm_u32(_SCALE_PAIR, "=r,f,f", amax[0], amax[1])
    inv = [_asm_f32(_RCP_LO, "=f,r", scale_pair), _asm_f32(_RCP_HI, "=f,r", scale_pair)]

    code_word = _CODE_WORD_F32X2 if cutlass.const_expr(paired_f32) else _CODE_WORD_SCALAR
    rCodes = cute.make_rmem_tensor(_CODE_WORDS, Uint32)
    for c in cutlass.range_constexpr(_CODE_WORDS):
        rCodes[c] = _asm_u32(
            code_word, "=r,r,r,f", rIn[2 * c], rIn[2 * c + 1], inv[c * 2 // _CODE_WORDS]
        )

    if unit < num_units:
        cute.autovec_copy(rCodes, cute.local_tile(mCodes, (_CODE_WORDS,), (unit,)))
        mScales[unit] = scale_pair


@cute.jit
def _pre_quant_launch(
    mA: cute.Tensor,
    mCodes: cute.Tensor,
    mScales: cute.Tensor,
    num_units: Int64,
    stream: cuda_drv.CUstream,
    threads_per_block: cutlass.Constexpr[int],
    paired_f32: cutlass.Constexpr[bool],
):
    num_blocks = Int32(cute.ceil_div(num_units, threads_per_block))
    _pre_quant_kernel(mA, mCodes, mScales, num_units, threads_per_block, paired_f32).launch(
        grid=[num_blocks, 1, 1],
        block=[threads_per_block, 1, 1],
        stream=stream,
    )
