"""Inline-PTX wrappers, the scale-group amax and the bf16 -> e4m3 per-token quant
shared by the kernels.

The quant is vLLM's dynamic per-token FP8 quant, ``scale = max(amax / 448,
MIN_SCALE)`` and ``codes = sat(x / scale)``, bit for bit, with one split
reciprocal per row instead of a division per code (``RCP_SPLIT``).
"""

from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from ._stats_ops import _asm_f32, _asm_u32

FP8_MAX = 448.0
# vLLM's per-token scale floor.
MIN_SCALE = 1.0 / (FP8_MAX * 512.0)


# amax over one scale group's four bf16x2 words ``$1..$4`` as f32 ``$0``, floored
# at 2^-100 (0f0D800000).
GROUP_AMAX = (
    "{\n\t"
    ".reg .b32 t;\n\t"
    ".reg .f32 a0, a1, a2, a3, a4, a5, a6, a7, m0, m1, m2;\n\t"
    + "".join(
        f"shl.b32 t, ${w + 1}, 16;\n\tmov.b32 a{2 * w}, t;\n\t"
        f"and.b32 t, ${w + 1}, 0xFFFF0000;\n\tmov.b32 a{2 * w + 1}, t;\n\t"
        for w in range(4)
    )
    + "".join(f"abs.f32 a{i}, a{i};\n\t" for i in range(8))
    + "max.f32 m0, a0, a1;\n\t"
    "max.f32 m0, m0, a2;\n\t"
    "max.f32 m1, a3, a4;\n\t"
    "max.f32 m1, m1, a5;\n\t"
    "max.f32 m2, a6, a7;\n\t"
    "max.f32 m2, m2, 0f0D800000;\n\t"
    "max.f32 m0, m0, m1;\n\t"
    "max.f32 $0, m0, m2;\n\t"
    "}"
)


@dsl_user_op
def asm_n(asm: str, cons: str, n_out: int, out_ty, *args, side_effects: bool = False, loc=None):
    """Inline PTX with ``n_out`` results of ``out_ty`` (a cutlass numeric type);
    with ``n_out == 0`` a side-effecting statement."""
    operands = [a.ir_value() for a in args]
    if n_out == 0:
        llvm.inline_asm(
            None,
            operands,
            asm,
            cons,
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
        )
        return []
    ty = out_ty.mlir_type
    res_ty = ty if n_out == 1 else llvm.StructType.get_literal([ty] * n_out)
    res = llvm.inline_asm(
        res_ty,
        operands,
        asm,
        cons,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
    )
    if n_out == 1:
        return [out_ty(res)]
    return [out_ty(llvm.extractvalue(ty, res, [i], loc=loc)) for i in range(n_out)]


@dsl_user_op
def ld_global_v4(addr: Int64, loc=None):
    return asm_n(
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        4,
        Uint32,
        addr,
        side_effects=True,
        loc=loc,
    )


@dsl_user_op
def ld_global_u32(addr: Int64, loc=None) -> Uint32:
    return asm_n("ld.global.b32 $0, [$1];", "=r,l", 1, Uint32, addr, side_effects=True, loc=loc)[0]


@dsl_user_op
def st_global_u32(addr: Int64, v: Uint32, loc=None):
    asm_n("st.global.b32 [$0], $1;", "l,r", 0, None, addr, v, loc=loc)


@dsl_user_op
def st_global_v4(addr: Int64, a, b, c, d, loc=None):
    asm_n(
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", 0, None, addr, a, b, c, d, loc=loc
    )


@dsl_user_op
def st_shared_u32(addr: Int32, v: Uint32, loc=None):
    asm_n("st.shared.b32 [$0], $1;", "r,r", 0, None, addr, v, loc=loc)


def warp_amax_bits(m: Uint32) -> Uint32:
    """The warp's amax of the bf16x2 abs-max words ``m``, as fp32 bits.

    ``max.bf16x2`` from 0 never yields NaN, so every value is a non-negative
    float (at most +inf), whose order is its bits' unsigned order: one
    ``redux.sync`` instead of a shuffle tree.
    """
    m = _asm_u32("max.bf16x2 $0, $1, $2;", "=r,r,r", m, _asm_u32("shr.b32 $0, $1, 16;", "=r,r", m))
    return _asm_u32(
        "{\n\t.reg .b32 t;\n\tshl.b32 t, $1, 16;\n\tredux.sync.max.u32 $0, t, 0xffffffff;\n\t}",
        "=r,r",
        m,
    )


# Exact-split reciprocal, ``$0, $1 = r_hi, r_lo`` of the scale ``$2``. r_hi
# keeps 16 significand bits of div.rn(1, scale), strictly below 1/scale, and
# r_lo = fma(-scale, r_hi, 1) * r_full > +0 (both zero when scale == +Inf).
# For every bf16 h (8-bit significand) h * r_hi is exact in fp32 (8 + 16 =
# 24 bits), r_hi + r_lo carries 1/scale to ~39 bits, and +-0 keeps its sign
# without a select: 0 e4m3 mismatches against div.rn over all 2^31 (bf16 h,
# bf16 amax) pairs, +-0, subnormals, +-Inf and NaN included.
RCP_SPLIT = (
    "{\n\t"
    ".reg .f32 r, negs, res, rh;\n\t"
    ".reg .b32 rb, rhb;\n\t"
    ".reg .pred z;\n\t"
    "div.rn.f32 r, 0f3F800000, $2;\n\t"
    "mov.b32 rb, r;\n\t"
    "setp.eq.u32 z, rb, 0;\n\t"
    "sub.u32 rhb, rb, 1;\n\t"
    "and.b32 rhb, rhb, 0xFFFFFF00;\n\t"
    "selp.b32 rhb, 0, rhb, z;\n\t"
    "mov.b32 rh, rhb;\n\t"
    "neg.f32 negs, $2;\n\t"
    "fma.rn.f32 res, negs, rh, 0f3F800000;\n\t"
    "mul.rn.f32 $1, res, r;\n\t"
    "selp.f32 $1, 0f00000000, $1, z;\n\t"
    "mov.f32 $0, rh;\n\t"
    "}"
)

# Two bf16x2 words $1, $2 and the split reciprocal $3, $4 -> 4 e4m3 codes. The
# clamp to [-448, 448]: max.f32 also maps NaN to -448, and satfinite rounds
# everything above 448 to 448, so the upper bound needs no min.
_QUANT_ELEM = (
    "mul.rn.f32 q, {r}, $3;\n\tfma.rn.f32 {r}, {r}, $4, q;\n\tmax.f32 {r}, {r}, 0fC3E00000;\n\t"
)
QUANT4_SPLIT = (
    "{\n\t"
    ".reg .b32 a0, a1, b0, b1;\n\t"
    ".reg .b16 c0, c1;\n\t"
    ".reg .f32 q;\n\t"
    "shl.b32 a0, $1, 16;\n\t"
    "and.b32 a1, $1, 0xFFFF0000;\n\t"
    "shl.b32 b0, $2, 16;\n\t"
    "and.b32 b1, $2, 0xFFFF0000;\n\t"
    + "".join(_QUANT_ELEM.format(r=r) for r in ("a0", "a1", "b0", "b1"))
    + "cvt.rn.satfinite.e4m3x2.f32 c0, a1, a0;\n\t"
    "cvt.rn.satfinite.e4m3x2.f32 c1, b1, b0;\n\t"
    "mov.b32 $0, {c0, c1};\n\t"
    "}"
)


def per_token_scale(amax: Float32) -> Float32:
    """``max(div.rn(amax, 448), MIN_SCALE)``, vLLM's per-token scale."""
    return _asm_f32(
        "{\n\t.reg .f32 t;\n\tdiv.rn.f32 t, $1, 0f43E00000;\n\tmax.f32 $0, t, $2;\n\t}",
        "=f,f,f",
        amax,
        Float32(MIN_SCALE),
    )


def quant4(w0: Uint32, w1: Uint32, r_hi: Float32, r_lo: Float32) -> Uint32:
    """Four e4m3 codes of the bf16x2 words ``w0``, ``w1`` (``QUANT4_SPLIT``)."""
    return _asm_u32(QUANT4_SPLIT, "=r,r,r,f,f", w0, w1, r_hi, r_lo)
