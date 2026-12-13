"""Register math of the grouped GEMM's fused SwiGLU epilogue
(``swiglu`` / ``swiglu_fp8``): fp32 accumulator pairs in, bf16x2 SwiGLU words
or e4m3x2 codes out."""

from cutlass import Float32, Uint32

from .._utils._ptx import GROUP_AMAX as _GROUP_AMAX
from .._utils._stats_ops import _asm_f32, _asm_u32

# Two (gate, up) fp32 pairs -> one bf16x2 word of silu(gate) * up in vLLM's
# rounding order: the GEMM output rounded to bf16, silu(x) = x / (1 + exp(-x))
# rounded to bf16, times up, rounded to bf16 (0fBFB8AA3B = -log2(e)). The
# divide is div.full (<= 2 ulp before the bf16 rounding): the epilogue is
# ALU-bound on its 128 threads, and the activation feeds the unmined down
# projection, so it need not match vLLM's IEEE divide bit for bit.
_SWIGLU_PAIR = (
    "{\n\t"
    ".reg .b32 g, h, t;\n\t"
    ".reg .f32 x0, x1, y0, y1, e0, e1, s0, s1;\n\t"
    "cvt.rn.bf16x2.f32 g, $3, $1;\n\t"
    "shl.b32 t, g, 16;\n\tmov.b32 x0, t;\n\t"
    "and.b32 t, g, 0xFFFF0000;\n\tmov.b32 x1, t;\n\t"
    "cvt.rn.bf16x2.f32 h, $4, $2;\n\t"
    "shl.b32 t, h, 16;\n\tmov.b32 y0, t;\n\t"
    "and.b32 t, h, 0xFFFF0000;\n\tmov.b32 y1, t;\n\t"
    "mul.rn.f32 e0, x0, 0fBFB8AA3B;\n\t"
    "ex2.approx.f32 e0, e0;\n\t"
    "add.rn.f32 e0, e0, 0f3F800000;\n\t"
    "div.full.f32 s0, x0, e0;\n\t"
    "mul.rn.f32 e1, x1, 0fBFB8AA3B;\n\t"
    "ex2.approx.f32 e1, e1;\n\t"
    "add.rn.f32 e1, e1, 0f3F800000;\n\t"
    "div.full.f32 s1, x1, e1;\n\t"
    "cvt.rn.bf16x2.f32 g, s1, s0;\n\t"
    "shl.b32 t, g, 16;\n\tmov.b32 s0, t;\n\t"
    "and.b32 t, g, 0xFFFF0000;\n\tmov.b32 s1, t;\n\t"
    "mul.rn.f32 s0, s0, y0;\n\t"
    "mul.rn.f32 s1, s1, y1;\n\t"
    "cvt.rn.bf16x2.f32 $0, s1, s0;\n\t"
    "}"
)
# A bf16x2 word times a scale reciprocal -> two satfinite e4m3 codes (low byte
# first), zero-extended to 32 bits.
_BF16X2_SCALED_E4M3X2 = (
    "{\n\t"
    ".reg .b32 t;\n\t"
    ".reg .b16 c;\n\t"
    ".reg .f32 lo, hi;\n\t"
    "shl.b32 t, $1, 16;\n\tmov.b32 lo, t;\n\t"
    "and.b32 t, $1, 0xFFFF0000;\n\tmov.b32 hi, t;\n\t"
    "mul.rn.f32 lo, lo, $2;\n\t"
    "mul.rn.f32 hi, hi, $2;\n\t"
    "cvt.rn.satfinite.e4m3x2.f32 c, hi, lo;\n\t"
    "cvt.u32.u16 $0, c;\n\t"
    "}"
)


def swiglu_bf16x2(gate0: Float32, up0: Float32, gate1: Float32, up1: Float32) -> Uint32:
    """``silu(gate) * up`` of two (gate, up) pairs as one bf16x2 word (lane 0 low)."""
    return _asm_u32(_SWIGLU_PAIR, "=r,f,f,f,f", gate0, up0, gate1, up1)


def scaled_e4m3x2(word: Uint32, inv_scale: Float32) -> Uint32:
    """Two bf16 lanes times ``inv_scale`` as satfinite e4m3 codes (low byte first)."""
    return _asm_u32(_BF16X2_SCALED_E4M3X2, "=r,r,f", word, inv_scale)


def group_amax(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32) -> Float32:
    """``max |x|`` over the eight bf16 lanes of four words (pre_quant's group amax)."""
    return _asm_f32(_GROUP_AMAX, "=f,r,r,r,r", w0, w1, w2, w3)


def max_f32(a: Float32, b: Float32) -> Float32:
    return _asm_f32("max.f32 $0, $1, $2;", "=f,f,f", a, b)
