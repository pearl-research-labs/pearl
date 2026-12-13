"""Packed rounding, scale-chain, and E1 device helpers."""

import struct

import cutlass
import cutlass.cute as cute

from .._utils._ptx import asm_n
from .._utils._stats_ops import _asm_f32, _asm_u32
from ..protocol_constants import (
    _INT_SQRT_PREC,
    NOISE_TARGET_NORM,
    QUANT_MAX,
    STRIP_EXP_OFFSET,
    STRIP_SMALL_RMS,
    R,
)
from ..tensor_hash_plus_stats._blake3_ops import (
    SINGLE_BLOCK_KEYED_FLAGS,
    compress_rolled,
)

MAX_E4M3 = QUANT_MAX  # 448.0, the e4m3 quant-grid ceiling
_NORM_FLOOR = 2.0**-32  # row_norms' (near-)zero-row floor on l2 and linf
# Noise-line normalization constants (the verifier's ``normalize_line``,
# ``zk-pow/src/v4/api/noise.rs``): the target norm times the fixed-point
# isqrt factor, and the squared factor applied under the isqrt.
_LINE_NORM_NUM = float(NOISE_TARGET_NORM * _INT_SQRT_PREC)  # 8192, exact bf16
_LINE_SQRT_SQ = _INT_SQRT_PREC * _INT_SQRT_PREC  # 1024

# The v4 noise-line address prefix ``side(1) | factor(1)`` (the verifier's
# ``sample_line``: ``Side::A = 0, Side::B = 1``; ``NoiseFactor::E = 0,
# NoiseFactor::F = 1``). The
# full 64-byte block message is ``side | factor | u32 LE line`` zero-padded;
# ``k`` and ``r`` are bound by the side's noise seed, not the address. E1/F1
# are A's row lines and shared basis, E2/F2 are B's.
_L_E1 = bytes((0, 0))
_L_F1 = bytes((0, 1))
_L_E2 = bytes((1, 0))
_L_F2 = bytes((1, 1))
_LABEL_LEN = len(_L_E1)
_ROW_OFF = _LABEL_LEN  # byte offset of the line index in the message
_ROW_W, _ROW_SH = _ROW_OFF // 4, (_ROW_OFF % 4) * 8


def _noise_base_words(label: bytes) -> tuple[int, ...]:
    """The 16 message words of the verifier's ``sample_line`` block with the line index zeroed."""
    if len(label) != _LABEL_LEN:
        raise ValueError(f"noise line address must be {_LABEL_LEN} bytes, got {len(label)}")
    material = (label + struct.pack("<I", 0)).ljust(64, b"\x00")
    return struct.unpack("<16I", material)


def _tcgen05_issue_fence():
    """``tcgen05.fence::before_thread_sync``: keeps a ``tcgen05.ld`` issued ahead of
    independent work in the issuing thread. Issue order only; ``tcgen05.wait::ld``
    still awaits the load."""
    asm_n("tcgen05.fence::before_thread_sync;", "~{memory}", 0, None)


def _st_async_peer_v2(smem_addr, lo, hi, mbar_addr, peer):
    """``st.async`` of the 8-byte pair (lo, hi) to cluster CTA ``peer``.

    ``smem_addr`` and ``mbar_addr`` are this CTA's 32-bit shared addresses
    of the destination and of the mbarrier; ``mapa`` moves both to the
    peer, whose mbarrier then counts the 8 bytes as completed transaction
    bytes when they land.
    """
    asm_n(
        "{\n\t"
        ".reg .b32 ra, rm;\n\t"
        "mapa.shared::cluster.u32 ra, $0, $4;\n\t"
        "mapa.shared::cluster.u32 rm, $1, $4;\n\t"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [ra], {$2, $3}, [rm];\n\t"
        "}",
        "r,r,r,r,r",
        0,
        None,
        *(cutlass.Uint32(v) for v in (smem_addr, mbar_addr, lo, hi, peer)),
    )


def _rndb(x):
    """Round fp32 through BF16 (RTNE) and widen back to fp32."""
    return cutlass.Float32(x).to(cutlass.BFloat16).to(cutlass.Float32)


def _e4m3x2_to_f16x2(v):
    """Packed exact widening of two e4m3 codes to f16x2 (register-direct peel operands)."""
    return _asm_u32("cvt.rn.f16x2.e4m3x2 $0, $1;", "=r,h", cutlass.Uint16(v))


def _widen_e4m3_to_f16(codes, values):
    """Widen an e4m3 register tensor into an equal-size f16 one, one packed cvt per pair.

    Exact: every e4m3 value is representable in f16; uses packed
    ``cvt.rn.f16x2.e4m3x2``.
    """
    code_words = cute.recast_tensor(codes, cutlass.Uint16)
    value_words = cute.recast_tensor(values, cutlass.Uint32)
    for word in range(cute.size(value_words)):  # plain helper: unrolled at trace time
        value_words[word] = _e4m3x2_to_f16x2(code_words[word])


def _f32x2_to_bf16x2(hi, lo):
    """Pack {hi, lo} fp32 into a bf16x2 register (two RTNE roundings)."""
    return _asm_u32(
        "cvt.rn.bf16x2.f32 $0, $1, $2;",
        "=r,f,f",
        cutlass.Float32(hi),
        cutlass.Float32(lo),
    )


def _opaque_u32(value):
    """``value`` in a per-thread register ptxas cannot constant-fold or
    treat as warp-uniform. ``%warpid`` is below 2**16, so the shifted term
    is zero and only blocks the fold."""
    return _asm_u32(
        "{\n\t"
        ".reg .b32 t;\n\t"
        "mov.u32 t, %warpid;\n\t"
        "shr.u32 t, t, 16;\n\t"
        f"or.b32 $0, t, 0x{value:08X};\n\t"
        "}",
        "=r",
    )


def _bias_codes(word):
    """A raw ldmatrix word's four int8 codes offset to ``q + 128``, the
    mantissa bytes ``_quantize_word`` builds exact fp32 codes from."""
    return cutlass.Uint32(word) ^ cutlass.Uint32(0x80808080)


def _scale_bits(scale):
    """A block's BF16 scale bits (low half of ``scale``) as fp32 bits."""
    return _asm_u32("prmt.b32 $0, $1, 0, 0x1044;", "=r,r", cutlass.Uint32(scale))


def _f32_hex(x: float) -> str:
    return f"0f{struct.unpack('<I', struct.pack('<f', x))[0]:08X}"


def _strip_state(alpha, l2, strip_g):
    """A row’s stochastic strip state from its scaled RMS ``s = alpha * l2``, per
    byte lane: the strip bound ``|e4m3(g * s)|`` in the low half and
    ``safe exponent | 1`` in code position in the high half. ``strip_g`` is the device's
    ``(g, g for s < STRIP_SMALL_RMS)``."""
    g, g_small = strip_g
    return _asm_u32(
        "{\n\t"
        ".reg .f32 s, g, w;\n\t"
        ".reg .b32 b, e, m;\n\t"
        ".reg .b16 h;\n\t"
        ".reg .pred p;\n\t"
        "mul.rn.f32 s, $1, $2;\n\t"
        f"setp.lt.f32 p, s, {_f32_hex(STRIP_SMALL_RMS)};\n\t"
        f"selp.f32 g, {_f32_hex(g_small)}, {_f32_hex(g)}, p;\n\t"
        "mul.rn.f32 w, g, s;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 h, w, w;\n\t"
        "cvt.u32.u16 m, h;\n\t"
        "and.b32 m, m, 0x7F;\n\t"
        "mov.b32 b, s;\n\t"
        "bfe.u32 e, b, 23, 8;\n\t"
        f"sub.u32 e, e, {127 + STRIP_EXP_OFFSET - 7};\n\t"
        "and.b32 e, e, 0xF;\n\t"
        "shl.b32 e, e, 3;\n\t"
        "or.b32 e, e, 1;\n\t"
        "shl.b32 e, e, 16;\n\t"
        "or.b32 m, m, e;\n\t"
        "mul.lo.u32 $0, m, 0x0101;\n\t"
        "}",
        "=r,f,f",
        cutlass.Float32(alpha),
        cutlass.Float32(l2),
    )


# ``2^23 + 128`` as fp32: a biased code byte ``q + 128`` in its low mantissa
# byte is exactly ``2^23 + 128 + q``.
_CODE_MAGIC = 0x4B000000
_CODE_BIAS = 0x4B000080


# A biased code byte ``q + 128`` in the low mantissa byte of f16 1024 is
# exactly ``1024 + 128 + q``.
_CODE_MAGIC_F16X2 = 0x6464
_CODE_BIAS_F16X2 = 0x64806480


def _round_and_strip(bound: str, code: str, apply_strip: bool) -> str:
    """PTX from the four fp32 columns ``x0..x3`` to the word's A' codes in
    ``$0``: e4m3 rounding, then (``apply_strip``) the strip with the coin of
    column 0 against the operands ``bound`` and ``code`` (see
    ``_quantize_word``)."""
    body = "cvt.rn.satfinite.e4m3x2.f32 l, x1, x0;\n\tcvt.rn.satfinite.e4m3x2.f32 h, x3, x2;\n\t"
    if not apply_strip:
        return body + "mov.b32 $0, {l, h};\n\t"
    return body + (
        # The coin passes unless bits 14..12 are all set (bits 14..8 < 112);
        # a failed coin zeroes the bound. With the sign forced on, a byte's
        # top bit survives the subtraction iff its magnitude is >= bound.
        "mov.b32 w, {l, h};\n\t"
        "mov.b32 t, x0;\n\t"
        "not.b32 t, t;\n\t"
        "and.b32 t, t, 0x7000;\n\t"
        "setp.ne.u32 p, t, 0;\n\t"
        f"selp.b32 cm, {bound}, 0, p;\n\t"
        "or.b32 m, w, 0x80808080;\n\t"
        "sub.u32 t, m, cm;\n\t"
        "prmt.b32 k, t, t, 0xBA98;\n\t"
        "and.b32 d, w, 0x87878787;\n\t"
        f"or.b32 d, d, {code};\n\t"
        "lop3.b32 $0, d, w, k, 0xD8;\n\t"
    )


def _quantize_word(biased, scale, alpha, beta, noise, strip_bound, strip_code, apply_strip, packed):
    """A' codes of one row's four aligned columns under one block scale.

    ``biased`` is ``_bias_codes`` of the code word, ``scale`` the block's
    BF16 scale bits in the low half for the packed SM100 path and in
    the high half as fp32 bits for the scalar path. ``noise`` contains
    the four columns' fp32 noise.
    Each column is ``e4m3(fma(beta, noise, (alpha * scale) * q))`` with one
    RNE rounding per operation (the verifier's ``fp32_fma``), saturating to
    +-448. With ``apply_strip``, the group's coin (bits 14..8 of column 0's
    mix) decides whether codes whose magnitude is below the row's strip
    bound become ``sign | safe exponent | mantissa | 1``; ``strip_bound``
    and ``strip_code`` are ``_strip_words``. ``packed`` (trace-time) uses
    the sm_100 f32x2 and mixed-precision forms. The codes become exact fp32
    through f16 (``_CODE_MAGIC_F16X2``); ``alpha * scale`` is exact in fp32
    (two 8-bit significands), so the bf16 FMA computes it unrounded.
    """
    regs = (
        ".reg .b32 t, w, m, k, d, cm;\n\t"
        ".reg .f32 c, q0, q1, q2, q3, x0, x1, x2, x3;\n\t"
        ".reg .b16 l, h;\n\t"
        ".reg .pred p;\n\t"
    )
    if packed:
        regs += ".reg .b32 h01, h23, kh;\n\t"
        regs += ".reg .b16 al, ah, sl, sh, e0, e1, e2, e3;\n\t.reg .f32 cz;\n\t"
        body = (
            "mov.b32 t, $3;\n\t"
            "mov.b32 {al, ah}, t;\n\t"
            "mov.b32 {sl, sh}, $2;\n\t"
            "mov.f32 cz, 0f00000000;\n\t"
            "fma.rn.f32.bf16 c, ah, sl, cz;\n\t"
        )
        body += (
            f"mov.b32 kh, {_CODE_BIAS_F16X2:#010x};\n\t"
            f"prmt.b32 h01, $1, {_CODE_MAGIC_F16X2:#06x}, 0x4140;\n\t"
            f"prmt.b32 h23, $1, {_CODE_MAGIC_F16X2:#06x}, 0x4342;\n\t"
            "sub.rn.f16x2 h01, h01, kh;\n\t"
            "sub.rn.f16x2 h23, h23, kh;\n\t"
            "mov.b32 {e0, e1}, h01;\n\t"
            "mov.b32 {e2, e3}, h23;\n\t"
            "cvt.f32.f16 q0, e0;\n\t"
            "cvt.f32.f16 q1, e1;\n\t"
            "cvt.f32.f16 q2, e2;\n\t"
            "cvt.f32.f16 q3, e3;\n\t"
        )
        regs += ".reg .b64 Q01, Q23, C, B, N01, N23, X01, X23;\n\t"
        body += (
            "mov.b64 Q01, {q0, q1};\n\t"
            "mov.b64 Q23, {q2, q3};\n\t"
            "mov.b64 C, {c, c};\n\t"
            "mul.rn.f32x2 Q01, Q01, C;\n\t"
            "mul.rn.f32x2 Q23, Q23, C;\n\t"
            "mov.b64 B, {$4, $4};\n\t"
            "mov.b64 N01, {$5, $6};\n\t"
            "mov.b64 N23, {$7, $8};\n\t"
            "fma.rn.f32x2 X01, B, N01, Q01;\n\t"
            "fma.rn.f32x2 X23, B, N23, Q23;\n\t"
            "mov.b64 {x0, x1}, X01;\n\t"
            "mov.b64 {x2, x3}, X23;\n\t"
        )
    else:
        regs += ".reg .b32 b0, b1, b2, b3;\n\t.reg .f32 s0, s1, s2, s3;\n\t"
        body = "and.b32 t, $2, 0xFFFF0000;\n\tmov.b32 c, t;\n\tmul.rn.f32 c, $3, c;\n\t"
        for i in range(4):
            body += f"prmt.b32 b{i}, $1, {_CODE_MAGIC:#010x}, 0x765{i};\n\t"
        for i in range(4):
            body += (
                f"mov.b32 q{i}, b{i};\n\t"
                f"sub.rn.f32 q{i}, q{i}, {_f32_hex(float(2**23 + 128))};\n\t"
                f"mul.rn.f32 s{i}, c, q{i};\n\t"
                f"fma.rn.f32 x{i}, $4, ${5 + i}, s{i};\n\t"
            )
    body += _round_and_strip("$9", "$10", apply_strip)
    return _asm_u32(
        "{\n\t" + regs + body + "}",
        "=r,r,r,f,f,f,f,f,f,r,r",
        cutlass.Uint32(biased),
        cutlass.Uint32(scale),
        cutlass.Float32(alpha),
        cutlass.Float32(beta),
        *(cutlass.Float32(n) for n in noise),
        cutlass.Uint32(strip_bound),
        cutlass.Uint32(strip_code),
    )


def _quantize_zero_word(beta, noise, strip_bound, strip_code, apply_strip, packed):
    """``_quantize_word`` of four zero codes, bit for bit, without the codes.

    A zero group opens to a signed zero ``s`` (+0 for a code-0 group, -0 for
    the zero substitute for the nonce-tail variant), so each column is ``fma(beta, noise,
    s)``. That equals the product ``beta * noise`` unless the product is an
    exact zero of the other sign. Beta is positive and the noise (a 32-term
    E1 . F1 dot product) is -0 only if every product is a negative zero,
    which needs an E1 or F1 zero code in each term; any nonzero product, or
    an exact cancellation, gives a nonzero value or +0, so the product is
    the column for every operand the kernel can see.
    """
    regs = (
        ".reg .b32 t, w, m, k, d, cm;\n\t"
        ".reg .f32 x0, x1, x2, x3;\n\t"
        ".reg .b16 l, h;\n\t"
        ".reg .pred p;\n\t"
    )
    if packed:
        regs += ".reg .b64 B, N01, N23, X01, X23;\n\t"
        body = (
            "mov.b64 B, {$1, $1};\n\t"
            "mov.b64 N01, {$2, $3};\n\t"
            "mov.b64 N23, {$4, $5};\n\t"
            "mul.rn.f32x2 X01, B, N01;\n\t"
            "mul.rn.f32x2 X23, B, N23;\n\t"
            "mov.b64 {x0, x1}, X01;\n\t"
            "mov.b64 {x2, x3}, X23;\n\t"
        )
    else:
        body = "".join(f"mul.rn.f32 x{i}, $1, ${2 + i};\n\t" for i in range(4))
    body += _round_and_strip("$6", "$7", apply_strip)
    return _asm_u32(
        "{\n\t" + regs + body + "}",
        "=r,f,f,f,f,f,r,r",
        cutlass.Float32(beta),
        *(cutlass.Float32(n) for n in noise),
        cutlass.Uint32(strip_bound),
        cutlass.Uint32(strip_code),
    )


def _strip_words(strip):
    """``_strip_state``'s per-row bound and code bytes, each replicated over
    a code word's four byte lanes."""
    strip = cutlass.Uint32(strip)
    bound = _asm_u32("prmt.b32 $0, $1, $1, 0x0000;", "=r,r", strip)
    code = _asm_u32("prmt.b32 $0, $1, $1, 0x2222;", "=r,r", strip)
    return bound, code


def _l2_grid_round_f32(x):
    """Round non-negative fp32 through BF16 to the nearest 4-bit grid step."""
    return _asm_f32(
        "{\n\t"
        ".reg .b16 h;\n\t"
        ".reg .b32 t;\n\t"
        "cvt.rn.bf16.f32 h, $1;\n\t"
        "cvt.u32.u16 t, h;\n\t"
        "add.u32 t, t, 2;\n\t"
        "and.b32 t, t, 0xFFFFFFFC;\n\t"
        "shl.b32 t, t, 16;\n\t"
        "mov.b32 $0, t;\n\t"
        "}",
        "=f,f",
        cutlass.Float32(x),
    )


# ---- shared reference-chain helpers (traced inline by both kernels) ----


def _scale_chain(ssq, amax, kf, delta_r, delta_over_std):
    """Derive BF16-valued ``(alpha, beta, l2)`` from row sumsq and absmax.

    Mirrors the reference chain: ``row_norms`` floors both norms at
    ``2^-32`` (the zero-row guard), then ``derive_row_scales`` computes
    ``alpha = QUANT_MAX / fma(delta_r, l2, linf)`` and
    ``beta = (alpha * l2) * delta_over_std`` (no floor on the scaled signal).
    """
    mean = cutlass.Float32(ssq) / kf
    l2 = cute.arch.fmax(
        _l2_grid_round_f32(cutlass.Float32(cute.math.sqrt(mean))),
        cutlass.Float32(_NORM_FLOOR),
    )
    # The committed FP10 norm rounds the maximum product to BF16 before the
    # scale-chain FMA. Round here as well when stats came from another producer.
    linf = cute.arch.fmax(_rndb(cutlass.Float32(amax)), cutlass.Float32(_NORM_FLOOR))
    nb = _rndb(cutlass.Float32(delta_r) * l2 + linf)
    alpha = _rndb(cutlass.Float32(MAX_E4M3) / nb)
    beta = _rndb(_rndb(alpha * l2) * cutlass.Float32(delta_over_std))
    return alpha, beta, l2


def _select_u32(pred, a, b):
    """``a`` when the u32 ``pred`` is nonzero, else ``b``."""
    return _asm_u32(
        "{\n\t.reg .pred p;\n\tsetp.ne.u32 p, $3, 0;\n\tselp.b32 $0, $1, $2, p;\n\t}",
        "=r,r,r,r",
        cutlass.Uint32(a),
        cutlass.Uint32(b),
        cutlass.Uint32(pred),
    )


def _line_scale(ssq):
    """``rndb(_LINE_NORM_NUM / rndb(isqrt(ssq * _LINE_SQRT_SQ)))`` for a line's
    integer square sum.

    ``ssq * _LINE_SQRT_SQ`` has at most 20 significant bits, so it is exact in
    fp32, and the approximate root is within one of the integer root: one
    upward and one downward step, each tested with an exact fma (the residual
    is a small integer), give the isqrt. The quotient's numerator is a power
    of two and its divisor has 8 significant bits, so the exact quotient is
    far from every bf16 rounding midpoint and the approximate reciprocal
    rounds the same. Exactness is checked over every ``ssq`` up to
    ``R * 128**2``.
    """
    v = cutlass.Float32(ssq * _LINE_SQRT_SQ)
    root = _asm_f32(
        "{\n\t.reg .f32 s, up, nv, d;\n\t.reg .pred p;\n\t"
        "sqrt.approx.ftz.f32 s, $1;\n\t"
        "cvt.rmi.f32.f32 s, s;\n\t"
        "neg.f32 nv, $1;\n\t"
        "add.f32 up, s, 0f3F800000;\n\t"
        "fma.rn.f32 d, up, up, nv;\n\t"
        "setp.le.f32 p, d, 0f00000000;\n\t"
        "selp.f32 s, up, s, p;\n\t"
        "fma.rn.f32 d, s, s, nv;\n\t"
        "setp.gt.f32 p, d, 0f00000000;\n\t"
        "@p add.f32 s, s, 0fBF800000;\n\t"
        "mov.f32 $0, s;\n\t}",
        "=f,f",
        v,
    )
    reciprocal = cute.arch.rcp_approx(_rndb(root))
    return _rndb(cutlass.Float32(_LINE_NORM_NUM) * reciprocal)


def _splat_bf16x2(s):
    """Broadcast a bf16 in the low half of ``s`` into both bf16x2 lanes.

    A ``mov`` of the half rather than a ``prmt``: ptxas folds it into the
    consuming packed multiply as an ``.H0_H0`` operand select, so the splat
    costs no instruction; a ``prmt`` splat is always issued."""
    return _asm_u32("mov.b32 $0, {$1, $1};", "=r,h", cutlass.Uint16(s))


def _noise_ssq_dp4a(word, acc):
    """``acc + sum(((b & 0x7F) + 1)**2)`` over the four bytes of ``word``:
    every ``(b & 0x7F) + 1`` is at most 0x80, so the byte-wise add carries
    into no neighbour."""
    return _asm_u32(
        "{\n\t.reg .b32 m;\n\t"
        "and.b32 m, $1, 0x7F7F7F7F;\n\t"
        "add.u32 m, m, 0x01010101;\n\t"
        "dp4a.u32.u32 $0, m, m, $2;\n\t}",
        "=r,r,r",
        cutlass.Uint32(word),
        cutlass.Uint32(acc),
    )


def _noise_pair_bf16x2(word, scale2, byte_selector):
    """One byte pair of a noise word as bf16x2 ``bf16((1 - 2*(b >> 7)) *
    ((b & 0x7F) + 1) * s)`` per lane (``byte_selector`` 0x1100: bytes 0-1,
    0x3322: bytes 2-3).

    The prmt copies each lane's byte into both of its halves (``b:b``), so
    ``b``'s bit 7 is already the lane's sign bit (bit 15). One lop3 makes the
    bf16 ``0x43:(b & 0x7F)`` = ``128 + (b & 0x7F)``, subtracting 127 gives the
    magnitude exactly, and a second lop3 xors in the sign. ``scale2`` (the
    line's scale, already bf16) times a magnitude of at most 8 bits is exact
    before its one RTNE, the same rounding as the fp32 product's ``rndb``.
    """
    return _asm_u32(
        "{\n\t.reg .b32 u, mg, v, k;\n\t"
        f"prmt.b32 u, $1, 0, 0x{byte_selector:04X};\n\t"
        "lop3.b32 mg, u, 0x007F007F, 0x43004300, 0xEA;\n\t"
        "mov.b32 k, 0x42FE42FE;\n\t"
        "sub.rn.bf16x2 v, mg, k;\n\t"
        "lop3.b32 v, v, 0x80008000, u, 0x78;\n\t"
        "mul.rn.bf16x2 $0, v, $2;\n\t}",
        "=r,r,r",
        cutlass.Uint32(word),
        cutlass.Uint32(scale2),
    )


def _bf16x2_lo_f32(pair):
    """The low bf16 lane of ``pair`` widened to fp32."""
    return _asm_f32(
        "{\n\t.reg .b32 t;\n\tshl.b32 t, $1, 16;\n\tmov.b32 $0, t;\n\t}",
        "=f,r",
        cutlass.Uint32(pair),
    )


def _bf16x2_hi_f32(pair):
    """The high bf16 lane of ``pair`` widened to fp32."""
    return _asm_f32(
        "{\n\t.reg .b32 t;\n\tand.b32 t, $1, 0xFFFF0000;\n\tmov.b32 $0, t;\n\t}",
        "=f,r",
        cutlass.Uint32(pair),
    )


def _generate_noise_line(key, index_u32, msg_base, output, parts=1, part=0):
    """Generate one normalized BF16-valued noise line from keyed BLAKE3 bytes.

    ``msg_base`` (from ``_noise_base_words``) carries the label and instance
    index; ``index_u32`` is the line's global index (an E row or an F column).

    With ``parts > 1`` the line is shared by ``parts`` consecutive lanes of a
    converged warp (``part`` = the lane's index in its group): each computes
    the compression and writes values ``part * R / parts ..`` (``output`` is
    ``R / parts`` long). The integer square sum is exact, so combining it
    over the group with butterfly shuffles cannot change a bit.
    """
    cv = [key[i] for i in range(8)]
    msg = [cutlass.Uint32(w) for w in msg_base]
    msg[_ROW_W] = msg[_ROW_W] + (index_u32 << _ROW_SH)
    if _ROW_SH:
        msg[_ROW_W + 1] = msg[_ROW_W + 1] + (index_u32 >> (32 - _ROW_SH))
    w = compress_rolled(cv, msg, 64, SINGLE_BLOCK_KEYED_FLAGS)
    values = R // parts
    words = list(w[: values // 4])
    for other in range(1, parts):
        for j in range(values // 4):
            words[j] = _select_u32(
                cutlass.Uint32(part) ^ other, words[j], w[other * values // 4 + j]
            )
    ssq = cutlass.Uint32(0)
    for word in words:
        ssq = _noise_ssq_dp4a(word, ssq)
    ssq = cutlass.Int32(ssq)
    lane_offset = 1
    while lane_offset < parts:
        ssq = ssq + cute.arch.shuffle_sync_bfly(ssq, offset=lane_offset)
        lane_offset *= 2
    scale = _line_scale(ssq)
    scale2 = _splat_bf16x2(cutlass.Uint32(scale.to(cutlass.BFloat16).bitcast(cutlass.Uint16)))
    for j, word in enumerate(words):
        for half, selector in enumerate((0x1100, 0x3322)):
            pair = _noise_pair_bf16x2(word, scale2, selector)
            output[4 * j + 2 * half] = _bf16x2_lo_f32(pair)
            output[4 * j + 2 * half + 1] = _bf16x2_hi_f32(pair)
