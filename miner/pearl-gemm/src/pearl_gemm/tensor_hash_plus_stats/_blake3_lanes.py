"""BLAKE3 compression distributed across aligned lane teams.

All lanes of each invoking warp must participate in the shuffles: the calls
use the full default participant mask. Quad/duo clamps partition source-lane
addressing only.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Uint32

from .._utils._ptx import asm_u32
from ._blake3 import IV0, IV1, IV2, IV3, MSG_BLOCK_SIZE_U32, _blake3_permute, _rotr32

QUAD_LANES = 4
QUAD_CLAMP = 32 - QUAD_LANES << 8 | 31
DUO_LANES = 2
DUO_CLAMP = 32 - DUO_LANES << 8 | 31
_PRMT_ROTR_CTL = {16: 4146, 8: 801}


def _prmt_rotr32(x, n):
    """An independent byte rotation keeps rotate-plus-add eligible for LEA.HI."""
    return asm_u32(f"prmt.b32 $0, $1, $1, {_PRMT_ROTR_CTL[n]:#06x};", "=r,r", Uint32(x))


def _reg_rotr32(x, amount):
    """A register shift amount prevents folding with the immediate rotation."""
    return asm_u32("shf.r.wrap.b32 $0, $1, $1, $2;", "=r,r,r", Uint32(x), Uint32(amount))


def _opaque_amount(n: int):
    """min(blockDim.z, 1) is one for every legal launch, opaque to ptxas."""
    return asm_u32(
        f"{{\n\t.reg .b32 t;\n\tmov.u32 t, %ntid.z;\n\tmin.u32 t, t, 1;\n\tadd.u32 $0, t, {n - 1};\n\t}}",
        "=r",
    )


def _quad_lane_mask(lane, lane_bits: int):
    return Uint32(0) - (Uint32(lane_bits) >> Uint32(lane) & Uint32(1))


def _quad_pick(v0, v1, v2, v3, sel):
    """The XOR mux has three inputs and lowers to one LOP3 per select."""
    k1, k3, k7 = sel
    t = v1 ^ (v0 ^ v1) & k1
    t = v2 ^ (t ^ v2) & k3
    return v3 ^ (t ^ v3) & k7


def _duo_pick(v0, v1, k0):
    return v1 ^ (v0 ^ v1) & k0


def _g(a, b, c, d, cx, cy, rot12):
    """BLAKE3's G on one column or diagonal. Returns the raw ``d XOR a`` so
    its byte rotation can follow the lane shuffle."""
    a = a + (b + cx)
    ax = a + cy
    t = d ^ a
    c = c + _rotr32(t, 16)
    d = _prmt_rotr32(t, 16)
    u = b ^ c
    a = ax + _rotr32(u, 12)
    b = _reg_rotr32(u, rot12)
    t = d ^ a
    c = c + _rotr32(t, 8)
    b = _rotr32(b ^ c, 7)
    return (a, b, c, t)


def _quad_round(a, b, c, d, cx, cy, dx, dy, up1, up2, up3, rot12):
    """One round on a quad team: the column G, a rotation of the team's lanes
    onto the diagonals, the diagonal G, and the rotation back."""
    a, b, c, t = _g(a, b, c, d, cx, cy, rot12)
    a = cute.arch.shuffle_sync(a, up3, mask_and_clamp=QUAD_CLAMP)
    c = cute.arch.shuffle_sync(c, up1, mask_and_clamp=QUAD_CLAMP)
    d = _prmt_rotr32(cute.arch.shuffle_sync(t, up2, mask_and_clamp=QUAD_CLAMP), 8)
    a, b, c, t = _g(a, b, c, d, dx, dy, rot12)
    a = cute.arch.shuffle_sync(a, up1, mask_and_clamp=QUAD_CLAMP)
    c = cute.arch.shuffle_sync(c, up3, mask_and_clamp=QUAD_CLAMP)
    d = _prmt_rotr32(cute.arch.shuffle_sync(t, up2, mask_and_clamp=QUAD_CLAMP), 8)
    return a, b, c, d


def _quad_words(w, sel):
    """This lane's column (``cx``, ``cy``) and diagonal (``dx``, ``dy``)
    message words of the round's permuted block ``w``."""
    return (
        _quad_pick(w[0], w[2], w[4], w[6], sel),
        _quad_pick(w[1], w[3], w[5], w[7], sel),
        _quad_pick(w[14], w[8], w[10], w[12], sel),
        _quad_pick(w[15], w[9], w[11], w[13], sel),
    )


def quad_lane_select(lane):
    """``_quad_pick``'s three select masks for ``lane`` of a quad."""
    return (_quad_lane_mask(lane, 1), _quad_lane_mask(lane, 3), _quad_lane_mask(lane, 7))


def _quad_state(cv, counter, block_len, flags, lane):
    """A quad lane's state row ``a, b, c, d`` (from two distributed or eight
    replicated CV words), its message-word selects, its shuffle sources and
    the opaque rotate amount."""
    sel = quad_lane_select(lane)
    if len(cv) == 2:
        a, b = cv
    else:
        a = _quad_pick(cv[0], cv[1], cv[2], cv[3], sel)
        b = _quad_pick(cv[4], cv[5], cv[6], cv[7], sel)
    c = _quad_pick(Uint32(IV0), Uint32(IV1), Uint32(IV2), Uint32(IV3), sel)
    d = _quad_pick(Uint32(counter), Uint32(0), Uint32(block_len), Uint32(flags), sel)
    return a, b, c, d, sel, lane + 1, lane + 2, lane + 3, _opaque_amount(12)


@cute.jit
def compress_quad_rolled(cv, m, counter, block_len, flags, lane):
    """One compression per four converged lanes; returns words lane and lane+4."""
    a, b, c, d, sel, up1, up2, up3, rot12 = _quad_state(cv, counter, block_len, flags, lane)
    # Scalars, not a list: the rolled loop carries each word in a register.
    m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15 = (
        m[i] for i in range(MSG_BLOCK_SIZE_U32)
    )
    for _round in cutlass.range(7, unroll=1):
        w = [m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15]
        cx, cy, dx, dy = _quad_words(w, sel)
        a, b, c, d = _quad_round(a, b, c, d, cx, cy, dx, dy, up1, up2, up3, rot12)
        m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15 = _blake3_permute(w)
    return [a ^ c, b ^ d]


@cute.jit
def compress_quad_unrolled(cv, m, counter, block_len, flags, lane):
    """Unrolled rounds with either two distributed or eight replicated CV words."""
    a, b, c, d, sel, up1, up2, up3, rot12 = _quad_state(cv, counter, block_len, flags, lane)
    w = [m[i] for i in range(MSG_BLOCK_SIZE_U32)]
    for r in range(7):
        cx, cy, dx, dy = _quad_words(w, sel)
        a, b, c, d = _quad_round(a, b, c, d, cx, cy, dx, dy, up1, up2, up3, rot12)
        if r < 6:
            w = _blake3_permute(w)
    return [a ^ c, b ^ d]


@cute.jit
def compress_duo_unrolled(cv, m, counter, block_len, flags, lane):
    """One compression per two converged lanes, with four CV words per lane."""
    k0 = _quad_lane_mask(lane, 1)
    a0, a1, b0, b1 = cv
    c0 = _duo_pick(Uint32(IV0), Uint32(IV2), k0)
    c1 = _duo_pick(Uint32(IV1), Uint32(IV3), k0)
    d0 = _duo_pick(Uint32(counter), Uint32(block_len), k0)
    d1 = _duo_pick(Uint32(0), Uint32(flags), k0)
    up1 = lane + 1
    rot12 = _opaque_amount(12)
    w = [m[i] for i in range(MSG_BLOCK_SIZE_U32)]
    for r in range(7):
        cx0 = _duo_pick(w[0], w[4], k0)
        cy0 = _duo_pick(w[1], w[5], k0)
        cx1 = _duo_pick(w[2], w[6], k0)
        cy1 = _duo_pick(w[3], w[7], k0)
        dx0 = _duo_pick(w[14], w[10], k0)
        dy0 = _duo_pick(w[15], w[11], k0)
        dx1 = _duo_pick(w[8], w[12], k0)
        dy1 = _duo_pick(w[9], w[13], k0)
        a0, b0, c0, t0 = _g(a0, b0, c0, d0, cx0, cy0, rot12)
        a1, b1, c1, t1 = _g(a1, b1, c1, d1, cx1, cy1, rot12)
        a_lo = cute.arch.shuffle_sync(a1, up1, mask_and_clamp=DUO_CLAMP)
        a1 = a0
        a0 = a_lo
        c_hi = cute.arch.shuffle_sync(c0, up1, mask_and_clamp=DUO_CLAMP)
        c0 = c1
        c1 = c_hi
        d0 = _prmt_rotr32(cute.arch.shuffle_sync(t0, up1, mask_and_clamp=DUO_CLAMP), 8)
        d1 = _prmt_rotr32(cute.arch.shuffle_sync(t1, up1, mask_and_clamp=DUO_CLAMP), 8)
        a0, b0, c0, t0 = _g(a0, b0, c0, d0, dx0, dy0, rot12)
        a1, b1, c1, t1 = _g(a1, b1, c1, d1, dx1, dy1, rot12)
        a_hi = cute.arch.shuffle_sync(a0, up1, mask_and_clamp=DUO_CLAMP)
        a0 = a1
        a1 = a_hi
        c_lo = cute.arch.shuffle_sync(c1, up1, mask_and_clamp=DUO_CLAMP)
        c1 = c0
        c0 = c_lo
        d0 = _prmt_rotr32(cute.arch.shuffle_sync(t0, up1, mask_and_clamp=DUO_CLAMP), 8)
        d1 = _prmt_rotr32(cute.arch.shuffle_sync(t1, up1, mask_and_clamp=DUO_CLAMP), 8)
        if r < 6:
            w = _blake3_permute(w)
    return [a0 ^ c0, a1 ^ c1, b0 ^ d0, b1 ^ d1]
