"""The mined down projection's real-row operands: ``silu_and_mul``, per-token
FP8 quant, ``alpha`` and the B2' peel ``[0 | A' F2^T]``, one routed row per
8-warp group of a persistent one-CTA-per-SM grid. Bit-exact against the
reference in ``tests/test_down_rows.py`` at ``I = 2048`` (``down_rows_supports``).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cutlass_dsl import dsl_user_op

from .._utils._ptx import (
    MIN_SCALE,
    RCP_SPLIT,
    asm_n,
    ld_global_u32,
    per_token_scale,
    quant4,
    st_global_u32,
    st_shared_u32,
    warp_amax_bits,
)
from .._utils._stats_ops import _asm_f32, _asm_u32, abs_max_bf16x2

PEEL_RANK = 32  # F2 rows
WARPS_PER_ROW = 8
F2_ROWS_PER_WARP = PEEL_RANK // WARPS_PER_ROW
QUANT_COLS = 8  # columns per lane in the quant
# The peel's fixed fp32 summation tree at I = 2048: 4 column blocks of 32
# slots, each slot an in-order chain over 16 contiguous columns, then a
# butterfly over the slots of each block and one over the blocks.
SLOT_COLS = 16
BLOCKS = 4
BLOCK_COLS = 32 * SLOT_COLS
INTER = BLOCKS * BLOCK_COLS
# Rows in flight per CTA: three 8-warp groups (768 threads) fill the register
# file, so one CTA lands per SM.
WARPGROUPS = 3
_F2_COPY_LANES = 8
# ``early``: a routed row ``r`` is a gate/up launch row, its group ``r // GROUP_ROWS``.
GROUP_ROWS = 256
GROUP_SHIFT = GROUP_ROWS.bit_length() - 1  # rows are >= 0: r >> GROUP_SHIFT


@dsl_user_op
def _ld2_v4(a: Int64, b: Int64, cop: str, loc=None):
    return asm_n(
        f"ld.global{cop}.v4.b32 {{$0, $1, $2, $3}}, [$8];\n\tld.global{cop}.v4.b32 {{$4, $5, $6, $7}}, [$9];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l,l",
        8,
        Uint32,
        a,
        b,
        side_effects=True,
        loc=loc,
    )


@dsl_user_op
def _ld_cg_u32(addr: Int64, loc=None) -> Uint32:
    return asm_n("ld.global.cg.b32 $0, [$1];", "=r,l", 1, Uint32, addr, side_effects=True, loc=loc)[
        0
    ]


@dsl_user_op
def _ld_acquire_s32(addr: Int64, loc=None) -> Int32:
    return asm_n(
        "ld.acquire.gpu.global.s32 $0, [$1];", "=r,l", 1, Int32, addr, side_effects=True, loc=loc
    )[0]


@dsl_user_op
def _ld_relaxed_s32(addr: Int64, loc=None) -> Int32:
    return asm_n(
        "ld.relaxed.gpu.global.s32 $0, [$1];", "=r,l", 1, Int32, addr, side_effects=True, loc=loc
    )[0]


@dsl_user_op
def _atom_add_acq_rel_u32(addr: Int64, loc=None) -> Uint32:
    return asm_n(
        "atom.acq_rel.gpu.global.add.u32 $0, [$1], 1;",
        "=r,l",
        1,
        Uint32,
        addr,
        side_effects=True,
        loc=loc,
    )[0]


@dsl_user_op
def _nanosleep_128(loc=None):
    asm_n("nanosleep.u32 128;", "", 0, None, loc=loc)


# Constant GROUP_ROWS-row expert blocks, real rows first: $2 = this lane's
# prefix[lane + 1] (lanes past the experts hold the count, which no slot
# reaches), $3 = slot s. Expert e = #{lanes: prefix[lane + 1] <= s}; out
# $0 = its launch row GROUP_ROWS e + s - prefix[e], $1 = its routed rows.
_PREFIX_ROW = (
    "{\n\t.reg .pred p;\n\t.reg .b32 b, e, lo, top;\n\t"
    "setp.le.s32 p, $2, $3;\n\tvote.sync.ballot.b32 b, p, 0xffffffff;\n\tpopc.b32 e, b;\n\t"
    "shfl.sync.idx.b32 top, $2, e, 0x1f, 0xffffffff;\n\t"
    "max.s32 lo, e, 1;\n\tsub.s32 lo, lo, 1;\n\tshfl.sync.idx.b32 lo, $2, lo, 0x1f, 0xffffffff;\n\t"
    "setp.eq.s32 p, e, 0;\n\tselp.b32 lo, 0, lo, p;\n\tsub.s32 $1, top, lo;\n\t"
    f"mad.lo.s32 e, e, {GROUP_ROWS}, $3;\n\tsub.s32 $0, e, lo;\n\t}}"
)


@dsl_user_op
def _st_global_v2(addr: Int64, a, b, loc=None):
    asm_n("st.global.v2.b32 [$0], {$1, $2};", "l,r,r", 0, None, addr, a, b, loc=loc)


@dsl_user_op
def _st_global_f32(addr: Int64, v: Float32, loc=None):
    asm_n("st.global.f32 [$0], $1;", "l,f", 0, None, addr, v, loc=loc)


@dsl_user_op
def _ld_global_f32(addr: Int64, loc=None) -> Float32:
    return asm_n("ld.global.f32 $0, [$1];", "=f,l", 1, Float32, addr, side_effects=True, loc=loc)[0]


@dsl_user_op
def _ld_shared_v4(addr: Int32, loc=None):
    return asm_n(
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        4,
        Uint32,
        addr,
        side_effects=True,
        loc=loc,
    )


@dsl_user_op
def _st_shared_v2(addr: Int32, a, b, loc=None):
    asm_n("st.shared.v2.b32 [$0], {$1, $2};", "r,r,r", 0, None, addr, a, b, loc=loc)


# --- arithmetic (bit-exact against the test reference) ------------------------

# One bf16x2 gate word and one bf16x2 up word -> bf16x2 h = bf16(silu(g)) * up.
# Per lane: g = f32(gate); n = -g; libdevice's __nv_expf(n) (ftz), its final
# 2^j scale fused with the + 1; silu = div.full(g, 1 + e^n). n = -g instead of
# 0 - g differs only at g = +-0, where e^n = 1 either way. div.full is spelled
# out without its tiny-divisor branch: the divisor 1 + e^n is >= 1 (or NaN).
_EXP_P1 = (
    "neg.f32 n{e}, g{e};\n\t"
    "fma.rn.ftz.f32 t{e}, n{e}, 0f3BBB989D, 0f3F000000;\n\t"
    "cvt.ftz.sat.f32.f32 t{e}, t{e};\n\t"
    "fma.rm.ftz.f32 j{e}, t{e}, 0f437C0000, 0f4B400001;\n\t"
    "add.f32 t{e}, j{e}, 0fCB40007F;\n\t"
    "neg.f32 t{e}, t{e};\n\t"
    "fma.rn.ftz.f32 t{e}, n{e}, 0f3FB8AA3B, t{e};\n\t"
    "fma.rn.ftz.f32 t{e}, n{e}, 0f32A57060, t{e};\n\t"
    "shl.b32 j{e}, j{e}, 23;\n\t"
    "ex2.approx.ftz.f32 t{e}, t{e};\n\t"
    "fma.rn.f32 t{e}, t{e}, j{e}, 0f3F800000;\n\t"
    "setp.gt.f32 p{e}, t{e}, 0f7E800000;\n\t"
    "@p{e} mul.f32 t{e}, t{e}, 0f3E800000;\n\t"
    "@p{e} mul.f32 g{e}, g{e}, 0f3E800000;\n\t"
    "rcp.approx.ftz.f32 t{e}, t{e};\n\t"
    "mul.f32 t{e}, g{e}, t{e};\n\t"
)
_SILU_MUL = (
    "{\n\t"
    ".reg .b32 g0, g1, n0, n1, t0, t1, j0, j1, s;\n\t"
    ".reg .pred p0, p1;\n\t"
    "shl.b32 g0, $1, 16;\n\t"
    "and.b32 g1, $1, 0xFFFF0000;\n\t"
    + _EXP_P1.format(e=0)
    + _EXP_P1.format(e=1)
    + "cvt.rn.bf16x2.f32 s, t1, t0;\n\t"
    "mul.rn.bf16x2 $0, $2, s;\n\t"
    "}"
)

# RCP_SPLIT from the row's reciprocal $3 = div.rn(1, $2), computed once (_RCP).
_RCP_SPLIT_OF = RCP_SPLIT.replace("div.rn.f32 r, 0f3F800000, $2;", "mov.f32 r, $3;")
# scale = max(div.rn($1, 448), $2) for a finite amax $1, without div.rn's range check
# and slow path: q = amax c, c = rn(1/448), then one residual step. Equal to div.rn
# for every finite bf16 amax.
_SCALE = (
    "{\n\t.reg .f32 q, d;\n\tmul.rn.f32 q, $1, 0f3B124925;\n\tfma.rn.f32 d, q, 0fC3E00000, $1;\n\t"
    "fma.rn.f32 q, d, 0f3B124925, q;\n\tmax.f32 $0, q, $2;\n\t}"
)
# div.rn(1, $1) for a normal $1 (every scale of a finite amax), without the range
# check and slow path: div.rn's own Newton steps from MUFU.RCP. Equal to div.rn
# for every such scale.
_RCP = (
    "{\n\t.reg .f32 r, e, n;\n\trcp.approx.ftz.f32 r, $1;\n\tneg.f32 n, $1;\n\t"
    "fma.rn.f32 e, n, r, 0f3F800000;\n\tfma.rn.f32 r, r, e, r;\n\t"
    "fma.rn.f32 e, n, r, 0f3F800000;\n\tfma.rn.f32 $0, e, r, r;\n\t}"
)

# 4 e4m3 codes -> 2 f16x2 words (exact).
_E4M3X4_F16 = (
    "{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, $2;\n\t"
    "cvt.rn.f16x2.e4m3x2 $0, lo;\n\tcvt.rn.f16x2.e4m3x2 $1, hi;\n\t}"
)


def _fhfma16():
    """One slot's sequential chain ``acc = sum_e q_e f_e`` over 16 columns: q as
    8 f16x2 words ($1-$8), f as 16 e4m3 bytes ($9-$12). The first term is the
    exact product (``c = -0`` keeps a zero product's sign, as a multiply would)."""
    body = ["{", ".reg .b16 q<16>, f<16>, e<8>;", ".reg .b32 w<8>;"]
    body += [f"mov.b32 {{e{2 * i}, e{2 * i + 1}}}, ${9 + i};" for i in range(4)]
    body += [f"cvt.rn.f16x2.e4m3x2 w{i}, e{i};" for i in range(8)]
    body += [f"mov.b32 {{f{2 * i}, f{2 * i + 1}}}, w{i};" for i in range(8)]
    body += [f"mov.b32 {{q{2 * i}, q{2 * i + 1}}}, ${1 + i};" for i in range(8)]
    body.append("fma.rn.f32.f16 $0, q0, f0, 0f80000000;")
    body += [f"fma.rn.f32.f16 $0, q{e}, f{e}, $0;" for e in range(1, 16)]
    body.append("}")
    return "\n\t".join(body)


_FHFMA16 = _fhfma16()
_FHFMA16_CONS = ",".join(["=f"] + ["r"] * 12)


def _add(a: Float32, b: Float32) -> Float32:
    return _asm_f32("add.rn.f32 $0, $1, $2;", "=f,f,f", Float32(a), Float32(b))


def _sel(pred: Int32, a: Float32, b: Float32) -> Float32:
    """``a`` where ``pred != 0``, else ``b``."""
    return _asm_f32(
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $1, 0;\n\tselp.f32 $0, $2, $3, p;\n\t}",
        "=f,r,f,f",
        Int32(pred),
        Float32(a),
        Float32(b),
    )


def _bfly(v: Float32, mask: int) -> Float32:
    return cute.arch.shuffle_sync_bfly(v, offset=mask)


@cute.kernel
def _down_rows_kernel(  # noqa: C901 (one persistent kernel: stage, quant, peel, flags)
    x_addr: Int64,
    x_stride: Int64,  # elements
    index_addr: Int64,
    end_addr: Int64,
    f2_addr: Int64,
    a_prime_addr: Int64,
    a_peel_addr: Int64,
    alpha_addr: Int64,
    slots: Int32,
    inter: cutlass.Constexpr[int],
    interleave: cutlass.Constexpr[int],
    pdl: cutlass.Constexpr[bool],
    peel: cutlass.Constexpr[bool],
    tables_addr: Int64,  # ``early``: the routed-tables word, polled to num_groups
    num_groups: Int32,
    stored_addr: Int64,  # ``early``: w13 stored-tile counts per group
    store_rows_addr: Int64,
    done_addr: Int64,
    w13_n_tiles: Int32,
    num_experts: Int32,
    w13_arows_addr: Int64,
    positions_addr: Int64,
    weights_addr: Int64,
    weights_stride: Int64,
    row_scale_addr: Int64,
    early: cutlass.Constexpr[bool],
    blocked: cutlass.Constexpr[bool],
    fold_weight: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grid, _, _ = cute.arch.grid_dim()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    wg = warp // WARPS_PER_ROW
    wq = warp % WARPS_PER_ROW
    f2_bytes = PEEL_RANK * inter

    smem = cutlass.utils.SmemAllocator()
    f2_base, q_base, mbar = None, None, None
    if cutlass.const_expr(peel):
        s_f2 = smem.allocate_array(cutlass.Uint8, f2_bytes, byte_alignment=128)
        s_q = smem.allocate_array(cutlass.Uint8, WARPGROUPS * inter, byte_alignment=128)
        f2_base = Int32(s_f2.toint())
        q_base = Int32(s_q.toint()) + wg * inter
    # Without the peel one barrier per row: the amax exchange alternates two slots.
    s_amax = smem.allocate_array(Float32, 2 * WARPGROUPS * WARPS_PER_ROW, byte_alignment=16)
    if cutlass.const_expr(peel):
        mbar = smem.allocate_array(cutlass.Int64, 1, byte_alignment=8)
    amax_base = Int32(s_amax.toint()) + wg * (2 * WARPS_PER_ROW * 4)
    # Lane L's slot columns in block w: BLOCK_COLS w + 16 L + (0..15).
    lane_col = lane * SLOT_COLS

    leader = Int32((wq == 0) & (lane == 0))

    if cutlass.const_expr(peel):
        if tidx == 0:
            cute.arch.mbarrier_init(mbar, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if warp == 0:
            if lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(mbar, f2_bytes)
            cute.arch.sync_warp()
            if lane < _F2_COPY_LANES:
                chunk = f2_bytes // _F2_COPY_LANES
                asm_n(
                    "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
                    "r,l,r,r",
                    0,
                    None,
                    f2_base + lane * chunk,
                    f2_addr + Int64(lane * chunk),
                    Int32(chunk),
                    Int32(mbar.toint()),
                )
    if cutlass.const_expr(early):
        # Skip the grid-wide wait on w13: wait only until w13's routing warps
        # publish the routed tables, then release the dependent down GEMM.
        # The polls spin on relaxed loads and acquire once the word is reached,
        # since an acquire load invalidates the SM's L1.
        if tidx == 0:
            seen = _ld_acquire_s32(tables_addr)
            if seen < num_groups:
                while seen < num_groups:
                    _nanosleep_128()
                    seen = _ld_relaxed_s32(tables_addr)
                seen = _ld_acquire_s32(tables_addr)
        cute.arch.sync_threads()
        if cutlass.const_expr(pdl):
            cute.arch.griddepcontrol_launch_dependents()
    elif cutlass.const_expr(pdl):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
    # The slot's row index is loaded beside the routed count (clamped into
    # the table; slots past the count are never used).
    # Slots fill a CTA's warpgroups first, so CTAs past the routed rows exit at
    # once and hand their SMs to the dependent GEMM.
    s0 = bidx * WARPGROUPS + wg
    step = grid * WARPGROUPS
    r_next = Int32(0)
    pfx = Int32(0)
    if cutlass.const_expr(blocked):
        # ``blocked``: end_addr is the routed rows' prefix and the rows follow
        # from it (_PREFIX_ROW), so one coalesced load gives the count and
        # every row, with no row table and no load dependent on the count.
        pfx_addr = end_addr + Int64(cutlass.min(lane, num_experts - 1) + 1) * 4
        if cutlass.const_expr(early):
            pfx = Int32(_ld_cg_u32(pfx_addr))
        else:
            pfx = Int32(ld_global_u32(pfx_addr))
        end = cutlass.min(
            Int32(
                _asm_u32(
                    "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                    "=r,r,r",
                    pfx,
                    num_experts - 1,
                )
            ),
            slots,
        )
    elif cutlass.const_expr(early):
        r_next = Int32(_ld_cg_u32(index_addr + Int64(cutlass.min(s0, slots - 1)) * 4))
        end = cutlass.min(Int32(_ld_cg_u32(end_addr)), slots)
    else:
        r_next = Int32(ld_global_u32(index_addr + Int64(cutlass.min(s0, slots - 1)) * 4))
        end = cutlass.min(Int32(ld_global_u32(end_addr)), slots)

    # The A' codes and alpha as CuTe views of their global rows: the stores below
    # address them through the tensors instead of byte offsets off a raw base.
    gAp = cute.make_tensor(
        cute.make_ptr(cutlass.Uint8, a_prime_addr, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((Int32(0x7FFFFFFF), inter), stride=(inter, 1)),
    )
    gAlpha = cute.make_tensor(
        cute.make_ptr(cutlass.Uint16, alpha_addr, cute.AddressSpace.gmem, assumed_align=2),
        cute.make_layout(Int32(0x7FFFFFFF)),
    )
    f2_ready = Int32(0)
    parity = Int32(0)
    for s in cutlass.range(s0, end, step, unroll=1):
        rows_e = Int32(0)
        if cutlass.const_expr(blocked):
            rr = asm_n(_PREFIX_ROW, "=r,=r,r,r", 2, Uint32, pfx, Int32(s))
            r = Int64(rr[0])
            rows_e = Int32(rr[1])
        else:
            r = Int64(r_next)
        amax_slot = amax_base + parity * (WARPS_PER_ROW * 4)
        if cutlass.const_expr(not peel):
            parity = parity ^ 1
        if cutlass.const_expr(early):
            if cutlass.const_expr(not blocked):
                r_next = Int32(_ld_cg_u32(index_addr + Int64(cutlass.min(s + step, slots - 1)) * 4))
            g = Int32(r) >> GROUP_SHIFT
            if leader != 0:
                rows_g = rows_e
                if cutlass.const_expr(not blocked):
                    rows_g = Int32(_ld_cg_u32(store_rows_addr + Int64(g) * 4))
                need = w13_n_tiles * ((rows_g + Int32(127)) >> 7)
                if need > Int32(0):
                    seen = _ld_acquire_s32(stored_addr + Int64(g) * 4)
                    if seen < need:
                        while seen < need:
                            _nanosleep_128()
                            seen = _ld_relaxed_s32(stored_addr + Int64(g) * 4)
                        seen = _ld_acquire_s32(stored_addr + Int64(g) * 4)
            cute.arch.barrier(barrier_id=1 + wg, number_of_threads=WARPS_PER_ROW * 32)
        elif cutlass.const_expr(not blocked):
            r_next = Int32(ld_global_u32(index_addr + Int64(cutlass.min(s + step, slots - 1)) * 4))
        row = x_addr + r * x_stride * 2

        # SwiGLU of this warp's half block: 8 columns per lane.
        c0 = wq * (BLOCK_COLS // 2) + lane * QUANT_COLS
        if cutlass.const_expr(interleave):
            gate_col = c0 // interleave * (2 * interleave) + c0 % interleave
            up_col = gate_col + interleave
        else:
            gate_col = c0
            up_col = c0 + inter
        # Both loads in one asm block, so the up load issues without waiting
        # for the gate words.
        gu = _ld2_v4(row + Int64(gate_col) * 2, row + Int64(up_col) * 2, ".cg" if early else "")
        gw, uw = gu[:4], gu[4:]
        # Overlap only lane 0's token lookup with SwiGLU + amax; never stall
        # warp 0 on shuffles or dependent loads before the amax barrier.
        fw_tok = Int32(0)
        if cutlass.const_expr(fold_weight):  # noqa: SIM102 (trace-time guard)
            if (wq == 0) & (lane == 0):
                if cutlass.const_expr(early):
                    fw_tok = Int32(_ld_cg_u32(w13_arows_addr + r * 4))
                else:
                    fw_tok = Int32(ld_global_u32(w13_arows_addr + r * 4))
        h = [_asm_u32(_SILU_MUL, "=r,r,r", gw[w], uw[w]) for w in range(4)]
        m = Uint32(0)
        for w in cutlass.range_constexpr(4):
            m = abs_max_bf16x2(m, h[w])
        amax_bits = warp_amax_bits(m)
        if lane == 0:
            st_shared_u32(amax_slot + wq * 4, amax_bits)
        cute.arch.barrier(barrier_id=1 + wg, number_of_threads=WARPS_PER_ROW * 32)
        # Issue positions/weights loads right after the amax barrier so they
        # overlap scale + FP8 quant instead of delaying warps 1..7 at the barrier.
        fw_pos = Int32(-1)
        fw_wt = Float32(0.0)
        if cutlass.const_expr(fold_weight):  # noqa: SIM102 (trace-time guard)
            if wq == 0:
                fw_tok = cute.arch.shuffle_sync(fw_tok, 0)
                if lane < 8:
                    pos_addr = positions_addr + (Int64(fw_tok) * 8 + Int64(lane)) * 4
                    if cutlass.const_expr(early):
                        fw_pos = Int32(_ld_cg_u32(pos_addr))
                    else:
                        fw_pos = Int32(ld_global_u32(pos_addr))
                    fw_wt = _ld_global_f32(
                        weights_addr + (Int64(fw_tok) * weights_stride + Int64(lane)) * 4
                    )
        a4 = _ld_shared_v4(amax_slot)
        b4 = _ld_shared_v4(amax_slot + 16)
        amax = _asm_f32(
            "{\n\t.reg .b32 x, y;\n\tmax.u32 x, $1, $2;\n\tmax.u32 y, $3, $4;\n\tmax.u32 x, x, y;\n\t"
            "max.u32 y, $5, $6;\n\tmax.u32 x, x, y;\n\tmax.u32 y, $7, $8;\n\tmax.u32 $0, x, y;\n\t}",
            "=f,r,r,r,r,r,r,r,r",
            *a4,
            *b4,
        )
        # Codes: the A' row in global, and the row's code buffer for the peel.
        # One reciprocal per row instead of a div.rn per code.
        scale = _asm_f32(_SCALE, "=f,f,f", amax, Float32(MIN_SCALE))
        rcp = _asm_f32(_RCP, "=f,f", scale)
        r_hi, r_lo = asm_n(_RCP_SPLIT_OF, "=f,=f,f,f", 2, Float32, scale, rcp)
        lo = quant4(h[0], h[1], r_hi, r_lo)
        hi = quant4(h[2], h[3], r_hi, r_lo)
        if _asm_u32("mov.b32 $0, $1;", "=r,f", amax) >= Uint32(0x7F800000):
            # _SCALE and _RCP hold for finite amax only.
            scale = per_token_scale(amax)
            r_hi, r_lo = asm_n(RCP_SPLIT, "=f,=f,f", 2, Float32, scale)
            lo = quant4(h[0], h[1], r_hi, r_lo)
            hi = quant4(h[2], h[3], r_hi, r_lo)
        rCodes = cute.make_rmem_tensor((2,), Uint32)
        rCodes[0] = lo
        rCodes[1] = hi
        cute.autovec_copy(
            cute.recast_tensor(rCodes, cutlass.Uint8),
            cute.local_tile(gAp[Int32(r), None], (QUANT_COLS,), (c0 // QUANT_COLS,)),
        )
        if cutlass.const_expr(peel):
            _st_shared_v2(q_base + c0, lo, hi)
        if wq == 0:
            if cutlass.const_expr(fold_weight):
                hit_mask = Uint32(cute.arch.vote_ballot_sync(fw_pos == Int32(r)))
                hit_lane = _asm_u32("bfind.u32 $0, $1;", "=r,r", hit_mask)
                w_r = cute.arch.shuffle_sync(fw_wt, Int32(hit_lane & Uint32(7)))
                if lane == 0:
                    _st_global_f32(
                        row_scale_addr + r * 4,
                        _asm_f32("mul.rn.f32 $0, $1, $2;", "=f,f,f", scale, w_r),
                    )
            elif lane == 0:
                alpha = _asm_u32(
                    "{\n\t.reg .f32 t;\n\t.reg .b16 b;\n\tdiv.full.f32 t, 0f3F800000, $1;\n\t"
                    "cvt.rn.bf16.f32 b, t;\n\tcvt.u32.u16 $0, b;\n\t}",
                    "=r,f",
                    scale,
                )
                gAlpha[Int32(r)] = alpha.to(cutlass.Uint16)
        if cutlass.const_expr(peel):
            cute.arch.barrier(barrier_id=1 + wg, number_of_threads=WARPS_PER_ROW * 32)

            # The peel: this warp's 4 F2 rows over all columns, one sequential
            # 16-term chain per (F2 row, block): the lane's slot.
            qh = []
            for b in cutlass.range_constexpr(BLOCKS):
                cw = _ld_shared_v4(q_base + b * BLOCK_COLS + lane_col)
                qb = []
                for w in cutlass.range_constexpr(4):
                    qb.extend(asm_n(_E4M3X4_F16, "=r,=r,r", 2, Uint32, cw[w]))
                qh.append(qb)
            if f2_ready == 0:
                cute.arch.mbarrier_wait(mbar, 0)
                f2_ready = Int32(1)
            acc = []
            for rr in cutlass.range_constexpr(F2_ROWS_PER_WARP):
                f2_row = f2_base + (wq * F2_ROWS_PER_WARP + rr) * inter + lane_col
                acc_r = []
                for b in cutlass.range_constexpr(BLOCKS):
                    fw = _ld_shared_v4(f2_row + b * BLOCK_COLS)
                    acc_r.append(_asm_f32(_FHFMA16, _FHFMA16_CONS, *qh[b], *fw))
                acc.append(acc_r)

            # The tree: lane bits 4..0 (the slot butterfly), then block bits
            # 1, 0, as a reduce-scatter over the 4 rows
            # (lane bits 4, 3: a lane keeps row 2 d4 + d3), then the 4 blocks
            # (lane bits 2, 1: block 2 d2 + d1).
            d4 = (lane >> 4) & 1
            v2 = [
                [
                    _add(
                        _sel(d4, acc[2 + j][b], acc[j][b]),
                        _bfly(_sel(d4, acc[j][b], acc[2 + j][b]), 16),
                    )
                    for b in range(BLOCKS)
                ]
                for j in range(2)
            ]
            d3 = (lane >> 3) & 1
            v1 = [
                _add(_sel(d3, v2[1][b], v2[0][b]), _bfly(_sel(d3, v2[0][b], v2[1][b]), 8))
                for b in range(BLOCKS)
            ]
            d2 = (lane >> 2) & 1
            u = [
                _add(_sel(d2, v1[2 + n], v1[n]), _bfly(_sel(d2, v1[n], v1[2 + n]), 4))
                for n in range(2)
            ]
            d1 = (lane >> 1) & 1
            tot = _add(_sel(d1, u[1], u[0]), _bfly(_sel(d1, u[0], u[1]), 2))
            tot = _add(tot, _bfly(tot, 1))
            # Block bit 1 (lane bit 2), then block bit 0 (lane bit 1).
            tot = _add(tot, _bfly(tot, 4))
            tot = _add(tot, _bfly(tot, 2))

            peel_row = a_peel_addr + r * (4 * PEEL_RANK)
            if (lane & 7) == 0:
                fr = wq * F2_ROWS_PER_WARP + (lane >> 3)
                pv = _asm_u32(
                    "{\n\t.reg .b16 b;\n\tcvt.rn.bf16.f32 b, $1;\n\tcvt.u32.u16 $0, b;\n\t}",
                    "=r,f",
                    tot,
                )
                asm_n(
                    "{\n\t.reg .b16 t;\n\tcvt.u16.u32 t, $1;\n\tst.global.b16 [$0], t;\n\t}",
                    "l,r",
                    0,
                    None,
                    peel_row + Int64(2 * (PEEL_RANK + fr)),
                    pv,
                )
            if lane == 1:
                z = Uint32(0)
                _st_global_v2(peel_row + Int64(wq * 8), z, z)
    if cutlass.const_expr(early):
        # The last CTA resets the early flags that w13 raised (every active
        # expert's stored tiles reached need before its rows completed here).
        cute.arch.sync_threads()
        if tidx == 0:
            done = _atom_add_acq_rel_u32(done_addr)
            if Int32(done) == grid - 1:
                st_global_u32(tables_addr, Uint32(0))
                st_global_u32(done_addr, Uint32(0))
                for g in cutlass.range(0, num_groups, 1, unroll=1):
                    st_global_u32(stored_addr + Int64(g) * 4, Uint32(0))
    if cutlass.const_expr(peel):  # noqa: SIM102 (trace-time guard)
        if f2_ready == 0:
            # Never leave the bulk copy in flight past the CTA's exit.
            cute.arch.mbarrier_wait(mbar, 0)


@cute.jit
def _down_rows_launch(
    x_addr: Int64,
    x_stride: Int64,
    index_addr: Int64,
    end_addr: Int64,
    f2_addr: Int64,
    a_prime_addr: Int64,
    a_peel_addr: Int64,
    alpha_addr: Int64,
    slots: Int32,
    grid: Int32,
    tables_addr: Int64,
    num_groups: Int32,
    stored_addr: Int64,
    store_rows_addr: Int64,
    done_addr: Int64,
    w13_n_tiles: Int32,
    num_experts: Int32,
    w13_arows_addr: Int64,
    positions_addr: Int64,
    weights_addr: Int64,
    weights_stride: Int64,
    row_scale_addr: Int64,
    stream,
    inter: cutlass.Constexpr[int],
    interleave: cutlass.Constexpr[int],
    pdl: cutlass.Constexpr[bool],
    peel: cutlass.Constexpr[bool] = True,
    early: cutlass.Constexpr[bool] = False,
    blocked: cutlass.Constexpr[bool] = False,
    fold_weight: cutlass.Constexpr[bool] = False,
):
    smem_bytes = 2 * WARPGROUPS * WARPS_PER_ROW * 4 + 256
    if cutlass.const_expr(peel):
        smem_bytes += PEEL_RANK * inter + WARPGROUPS * inter
    _down_rows_kernel(
        x_addr,
        x_stride,
        index_addr,
        end_addr,
        f2_addr,
        a_prime_addr,
        a_peel_addr,
        alpha_addr,
        slots,
        inter,
        interleave,
        pdl,
        peel,
        tables_addr,
        num_groups,
        stored_addr,
        store_rows_addr,
        done_addr,
        w13_n_tiles,
        num_experts,
        w13_arows_addr,
        positions_addr,
        weights_addr,
        weights_stride,
        row_scale_addr,
        early,
        blocked,
        fold_weight,
    ).launch(
        grid=[grid, 1, 1],
        block=[WARPGROUPS * WARPS_PER_ROW * 32, 1, 1],
        smem=smem_bytes,
        stream=stream,
        use_pdl=pdl,
    )
