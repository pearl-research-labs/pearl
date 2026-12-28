"""SM100 ``tile::gather4`` TMA loads of indexed A rows for the grouped GEMM.

The CuTe DSL builds and owns an ordinary tiled TMA descriptor over the source
rows (a one-row box of one K tile, SW128); its Python facade has no gather4
copy op yet, so one ``cp.async.bulk.tensor.2d...tile::gather4`` instruction is
emitted against that descriptor through LLVM inline assembly. Each instruction
loads one K tile of four independently indexed rows into four consecutive
128-byte shared-memory rows -- the SW128 K-major A stage's row order -- and
the TMA unit applies the swizzle from the destination address, so the stage
is byte-identical to a whole-tile load of the same rows. A row index of -1
is out of bounds: the TMA unit zero-fills it, and its bytes still count
toward the barrier's transaction.
"""

import cutlass
import cutlass._mlir.dialects.cute_nvgpu as _cute_nvgpu_ir
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

# Bytes of one gathered row: one K tile of e4m3 (one SW128 row).
GATHER_ROW_BYTES = 128
GATHER_ROWS = 4

# The 2-CTA tile's gather4: the destination stays CTA-local, the barrier is the pair
# leader's (bit 24 of a shared::cluster address selects the peer; clearing
# it addresses the leader), as the 2-CTA whole-tile load completes.
_GATHER4_2CTA = (
    "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4."
    "mbarrier::complete_tx::bytes.cta_group::2 "
    "[$0], [$1, {$2, $3, $4, $5, $6}], [$7];"
)
_PEER_BIT_CLEAR = -0x1000001  # int32 spelling of 0xFEFFFFFF
# The 1-SM tile's: the CTA's own destination and barrier.
_GATHER4_1CTA = (
    "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4."
    "mbarrier::complete_tx::bytes "
    "[$0], [$1, {$2, $3, $4, $5, $6}], [$7];"
)


def make_row_gather_atom(rows: cute.Tensor) -> cute.CopyAtom:
    """The tiled TMA atom whose descriptor the gathers address: ``rows`` is the
    ``(num_rows, k)`` row-major e4m3 source, viewed ``(k, num_rows)`` with a
    ``(GATHER_ROW_BYTES, 1)`` SW128 box."""
    view = cute.make_tensor(
        rows.iterator,
        cute.make_layout((rows.shape[1], rows.shape[0]), stride=(1, rows.stride[0])),
    )
    box = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3),
        0,
        cute.make_layout((GATHER_ROW_BYTES, 1), stride=(1, GATHER_ROW_BYTES)),
    )
    atom, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), view, box, (GATHER_ROW_BYTES, 1)
    )
    return atom


@dsl_user_op
def _descriptor_ptr(
    atom: cute.CopyAtom,
    mbar_ptr: cute.Pointer,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cute.Pointer:
    executable = atom._unpack(tma_bar_ptr=mbar_ptr, loc=loc, ip=ip)
    ptr_type = ir.Type.parse("!cute.ptr<!cute_nvgpu.tma_descriptor_tiled, generic, align<64>>")
    return _cute_nvgpu_ir.get_tma_desc_addr(ptr_type, executable, loc=loc, ip=ip)


@dsl_user_op
def gather4_rows(
    atom: cute.CopyAtom,
    dst_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    k_offset: cutlass.Int32,
    rows: tuple,
    pair: bool = True,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Load K columns ``[k_offset, k_offset + 128)`` of the four source
    ``rows`` into ``dst_ptr`` (four consecutive 128-byte rows), completing
    the pair leader's ``mbar_ptr`` transaction (``pair``, the 2-CTA tile) or
    this CTA's (a 1-SM tile). Issued by the calling thread itself (no
    election): every lane may issue its own four rows."""
    descriptor = _descriptor_ptr(atom, mbar_ptr, loc=loc, ip=ip)
    mbar = mbar_ptr.toint(loc=loc, ip=ip)
    if pair:
        mbar = mbar & cutlass.Int32(_PEER_BIT_CLEAR)
    llvm.inline_asm(
        None,
        [
            dst_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            descriptor.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(k_offset).ir_value(loc=loc, ip=ip),
            *(cutlass.Int32(r).ir_value(loc=loc, ip=ip) for r in rows),
            cutlass.Int32(mbar).ir_value(loc=loc, ip=ip),
        ],
        _GATHER4_2CTA if pair else _GATHER4_1CTA,
        "r,l,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
