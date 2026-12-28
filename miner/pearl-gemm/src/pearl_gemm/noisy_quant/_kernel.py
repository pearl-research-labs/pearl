"""Blackwell (SM100) fused activation stats, noising, quantization, and peel kernel.

The ``E1 @ F1`` noise dot and the ``A' @ F2^T`` peel both run on the real
``tcgen05.mma`` kind::f8f6f4 atom (``MmaF8F6F4Op``).

- a dedicated MMA warp issues the noise UMMA
  ``noise^T (bk x rows) = F1_tile (bk x 32, e4m3) @ E1^T (rows x 32, e4m3)``
  per k-tile into a two-stage TMEM accumulator. K = 32 is the atom's fixed
  contraction depth; F1 arrives from ``pack_noise_factor`` already
  zero-padded to 32 columns and E1's operand tile is written zero-padded, so
  the atom computes the reference's zero-padded K = 32 product bit-exactly
  (it *is* the pinned arithmetic, accumulating from +0);
- consumers drain each accumulator stage through shared memory
  (``tcgen05.ld`` -> STS f32) and the quantize chain reads those fp32
  noise values directly, so A' codes stay bit-identical to the reference;
- the peel UMMA consumes the staged A' tile (64-row operand buffer,
  pad rows zeroed once) against the staged F2 tile, accumulating the CTA's
  whole k-slice in TMEM.

The consumer C-fragment ownership (``tiled_mma_n``/``tiled_mma_u16``) is
layout scaffolding only -- those tiled MMAs issue no MMA instructions; the
only MMA atom the kernel executes is ``tcgen05.MmaF8F6F4Op``.

The architecture-neutral phases (the producer and output warps, the A
decode, the quantize chain, and the k-slice rendezvous) are inherited from
``_kernel_common._NoisyQuant``; this module holds the MMA-bound phases.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import BFloat16 as bf16
from cutlass import Float32
from cutlass import Int32 as i32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import SmemLayoutAtomKind, make_smem_layout_atom
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils.tmem_allocator import compute_tmem_cols_from_layout

from .._utils._arch import Arch
from ..protocol_constants import BLOCK_SCALE_GROUP, PACKED_NOISE_K, PEEL_COLS, R
from ._kernel_common import (
    _NOISE_SKEW_ELEMS,
    _OUT_STAGES,
    HALF_TILE_ROWS,
    WG_THREADS,
    NoiseLoadMode,
    _ConsumerCoords,
    _ConsumerGlobals,
    _ConsumerShared,
    _NamedBarrier,
    _noise_n_permutation,
    _NoisyQuant,
)
from ._quantization_ops import (
    _bias_codes,
    _f32x2_to_bf16x2,
    _opaque_u32,
    _scale_chain,
    _st_async_peer_v2,
    _strip_state,
    _tcgen05_issue_fence,
)

_SMEM_CAPACITY_BYTES = Arch.SM100.smem_capacity_bytes
# A zero-pad record (one 256-byte row per staged pad layer) and the u32 word
# offsets of its fields: a_keys | HR || HO | the pad plane's last-row code tail
# | its scale tail | its stats pair | padding.
PAD_RECORD_WORDS = 64
_PAD_ROUTING_WORD = 24
_PAD_CODES_WORD = 40
_PAD_SCALES_WORD = 56
_PAD_STATS_WORD = 60
# The widest k-slice cluster for the distributed-shared-memory rendezvous:
# wider clusters do not pack onto the GPCs, so a grid that fits one wave
# would need two. Wider k-splits rendezvous through global memory.
_CLUSTER_KSPLIT_MAX = 4
# u16 columns one ``ldmatrix.x4`` / ``stmatrix.x4`` moves per 16-row fragment:
# two 8-column C-fragment atoms, i.e. two 16-column tile strips.
_STRIP_PAIR_U16_COLS = 16
# Lanes sharing each consumer-generated E1 row: they split the row's
# normalization but each repeats its compression, and more lanes put two
# compressing warps on a sub-partition, where the compression is issue-bound.
_E1_LANES_PER_ROW = 2


def _tile_load_layout(half_tile_layout, row_halves, tile_stages):
    """View ``row_halves`` consecutive dense half-tile stages of a staged
    (rows, cols, stage) smem layout as one (row_halves*rows, cols) stage."""
    outer = half_tile_layout.outer
    half_tile_elems = cute.size(cute.slice_(outer, (None, None, 0)))
    return cute.make_composed_layout(
        half_tile_layout.inner,
        0,
        cute.make_layout(
            ((*outer.shape[0], row_halves), outer.shape[1], tile_stages),
            stride=(
                (*outer.stride[0], half_tile_elems),
                outer.stride[1],
                half_tile_elems * row_halves,
            ),
        ),
    )


def _advanced(state, steps):
    """``state`` advanced by ``steps <= state.stages`` slots: one wrap test,
    where ``steps`` calls to ``advance`` would test once per slot. A
    power-of-two depth wraps with a shift and a mask instead of a compare;
    a two-slot pipe advanced by one alternates its index and flips its
    phase as index 1 wraps."""
    stages = state.stages
    assert steps <= stages
    if stages == 2 and steps == 1:
        index = state.index ^ 1
        wrapped = state.index
    elif stages & (stages - 1) == 0:
        stepped = state.index + steps
        index = stepped & (stages - 1)
        wrapped = stepped >> (stages.bit_length() - 1)
    else:
        stepped = state.index + steps
        wrapped = i32(stepped >= stages)
        index = stepped - stages * wrapped
    return pipeline.PipelineState(stages, state.count + steps, index, state.phase ^ wrapped)


def _umma_reader_view(pipe):
    """A ``PipelineAsyncUmma`` over ``pipe``'s already-initialized barriers.

    Its readers wait on ``pipe``'s full barriers and release the empty ones
    with a UMMA commit, so ``pipe``'s empty arrive count must include that
    commit. No barrier is initialized again.
    """
    return pipeline.PipelineAsyncUmma(
        pipe.sync_object_full,
        pipe.sync_object_empty.recast_to_new_op_type(pipeline.PipelineOp.TCGen05Mma),
        pipe.num_stages,
        None,
        None,
        tcgen05.CtaGroup.ONE,
    )


class _NoisyQuantSm100(_NoisyQuant):
    """Warp-specialized noising at 16-row MMA granularity on the f8f6f4 UMMA atom."""

    # Rotated k-slice walk (``_slice_k_tile``): the one-wave grid must not
    # read and write one 256-column band of HBM in lockstep.
    rotate_k_tiles = True
    tile_box_loads = True
    _packed_f32 = True
    share_e1_rows = True
    _consumer_e1_any_ksplit = True
    # Direct orientation: four-warp consumer groups per 128-column F1 panel,
    # each owning bk_mma / consumer_col_split of the panel's columns.
    consumer_col_split = 2

    def __init__(
        self,
        bk: int,
        stages: int,
        ksplit: int,
        out_stages: int = _OUT_STAGES,
        msg_base: tuple = (),
        consts: tuple = (0.0, 0.0),
        load_mode: NoiseLoadMode = NoiseLoadMode.RESIDENT,
        rows: int = 16,
        factor_stages: int = 0,
        cluster_rendezvous: bool = False,
        pad_only: bool = False,
        tile_groups: int = 1,
    ):
        assert not cluster_rendezvous or 1 < ksplit <= _CLUSTER_KSPLIT_MAX
        # Pad plane (``pad_only``): zero A except its last row's nonce tail,
        # no peel and so no k-slice rendezvous (see ``_pad_row_scales``).
        # Transposed orientation only (rows < 64).
        assert not pad_only or (not cluster_rendezvous and rows < 64)
        self.pad_only = pad_only
        super().__init__(
            bk,
            stages,
            ksplit,
            out_stages,
            msg_base,
            consts,
            load_mode,
            rows,
            factor_stages,
        )
        # A row block's k-slices form one cluster whose rendezvous moves the
        # AF2 partials through distributed shared memory; otherwise they
        # rendezvous through global memory.
        self.cluster_ks = ksplit if cluster_rendezvous else 1
        # The noise UMMA consumes F1 in panels of at most 128 rows.
        self.bk_mma = min(self.bk, 128)
        self.nblk = self.bk // self.bk_mma
        # Direct orientation (rows == 64): the noise UMMA is M=64 (E1 as the
        # A operand, one 128-column F1 panel as B per accumulator stage)
        # and the consumers read their fragments straight from TMEM, split
        # by row (one A half-tile per warp). rows < 64 keep the transposed
        # orientation with the f32 staging tile.
        self.direct = self.rows == 64
        # Producer order: A ahead of the factor
        # stages in the direct orientation only.
        self.a_before_factors = self.direct
        # One acc stage per 128-column panel in the direct orientation; the
        # TMEM budget (512 columns, minus the peel) caps it at three.
        self.acc_stages = 3 if self.direct else 2
        # Direct orientation: ``consumer_col_split`` four-warp consumer
        # groups per 128-column F1 panel (warp w: rows 16*(w%4).., panel
        # (w//4) % nblk, column part w // (4*nblk)). The groups share each
        # SM sub-partition, so the latency-bound open/quantize chain of one
        # group issues under the others' stalls. The transposed orientation
        # splits columns only (rows < 64 cannot widen without splitting a
        # half-tile's rows across warps): one four-warp drain group per
        # 128-column block, every warp quantizing its own column strips.
        self.col_split = self.consumer_col_split if self.direct else 1
        # With tile_groups=2, transposed tiles interleave across two consumer
        # groups, each keeping four drain warps per 128-column panel.
        assert tile_groups == 1 or (
            tile_groups == 2 and not self.direct and not pad_only and ksplit <= _CLUSTER_KSPLIT_MAX
        )
        self.tile_groups = tile_groups
        self.tile_group_warps = 4 * self.nblk * self.col_split
        self.tile_group_threads = 32 * self.tile_group_warps
        self.consumer_warps = tile_groups * self.tile_group_warps
        self.consumer_threads = 32 * self.consumer_warps
        self.warp_cols = self.bk_mma // self.col_split
        # The direct orientation runs the merged (tile-granular) A pipe only
        # (``resolve_noisy_quant_config`` rejects the others) and never the pad
        # plane's nonce tail (``pad_only`` is transposed only).
        assert not self.direct or (self.a_tile_pipe and not pad_only)
        if self.tile_groups > 1 and self.load_mode == NoiseLoadMode.RING:
            # Keep each tile group's stages fixed across the A ring's wraps.
            row_halves = self.rows // HALF_TILE_ROWS
            unit = self.tile_groups * row_halves
            self.ring_a_stages = unit * -(-self.ring_a_stages // unit)
            if self.a_tile_pipe:
                self.a_pipe_stages = self.ring_a_stages // row_halves
        # Columns per C-fragment N group: 16 per column-splitting consumer
        # warp in the transposed orientation. In the direct orientation a
        # warp's ``warp_cols`` columns of its panel are whole 16-column
        # strips, so a group is one strip.
        self.n_group = 16 if self.direct else 16 * self.tile_group_warps
        self.producer_warp = self.consumer_warps
        self.output_warp = self.consumer_warps + 1
        self.mma_warp = self.consumer_warps + 2
        # When the consumers own E1 (``consumer_e1``), warps ``e1_warps``
        # generate it in the prologue while warps 0-1 combine the row stats,
        # ``e1_lanes`` lanes per row (``_generate_e1_rows``).
        self.e1_lanes = _E1_LANES_PER_ROW
        while 2 + self.rows * self.e1_lanes // 32 > self.consumer_warps:
            self.e1_lanes //= 2
        self.e1_warps = range(2, 2 + self.rows * self.e1_lanes // 32)
        # Consumer threads sharing each row of the ``ksplit == 1`` beta * E1
        # peel half, so no warp starts its first tile behind the others.
        self.peel_row_threads = 1
        while self.rows * self.peel_row_threads * 2 <= self.consumer_threads and (
            R % (self.peel_row_threads * 2) == 0
        ):
            self.peel_row_threads *= 2
        # E1_READY participants: the consumers, the MMA warp (its TMEM-pointer
        # publication rides the same barrier) and, unless the consumers own
        # E1, the E1 generator (the output warp).
        self.e1_ready_threads = self.consumer_threads + (32 if self.consumer_e1 else 64)
        # Scale-tile swizzle parameters (see ``sAs_layout``): a 128-byte
        # smem line holds ``64 // scale_groups`` scale rows, and the TMA
        # swizzle XORs bits [3, 4] of a row's group index with that row's
        # line index within the 8-row pattern.
        self.scale_groups = self.bk // BLOCK_SCALE_GROUP
        self.scale_swz_shift = (64 // self.scale_groups).bit_length() - 1
        self.scale_swz_mask = self.scale_groups // 8 - 1

    def _a_stage_count(self, k: int) -> int:
        """A half-tile stages: the whole k-slice when resident, else the ring."""
        if self.load_mode == NoiseLoadMode.RESIDENT:
            return self.rows // HALF_TILE_ROWS * k // (self.bk * self.ksplit)
        return self.ring_a_stages

    def _operand_elems(self, k: int) -> dict[str, int]:
        """Element counts of the TMA/UMMA operand buffers, which ``__call__``
        asserts against the cosizes of the layouts it builds."""
        a_stages = self._a_stage_count(k)
        return {
            "sE1B": (64 if self.direct else self.rows) * PACKED_NOISE_K,
            "sAq": HALF_TILE_ROWS * (self.bk // 2) * a_stages,
            "sAs": HALF_TILE_ROWS * (self.bk // BLOCK_SCALE_GROUP) * a_stages,
            "sF1": self.bk * PACKED_NOISE_K * self.factor_stages,
            # A pad plane loads no F2 (``shared_storage_type`` keeps a stub).
            **({} if self.pad_only else {"sF2": R * self.bk * self.factor_stages}),
        }

    def shared_storage_type(self, k: int):
        """The kernel's ``SharedStorage`` at ``k``; built outside the trace
        too, so the host sizes launches from the exact struct."""
        rows, bk, out_stages = self.rows, self.bk, self.out_stages
        row_halves = rows // HALF_TILE_ROWS
        a_stage_count = self._a_stage_count(k)
        factor_stages, cluster_ks = self.factor_stages, self.cluster_ks
        acc_stages, direct = self.acc_stages, self.direct
        elems = self._operand_elems(k)
        e1b_elems, aq_elems, as_elems, f1_elems = (elems[n] for n in ("sE1B", "sAq", "sAs", "sF1"))
        # A pad plane has no peel: no F2 ring and no peel barriers, and its A'
        # stages hold only its own rows (no 64-row peel operand). The smaller
        # footprint lets back-to-back PDL launches share an SM.
        pad_only = self.pad_only
        f2_elems = 4 if pad_only else elems["sF2"]
        f2_bars = 2 if pad_only else factor_stages * 2
        peel_bars = 2 if pad_only else out_stages * 2
        ap_elems = (rows if pad_only else 64) * bk * out_stages
        f8, u16 = cutlass.Float8E4M3FN, cutlass.Uint16

        @cute.struct
        class SharedStorage:
            factor_mbar: cute.struct.MemRange[cutlass.Int64, factor_stages * 2]
            f2_mbar: cute.struct.MemRange[cutlass.Int64, f2_bars]
            a_mbar: cute.struct.MemRange[cutlass.Int64, a_stage_count * 2]
            output_mbar: cute.struct.MemRange[cutlass.Int64, out_stages * 2]
            peel_mbar: cute.struct.MemRange[cutlass.Int64, peel_bars]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2 * acc_stages]
            peel_done_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            part_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            sPart: cute.struct.Align[
                cute.struct.MemRange[Float32, cluster_ks * rows * R if cluster_ks > 1 else 4],
                16,
            ]
            sAlpha: cute.struct.MemRange[Float32, 16 * row_halves]
            sBeta: cute.struct.MemRange[Float32, 16 * row_halves]
            sStrip: cute.struct.MemRange[cutlass.Uint32, 16 * row_halves]
            sCompletion: cute.struct.MemRange[cutlass.Int32, 4]
            sE1: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, 16 * row_halves * R], 128]
            sNoise: cute.struct.Align[
                cute.struct.MemRange[
                    Float32, 4 if direct else self.tile_groups * rows * (bk + _NOISE_SKEW_ELEMS)
                ],
                1024,
            ]
            sE1B: cute.struct.Align[cute.struct.MemRange[f8, e1b_elems], 1024]
            sAq: cute.struct.Align[cute.struct.MemRange[u16, aq_elems], 1024]
            sAs: cute.struct.Align[cute.struct.MemRange[u16, as_elems], 1024]
            sF1: cute.struct.Align[cute.struct.MemRange[f8, f1_elems], 1024]
            sF2: cute.struct.Align[cute.struct.MemRange[f8, f2_elems], 1024]
            sAp: cute.struct.Align[cute.struct.MemRange[f8, ap_elems], 1024]

        return SharedStorage

    # -- device helpers -----------------------------------------------------

    @cute.jit
    def _open_a_fragment_sm100(
        self,
        lane_scales,
        shared_stage,
        code_words,
        a_words,
    ):
        """``_open_a_fragment`` over the swizzled scale tile: ``lane_scales``
        holds, per 16-column repeat, the plain-strided twin of the TMA target
        offset to the lane's fragment row and pre-swizzled group."""
        code_u32 = cute.recast_tensor(code_words, cutlass.Uint32)
        for repeat in cutlass.range_constexpr(self.bk // self.n_group):
            for row_half in cutlass.range_constexpr(2):
                scale = cutlass.Uint32(lane_scales[repeat][(8 * row_half, 0, shared_stage)])
                word32 = code_u32[row_half + 2 * repeat]
                a_words[row_half + 2 * (0 + 2 * repeat)] = _bias_codes(word32)
                a_words[row_half + 2 * (1 + 2 * repeat)] = scale

    @cute.jit
    def _f1_tma_view(self, mF1e4, k):
        """F1 as the direct noise UMMA's B operand, rows permuted so the
        accumulator columns come out in ldmatrix order.

        Tile column c of a 16-column strip is held by the ldmatrix/stmatrix
        fragment at byte position ``4q + i`` (q = lane & 3, i < 4) but by
        the ``tcgen05.ld.16x256b`` fragment at ``2q + p`` and ``8 + 2q + p``
        (p < 2): a swap of column bits (3, 2, 1) -> (2, 1, 3). TMEM column
        n of a panel holds the F1 row the smem panel stores at n, so the
        TMA loads F1 through a view whose row index is factored as
        ``(p, q, h, strip)`` with row strides ``(1, 4, 2, 16)``: smem row
        ``16*strip + 8*h + 2*q + p`` receives F1 row ``16*strip + 4*q +
        2*h + p``, and the fragments line up with no per-element shuffle.
        The blob itself is untouched (one extra TMA tensor-map dimension per
        factored mode; every stride is a 32-byte row multiple).
        """
        return cute.make_tensor(
            mF1e4.iterator,
            cute.make_layout(
                ((2, 4, 2, k // 16), PACKED_NOISE_K),
                stride=(
                    (
                        PACKED_NOISE_K,
                        4 * PACKED_NOISE_K,
                        2 * PACKED_NOISE_K,
                        16 * PACKED_NOISE_K,
                    ),
                    1,
                ),
            ),
        )

    @cute.jit
    def _e1_operand_row(self, sE1B, local_row):
        """One row's K-padded codes in the noise MMA's E1 operand image (the
        UMMA canonical K-major B tile here)."""
        return sE1B[((local_row, None), 0, 0, 0)]

    @cute.jit
    def _write_e1_peel_rows(self, sE1, sBeta, mPeel, row_block, thread_idx, row_threads):
        """Write the tile's beta * E1 peel half, ``row_threads`` threads per row."""
        row = thread_idx // row_threads
        if row < self.rows:
            self._write_e1_peel_row(
                sE1,
                sBeta,
                cute.local_tile(
                    mPeel,
                    (HALF_TILE_ROWS, PEEL_COLS),
                    (row_block * (self.rows // HALF_TILE_ROWS) + row // HALF_TILE_ROWS, 0),
                ),
                row,
                thread_idx % row_threads,
                row_threads,
            )

    @cute.jit
    def _issue_noise_umma(
        self,
        tiled_mma_noise,
        tCtNoiseBase,
        tCrF1,
        tCrE1,
        acc_pipe,
        acc_write,
        factor_index,
    ):
        """Issue one k-tile's noise UMMA(s), fresh accumulation each.

        Transposed orientation (rows < 64): one acc stage holds the whole
        tile (``nblk`` M-blocks share the stage index). Direct orientation
        (rows == 64): each 128-column panel is its own acc stage, E1 is the
        A operand, and the F1 panel is B.
        """
        if cutlass.const_expr(self.direct):
            for pan in cutlass.range_constexpr(self.nblk):
                acc_pipe.producer_acquire(acc_write)
                tiled_mma_noise.set(tcgen05.Field.ACCUMULATE, False)
                cute.gemm(
                    tiled_mma_noise,
                    tCtNoiseBase[(None, None, None, acc_write.index)],
                    tCrE1[(None, None, 0, 0)],
                    tCrF1[(None, None, 0, factor_index * self.nblk + pan)],
                    tCtNoiseBase[(None, None, None, acc_write.index)],
                )
                acc_pipe.producer_commit(acc_write)
                acc_write.advance()
        else:
            acc_pipe.producer_acquire(acc_write)
            tiled_mma_noise.set(tcgen05.Field.ACCUMULATE, False)
            for blk in cutlass.range_constexpr(self.nblk):
                slot = acc_write.index * self.nblk + blk
                cute.gemm(
                    tiled_mma_noise,
                    tCtNoiseBase[(None, None, None, slot)],
                    tCrF1[(None, None, 0, factor_index * self.nblk + blk)],
                    tCrE1[(None, None, 0, 0)],
                    tCtNoiseBase[(None, None, None, slot)],
                )
            acc_pipe.producer_commit(acc_write)
            acc_write.advance()
        return tiled_mma_noise, acc_write

    @cute.jit
    def _run_mma_warp(
        self,
        tiled_mma_noise,
        tiled_mma_peel,
        tCrF1,
        tCrE1,
        tCrPa,
        tCrPb,
        tmem,
        tCtNoise_fake,
        tCtPeel_fake,
        noise_cols: cutlass.Constexpr,
        factor_pipe,
        f2_pipe,
        acc_pipe,
        peel_pipe,
        peel_done,
        tile_count,
    ):
        """Issue the noise and peel UMMAs; both are f8f6f4 atoms.

        The warp allocated TMEM before entering; the E1_READY barrier it
        arrives at below publishes the smem-held TMEM pointer, so every
        retriever reads the pointer only after it.
        """
        factor_read = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.factor_stages
        )
        acc_write = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.acc_stages
        )
        peel_read = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.out_stages
        )
        peel_done_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

        f2_read = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.factor_stages
        )

        cute.arch.barrier(
            barrier_id=_NamedBarrier.E1_READY,
            number_of_threads=self.e1_ready_threads,
        )
        acc_ptr = tmem.retrieve_ptr(Float32)
        tCtNoiseBase = cute.make_tensor(acc_ptr, tCtNoise_fake.layout)
        if cutlass.const_expr(self.pad_only):
            # No peel: the noise UMMAs run back to back.
            for _ in cutlass.range(tile_count, unroll=1):
                factor_pipe.consumer_wait(factor_read)
                tiled_mma_noise, acc_write = self._issue_noise_umma(
                    tiled_mma_noise,
                    tCtNoiseBase,
                    tCrF1,
                    tCrE1,
                    acc_pipe,
                    acc_write,
                    factor_read.index,
                )
                factor_pipe.consumer_release(factor_read)
                factor_read.advance()
            acc_pipe.producer_tail(acc_write)
        else:
            tCtPeel = cute.make_tensor(acc_ptr + noise_cols, tCtPeel_fake.layout)[
                (None, None, None, 0)
            ]

            # Noise UMMA for tile 0. F1 stages are released at noise-UMMA
            # completion (their only reader), so the tile i+1 factor TMA is
            # decoupled from the tile i-1 peel handshake.
            factor_pipe.consumer_wait(factor_read)
            tiled_mma_noise, acc_write = self._issue_noise_umma(
                tiled_mma_noise, tCtNoiseBase, tCrF1, tCrE1, acc_pipe, acc_write, factor_read.index
            )
            factor_pipe.consumer_release(factor_read)
            factor_read.advance()

            tiled_mma_peel.set(tcgen05.Field.ACCUMULATE, False)
            peel_k_blocks = cute.size(tCrPa, mode=[2])
            for tile_index in cutlass.range(tile_count, unroll=1):
                if tile_index + 1 < tile_count:
                    factor_pipe.consumer_wait(factor_read)
                    tiled_mma_noise, acc_write = self._issue_noise_umma(
                        tiled_mma_noise,
                        tCtNoiseBase,
                        tCrF1,
                        tCrE1,
                        acc_pipe,
                        acc_write,
                        factor_read.index,
                    )
                    factor_pipe.consumer_release(factor_read)
                    factor_read.advance()

                # Peel UMMA over this tile's staged A' against its F2 stage.
                peel_pipe.consumer_wait(peel_read)
                f2_pipe.consumer_wait(f2_read)
                for k_blk in cutlass.range_constexpr(peel_k_blocks):
                    cute.gemm(
                        tiled_mma_peel,
                        tCtPeel,
                        tCrPa[(None, None, k_blk, peel_read.index)],
                        tCrPb[(None, None, k_blk, f2_read.index)],
                        tCtPeel,
                    )
                    tiled_mma_peel.set(tcgen05.Field.ACCUMULATE, True)
                peel_pipe.consumer_release(peel_read)
                peel_read.advance()

                # The release is UMMA-commit based (PipelineTmaUmma), so it
                # fires only after the peel UMMAs that read the stage complete.
                f2_pipe.consumer_release(f2_read)
                f2_read.advance()

            peel_done.producer_commit(peel_done_state)
            acc_pipe.producer_tail(acc_write)

    # -- consumers ----------------------------------------------------------

    @cute.jit
    def _tile_group_barrier(self, group):
        if cutlass.const_expr(self.tile_groups == 1):  # noqa: SIM114 (constexpr over dynamic)
            cute.arch.barrier(
                barrier_id=_NamedBarrier.CONSUMER, number_of_threads=self.tile_group_threads
            )
        elif group == 0:
            cute.arch.barrier(
                barrier_id=_NamedBarrier.CONSUMER, number_of_threads=self.tile_group_threads
            )
        else:
            cute.arch.barrier(
                barrier_id=_NamedBarrier.CONSUMER_G1, number_of_threads=self.tile_group_threads
            )

    @cute.jit
    def _stage_row_scales(self, globals_, shared, coords, mE1, mKey, sE1B, consumer_warp):
        """Combine the tile rows' stats into shared (alpha, beta, strip), with
        E1 generation on the other consumer warps, then sync the consumers."""
        thread_idx, k_slice, row_block = coords.thread, coords.k_slice, coords.row_block
        total_k_tiles = coords.total_k_tiles
        if thread_idx < self.rows:
            global_row = row_block * self.rows + thread_idx
            alpha, beta, l2 = self._combine_row_stats(
                globals_.stats,
                global_row,
                total_k_tiles * self.bk // 512,
                total_k_tiles * self.bk,
            )
            shared.alpha[thread_idx] = alpha
            shared.beta[thread_idx] = beta
            shared.strip[thread_idx] = _strip_state(alpha, l2, self._strip_g)
            if k_slice == 0:
                globals_.alpha[global_row] = alpha.to(bf16)
                globals_.beta[global_row] = beta.to(bf16)
        elif cutlass.const_expr(self.consumer_e1):  # noqa: SIM102
            if consumer_warp >= self.e1_warps.start and consumer_warp < self.e1_warps.stop:
                self._generate_e1_rows(
                    mE1,
                    mKey,
                    shared.e1,
                    sE1B,
                    32 // self.e1_lanes * (consumer_warp - self.e1_warps.start),
                    coords.lane,
                    k_slice,
                    row_block,
                    self.e1_lanes,
                )
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier(
            barrier_id=_NamedBarrier.CONSUMER,
            number_of_threads=self.consumer_threads,
        )

    # noqa C901: the pad plane's last-row / zero-row split.
    @cute.jit
    def _pad_row_scales(  # noqa: C901
        self, globals_, shared, coords, first_fragment_row, has_last_row, pad_stats
    ):
        """A pad plane's fragment-row (alpha, beta, strip) pairs.

        Zero rows take the all-zero stats chain, computed in registers. Only
        the CTAs holding the plane's last row (``has_last_row``) combine that
        row's stats (``pad_stats`` standing in for its record pair) and stage
        them; the rest skip the loads and the barrier. Returns the per
        row-half alpha, beta and strip pairs and the zero rows' beta and strip.
        """
        mAlpha, mBeta = globals_.alpha, globals_.beta
        sAlpha, sBeta, sStrip = shared.alpha, shared.beta, shared.strip
        thread_idx, k_slice, row_block = coords.thread, coords.k_slice, coords.row_block
        total_k_tiles = coords.total_k_tiles
        row_halves = self.rows // HALF_TILE_ROWS
        zero = Float32(0.0)
        alpha0, beta0, l2_0 = _scale_chain(
            zero, zero, Float32(total_k_tiles * self.bk), self.consts[0], self.consts[1]
        )
        strip0 = _strip_state(alpha0, l2_0, self._strip_g)
        # The fragment rows' (alpha, beta, strip), zero rows' by default.
        r_alpha = cute.make_rmem_tensor(2 * row_halves, Float32)
        r_beta = cute.make_rmem_tensor(2 * row_halves, Float32)
        r_strip = cute.make_rmem_tensor(2 * row_halves, cutlass.Uint32)
        for slot in cutlass.range_constexpr(2 * row_halves):
            r_alpha[slot] = alpha0
            r_beta[slot] = beta0
            r_strip[slot] = strip0
        if has_last_row:
            if thread_idx < self.rows:
                global_row = row_block * self.rows + thread_idx
                alpha, beta, strip = alpha0, beta0, strip0
                if thread_idx == self.rows - 1:
                    alpha, beta, l2 = self._combine_row_stats(
                        globals_.stats,
                        global_row,
                        total_k_tiles * self.bk // 512,
                        total_k_tiles * self.bk,
                        pad_stats,
                    )
                    strip = _strip_state(alpha, l2, self._strip_g)
                sAlpha[thread_idx] = alpha
                sBeta[thread_idx] = beta
                sStrip[thread_idx] = strip
                if k_slice == 0:
                    mAlpha[global_row] = alpha.to(bf16)
                    mBeta[global_row] = beta.to(bf16)
            cute.arch.barrier(
                barrier_id=_NamedBarrier.CONSUMER,
                number_of_threads=self.consumer_threads,
            )
            for row_half in cutlass.range_constexpr(row_halves):
                for fragment_half in cutlass.range_constexpr(2):
                    row = row_half * 16 + first_fragment_row + 8 * fragment_half
                    slot = 2 * row_half + fragment_half
                    r_alpha[slot] = sAlpha[row]
                    r_beta[slot] = sBeta[row]
                    r_strip[slot] = sStrip[row]
        elif k_slice == 0:  # noqa: SIM102
            if thread_idx < self.rows:
                global_row = row_block * self.rows + thread_idx
                mAlpha[global_row] = alpha0.to(bf16)
                mBeta[global_row] = beta0.to(bf16)
        alpha_word_pairs = []
        beta_word_pairs = []
        strip_word_pairs = []
        for row_half in cutlass.range_constexpr(row_halves):
            slots = (2 * row_half, 2 * row_half + 1)
            alpha_word_pairs.append(tuple(r_alpha[slot] for slot in slots))
            beta_word_pairs.append(tuple(r_beta[slot] for slot in slots))
            strip_word_pairs.append(tuple(r_strip[slot] for slot in slots))
        return alpha_word_pairs, beta_word_pairs, strip_word_pairs, beta0, strip0

    @cute.jit
    def _retrieve_tmem_views(
        self, tmem, tCtNoise_fake, tCtPeel_fake, noise_cols: cutlass.Constexpr
    ):
        """Wait for E1_READY, whose passage orders the MMA warp's TMEM
        allocation before this read, and return the noise and peel views."""
        cute.arch.barrier(
            barrier_id=_NamedBarrier.E1_READY,
            number_of_threads=self.e1_ready_threads,
        )
        acc_ptr = tmem.retrieve_ptr(Float32)
        tCtNoiseBase = cute.make_tensor(acc_ptr, tCtNoise_fake.layout)
        tCtPeel = None
        if cutlass.const_expr(not self.pad_only):
            tCtPeel = cute.make_tensor(acc_ptr + noise_cols, tCtPeel_fake.layout)[
                ((None, None), 0, 0, 0)
            ]
        return tCtNoiseBase, tCtPeel

    @cute.jit
    def _wait_a_stage(self, a_pipe, a_read, has_a):
        """Wait for ``a_read``; a pad plane's zero CTAs never touch the pipe."""
        if cutlass.const_expr(self.pad_only):
            if has_a:
                a_pipe.consumer_wait(a_read)
        else:
            a_pipe.consumer_wait(a_read)

    @cute.jit
    def _load_a_half_tile(
        self,
        a_pipe,
        a_read,
        tile_index,
        row_half,
        tiled_copy_aq,
        shared_code_partition,
        code_words,
        carried_ring: cutlass.Constexpr,
    ):
        """Ldmatrix one A half-tile's codes and return its stage. The carried
        ring waits per half-tile here; the tile pipe has already waited."""
        tile_stage = None
        if cutlass.const_expr(self.a_tile_pipe or carried_ring):
            tile_stage = a_read.index
        if cutlass.const_expr(carried_ring):
            a_pipe.consumer_wait(a_read)
        return self._load_a_codes(
            a_pipe,
            tile_index,
            row_half,
            tiled_copy_aq,
            shared_code_partition,
            code_words,
            tile_stage=tile_stage,
        )

    @cute.jit
    def _gather_noise_pairs(self, sNoiseF, noise_coords, noise_words, row_half, first_fragment_row):
        """Read the half-tile's noise pairs: two f32 staging reads each."""
        for block in cutlass.range_constexpr(2 * self.bk // self.n_group):
            col_lo = noise_coords[4 * block][1]
            col_hi = noise_coords[4 * block + 1][1]
            for fragment_half in cutlass.range_constexpr(2):
                noise_row = 16 * row_half + first_fragment_row + 8 * fragment_half
                pair = fragment_half + 2 * block
                noise_words[2 * pair] = sNoiseF[(noise_row, col_lo)]
                noise_words[2 * pair + 1] = sNoiseF[(noise_row, col_hi)]

    @cute.jit
    def _quantize_half_tile(
        self,
        noise_words,
        a_words,
        quantized_words,
        alpha_pair,
        beta_pair,
        strip_pair,
        has_last_row,
        beta0,
        strip0,
    ):
        """Quantize one half-tile; a pad plane's all-zero CTAs take the
        zero-row shortcut."""
        if cutlass.const_expr(self.pad_only):
            if has_last_row:
                self._quantize_fragment(
                    noise_words, a_words, quantized_words, alpha_pair, beta_pair, strip_pair
                )
            else:
                self._quantize_fragment_zero(noise_words, quantized_words, beta0, strip0)
        else:
            self._quantize_fragment(
                noise_words, a_words, quantized_words, alpha_pair, beta_pair, strip_pair
            )

    @cute.jit
    def _release_a_stage(
        self, a_pipe, a_read, has_a, tile_index, row_half, carried_ring: cutlass.Constexpr
    ):
        """Release the A stage after a half-tile's quantize and return the
        advanced read state: per tile on the tile pipe, per half-tile on the
        carried ring, derived from the tile index otherwise."""
        row_halves = self.rows // HALF_TILE_ROWS
        if cutlass.const_expr(self.a_tile_pipe):
            if cutlass.const_expr(row_half == row_halves - 1):
                if cutlass.const_expr(self.pad_only):
                    if has_a:
                        a_pipe.consumer_release(a_read)
                else:
                    a_pipe.consumer_release(a_read)
                a_read = _advanced(a_read, self.tile_groups)
        elif cutlass.const_expr(carried_ring):
            if cutlass.const_expr(self.pad_only):
                if has_a:
                    a_pipe.consumer_release(a_read)
            else:
                a_pipe.consumer_release(a_read)
            a_read = _advanced(a_read, 1)
        elif cutlass.const_expr(self.pad_only):
            if has_a:
                self._release_a_half_tile(a_pipe, tile_index, row_half)
        else:
            self._release_a_half_tile(a_pipe, tile_index, row_half)
        return a_read

    @cute.jit
    def _drain_noise_tile(
        self,
        acc_pipe,
        acc_read,
        tiled_t2r_noise,
        thr_t2r_noise,
        tCtNoiseBase,
        noise_rmem,
        sNoiseT,
        drain_block,
        group,
    ):
        """Drain one tile's noise accumulator: TMEM -> registers -> the
        (rows, bk) f32 staging tile, transposed on the way through."""
        acc_pipe.consumer_wait(acc_read)
        cute.copy(
            tiled_t2r_noise,
            thr_t2r_noise.partition_S(
                tCtNoiseBase[((None, None), 0, 0, acc_read.index * self.nblk + drain_block)]
            ),
            noise_rmem,
        )
        # WAR guard: no warp may overwrite the staging tile until every
        # warp has finished the previous tile's noise reads (quantize
        # reads rows other warps drained). Sits after the tcgen05.ld
        # issues so the wait hides under load latency.
        self._tile_group_barrier(group)
        cute.autovec_copy(noise_rmem, thr_t2r_noise.partition_D(sNoiseT[(None, None, drain_block)]))
        cute.arch.fence_view_async_tmem_load()
        acc_pipe.consumer_release(acc_read)

    @cute.jit
    def _store_quantized_half_tile(
        self,
        output_pipe,
        peel_pipe,
        write_state,
        tiled_copy_output,
        quantized_words,
        shared_output_partition,
        row_half,
    ):
        """Stmatrix one half-tile of A' into the write stage, acquired at the
        first half-tile and committed after the last; returns the state."""
        row_halves = self.rows // HALF_TILE_ROWS
        if cutlass.const_expr(row_half == 0):
            output_pipe.producer_acquire(write_state)
            if cutlass.const_expr(not self.pad_only):
                peel_pipe.producer_acquire(write_state)
        cute.copy(
            tiled_copy_output,
            tiled_copy_output.retile(quantized_words)[(None, 0, None)],
            shared_output_partition[(None, row_half, None, write_state.index)],
        )
        if cutlass.const_expr(row_half == row_halves - 1):
            cute.arch.fence_proxy("async.shared", space="cta")
            output_pipe.producer_commit(write_state)
            if cutlass.const_expr(not self.pad_only):
                peel_pipe.producer_commit(write_state)
            write_state = _advanced(write_state, self.tile_groups)
        return write_state

    @cute.jit
    def _finalize_consumer(
        self, globals_, shared, coords, tiled_t2r_peel, tCtPeel, peel_done, partials
    ):
        """The peel readback and k-slice rendezvous: 128-thread constructs,
        run by the first consumer warpgroup."""
        if coords.thread < WG_THREADS:
            self._finalize_peel_sm100(
                tiled_t2r_peel,
                tCtPeel,
                peel_done,
                shared.e1,
                shared.beta,
                globals_.peel,
                globals_.partials,
                globals_.counters,
                shared.completion,
                coords.thread,
                coords.k_slice,
                coords.row_block,
                partials,
            )

    # noqa C901: compile-time load-mode dispatch in the hot tile loop.
    @cute.jit
    def _run_consumer_warpgroup_sm100(  # noqa: C901
        self,
        globals_: _ConsumerGlobals,
        tiled_mma_n,
        tiled_mma_u16,
        shared: _ConsumerShared,
        mE1,
        mKey,
        sE1B,
        sNoise,
        tiled_t2r_noise,
        tmem,
        tCtNoise_fake,
        tCtPeel_fake,
        noise_cols: cutlass.Constexpr,
        tiled_t2r_peel,
        a_pipe,
        acc_pipe,
        output_pipe,
        peel_pipe,
        peel_done,
        coords: _ConsumerCoords,
        has_a: cutlass.Boolean,
        partials,
        has_last_row=None,
        pad_stats=None,
    ):
        """Stats, TMEM noise drain, decode, quantize, and peel readback.

        A pad plane (``pad_only``) takes its scales from ``_pad_row_scales``
        and skips the peel. TMEM is allocated by the MMA warp while this
        warpgroup runs its stats/E1 prologue (see ``_retrieve_tmem_views``).
        """
        mPeel = globals_.peel
        sAq, sAs = shared.a_codes, shared.a_scales
        sAp = shared.a_prime
        sE1, sAlpha, sBeta, sStrip = shared.e1, shared.alpha, shared.beta, shared.strip
        thread_idx, lane = coords.thread, coords.lane
        row_block, tile_count = coords.row_block, coords.tile_count
        row_halves = self.rows // HALF_TILE_ROWS

        group = i32(0)
        group_thread = thread_idx
        if cutlass.const_expr(self.tile_groups > 1):
            group = cute.arch.make_warp_uniform(thread_idx // self.tile_group_threads)
            group_thread = thread_idx % self.tile_group_threads
        noise_thread = tiled_mma_n.get_slice(group_thread)
        noise_coords = noise_thread.partition_C(cute.make_identity_tensor((16, self.bk)))

        pair_template = cute.make_identity_tensor((16, self.bk // 2))
        pair_fragment_shape = tiled_mma_u16.get_slice(group_thread).partition_C(pair_template).shape
        code_words = cute.make_rmem_tensor(pair_fragment_shape, cutlass.Uint16)
        quantized_word_fragments = [
            cute.make_rmem_tensor(pair_fragment_shape, cutlass.Uint16) for _ in range(row_halves)
        ]
        a_fragment_shape = noise_thread.partition_C(cute.make_identity_tensor((16, self.bk))).shape
        a_fragment = cute.make_rmem_tensor(a_fragment_shape, bf16)
        a_words = cute.recast_tensor(a_fragment, cutlass.Uint32)
        if cutlass.const_expr(self.pad_only):
            # The zero-CTA substitute: the exact opened value of an all-zero
            # group is bf16(0 * s) == +0. The has-A CTA overwrites every
            # element per tile, so one fill covers both cases.
            a_fragment.fill(bf16(0.0))
        noise_words = cute.make_rmem_tensor(8 * self.bk // self.n_group, Float32)

        consumer_warp = thread_idx // 32
        scale_group_base = 2 * (group_thread // 32) + ((lane >> 1) & 1)
        first_fragment_row = lane >> 2
        # The lane's scale-group index per 16-column repeat, with the
        # CuTe swizzle of ``sAs_layout`` (the K_SW64 / K_SW32 atom) folded
        # in once: its XOR term depends only on the fragment row (the +8
        # row-half offset never reaches the XORed bits), so the opener
        # reads through a plain-strided view with these indices instead of
        # composing the swizzle on every scale load.
        scale_swizzle = ((first_fragment_row >> self.scale_swz_shift) & self.scale_swz_mask) << 3
        scale_groups = [
            (scale_group_base + (self.n_group // 8) * repeat) ^ scale_swizzle
            for repeat in range(self.bk // self.n_group)
        ]
        # The twin is linear, so each repeat's lane origin folds into a
        # pointer once and a tile's loads are one stage offset plus immediates.
        lane_scales = [
            cute.make_tensor(
                sAs.iterator + cute.crd2idx((first_fragment_row, group, 0), sAs.layout), sAs.layout
            )
            for group in scale_groups
        ]

        # TMEM noise drain partitioning: warp w drains 128-column block
        # w // 4 and owns its TMEM lanes (= transposed tile columns)
        # 32*(w%4)..+31.
        drain_block = cute.arch.make_warp_uniform(group_thread // WG_THREADS)
        thr_t2r_noise = tiled_t2r_noise.get_slice(group_thread % WG_THREADS)
        noise_rmem = cute.make_rmem_tensor(
            thr_t2r_noise.partition_D(cute.make_identity_tensor((self.bk_mma, self.rows))).shape,
            Float32,
        )
        # Transposed f32 staging view (+16-float row skew for bank spread).
        # Consumers stage noise in f32 shared memory.
        group_noise = sNoise.iterator + group * self.rows * (self.bk + _NOISE_SKEW_ELEMS)
        sNoiseT = cute.make_tensor(
            group_noise,
            cute.make_layout(
                (self.bk_mma, self.rows, self.nblk),
                stride=(1, self.bk + _NOISE_SKEW_ELEMS, self.bk_mma),
            ),
        )
        sNoiseF = cute.make_tensor(
            cute.recast_ptr(group_noise, dtype=Float32),
            cute.make_layout((self.rows, self.bk), stride=(self.bk + _NOISE_SKEW_ELEMS, 1)),
        )

        a_copy_atom = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), cutlass.Uint16
        )
        tiled_copy_aq = cute.make_tiled_copy_C(a_copy_atom, tiled_mma_u16)
        shared_code_partition = tiled_copy_aq.get_slice(group_thread).partition_S(sAq)
        output_copy_atom = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(False, 2), cutlass.Uint16
        )
        tiled_copy_output = cute.make_tiled_copy_C(output_copy_atom, tiled_mma_u16)
        shared_output_partition = tiled_copy_output.get_slice(group_thread).partition_D(sAp)

        beta0 = None
        strip0 = None
        if cutlass.const_expr(self.pad_only):
            alpha_word_pairs, beta_word_pairs, strip_word_pairs, beta0, strip0 = (
                self._pad_row_scales(
                    globals_, shared, coords, first_fragment_row, has_last_row, pad_stats
                )
            )
        else:
            self._stage_row_scales(globals_, shared, coords, mE1, mKey, sE1B, consumer_warp)
            alpha_word_pairs = []
            beta_word_pairs = []
            strip_word_pairs = []
            for row_half in cutlass.range_constexpr(row_halves):
                rows = (row_half * 16 + first_fragment_row, row_half * 16 + first_fragment_row + 8)
                alpha_word_pairs.append(tuple(sAlpha[row] for row in rows))
                beta_word_pairs.append(tuple(sBeta[row] for row in rows))
                strip_word_pairs.append(tuple(sStrip[row] for row in rows))

        tCtNoiseBase, tCtPeel = self._retrieve_tmem_views(
            tmem, tCtNoise_fake, tCtPeel_fake, noise_cols
        )

        # The bit-exact beta * E1 peel half needs only sE1 and sBeta, both
        # final at this barrier -- write it here, hidden under the first
        # noise UMMA's latency, instead of serialized after the peel-readback
        # tail. (ksplit > 1 leaves it to the rendezvous, where k-slice 0
        # writes it.)
        if cutlass.const_expr(self.ksplit == 1 and not self.pad_only):
            self._write_e1_peel_rows(
                sE1, sBeta, mPeel, row_block, thread_idx, self.peel_row_threads
            )

        if cutlass.const_expr(self.tile_groups == 1):
            acc_read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
        else:
            acc_read = pipeline.PipelineState(self.acc_stages, group, group, i32(0))
        # Per-thread-zero seeds keep the states in vector registers (see
        # _run_consumer_warpgroup_direct). The A' and peel pipes share one
        # state; the A state is per tile on the tile pipe, per half-tile on
        # the ring (other load modes derive it from the tile index).
        zero = i32(_opaque_u32(0))
        stage_seed = zero if cutlass.const_expr(self.tile_groups == 1) else group
        write_state = pipeline.PipelineState(self.out_stages, stage_seed, stage_seed, zero + 1)
        carried_ring = not self.a_tile_pipe and self.load_mode == NoiseLoadMode.RING
        a_read = None
        if cutlass.const_expr(self.a_tile_pipe):
            a_read = pipeline.PipelineState(self.a_pipe_stages, stage_seed, stage_seed, zero)
        elif cutlass.const_expr(carried_ring):
            first_half_tile = (
                zero if cutlass.const_expr(self.tile_groups == 1) else group * row_halves
            )
            a_read = pipeline.PipelineState(
                self.a_stage_count, first_half_tile, first_half_tile, zero
            )
        for tile_index in cutlass.range(group, tile_count, self.tile_groups, unroll=1):
            self._drain_noise_tile(
                acc_pipe,
                acc_read,
                tiled_t2r_noise,
                thr_t2r_noise,
                tCtNoiseBase,
                noise_rmem,
                sNoiseT,
                drain_block,
                group,
            )
            if cutlass.const_expr(self.tile_groups == 1):
                acc_read.advance()
            else:
                acc_read = _advanced(acc_read, self.tile_groups)
            self._tile_group_barrier(group)

            if cutlass.const_expr(self.a_tile_pipe):
                self._wait_a_stage(a_pipe, a_read, has_a)
            for row_half in cutlass.range_constexpr(row_halves):
                if cutlass.const_expr(self.pad_only):
                    # The has-A CTA loads and opens before the noise staging
                    # (a one-CTA schedule change); zero CTAs keep a_words at
                    # the +0 fill and touch neither the pipe nor the blobs.
                    if has_a:
                        stage = self._load_a_half_tile(
                            a_pipe,
                            a_read,
                            tile_index,
                            row_half,
                            tiled_copy_aq,
                            shared_code_partition,
                            code_words,
                            carried_ring,
                        )
                        self._open_a_fragment_sm100(lane_scales, stage, code_words, a_words)
                else:
                    stage = self._load_a_half_tile(
                        a_pipe,
                        a_read,
                        tile_index,
                        row_half,
                        tiled_copy_aq,
                        shared_code_partition,
                        code_words,
                        carried_ring,
                    )
                self._gather_noise_pairs(
                    sNoiseF, noise_coords, noise_words, row_half, first_fragment_row
                )
                if cutlass.const_expr(not self.pad_only):
                    self._open_a_fragment_sm100(lane_scales, stage, code_words, a_words)
                self._quantize_half_tile(
                    noise_words,
                    a_words,
                    quantized_word_fragments[row_half],
                    alpha_word_pairs[row_half],
                    beta_word_pairs[row_half],
                    strip_word_pairs[row_half],
                    has_last_row,
                    beta0,
                    strip0,
                )
                a_read = self._release_a_stage(
                    a_pipe, a_read, has_a, tile_index, row_half, carried_ring
                )

                write_state = self._store_quantized_half_tile(
                    output_pipe,
                    peel_pipe,
                    write_state,
                    tiled_copy_output,
                    quantized_word_fragments[row_half],
                    shared_output_partition,
                    row_half,
                )
            if cutlass.const_expr(carried_ring and self.tile_groups > 1):
                # The next tile belongs to the other group.
                a_read = _advanced(a_read, row_halves)

        if cutlass.const_expr(not self.pad_only):
            self._finalize_consumer(
                globals_, shared, coords, tiled_t2r_peel, tCtPeel, peel_done, partials
            )

    # noqa C901: the fixed-order k-slice rendezvous; the nesting is the
    # reduction order itself.
    @cute.jit
    def _complete_k_slices(
        self,
        sE1,
        sBeta,
        mPeel,
        mPart,
        mCnt,
        completion_flag,
        thread_idx,
        k_slice,
        row_block,
    ):
        """The global k-slice rendezvous (``ksplit > 1``), one warpgroup.

        The beta * E1 half needs no partial, so k-slice 0 writes it while
        its counter atomic is in flight. After this CTA's AF2 partial is in
        ``mPart``, the last-arriving CTA of the row block reduces the
        partials (``_reduce_k_slice_partials``).
        """
        cute.arch.barrier(
            barrier_id=_NamedBarrier.CONSUMER,
            number_of_threads=WG_THREADS,
        )
        self._arrive_k_slice_counter(mCnt, completion_flag, thread_idx, row_block)
        if k_slice == 0:
            self._write_e1_peel_rows(
                sE1, sBeta, mPeel, row_block, thread_idx, WG_THREADS // self.rows
            )
        cute.arch.barrier(
            barrier_id=_NamedBarrier.CONSUMER,
            number_of_threads=WG_THREADS,
        )
        if completion_flag[0] == 1:
            self._reduce_k_slice_partials(
                mPart, row_block * self.rows, mPeel, row_block, thread_idx
            )

    @cute.jit
    def _reduce_k_slice_partials(self, partials, row_base, mPeel, row_block, thread_idx):
        """Sum the row block's AF2 partials into its peel half, one warpgroup.

        ``partials`` is a (ksplit, rows, R) view whose rows
        ``row_base..+rows`` hold the row block. Each thread sums four
        adjacent columns in increasing k-slice order from +0, so both
        rendezvous give every element the same add chain (bit-exact).
        """
        vec = 4
        for unit in cutlass.range_constexpr(self.rows * R // (WG_THREADS * vec)):
            element = (unit * WG_THREADS + thread_idx) * vec
            row = element // R
            column = element % R
            slices = []
            for ordered_slice in cutlass.range_constexpr(self.ksplit):
                values = cute.make_rmem_tensor(vec, Float32)
                offset = cute.crd2idx((ordered_slice, row_base + row, column), partials.layout)
                cute.autovec_copy(
                    cute.make_tensor(
                        partials.iterator + cute.assume(offset, divby=vec),
                        cute.make_layout(vec),
                    ),
                    values,
                )
                slices.append(values)
            reduced = cute.make_rmem_tensor(vec, bf16)
            for i in cutlass.range_constexpr(vec):
                total = Float32(0.0)
                for values in slices:
                    total = total + values[i]
                reduced[i] = total.to(bf16)
            offset = cute.crd2idx((row_block * self.rows + row, R + column), mPeel.layout)
            cute.autovec_copy(
                reduced,
                cute.make_tensor(
                    mPeel.iterator + cute.assume(offset, divby=vec),
                    cute.make_layout(vec),
                ),
            )

    @cute.jit
    def _cluster_complete_k_slices(  # noqa: C901
        self,
        peel_rmem,
        peel_coords,
        partials,
        sE1,
        sBeta,
        mPeel,
        thread_idx,
        k_slice,
        row_block,
    ):
        """The k-slice rendezvous (``ksplit > 1``) over the row block's
        k-slice cluster, one warpgroup.

        Every k-slice puts its AF2 partial in slot ``k_slice`` of the
        leader's (k-slice 0) ``sPart``: the peers with ``st.async``, whose
        bytes complete on the leader's ``part_mbar``, so the leader's one
        mbarrier wait covers every peer. The leader writes the beta * E1
        half meanwhile, then reduces the slots (``_reduce_k_slice_partials``).
        """
        sPart, part_mbar = partials
        slot = self.rows * R
        peel_bits = cute.recast_tensor(peel_rmem, cutlass.Int32)
        if k_slice == 0:
            if thread_idx == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(part_mbar, (self.ksplit - 1) * slot * 4)
            for item in cutlass.range_constexpr(cute.size(peel_rmem)):
                local_row = peel_coords[item][0]
                if local_row < self.rows:
                    sPart[local_row * R + peel_coords[item][1]] = peel_rmem[item]
            self._write_e1_peel_rows(
                sE1, sBeta, mPeel, row_block, thread_idx, WG_THREADS // self.rows
            )
            cute.arch.barrier(
                barrier_id=_NamedBarrier.CONSUMER,
                number_of_threads=WG_THREADS,
            )
            cute.arch.mbarrier_wait(part_mbar, 0)
            self._reduce_k_slice_partials(
                cute.make_tensor(
                    sPart.iterator,
                    cute.make_layout((self.ksplit, self.rows, R), stride=(slot, R, 1)),
                ),
                0,
                mPeel,
                row_block,
                thread_idx,
            )
        else:
            for item in cutlass.range_constexpr(0, cute.size(peel_rmem), 2):
                local_row = peel_coords[item][0]
                if local_row < self.rows:
                    index = k_slice * slot + local_row * R + peel_coords[item][1]
                    _st_async_peer_v2(
                        (sPart.iterator + cute.assume(index, divby=2)).toint(),
                        peel_bits[item],
                        peel_bits[item + 1],
                        part_mbar.toint(),
                        0,
                    )

    @cute.jit
    def _finalize_peel_sm100(  # noqa: C901
        self,
        tiled_t2r_peel,
        tCtPeel,
        peel_done,
        sE1,
        sBeta,
        mPeel,
        mPart,
        mCnt,
        completion_flag,
        thread_idx,
        k_slice,
        row_block,
        partials,
    ):
        """Peel readback: wait for the last peel UMMA, then write this
        k-slice's AF2 columns and the bit-exact beta * E1 half."""
        peel_done.consumer_wait(pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1))
        thr_t2r_peel = tiled_t2r_peel.get_slice(thread_idx)
        peel_coords = thr_t2r_peel.partition_D(cute.make_identity_tensor((64, R)))
        peel_rmem = cute.make_rmem_tensor(peel_coords.shape, Float32)
        cute.copy(tiled_t2r_peel, thr_t2r_peel.partition_S(tCtPeel), peel_rmem)
        cute.arch.fence_view_async_tmem_load()

        peel_output = cute.local_tile(mPeel, (self.rows, PEEL_COLS), (row_block, 0))
        if cutlass.const_expr(self.ksplit == 1):
            # The beta * E1 half was already written before the tile loop
            # (it needs only sE1 and sBeta); only the AF2 columns remain,
            # one bf16x2 word per adjacent value pair.
            peel_words = cute.recast_tensor(peel_output, cutlass.Uint32)
            for item in cutlass.range_constexpr(0, cute.size(peel_rmem), 2):
                local_row = peel_coords[item][0]
                peel_col = peel_coords[item][1]
                if local_row < self.rows:
                    peel_words[(local_row, (R + peel_col) // 2)] = _f32x2_to_bf16x2(
                        peel_rmem[item + 1], peel_rmem[item]
                    )
        elif cutlass.const_expr(self.cluster_ks > 1):
            self._cluster_complete_k_slices(
                peel_rmem, peel_coords, partials, sE1, sBeta, mPeel, thread_idx, k_slice, row_block
            )
        else:
            for item in cutlass.range_constexpr(cute.size(peel_rmem)):
                local_row = peel_coords[item][0]
                peel_col = peel_coords[item][1]
                if local_row < self.rows:
                    mPart[(k_slice, row_block * self.rows + local_row, peel_col)] = peel_rmem[item]
            self._complete_k_slices(
                sE1, sBeta, mPeel, mPart, mCnt, completion_flag, thread_idx, k_slice, row_block
            )

    # noqa C901: the direct-topology hot loop; compile-time panel dispatch.
    @cute.jit
    def _run_consumer_warpgroup_direct(  # noqa: C901
        self,
        globals_: _ConsumerGlobals,
        tiled_mma_u16,
        shared: _ConsumerShared,
        mE1,
        mKey,
        sE1B,
        tiled_t2r_noise,
        tmem,
        tCtNoise_fake,
        tCtPeel_fake,
        noise_cols: cutlass.Constexpr,
        tiled_t2r_peel,
        a_pipe,
        acc_pipe,
        output_pipe,
        peel_done,
        coords: _ConsumerCoords,
        partials,
    ):
        """rows=64 consumers, noise read straight from TMEM.

        The M=64 noise accumulator puts tile row r in TMEM lane
        ``r%16 + 32*(r//16)``, so warp w's lane quad holds rows
        16*(w%4)..+15: the warps split the tile by ROW (one A half-tile's
        rows each), by PANEL (panel ``(w//4) % nblk``, i.e. its acc stage)
        and by COLUMN PART within the panel (part ``w // (4*nblk)`` of
        ``consumer_col_split``, ``warp_cols`` columns each).
        ``tcgen05.ld.16x256b`` then hands each thread the m16n8 C-fragment
        positions (rows r, r+8; column pair 2q, 2q+1 per 8-column step) --
        the same positions ldmatrix/stmatrix use for the codes and A', up
        to a fixed column bit-swap inside each 16-column strip that the F1
        TMA view undoes (see ``_f1_tma_view``). No staging tile, no
        per-tile consumer barrier.

        Exactness of the orientation flip: the atom's K = 32 result is the
        order-independent exact integer dot rounded once to f32 (every
        product lies on the 2^-8 grid, above the truncation window), so
        swapping which operand feeds which port cannot
        change a bit.
        """
        mPeel = globals_.peel
        sAq, sAs = shared.a_codes, shared.a_scales
        sAp = shared.a_prime
        sE1, sAlpha, sBeta, sStrip = shared.e1, shared.alpha, shared.beta, shared.strip
        thread_idx, lane = coords.thread, coords.lane
        row_block, tile_count = coords.row_block, coords.tile_count
        consumer_warp = cute.arch.make_warp_uniform(thread_idx // 32)
        # Row quad (TMEM lane quad / A half-tile rows) and F1 panel of this warp.
        row_quad = consumer_warp % 4
        panel = (consumer_warp // 4) % self.nblk
        # The warp's ``warp_cols`` columns of the panel, and their index
        # among the tile's column blocks of that width.
        col_part = consumer_warp // (4 * self.nblk)
        col_block = panel * self.col_split + col_part
        first_fragment_row = lane >> 2
        panel_strips = self.warp_cols // 16
        panel_u16_cols = self.warp_cols // 2

        # Per-warp fragment I/O over the warp's own (16, warp_cols/2) u16
        # half-tile panel.
        pair_fragment_shape = (
            tiled_mma_u16.get_slice(lane)
            .partition_C(cute.make_identity_tensor((16, panel_u16_cols)))
            .shape
        )
        code_words = cute.make_rmem_tensor(pair_fragment_shape, cutlass.Uint16)
        quantized_words = cute.make_rmem_tensor(pair_fragment_shape, cutlass.Uint16)
        # Opened A words and fp32 noise pairs: pair index row_half + 2 *
        # (pair + 2 * strip) -- the _quantize_fragment pair convention,
        # strips counted within the panel.
        a_words = cute.make_rmem_tensor(self.warp_cols // 4, cutlass.Uint32)
        noise_words = cute.make_rmem_tensor(self.warp_cols // 2, Float32)

        # The warp's panel of the code stages (all 16 rows of the half-tile
        # stage: the stage is already one half-tile) and of the A' stages
        # (its 16 rows, its panel's columns).
        sAq_panel = cute.local_tile(sAq, (16, panel_u16_cols), (0, col_block, None))
        sAp_panel = cute.local_tile(sAp, (16, panel_u16_cols), (row_quad, col_block, None))
        # One x4 per strip pair (``tiled_mma_u16``'s N tile).
        assert panel_u16_cols % _STRIP_PAIR_U16_COLS == 0
        a_copy_atom = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.Uint16
        )
        tiled_copy_aq = cute.make_tiled_copy_C(a_copy_atom, tiled_mma_u16)
        shared_code_partition = tiled_copy_aq.get_slice(lane).partition_S(sAq_panel)
        output_copy_atom = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4), cutlass.Uint16
        )
        tiled_copy_output = cute.make_tiled_copy_C(output_copy_atom, tiled_mma_u16)
        shared_output_partition = tiled_copy_output.get_slice(lane).partition_D(sAp_panel)

        # Scale groups: the thread's four code bytes per tile strip t sit in
        # group 2*t + ((lane >> 1) & 1); the scale-tile swizzle (sAs_layout)
        # XORs bits [3, 4] of that index (= t // 4) with a term that depends
        # only on the fragment row. Fold it into per-lane residues, one per
        # run of four strips of this warp's panel, so every scale load is
        # residue + immediate.
        scale_swizzle = (first_fragment_row >> self.scale_swz_shift) & self.scale_swz_mask
        scale_base = (lane >> 1) & 1
        first_run = (panel_strips // 4) * col_block
        scale_residues = [
            8 * ((first_run + run) ^ scale_swizzle) + scale_base for run in range(panel_strips // 4)
        ]
        # The plain twin is linear, so a lane's origin folds into the pointer
        # and a tile's loads are one stage offset plus immediates.
        lane_scales = [
            cute.make_tensor(
                sAs.iterator + cute.crd2idx((first_fragment_row, residue, 0), sAs.layout),
                sAs.layout,
            )
            for residue in scale_residues
        ]

        thr_t2r = tiled_t2r_noise.get_slice(thread_idx % WG_THREADS)
        panel_coords = thr_t2r.partition_D(cute.make_identity_tensor((64, self.bk_mma)))
        noise_rmem = cute.make_rmem_tensor(panel_coords[(None, None, 0)].shape, Float32)
        # Ld16x256b value i = pair + 2*row_half + 4*step (8-column steps).
        assert cute.size(panel_coords) == 4 * (self.bk_mma // 8)

        self._stage_row_scales(globals_, shared, coords, mE1, mKey, sE1B, consumer_warp)
        row_0 = 16 * row_quad + first_fragment_row
        alpha_pairs = (sAlpha[row_0], sAlpha[row_0 + 8])
        beta_pairs = (sBeta[row_0], sBeta[row_0 + 8])
        strip_pairs = (sStrip[row_0], sStrip[row_0 + 8])

        tCtNoiseBase, tCtPeel = self._retrieve_tmem_views(
            tmem, tCtNoise_fake, tCtPeel_fake, noise_cols
        )

        if cutlass.const_expr(self.ksplit == 1):
            self._write_e1_peel_rows(
                sE1, sBeta, mPeel, row_block, thread_idx, self.peel_row_threads
            )

        # The pipeline states start from a per-thread zero: ptxas then keeps
        # them in vector registers, where the per-tile stage offsets of the
        # smem addresses fold into one IMAD each; from a constant start it
        # makes them uniform and copies each offset to a vector register
        # before every ldmatrix/stmatrix.
        zero = i32(_opaque_u32(0))
        # A producer starts on phase 1 (its empty barriers begin released).
        write_state = pipeline.PipelineState(self.out_stages, zero, zero, zero + 1)
        # The MMA warp issues panel p of tile t into acc slot nblk*t + p
        # (see _issue_noise_umma); the panel's column-part groups each read
        # their columns of that slot and release it.
        acc_read = pipeline.PipelineState(
            self.acc_stages,
            i32(panel),
            i32(panel % self.acc_stages),
            i32((panel // self.acc_stages) % 2),
        )
        # The direct orientation always runs the tile-granular A pipe.
        a_read = pipeline.PipelineState(self.a_pipe_stages, zero, zero, zero)
        for tile_index in cutlass.range(tile_count, unroll=1):
            # This warp's panel of its half-tile's codes -- issued before
            # the TMEM wait so the ldmatrix latency hides under it.
            a_pipe.consumer_wait(a_read)
            stage = self._load_a_codes(
                a_pipe,
                tile_index,
                row_quad,
                tiled_copy_aq,
                shared_code_partition,
                code_words,
                tile_stage=a_read.index,
            )
            acc_pipe.consumer_wait(acc_read)
            cute.copy(
                tiled_t2r_noise,
                thr_t2r.partition_S(tCtNoiseBase[((None, None), 0, 0, acc_read.index)])[
                    (None, None, col_part)
                ],
                noise_rmem,
            )
            # The decode does not depend on the noise: it runs in the
            # shadow of the TMEM load, between its issue and its wait.
            # The tcgen05 fence pins the load's issue here (ptxas would
            # otherwise sink it to the wait to shorten the 64-register
            # live range); the wait below is where the pack may start.
            _tcgen05_issue_fence()
            self._open_a_panel(lane_scales, stage, code_words, a_words)
            cute.arch.fence_view_async_tmem_load()
            acc_pipe.consumer_release(acc_read)
            # Pack the panel's noise: step 2s (+1) of the panel is the lo
            # (hi) code pair of panel strip s.
            for s in cutlass.range_constexpr(panel_strips):
                for pair in cutlass.range_constexpr(2):
                    for row_half in cutlass.range_constexpr(2):
                        i = 4 * (2 * s + pair) + 2 * row_half
                        word = row_half + 2 * (pair + 2 * s)
                        noise_words[2 * word] = noise_rmem[i]
                        noise_words[2 * word + 1] = noise_rmem[i + 1]
            self._quantize_fragment(
                noise_words,
                a_words,
                quantized_words,
                alpha_pairs,
                beta_pairs,
                strip_pairs,
            )
            a_pipe.consumer_release(a_read)
            a_read = _advanced(a_read, 1)
            # The A' stage is needed only by the stmatrix below, so its
            # acquire sits after the quantize chain.
            output_pipe.producer_acquire(write_state)
            cute.copy(
                tiled_copy_output,
                tiled_copy_output.retile(quantized_words)[(None, 0, None)],
                shared_output_partition[(None, 0, None, write_state.index)],
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            output_pipe.producer_commit(write_state)
            write_state = _advanced(write_state, 1)
            acc_read = _advanced(acc_read, self.nblk)

        self._finalize_consumer(
            globals_, shared, coords, tiled_t2r_peel, tCtPeel, peel_done, partials
        )

    @cute.jit
    def _scatter_pad_record(self, record, keys, routing, codes, scales, stats, lane):
        """Copy a staged pad record into its destinations ahead of this CTA's
        A loads: the async-proxy fence orders the code and scale tails before
        the TMA reads them."""
        for dst, first_word in (
            (keys, 0),
            (routing, _PAD_ROUTING_WORD),
            (codes, _PAD_CODES_WORD),
            (scales, _PAD_SCALES_WORD),
            (stats, _PAD_STATS_WORD),
        ):
            if lane < cute.size(dst):
                dst[lane] = record[first_word + lane]
        cute.arch.fence_acq_rel_gpu()
        cute.arch.fence_proxy("async.global")
        cute.arch.sync_warp()

    @cute.jit
    def _open_a_panel(
        self,
        lane_scales,
        shared_stage,
        code_words,
        a_words,
    ):
        """``_open_a_fragment`` over the warp's ``warp_cols`` columns of the
        row-split fragment: panel strip ``s`` uses scale group
        ``residue[s//4] + 2*(s%4)`` (the swizzle fold, see the caller), read
        through ``lane_scales[s//4]``, the scale stages offset to the lane's
        (fragment row, residue) origin."""
        code_u32 = cute.recast_tensor(code_words, cutlass.Uint32)
        for s in cutlass.range_constexpr(self.warp_cols // 16):
            for row_half in cutlass.range_constexpr(2):
                scale = cutlass.Uint32(
                    lane_scales[s // 4][(8 * row_half, 2 * (s % 4), shared_stage)]
                )
                word32 = code_u32[row_half + 2 * s]
                a_words[row_half + 2 * (0 + 2 * s)] = _bias_codes(word32)
                a_words[row_half + 2 * (1 + 2 * s)] = scale

    @cute.jit
    def _make_smem_layouts(
        self, tiled_mma_noise, tiled_mma_peel, tiler_noise, tiler_peel, a_stage_count
    ):
        """The staged shared-memory layouts: A codes and scales, F1, E1, F2
        and the three views of A'."""
        bk = self.bk
        out_stages, factor_stages = self.out_stages, self.factor_stages
        f8 = cutlass.Float8E4M3FN
        u16 = cutlass.Uint16
        # A codes/scales staging (opened in registers).
        sAq_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, (16, 16, bk // 2), u16, a_stage_count
        )
        # Group scales: a (16, bk/8) u16 half-tile per stage, TMA-swizzled at
        # the row width (64 B at bk=256, 32 B at bk=128). The opener's
        # per-warp scale load touches eight fragment rows at that stride,
        # which unswizzled fall on two banks (a 4-way conflict); the
        # swizzle spreads them over eight.
        scale_row_bytes = 2 * bk // BLOCK_SCALE_GROUP
        assert scale_row_bytes in (32, 64)
        sAs_layout = cute.tile_to_shape(
            make_smem_layout_atom(
                SmemLayoutAtomKind.K_SW64 if scale_row_bytes == 64 else SmemLayoutAtomKind.K_SW32,
                u16,
            ),
            (16, bk // BLOCK_SCALE_GROUP, a_stage_count),
            order=(0, 1, 2),
        )
        # UMMA operand layouts. In the direct topology E1 is the noise A
        # operand and the F1 panels are B; both byte images match the
        # transposed orientation's (K-major (rows|panel, 32) tiles).
        if cutlass.const_expr(self.direct):
            sF1_layout = sm100_utils.make_smem_layout_b(
                tiled_mma_noise, tiler_noise, f8, self.nblk * factor_stages
            )
            sE1B_layout = sm100_utils.make_smem_layout_a(tiled_mma_noise, tiler_noise, f8, 1)
        else:
            sF1_layout = sm100_utils.make_smem_layout_a(
                tiled_mma_noise, tiler_noise, f8, self.nblk * factor_stages
            )
            sE1B_layout = sm100_utils.make_smem_layout_b(tiled_mma_noise, tiler_noise, f8, 1)
        sF2_layout = sm100_utils.make_smem_layout_b(tiled_mma_peel, tiler_peel, f8, factor_stages)
        # A' uses the K-major SWIZZLE_128B atom (16-byte chunks of each
        # 128-byte row XOR-permuted by r % 8), seen through three views: the
        # peel UMMA's (64-row M extent), the TMA store's (rows x 128 B boxes,
        # full 32-byte sectors) and the stmatrix writers' u16 twin. Pad rows
        # (rows..63) are never written; they feed only ignored accumulator rows.
        sAp_layout = sm100_utils.make_smem_layout_a(tiled_mma_peel, tiler_peel, f8, out_stages)
        sAp_store_layout = cute.make_composed_layout(
            make_smem_layout_atom(SmemLayoutAtomKind.K_SW128, f8).inner,
            0,
            cute.make_layout(
                ((8, self.rows // 8), (128, bk // 128), out_stages),
                stride=(
                    (128, 1024),
                    (1, self.rows * 128 if self.pad_only else 8192),
                    (self.rows if self.pad_only else 64) * bk,
                ),
            ),
        )
        # Pointer swizzles are byte-addressed in the DSL (the u16 and f8
        # SW128 atoms share S<3,4,3>), so the u16 twin keeps the f8 swizzle
        # over the element-recast strides.
        sApU16_layout = cute.make_composed_layout(
            sAp_store_layout.inner, 0, cute.recast_layout(16, 8, sAp_store_layout).outer
        )
        return (
            sAq_layout,
            sAs_layout,
            sF1_layout,
            sE1B_layout,
            sF2_layout,
            sAp_layout,
            sAp_store_layout,
            sApU16_layout,
        )

    # -- launch -------------------------------------------------------------

    @cute.jit
    def __call__(
        self,
        mAqCodes: cute.Tensor,  # (m, k) i8: committed activation codes blob
        mAs: cute.Tensor,  # (m, k/8) bf16: committed group-scales blob
        mAlpha: cute.Tensor,  # (m,) bf16 out
        mBeta: cute.Tensor,  # (m,) bf16 out
        mE1: cute.Tensor,  # (m*r,) e4m3 flat out
        mF1e4: cute.Tensor,  # (k, 2r) s8 view: zero-padded e4m3 F1 (pack_noise_factor)
        mF2: cute.Tensor,  # (r, k) e4m3: original codes
        mAp: cute.Tensor,  # (m, k) e4m3 out
        mPeel: cute.Tensor,  # (m, 2r) bf16 out
        mPart: cute.Tensor,  # (ksplit, m, r) f32 scratch (dummy if ksplit == 1)
        mKey: cute.Tensor,  # (8,) u32: cA
        mStat: cute.Tensor,  # (2*m*k/512,) f32: commit per-chunk (ssq, absmax)
        mCnt: cute.Tensor,  # (m/rows,) i32 peel counters (dummy when ksplit == 1)
        stream,
        # The pad-record scatter (``pad_only``), all u32 words: the record,
        # then its destinations a_keys, HR || HO, and the last row's codes,
        # scales and stats tails.
        mPadRecord: cute.Tensor | None = None,
        mPadKeys: cute.Tensor | None = None,
        mPadRouting: cute.Tensor | None = None,
        mPadCodes: cute.Tensor | None = None,
        mPadScales: cute.Tensor | None = None,
        mPadStats: cute.Tensor | None = None,
    ):
        m, k = mAqCodes.shape
        # Static chunk count for the batched stats combine (k is a
        # trace-time int: the compile cache is keyed on (m, k)).
        self.stats_chunks = k // 512
        bk, ks = self.bk, self.ksplit
        row_halves = self.rows // HALF_TILE_ROWS
        f8 = cutlass.Float8E4M3FN
        u16 = cutlass.Uint16

        # -- tcgen05 tiled MMAs (the only MMA atoms the kernel executes) --
        tiled_mma_noise = sm100_utils.make_trivial_tiled_mma(
            f8,
            f8,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (64, 128) if self.direct else (self.bk_mma, self.rows),
        )
        tiled_mma_peel = sm100_utils.make_trivial_tiled_mma(
            f8,
            f8,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (64, R),
        )
        tiler_noise = (64, 128, 32) if self.direct else (self.bk_mma, self.rows, 32)
        tiler_peel = (64, R, bk)

        # -- layout scaffolding (issues no MMA; see module docstring) --
        op16 = cute.nvgpu.warp.MmaF16BF16Op(cutlass.Float16, Float32, (16, 8, 16))
        tiled_mma_n = cute.make_tiled_mma(
            op16,
            (1, self.tile_group_warps, 1),
            permutation_mnk=(
                None,
                _noise_n_permutation(self.tile_group_warps),
                None,
            ),
        )
        # Direct orientation: one warp's atom over its column part of a
        # 16-row half-tile (``warp_cols`` columns, not every column). The
        # N tile is a strip pair (same value order), so the code and A'
        # moves are one x4 per pair.
        tiled_mma_u16 = cute.make_tiled_mma(
            op16,
            (1, 1, 1) if self.direct else (1, self.tile_group_warps, 1),
            permutation_mnk=(None, _STRIP_PAIR_U16_COLS, None) if self.direct else None,
        )

        a_stage_count = self._a_stage_count(k)

        (
            sAq_layout,
            sAs_layout,
            sF1_layout,
            sE1B_layout,
            sF2_layout,
            sAp_layout,
            sAp_store_layout,
            sApU16_layout,
        ) = self._make_smem_layouts(
            tiled_mma_noise, tiled_mma_peel, tiler_noise, tiler_peel, a_stage_count
        )

        def _tma_load(tensor, smem_layout_staged, tile_shape):
            return cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                tensor,
                cute.slice_(smem_layout_staged, (None, None, 0)),
                tile_shape,
            )

        mAqScales = cute.make_tensor(cute.recast_ptr(mAs.iterator, dtype=u16), mAs.layout)
        mAqCodesU16 = cute.make_tensor(
            cute.recast_ptr(mAqCodes.iterator, dtype=u16),
            cute.make_layout((m, k // 2), stride=(k // 2, 1)),
        )
        mApE4 = cute.make_tensor(
            cute.recast_ptr(mAp.iterator, dtype=f8),
            cute.make_layout((m, k), stride=(mAp.stride[0], 1)),
        )
        # Recast the int8 view to its real e4m3 element type.
        mF1e4 = cute.make_tensor(
            cute.recast_ptr(mF1e4.iterator, dtype=f8),
            cute.make_layout((k, PACKED_NOISE_K), stride=(PACKED_NOISE_K, 1)),
        )

        # The tile pipe stages a tile's half-tiles in consecutive stages, so
        # one TMA box per blob fills them all: the load view folds the
        # half-tile index into the row mode.
        if cutlass.const_expr(self.a_tile_load):
            sAq_load_layout = _tile_load_layout(sAq_layout, row_halves, self.a_pipe_stages)
            sAs_load_layout = _tile_load_layout(sAs_layout, row_halves, self.a_pipe_stages)
            # A TMA box spans only the global tensor's own modes, so split the
            # code blob's rows into half-tiles and its columns into 128-byte
            # swizzle rows: the tile's smem image then is a single 4-D box.
            code_atom_cols = cute.size(sAq_layout.outer, mode=[1, 0])
            mAqCodesU16 = cute.make_tensor(
                mAqCodesU16.iterator,
                cute.make_layout(
                    (
                        (HALF_TILE_ROWS, m // HALF_TILE_ROWS),
                        (code_atom_cols, k // 2 // code_atom_cols),
                    ),
                    stride=((k // 2, HALF_TILE_ROWS * k // 2), (1, code_atom_cols)),
                ),
            )
        else:
            sAq_load_layout, sAs_load_layout = sAq_layout, sAs_layout
        tma_aq, tma_taq = _tma_load(mAqCodesU16, sAq_load_layout, (self.a_load_rows, bk // 2))
        tma_as, tma_tas = _tma_load(
            mAqScales, sAs_load_layout, (self.a_load_rows, bk // BLOCK_SCALE_GROUP)
        )

        if cutlass.const_expr(self.direct):
            tma_f1, tma_tf1 = cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
                self._f1_tma_view(mF1e4, k),
                cute.slice_(sF1_layout, (None, None, None, 0)),
                tiler_noise,
                tiled_mma_noise,
            )
        else:
            tma_f1, tma_tf1 = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
                mF1e4,
                cute.slice_(sF1_layout, (None, None, None, 0)),
                tiler_noise,
                tiled_mma_noise,
            )
        tma_f2, tma_tf2 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mF2,
            cute.slice_(sF2_layout, (None, None, None, 0)),
            tiler_peel,
            tiled_mma_peel,
        )
        tma_q, tma_tq = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mApE4,
            cute.slice_(sAp_store_layout, (None, None, 0)),
            (self.rows, bk),
        )

        f1_slot_bytes = cute.size_in_bytes(f8, cute.slice_(sF1_layout, (None, None, None, 0)))
        f2_slot_bytes = cute.size_in_bytes(f8, cute.slice_(sF2_layout, (None, None, None, 0)))
        factor_tx_bytes = self.nblk * f1_slot_bytes
        f2_tx_bytes = f2_slot_bytes
        a_tile_bytes = cute.size_in_bytes(
            u16, cute.slice_(sAq_layout, (None, None, 0))
        ) + cute.size_in_bytes(u16, cute.slice_(sAs_layout, (None, None, 0)))

        SharedStorage = self.shared_storage_type(k)
        operand_cosizes = {
            "sE1B": cute.cosize(sE1B_layout),
            "sAq": cute.cosize(sAq_layout),
            "sAs": cute.cosize(sAs_layout),
            "sF1": cute.cosize(sF1_layout),
        }
        if cutlass.const_expr(not self.pad_only):
            operand_cosizes["sF2"] = cute.cosize(sF2_layout)
        assert operand_cosizes == self._operand_elems(k), operand_cosizes

        self.a_stage_count = a_stage_count
        self.shared_storage = SharedStorage
        assert SharedStorage.size_in_bytes() <= _SMEM_CAPACITY_BYTES, (
            f"smem overflow: {SharedStorage.size_in_bytes()} bytes"
        )

        grid = (ks, m // self.rows, 1)
        self.kernel(
            tma_aq,
            tma_taq,
            tma_as,
            tma_tas,
            tma_f1,
            tma_tf1,
            tma_f2,
            tma_tf2,
            tma_q,
            tma_tq,
            mAlpha,
            mBeta,
            mE1,
            mPeel,
            mPart,
            mKey,
            mStat,
            mCnt,
            tiled_mma_noise,
            tiled_mma_peel,
            tiled_mma_n,
            tiled_mma_u16,
            sAq_layout,
            sAs_layout,
            sAq_load_layout,
            sAs_load_layout,
            sF1_layout,
            sE1B_layout,
            sF2_layout,
            sAp_layout,
            sApU16_layout,
            sAp_store_layout,
            factor_tx_bytes,
            f2_tx_bytes,
            a_tile_bytes,
            mPadRecord,
            mPadKeys,
            mPadRouting,
            mPadCodes,
            mPadScales,
            mPadStats,
        ).launch(
            grid=grid,
            block=[self.consumer_threads + 96, 1, 1],
            cluster=[self.cluster_ks, 1, 1] if self.cluster_ks > 1 else None,
            stream=stream,
            use_pdl=True,
            # Without the bound ptxas trades the rows<64 consumer's loop
            # instructions for registers to fit several CTAs; shared memory
            # sets the residency. The direct kernel launches without it.
            min_blocks_per_mp=0 if self.direct else 1,
        )

    @cute.jit
    def _make_pipelines(
        self,
        storage,
        factor_tx_bytes: cutlass.Constexpr,
        f2_tx_bytes: cutlass.Constexpr,
        a_tile_bytes: cutlass.Constexpr,
    ):
        """Create the kernel's mbarrier pipelines (init deferred to the
        caller's ``pipeline_init_arrive``)."""
        row_halves = self.rows // HALF_TILE_ROWS
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        consumer_warpgroup = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.tile_group_threads
        )
        # Acc-stage releases: in the direct orientation the panel's
        # col_split 128-thread consumer groups own each stage. On the
        # transposed path the group for a tile releases its stage.
        acc_consumer = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            WG_THREADS * self.col_split if self.direct else self.tile_group_threads,
        )
        # A-stage releases (TMA-async releases arrive once per calling
        # warp): one per consumer warp of the tile group.
        a_consumer = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.tile_group_warps)
        output_consumer = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
        mma_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)

        factor_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.factor_mbar.data_ptr(),
            num_stages=self.factor_stages,
            producer_group=producer_group,
            consumer_group=mma_group,
            tx_count=factor_tx_bytes,
            defer_sync=True,
        )
        f2_pipe = None
        if cutlass.const_expr(not self.pad_only):
            f2_pipe = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.f2_mbar.data_ptr(),
                num_stages=self.factor_stages,
                producer_group=producer_group,
                consumer_group=mma_group,
                tx_count=f2_tx_bytes,
                defer_sync=True,
            )
        a_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=self.a_pipe_stages if self.a_tile_pipe else self.a_stage_count,
            producer_group=producer_group,
            consumer_group=a_consumer,
            tx_count=(row_halves * a_tile_bytes) if self.a_tile_pipe else a_tile_bytes,
            defer_sync=True,
        )
        # The A' stages have two readers, the TMA store (output warp) and the
        # peel UMMA (MMA warp). In the direct orientation the peel pipe is a
        # view of the output pipe's barrier array (``_umma_reader_view``):
        # both readers wait on its full barriers and release its empty ones
        # (the output warp's per-thread arrivals plus one UMMA commit), so the
        # consumers acquire and commit each stage once. The transposed
        # consumer keeps a barrier array per pipe: sharing one there costs
        # ptxas the registers that hold its loop-invariant staging addresses.
        if cutlass.const_expr(self.direct):
            output_readers = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, output_consumer.size + mma_group.size
            )
        else:
            output_readers = output_consumer
        output_pipe = pipeline.PipelineAsync.create(
            barrier_storage=storage.output_mbar.data_ptr(),
            num_stages=self.out_stages,
            producer_group=consumer_warpgroup,
            consumer_group=output_readers,
            defer_sync=True,
        )
        if cutlass.const_expr(self.pad_only):
            peel_pipe = None
        elif cutlass.const_expr(self.direct):
            peel_pipe = _umma_reader_view(output_pipe)
        else:
            peel_pipe = pipeline.PipelineAsyncUmma.create(
                barrier_storage=storage.peel_mbar.data_ptr(),
                num_stages=self.out_stages,
                producer_group=consumer_warpgroup,
                consumer_group=mma_group,
                defer_sync=True,
            )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=mma_group,
            consumer_group=acc_consumer,
            defer_sync=True,
        )
        peel_done = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.peel_done_mbar.data_ptr(),
            num_stages=1,
            producer_group=mma_group,
            consumer_group=consumer_warpgroup,
            defer_sync=True,
        )
        return factor_pipe, f2_pipe, a_pipe, output_pipe, peel_pipe, acc_pipe, peel_done

    @cute.jit
    def _make_tmem_layouts(self, tiled_mma_noise, tiled_mma_peel):
        """The TMEM accumulator layouts and their TMEM -> register copies.

        Returns the noise and peel accumulator layouts, the noise columns
        (the peel accumulator's offset), the allocation size and the noise
        and peel copies.
        """
        # TMEM accumulators: noise (2 stages x nblk column blocks) + peel.
        if cutlass.const_expr(self.direct):
            # The interleaved M=64 fragment has no derivable stage stride
            # (make_fragment_C leaves it dynamic), so stage the one-slot
            # layout by hand: one bk_mma-column panel per stage.
            acc_shape_noise = tiled_mma_noise.partition_shape_C((64, 128))
            fake_one = tiled_mma_noise.make_fragment_C(cute.append(acc_shape_noise, 1))
            tCtNoise_fake = cute.make_tensor(
                fake_one.iterator,
                cute.make_layout(
                    (*fake_one.layout.shape[:3], self.acc_stages),
                    stride=(*fake_one.layout.stride[:3], 128),
                ),
            )
            noise_cols = 128 * self.acc_stages
        else:
            acc_shape_noise = tiled_mma_noise.partition_shape_C((self.bk_mma, self.rows))
            noise_slots = self.acc_stages * self.nblk
            tCtNoise_fake = tiled_mma_noise.make_fragment_C(
                cute.append(acc_shape_noise, noise_slots)
            )
            noise_cols = compute_tmem_cols_from_layout(tCtNoise_fake.layout, Float32)
        acc_shape_peel = tiled_mma_peel.partition_shape_C((64, R))
        tCtPeel_fake = tiled_mma_peel.make_fragment_C(cute.append(acc_shape_peel, 1))
        peel_cols = compute_tmem_cols_from_layout(tCtPeel_fake.layout, Float32)
        if cutlass.const_expr(self.pad_only):
            peel_cols = 0
        total_cols = max(32, 1 << (int(noise_cols) + int(peel_cols) - 1).bit_length())

        if cutlass.const_expr(self.direct):
            # 16-dp loads: the M=64 accumulator interleaves rows into lane
            # quads (row r -> lane r%16 + 32*(r//16)), so warp w's quad holds
            # rows 16w..16w+15 -- exactly its A half-tile's rows. One
            # repetition covers eight columns; a warp loads its warp_cols.
            tiled_t2r_noise = tcgen05.make_tmem_copy(
                cute.make_copy_atom(
                    tcgen05.Ld16x256bOp(tcgen05.Repetition(16 // self.col_split)), Float32
                ),
                tCtNoise_fake[((None, None), 0, 0, 0)],
            )
        else:
            tiled_t2r_noise = tcgen05.make_tmem_copy(
                cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(self.rows)), Float32),
                tCtNoise_fake[((None, None), 0, 0, 0)],
            )
        # 16x256b: a thread's values pair up as adjacent columns of a row
        # (``_finalize_peel_sm100`` stores them as bf16x2 words); one
        # repetition covers eight columns.
        tiled_t2r_peel = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition(R // 8)), Float32),
            tCtPeel_fake[((None, None), 0, 0, 0)],
        )
        return tCtNoise_fake, tCtPeel_fake, noise_cols, total_cols, tiled_t2r_noise, tiled_t2r_peel

    # noqa C901: warp-role dispatch; the branches are the topology.
    @cute.kernel
    def kernel(  # noqa: C901
        self,
        tma_aq: cute.CopyAtom,
        mAqCodes: cute.Tensor,
        tma_as: cute.CopyAtom,
        mAqScales: cute.Tensor,
        tma_f1: cute.CopyAtom,
        mF1e4: cute.Tensor,
        tma_f2: cute.CopyAtom,
        mF2: cute.Tensor,
        tma_q: cute.CopyAtom,
        mAp: cute.Tensor,
        mAlpha: cute.Tensor,
        mBeta: cute.Tensor,
        mE1: cute.Tensor,
        mPeel: cute.Tensor,
        mPart: cute.Tensor,
        mKey: cute.Tensor,
        mStat: cute.Tensor,
        mCnt: cute.Tensor,
        tiled_mma_noise: cute.TiledMma,
        tiled_mma_peel: cute.TiledMma,
        tiled_mma_n: cute.TiledMma,
        tiled_mma_u16: cute.TiledMma,
        sAq_layout: cute.ComposedLayout,
        sAs_layout: cute.ComposedLayout,
        sAq_load_layout: cute.ComposedLayout,
        sAs_load_layout: cute.ComposedLayout,
        sF1_layout: cute.ComposedLayout,
        sE1B_layout: cute.ComposedLayout,
        sF2_layout: cute.ComposedLayout,
        sAp_layout: cute.ComposedLayout,
        sApU16_layout: cute.ComposedLayout,
        sAp_store_layout: cute.ComposedLayout,
        factor_tx_bytes: cutlass.Constexpr,
        f2_tx_bytes: cutlass.Constexpr,
        a_tile_bytes: cutlass.Constexpr,
        mPadRecord: cute.Tensor | None = None,
        mPadKeys: cute.Tensor | None = None,
        mPadRouting: cute.Tensor | None = None,
        mPadCodes: cute.Tensor | None = None,
        mPadScales: cute.Tensor | None = None,
        mPadStats: cute.Tensor | None = None,
    ):
        bk, ks = self.bk, self.ksplit
        cluster_ks = self.cluster_ks
        row_halves = self.rows // HALF_TILE_ROWS

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.producer_warp:
            self._prefetch_tma_descriptors(tma_aq, tma_as, tma_f1, tma_f2, tma_q)

        k_slice, row_block, _ = cute.arch.block_idx()
        thread_idx, _, _ = cute.arch.thread_idx()
        lane = thread_idx % 32
        # With a zero-filled input, the nonce tail lives in A's last row and last k
        # columns, so exactly one CTA has nonzero A data; every other CTA
        # substitutes the zero-group opened value and never touches A.
        if cutlass.const_expr(self.pad_only):
            _, row_blocks, _ = cute.arch.grid_dim()
            has_last_row = row_block == row_blocks - 1
            has_a = (k_slice == ks - 1) & has_last_row
        else:
            has_last_row = cutlass.Boolean(True)
            has_a = cutlass.Boolean(True)
        # A scattered pad record's stats pair: the last row's, read from the
        # record because the scatter writes the plane's copy concurrently.
        pad_stats = None
        if cutlass.const_expr(self.pad_only):
            pad_stats = cute.make_tensor(
                cute.recast_ptr(mPadRecord.iterator + _PAD_STATS_WORD, dtype=Float32),
                cute.make_layout(2),
            )

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=_NamedBarrier.TMEM_PTR,
            num_threads=32 * (self.consumer_warps + 1),  # consumer warps + MMA warp
        )
        tmem = cutlass.utils.TmemAllocator(
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp,
        )

        factor_pipe, f2_pipe, a_pipe, output_pipe, peel_pipe, acc_pipe, peel_done = (
            self._make_pipelines(storage, factor_tx_bytes, f2_tx_bytes, a_tile_bytes)
        )
        part_mbar = storage.part_mbar.data_ptr()
        if cutlass.const_expr(cluster_ks > 1):  # noqa: SIM102 (trace-time guard)
            if warp_idx == self.mma_warp:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(part_mbar, 1)
        # With a k-slice cluster the init sync spans it, so no peer's
        # partial store reaches ``part_mbar`` before its init.
        pipeline_init_arrive(cluster_shape_mn=(cluster_ks, 1), is_relaxed=True)

        sAq = storage.sAq.get_tensor(sAq_layout.outer, swizzle=sAq_layout.inner)
        # Plain-strided twin of the scale tile for the opener, which folds
        # the swizzle into its group indices once per lane (see
        # _open_a_fragment_sm100) instead of per load.
        sAsPlain = storage.sAs.get_tensor(
            cute.make_layout(
                (16, self.scale_groups, cute.size(sAs_layout, mode=[2])),
                stride=(self.scale_groups, 1, 16 * self.scale_groups),
            )
        )
        sF1 = storage.sF1.get_tensor(sF1_layout.outer, swizzle=sF1_layout.inner)
        sE1B = storage.sE1B.get_tensor(sE1B_layout.outer, swizzle=sE1B_layout.inner)
        # A pad plane's stub F2 buffer: the consumers' shared bundle carries it.
        sF2 = storage.sF2.get_tensor(cute.make_layout(4))
        sApE4 = None
        if cutlass.const_expr(not self.pad_only):
            sF2 = storage.sF2.get_tensor(sF2_layout.outer, swizzle=sF2_layout.inner)
            sApE4 = storage.sAp.get_tensor(sAp_layout.outer, swizzle=sAp_layout.inner)
        sApU16 = storage.sAp.get_tensor(
            sApU16_layout.outer, swizzle=sApU16_layout.inner, dtype=cutlass.Uint16
        )
        sApStore = storage.sAp.get_tensor(sAp_store_layout.outer, swizzle=sAp_store_layout.inner)

        sNoise = storage.sNoise.get_tensor(
            cute.make_layout((self.rows, bk), stride=(bk + _NOISE_SKEW_ELEMS, 1))
        )
        sE1 = storage.sE1.get_tensor(cute.make_layout((16, R, row_halves), stride=(R, 1, 16 * R)))
        sAlpha = storage.sAlpha.get_tensor(cute.make_layout(self.rows))
        sBeta = storage.sBeta.get_tensor(cute.make_layout(self.rows))
        sStrip = storage.sStrip.get_tensor(cute.make_layout(self.rows))
        completion_flag = storage.sCompletion.get_tensor(cute.make_layout(4))
        sPart = storage.sPart.get_tensor(
            cute.make_layout(cluster_ks * self.rows * R if cluster_ks > 1 else 4)
        )

        gAq = cute.local_tile(mAqCodes, (self.a_load_rows, bk // 2), (None, None))
        gAs = cute.local_tile(mAqScales, (self.a_load_rows, bk // BLOCK_SCALE_GROUP), (None, None))
        sAqLoad = storage.sAq.get_tensor(sAq_load_layout.outer, swizzle=sAq_load_layout.inner)
        sAsLoad = storage.sAs.get_tensor(sAs_load_layout.outer, swizzle=sAs_load_layout.inner)
        gAp = cute.local_tile(mAp, (self.rows, bk), (None, None))
        gF1 = cute.local_tile(mF1e4, (self.bk_mma, PACKED_NOISE_K), (None, 0))
        gF2 = cute.local_tile(mF2, (R, bk), (0, None))  # (r, bk, kt)

        total_k_tiles = cute.size(gAp, mode=[3])
        tile_count = total_k_tiles // ks
        first_k_tile = k_slice * tile_count
        first_row_half = row_block * row_halves

        cta_layout = cute.make_layout(1)
        tAsAq, tAgAq = cpasync.tma_partition(
            tma_aq, 0, cta_layout, cute.group_modes(sAqLoad, 0, 2), cute.group_modes(gAq, 0, 2)
        )
        tAsAs, tAgAs = cpasync.tma_partition(
            tma_as, 0, cta_layout, cute.group_modes(sAsLoad, 0, 2), cute.group_modes(gAs, 0, 2)
        )
        tFsF1, tFgF1 = cpasync.tma_partition(
            tma_f1,
            0,
            cta_layout,
            cute.group_modes(sF1, 0, 3),
            cute.group_modes(gF1, 0, 2),
        )
        tFsF2, tFgF2 = None, None
        if cutlass.const_expr(not self.pad_only):
            tFsF2, tFgF2 = cpasync.tma_partition(
                tma_f2,
                0,
                cta_layout,
                cute.group_modes(sF2, 0, 3),
                cute.group_modes(gF2, 0, 2),
            )
        tQsQ, tQgQ = cpasync.tma_partition(
            tma_q,
            0,
            cta_layout,
            cute.group_modes(sApStore, 0, 2),
            cute.group_modes(gAp, 0, 2),
        )

        tCtNoise_fake, tCtPeel_fake, noise_cols, total_cols, tiled_t2r_noise, tiled_t2r_peel = (
            self._make_tmem_layouts(tiled_mma_noise, tiled_mma_peel)
        )

        pipeline_init_wait(cluster_shape_mn=(cluster_ks, 1))

        # Programmatic dependent launch: everything above touches only this CTA's
        # shared memory, mbarriers and parameters. Every warp waits before its first
        # global access (the L2 prefetch is a hint), and the TMEM alloc stays after
        # the wait; the dependent grid is released at once.
        if warp_idx == self.producer_warp:
            self._prefetch_first_tile(
                tma_aq,
                tma_as,
                tma_f1,
                tma_f2,
                tAgAq,
                tAgAs,
                tFgF1,
                tFgF2,
                first_row_half,
                first_k_tile,
                tile_count,
            )
        elif warp_idx < self.producer_warp:
            self._prefetch_row_inputs(mStat, mKey, row_block, thread_idx, self.consumer_threads)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        if warp_idx == self.producer_warp:
            if cutlass.const_expr(self.pad_only):  # noqa: SIM102
                # The record's tails sit in the k-slice this CTA alone reads.
                if has_a:
                    self._scatter_pad_record(
                        mPadRecord, mPadKeys, mPadRouting, mPadCodes, mPadScales, mPadStats, lane
                    )
            self._run_producer_warp(
                tma_aq,
                tma_as,
                tma_f1,
                tma_f2,
                tAsAq,
                tAgAq,
                tAsAs,
                tAgAs,
                tFsF1,
                tFgF1,
                tFsF2,
                tFgF2,
                factor_pipe,
                f2_pipe,
                a_pipe,
                first_row_half,
                first_k_tile,
                tile_count,
                has_a,
            )
        elif warp_idx == self.output_warp:
            self._run_output_warp(
                tma_q,
                tQsQ,
                tQgQ,
                mE1,
                mKey,
                sE1,
                sE1B,
                output_pipe,
                lane,
                k_slice,
                row_block,
                first_k_tile,
                tile_count,
            )
        elif warp_idx == self.mma_warp:
            # The (prologue-idle) MMA warp is the TMEM allocator, so the
            # alloc overlaps the consumer stats/E1 prologue. E1_READY is the
            # pointer's publication point; the end-of-kernel barrier below
            # fences every consumer's last TMEM read before the free.
            tmem.allocate(total_cols)
            tmem.relinquish_alloc_permit()
            if cutlass.const_expr(self.direct):
                tCrE1 = tiled_mma_noise.make_fragment_A(sE1B)
                tCrF1 = tiled_mma_noise.make_fragment_B(sF1)
            else:
                tCrF1 = tiled_mma_noise.make_fragment_A(sF1)
                tCrE1 = tiled_mma_noise.make_fragment_B(sE1B)
            tCrPa, tCrPb = None, None
            if cutlass.const_expr(not self.pad_only):
                tCrPa = tiled_mma_peel.make_fragment_A(sApE4)
                tCrPb = tiled_mma_peel.make_fragment_B(sF2)
            self._run_mma_warp(
                tiled_mma_noise,
                tiled_mma_peel,
                tCrF1,
                tCrE1,
                tCrPa,
                tCrPb,
                tmem,
                tCtNoise_fake,
                tCtPeel_fake,
                noise_cols,
                factor_pipe,
                f2_pipe,
                acc_pipe,
                peel_pipe,
                peel_done,
                tile_count,
            )
            tmem_alloc_barrier.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(Float32))
        elif warp_idx < self.producer_warp:
            consumer_globals = _ConsumerGlobals(mAlpha, mBeta, mPeel, mPart, mStat, mCnt)
            consumer_shared = _ConsumerShared(
                sAq, sAsPlain, sF1, sF2, sApU16, sE1, sAlpha, sBeta, completion_flag, sStrip
            )
            consumer_coords = _ConsumerCoords(
                thread_idx, lane, k_slice, row_block, tile_count, total_k_tiles
            )
            if cutlass.const_expr(self.direct):
                self._run_consumer_warpgroup_direct(
                    consumer_globals,
                    tiled_mma_u16,
                    consumer_shared,
                    mE1,
                    mKey,
                    sE1B,
                    tiled_t2r_noise,
                    tmem,
                    tCtNoise_fake,
                    tCtPeel_fake,
                    noise_cols,
                    tiled_t2r_peel,
                    a_pipe,
                    acc_pipe,
                    output_pipe,
                    peel_done,
                    consumer_coords,
                    (sPart, part_mbar),
                )
            else:
                self._run_consumer_warpgroup_sm100(
                    consumer_globals,
                    tiled_mma_n,
                    tiled_mma_u16,
                    consumer_shared,
                    mE1,
                    mKey,
                    sE1B,
                    sNoise,
                    tiled_t2r_noise,
                    tmem,
                    tCtNoise_fake,
                    tCtPeel_fake,
                    noise_cols,
                    tiled_t2r_peel,
                    a_pipe,
                    acc_pipe,
                    output_pipe,
                    peel_pipe,
                    peel_done,
                    consumer_coords,
                    has_a,
                    (sPart, part_mbar),
                    has_last_row,
                    pad_stats,
                )
            tmem_alloc_barrier.arrive()
