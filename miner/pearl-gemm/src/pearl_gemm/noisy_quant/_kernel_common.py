"""Architecture-neutral phases of the fused stats, noising, quantization, and peel kernel.

``_NoisyQuant`` is the base every family subclasses: the A staging and
decode, the TMA producer warp, the E1 / A'-store output warp, the packed
quantize chain, and the k-slice rendezvous. The TMEM-free topology SM90 and
SM120 share is ``_kernel_register_peel._NoisyQuantRegisterPeel``.
"""

import enum
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Float32
from quack.cute_dsl_utils import mlir_namedtuple

from ..protocol_constants import PACKED_NOISE_K, PEEL_COLS, STRIP_G, STRIP_G_SMALL_RMS, R
from ._quantization_ops import (
    _bias_codes,
    _e4m3x2_to_f16x2,
    _generate_noise_line,
    _quantize_word,
    _quantize_zero_word,
    _rndb,
    _scale_bits,
    _scale_chain,
    _strip_words,
)

WG_THREADS = 128
HALF_TILE_ROWS = 16  # A is staged and consumed in 16-row half-tiles
_OUT_STAGES = 2  # staged A' output tiles feeding the TMA store warp
_NOISE_SKEW_ELEMS = 16  # the f32 noise staging tile's per-row skew (bank spread)
_L2_LINE_BYTES = 128
_L2_LINE_FLOATS = _L2_LINE_BYTES * 8 // Float32.width
# The register-direct peel (SM90, SM120): four consumer warps, three of which
# publish their partials to warp 0.
_REGISTER_PEEL_WARPS = 4
_PEEL_PARTIAL_WARPS = _REGISTER_PEEL_WARPS - 1
# The register-direct peel's warp-level f16 atom (m16n8k16).
_PEEL_ATOM_MNK = (16, 8, 16)
_ATOM_N = _PEEL_ATOM_MNK[1]
_PEEL_STRIP_COLS = _PEEL_ATOM_MNK[2]  # one peel k-step = one 16-column A' strip
_C_FRAGMENT_VALUES = 4  # f32 values per thread per m16n8 C atom
# Per-thread peel accumulator of one 16-row half: 16 x R f32 over 32 lanes,
# published to the combining warp in float4 groups.
_PEEL_VALUES_PER_THREAD = 16 * R // 32
_PEEL_FRAGMENT_GROUPS = _PEEL_VALUES_PER_THREAD // _C_FRAGMENT_VALUES


def _noise_n_permutation(consumer_warps: int) -> cute.Layout:
    """The consumer fragment scaffolding's N permutation.

    Each warp owns 16 contiguous columns per ``16 * consumer_warps``-column
    group, with the instance pairs interleaved at 2-column granularity so a
    thread's four bytes per 16-column strip stay contiguous and its noise
    pairs stay column-adjacent. The quantize chain's word map is keyed to it.
    """
    return cute.make_layout((2, 4, consumer_warps, 2), stride=(1, 4, 16, 2))


class NoiseLoadMode(enum.StrEnum):
    """How a CTA stages its A k-slice in shared memory.

    ``RESIDENT`` retains the full slice, ``RING`` streams each half-tile once
    through bounded stages, and ``MERGED`` streams whole tiles through a ring
    as deep as the factor pipeline, with one handshake per tile.
    """

    RESIDENT = "resident"
    RING = "ring"
    MERGED = "merged"


class _NamedBarrier(enum.IntEnum):
    CONSUMER = 3
    E1_READY = 4
    TMEM_PTR = 5
    CONSUMER_G1 = 6


@mlir_namedtuple
class _ConsumerGlobals(NamedTuple):
    alpha: cute.Tensor
    beta: cute.Tensor
    peel: cute.Tensor
    partials: cute.Tensor
    stats: cute.Tensor
    counters: cute.Tensor


@mlir_namedtuple
class _ConsumerShared(NamedTuple):
    a_codes: cute.Tensor
    a_scales: cute.Tensor
    f1: cute.Tensor
    f2: cute.Tensor
    a_prime: cute.Tensor
    e1: cute.Tensor
    alpha: cute.Tensor
    beta: cute.Tensor
    completion: cute.Tensor
    strip: cute.Tensor


@mlir_namedtuple
class _ConsumerCoords(NamedTuple):
    thread: cutlass.Int32
    lane: cutlass.Int32
    k_slice: cutlass.Int32
    row_block: cutlass.Int32
    tile_count: cutlass.Int32
    total_k_tiles: cutlass.Int32


class _NoisyQuant:
    """Shared phases of the warp-specialized noising kernel at 16-row granularity.

    Subclasses set the warp topology (``consumer_warps``, ``consumer_threads``,
    ``n_group``, ``producer_warp``, ``output_warp``, ``e1_ready_threads``,
    ``nblk``) and implement ``_e1_operand_row``, the consumers and the launch.
    """

    # Consumer-side E1 overlaps the BLAKE3 prologue with the stats combine.
    _consumer_e1_enabled = True
    # ... at every ksplit; otherwise only at ksplit == 1.
    _consumer_e1_any_ksplit = False
    # Walk each row block's k-slice from offset row_block (``_slice_k_tile``).
    # Enabled on SM100; other families walk k-tiles in natural order.
    rotate_k_tiles = False
    # The producer stages each tile's A before its F1/F2 factor stages, so a
    # wait on a factor stage (F2 is held until the tile's peel) never delays
    # the HBM-bound A load behind it. SM100's direct orientation enables it;
    # the rest keep factors first.
    a_before_factors = False
    # On the tile pipe, load each blob's whole tile with one TMA box; the
    # family must build tile-spanning TMA views. Otherwise one per half-tile.
    tile_box_loads = False
    # Whether the committed device's quantizer reduces the row magnitude, and its strip g
    # (rows with alpha * l2 >= STRIP_SMALL_RMS, below it).
    _apply_strip = True
    _strip_g = (STRIP_G, STRIP_G_SMALL_RMS)
    # Whether the family's target has the sm_100 f32x2 add/mul/fma forms.
    _packed_f32 = False
    # The output warp shares each E1 row over several lanes when the row
    # block is narrower than the warp; the family's ``_e1_operand_row`` must
    # be a plain K slice.
    share_e1_rows = False
    # The SM100 pad-plane variant omits the peel. See ``_NoisyQuantSm100``.
    pad_only = False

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
        nonce_tail_only: bool = False,
        factor_stages: int = 0,
        row_base: int = 0,
    ):
        # bk == 64 would need an M=64 noise UMMA whose interleaved TMEM
        # fragment none of the t2r drain paths cover.
        assert bk in (128, 256)
        assert stages >= 2
        # F1/F2 ring depth; 0 ties it to the A ring's (``stages``). The
        # SM100 kernel runs a deeper factor ring; the register-peel
        # families keep the two rings in step.
        assert factor_stages == 0 or factor_stages >= 2
        self.factor_stages = factor_stages or stages
        assert 1 <= ksplit <= 32
        assert out_stages >= 2
        assert msg_base
        assert rows in (16, 32, 64)
        assert isinstance(load_mode, NoiseLoadMode)
        # In this variant, A is all zeros except the nonce tail in
        # its last row, so only the last (row_block, k_slice) CTA loads and
        # opens A; every other CTA substitutes the exact opened value of a
        # zero group, bf16(0 * s) == +0, without touching the blobs. The
        # caller owns the zero-outside-that-slice precondition.
        assert isinstance(nonce_tail_only, bool)
        self.nonce_tail_only = nonce_tail_only
        self.load_mode = load_mode
        self.rows = rows
        self.bk = bk
        self.stages = stages
        self.ksplit = ksplit
        self.out_stages = out_stages
        # E2 uses the row's position in global B, while buffers stay rank-local.
        self.row_base = row_base
        self.msg_base = msg_base
        self.consts = consts
        # A MERGED request runs as a RING with the merged stage budget: A
        # rides its own pipe rather than the factor pipeline's barriers (on
        # SM100 the MMA warp alone consumes the factors).
        was_merged = self.load_mode == NoiseLoadMode.MERGED
        row_halves = self.rows // HALF_TILE_ROWS
        if was_merged:
            self.load_mode = NoiseLoadMode.RING
            self.ring_a_stages = self.stages * row_halves
        else:
            self.ring_a_stages = self.stages
        # Merged-mode configs use a tile-granular A handshake: one mbarrier
        # transaction covers a whole tile's half-tile TMA copies, so each
        # side pays one sleep/wake round trip per tile instead of one per
        # half-tile. Native-RING pins keep the classic per-half-tile pipe.
        self.a_tile_pipe = was_merged
        self.a_pipe_stages = self.stages if self.a_tile_pipe else 0
        if self.a_tile_pipe:
            self.ring_a_stages = self.a_pipe_stages * row_halves
        # A one-half-tile tile already loads with one box per blob, so it
        # keeps the plain half-tile view.
        self.a_tile_load = self.tile_box_loads and self.a_tile_pipe and row_halves > 1
        self.a_load_rows = self.rows if self.a_tile_load else HALF_TILE_ROWS
        self.consumer_e1 = (
            self._consumer_e1_enabled
            and self.rows == 64
            and (self.ksplit == 1 or self._consumer_e1_any_ksplit)
        )

    # -- device helpers -----------------------------------------------------

    def _e1_operand_row(self, sE1B, local_row):
        """One row's K-padded codes in the family's noise-MMA E1 operand image."""
        raise NotImplementedError

    @cute.jit
    def _prefetch_tma_descriptors(self, tma_aq, tma_as, tma_f1, tma_f2, tma_q):
        """Prefetch all descriptors used by the producer and output warps."""
        cute.nvgpu.cpasync.prefetch_descriptor(tma_aq)
        cute.nvgpu.cpasync.prefetch_descriptor(tma_as)
        cute.nvgpu.cpasync.prefetch_descriptor(tma_f1)
        if cutlass.const_expr(not self.pad_only):
            cute.nvgpu.cpasync.prefetch_descriptor(tma_f2)
        cute.nvgpu.cpasync.prefetch_descriptor(tma_q)

    @cute.jit
    def _copy_a_rows(
        self,
        tma_aq,
        tma_as,
        tAsAq,
        tAgAq,
        tAsAs,
        tAgAs,
        row_block,
        k_tile,
        shared_stage,
        barrier,
    ):
        """Stage one A load unit (``a_load_rows`` rows: a half-tile, or the
        whole tile on ``a_tile_load``): its code bytes and its group scales.

        Both copies land on the same barrier, so the consumer's single wait
        covers the whole 1.25 byte/element unit.
        """
        cute.copy(
            tma_aq,
            tAgAq[(None, row_block, k_tile)],
            tAsAq[(None, shared_stage)],
            tma_bar_ptr=barrier,
        )
        cute.copy(
            tma_as,
            tAgAs[(None, row_block, k_tile)],
            tAsAs[(None, shared_stage)],
            tma_bar_ptr=barrier,
        )

    @cute.jit
    def _wait_a_half_tile(
        self,
        a_pipe,
        tile_index,
        row_half,
    ):
        """Wait for one A half-tile's stage and return its shared stage index."""
        row_halves = self.rows // HALF_TILE_ROWS
        half_tile_index = row_halves * tile_index + row_half
        i32 = cutlass.Int32

        if cutlass.const_expr(self.load_mode == NoiseLoadMode.RESIDENT):
            shared_stage = i32(half_tile_index)
            a_pipe.consumer_wait(
                pipeline.PipelineState(
                    self.a_stage_count,
                    i32(half_tile_index),
                    i32(half_tile_index),
                    i32(0),
                )
            )
        else:
            shared_stage = i32(half_tile_index % self.a_stage_count)
            a_pipe.consumer_wait(
                pipeline.PipelineState(
                    self.a_stage_count,
                    i32(half_tile_index),
                    shared_stage,
                    i32((half_tile_index // self.a_stage_count) % 2),
                )
            )
        return shared_stage

    @cute.jit
    def _release_a_half_tile(self, a_pipe, tile_index, row_half):
        """Release one consumed A half-tile back to the ring producer."""
        if cutlass.const_expr(self.load_mode == NoiseLoadMode.RING):
            row_halves = self.rows // HALF_TILE_ROWS
            half_tile_index = row_halves * tile_index + row_half
            i32 = cutlass.Int32
            a_pipe.consumer_release(
                pipeline.PipelineState(
                    self.a_stage_count,
                    i32(half_tile_index),
                    i32(half_tile_index % self.a_stage_count),
                    i32((half_tile_index // self.a_stage_count) % 2),
                )
            )

    @cute.jit
    def _wait_a_tile(self, a_pipe, tile_index):
        """Wait for one whole A tile's stage (tile-granular pipe only)."""
        a_pipe.consumer_wait(
            pipeline.PipelineState(
                self.a_pipe_stages,
                cutlass.Int32(tile_index),
                cutlass.Int32(tile_index % self.a_pipe_stages),
                cutlass.Int32((tile_index // self.a_pipe_stages) % 2),
            )
        )

    @cute.jit
    def _release_a_tile(self, a_pipe, tile_index):
        """Release one consumed A tile (tile-granular pipe only)."""
        a_pipe.consumer_release(
            pipeline.PipelineState(
                self.a_pipe_stages,
                cutlass.Int32(tile_index),
                cutlass.Int32(tile_index % self.a_pipe_stages),
                cutlass.Int32((tile_index // self.a_pipe_stages) % 2),
            )
        )

    @cute.jit
    def _load_a_codes(
        self,
        a_pipe,
        tile_index,
        row_half,
        tiled_copy_aq,
        shared_code_partition,
        code_words,
        tile_stage=None,
    ):
        """Ldmatrix one A unit's codes and return the stage.

        On the tile pipe the caller has already waited for the tile.
        ``tile_stage`` is that pipe stage when the caller tracks it;
        otherwise this derives it from ``tile_index``. On the half-tile
        pipe a passed ``tile_stage`` is the half-tile's stage, already
        waited for. With no ``tile_stage``, this waits for the half-tile.
        """
        if cutlass.const_expr(self.a_tile_pipe):
            row_halves = self.rows // HALF_TILE_ROWS
            if cutlass.const_expr(tile_stage is None):
                tile_stage = tile_index % self.a_pipe_stages
            stage = cutlass.Int32(tile_stage * row_halves + row_half)
        elif cutlass.const_expr(tile_stage is not None):
            stage = cutlass.Int32(tile_stage)
        else:
            stage = self._wait_a_half_tile(a_pipe, tile_index, row_half)
        cute.copy(
            tiled_copy_aq,
            shared_code_partition[(None, None, None, stage)],
            tiled_copy_aq.retile(code_words),
        )
        return stage

    @cute.jit
    def _write_e1_peel_row(
        self,
        shared_e1,
        shared_beta,
        peel_output,
        row,
        part=0,
        parts=1,
    ):
        """Write beta * E1 for one row using the reference rounding step.

        With ``parts > 1`` the row is shared by ``parts`` threads and thread
        ``part`` writes its ``R / parts`` consecutive columns.
        """
        values = R // parts
        beta_value = shared_beta[row]
        peel_values = cute.make_rmem_tensor(values, cutlass.BFloat16)
        for i in cutlass.range_constexpr(values):
            e1_value = shared_e1[(row % 16, part * values + i, row // 16)].to(Float32)
            peel_values[i] = _rndb(beta_value * e1_value).to(cutlass.BFloat16)
        peel_offset = cute.crd2idx((row % 16, part * values), peel_output.layout)
        cute.autovec_copy(
            peel_values,
            cute.make_tensor(
                peel_output.iterator + cute.assume(peel_offset, divby=values),
                cute.make_layout(values),
            ),
        )

    @cute.jit
    def _reduce_ordered_k_slices(
        self,
        global_partials,
        peel_reduction,
        peel_output,
        global_row,
        local_row,
    ):
        """Reduce one row's AF2 partials in increasing k-slice order."""
        for column in cutlass.range_constexpr(R):
            peel_reduction[column] = Float32(0.0)
        for ordered_slice in cutlass.range_constexpr(self.ksplit):
            for column in cutlass.range_constexpr(R):
                peel_reduction[column] = (
                    peel_reduction[column] + global_partials[ordered_slice, global_row, column]
                )
        for column in cutlass.range_constexpr(R):
            peel_output[local_row, R + column] = peel_reduction[column].to(cutlass.BFloat16)

    @cute.jit
    def _combine_row_stats(
        self,
        stats: cute.Tensor,
        row: cutlass.Int32,
        chunks_per_row: cutlass.Int32,
        row_width: cutlass.Int32,
        last_pair=None,
    ):
        """Combine one row's commit partials and derive ``(alpha, beta, l2)``.

        All (ssq, absmax) pairs are fetched into registers with independent
        wide loads first, then reduced in the pinned chunk order -- load
        order does not touch FP order, so alpha/beta stay bit-exact.
        ``last_pair`` (a pad record's stats words) stands in for the row's
        final pair, which the record scatter may be writing concurrently.
        """
        chunks = self.stats_chunks
        # A row's stats span 8 * chunks bytes, so 16B alignment (LDG.128)
        # holds whenever the chunk count is even.
        width = 4 if chunks % 2 == 0 else 2
        pairs = cute.make_rmem_tensor((width, chunks * 2 // width), Float32)
        # The row offset is a multiple of the vector width (the host
        # passes the stats 16-byte aligned); without the assumption the
        # copy cannot prove alignment and issues one 4-byte load per float.
        src = cute.make_tensor(
            stats.iterator + cute.assume(row * (2 * chunks), divby=width),
            cute.make_layout((width, chunks * 2 // width)),
        )
        for group in cutlass.range_constexpr(chunks * 2 // width):
            cute.autovec_copy(src[(None, group)], pairs[(None, group)])
        pairs = cute.make_tensor(pairs.iterator, cute.make_layout((2, chunks)))
        if cutlass.const_expr(last_pair is not None):
            pairs[(0, chunks - 1)] = last_pair[0]
            pairs[(1, chunks - 1)] = last_pair[1]
        sum_squares = Float32(0.0)
        abs_max = Float32(0.0)
        for chunk in cutlass.range_constexpr(chunks):
            sum_squares = sum_squares + pairs[(0, chunk)]
            abs_max = cute.arch.fmax(abs_max, pairs[(1, chunk)])
        return _scale_chain(
            sum_squares,
            abs_max,
            Float32(row_width),
            self.consts[0],
            self.consts[1],
        )

    @cute.jit
    def _open_a_fragment(
        self,
        shared_scales,
        shared_stage,
        group_base,
        first_fragment_row,
        code_words,
        a_words,
    ):
        """Open one tile's A codes: each raw ldmatrix word (``_bias_codes``)
        and its block's BF16 scale bits, stored as fp32 bits on scalar paths."""
        code_u32 = cute.recast_tensor(code_words, cutlass.Uint32)
        for repeat in cutlass.range_constexpr(self.bk // self.n_group):
            group = group_base + (self.n_group // 8) * repeat
            for row_half in cutlass.range_constexpr(2):
                scale = cutlass.Uint32(
                    shared_scales[(first_fragment_row + 8 * row_half, group, shared_stage)]
                )
                if cutlass.const_expr(not self._packed_f32):
                    scale = _scale_bits(scale)
                word32 = code_u32[row_half + 2 * repeat]
                a_words[row_half + 2 * (0 + 2 * repeat)] = _bias_codes(word32)
                a_words[row_half + 2 * (1 + 2 * repeat)] = scale

    @cute.jit
    def _quantize_fragment(
        self,
        noise_values: cute.Tensor,
        a_words: cute.Tensor,
        a_prime_words: cute.Tensor,
        alphas,
        betas,
        strips,
    ):
        """Quantize the opened codes (``_open_a_fragment``) and fp32 noise
        into A' codes, per fragment half under its row's
        ``alphas``/``betas``/``strips``.

        ``column_block`` runs over the fragment's N instances (two pairs
        each, ``noise_values[2 * pair + {0, 1}]`` the pair's (lo, hi) column
        noise: ``2 * columns / n_group``, taken from the noise count so a
        panel-wide fragment works as well as a tile-wide one); the word map
        ``(blk % 2) + 2h + 4*(blk // 2)`` is the (d, g) -> u16-fragment
        decomposition, invariant across the 4- and 8-warp topologies. Column
        blocks ``2c, 2c+1`` of one row half are one u32, ``j = h + 2c``: a
        row's four contiguous columns under one block scale, whose pair
        slots hold the biased code word and the block scale.
        """
        column_blocks = cute.size(noise_values) // 4
        assert column_blocks % 2 == 0
        a_prime_pairs = cute.recast_tensor(a_prime_words, cutlass.Uint32)
        strip_words = [_strip_words(strips[row_half]) for row_half in range(2)]
        for column_pair in cutlass.range_constexpr(column_blocks // 2):
            for row_half in cutlass.range_constexpr(2):
                codes_slot = row_half + 4 * column_pair
                scale_slot = codes_slot + 2
                a_prime_pairs[row_half + 2 * column_pair] = _quantize_word(
                    a_words[codes_slot],
                    a_words[scale_slot],
                    alphas[row_half],
                    betas[row_half],
                    (
                        noise_values[2 * codes_slot],
                        noise_values[2 * codes_slot + 1],
                        noise_values[2 * scale_slot],
                        noise_values[2 * scale_slot + 1],
                    ),
                    *strip_words[row_half],
                    self._apply_strip,
                    self._packed_f32,
                )

    @cute.jit
    def _quantize_fragment_zero(
        self, noise_values: cute.Tensor, a_prime_words: cute.Tensor, beta, strip
    ):
        """``_quantize_fragment`` of an all-zero A fragment under one row
        scale pair (a pad plane's zero rows): ``_quantize_zero_word`` per
        word, so no A is opened and the A' codes are the opened path's bit
        for bit."""
        column_blocks = cute.size(noise_values) // 4
        assert column_blocks % 2 == 0
        a_prime_pairs = cute.recast_tensor(a_prime_words, cutlass.Uint32)
        strip_bound, strip_code = _strip_words(strip)
        for column_pair in cutlass.range_constexpr(column_blocks // 2):
            for row_half in cutlass.range_constexpr(2):
                codes_slot = row_half + 4 * column_pair
                scale_slot = codes_slot + 2
                a_prime_pairs[row_half + 2 * column_pair] = _quantize_zero_word(
                    beta,
                    (
                        noise_values[2 * codes_slot],
                        noise_values[2 * codes_slot + 1],
                        noise_values[2 * scale_slot],
                        noise_values[2 * scale_slot + 1],
                    ),
                    strip_bound,
                    strip_code,
                    self._apply_strip,
                    self._packed_f32,
                )

    @cute.jit
    def _generate_e1_rows(self, mE1, mKey, sE1, sE1B, first_row, lane, k_slice, row_block, parts=1):
        """Generate and stage up to 32 noise rows (E1, or E2 for mirrored B).

        ``row_base`` selects their global physical row addresses; setup derives
        it from the slice's position in the committed matrix. All input and
        output buffer indices remain local to the launch. With ``parts > 1``
        each row is shared by ``parts`` consecutive lanes (``_generate_noise_line``),
        so the warp stages ``32 / parts`` rows and each lane its slice of them.

        The staging stores go through an rmem ``codes || zero-pad`` image and
        a few vectorized copies instead of R-unrolled scalar store loops.
        """
        # A shared row's lanes write disjoint slices of its operand row, so
        # there is no owner for a zero pad.
        assert parts == 1 or R == PACKED_NOISE_K
        f16 = cutlass.Float16
        f8 = cutlass.Float8E4M3FN
        values = R // parts
        e1_padded = cute.make_rmem_tensor(PACKED_NOISE_K // parts, f8)
        e1_values = cute.make_rmem_tensor(values, f16)
        local_row = first_row + (lane // parts if parts > 1 else lane)
        part = lane % parts if parts > 1 else 0
        if local_row < self.rows:
            global_row = row_block * self.rows + local_row
            e1_codes = cute.make_tensor(e1_padded.iterator, cute.make_layout(values))
            e1_line = cute.make_rmem_tensor(values, Float32)
            _generate_noise_line(
                mKey,
                cutlass.Uint32(global_row + self.row_base),
                self.msg_base,
                e1_line,
                parts,
                part,
            )
            e1_codes.store(e1_line.load().to(f8))
            # Pad the noise-MMA operand to the atom's K. Zero pad products are
            # exact zeros; skipped when R already fills the atom.
            if cutlass.const_expr(R < PACKED_NOISE_K):
                e1_zeros = cute.make_tensor(
                    e1_padded.iterator + R, cute.make_layout(PACKED_NOISE_K - R)
                )
                e1_zeros.fill(f8(0.0))
            # Packed exact e4m3 -> f16 widening (feeds only the peel, which a
            # pad plane skips).
            if cutlass.const_expr(not self.pad_only):
                e1_code_words = cute.recast_tensor(e1_codes, cutlass.Uint16)
                e1_value_words = cute.recast_tensor(e1_values, cutlass.Uint32)
                for word in cutlass.range_constexpr(values // 2):
                    e1_value_words[word] = _e4m3x2_to_f16x2(e1_code_words[word])
                sE1_offset = cute.crd2idx(
                    (local_row % 16, part * values, local_row // 16), sE1.layout
                )
                cute.autovec_copy(
                    e1_values,
                    cute.make_tensor(
                        sE1.iterator + cute.assume(sE1_offset, divby=values),
                        cute.make_layout(values),
                    ),
                )
            operand_row = self._e1_operand_row(sE1B, local_row)
            if cutlass.const_expr(parts > 1):
                operand_row = cute.local_tile(operand_row, (values,), (part,))
            cute.autovec_copy(e1_padded, operand_row)
            if k_slice == 0:
                cute.autovec_copy(
                    e1_codes,
                    cute.local_tile(mE1, (values,), (global_row * parts + part,)),
                )

    @cute.jit
    def _produce_factor_tile(
        self,
        tma_f1,
        tma_f2,
        tFsF1,
        tFgF1,
        tFsF2,
        tFgF2,
        factor_pipe,
        f2_pipe,
        factor_write_state,
        f2_write_state,
        k_tile,
    ):
        """Stage one tile's F1 and F2 factors on their factor pipes.

        Returns the advanced write states; cute.jit helpers do not propagate
        argument-object mutation, so callers must reassign them.
        """
        factor_pipe.producer_acquire(factor_write_state)
        factor_barrier = factor_pipe.producer_get_barrier(factor_write_state)
        stage = factor_write_state.index
        for blk in cutlass.range_constexpr(self.nblk):
            cute.copy(
                tma_f1,
                tFgF1[(None, k_tile * self.nblk + blk)],
                tFsF1[(None, stage * self.nblk + blk)],
                tma_bar_ptr=factor_barrier,
            )
        factor_pipe.producer_commit(factor_write_state)
        factor_write_state.advance()
        if cutlass.const_expr(not self.pad_only):
            f2_pipe.producer_acquire(f2_write_state)
            cute.copy(
                tma_f2,
                tFgF2[(None, k_tile)],
                tFsF2[(None, f2_write_state.index)],
                tma_bar_ptr=f2_pipe.producer_get_barrier(f2_write_state),
            )
            f2_pipe.producer_commit(f2_write_state)
            f2_write_state.advance()
        return factor_write_state, f2_write_state

    @cute.jit
    def _prefetch_row_inputs(self, mStat, mKey, row_block, thread_idx, threads: cutlass.Constexpr):
        """L2-prefetch the CTA's commit-stat rows and the noise key.

        Hints only, like ``_prefetch_first_tile``. The stat rows are
        16-byte aligned, not line aligned, so one extra line covers the tail;
        each line is clamped to the tensor's last element, so the last row
        block's extra line never points past ``mStat``.
        """
        # A pad plane reads the stats of its last row only.
        if cutlass.const_expr(not self.pad_only):
            row_floats = 2 * self.stats_chunks
            lines = self.rows * row_floats * Float32.width // 8 // _L2_LINE_BYTES + 1
            first = row_block * self.rows * row_floats
            last = cute.size(mStat) - 1 - first
            base = mStat.iterator + first
            for line in cutlass.range(thread_idx, lines, threads, unroll=1):
                offset = cutlass.min(line * _L2_LINE_FLOATS, last)
                cute.arch.prefetch((base + offset).llvm_ptr, cache_level="L2")
        if thread_idx == threads - 1:
            cute.arch.prefetch(mKey.iterator.llvm_ptr, cache_level="L2")

    @cute.jit
    def _prefetch_first_tile(
        self,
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
    ):
        """L2-prefetch the boxes of the CTA's first tile (A, F1, F2).

        A prefetch moves nothing into the CTA and is not a read of the
        values, so it may run before the grid-dependency wait: the loads
        after the wait still read through L2, the point of coherence.
        """
        row_halves = self.rows // HALF_TILE_ROWS
        row_block = first_row_half // row_halves
        k_tile = self._slice_k_tile(first_k_tile, tile_count, 0, row_block)
        # A pad plane's A is all zero but one CTA's tile: no A hint.
        if cutlass.const_expr(not self.pad_only):
            a_units = 1 if self.a_tile_load else row_halves
            for unit in cutlass.range_constexpr(a_units):
                a_row = row_block if cutlass.const_expr(self.a_tile_load) else first_row_half + unit
                cute.prefetch(tma_aq, tAgAq[(None, a_row, k_tile)])
                cute.prefetch(tma_as, tAgAs[(None, a_row, k_tile)])
        for blk in cutlass.range_constexpr(self.nblk):
            cute.prefetch(tma_f1, tFgF1[(None, k_tile * self.nblk + blk)])
        if cutlass.const_expr(not self.pad_only):
            cute.prefetch(tma_f2, tFgF2[(None, k_tile)])

    @cute.jit
    def _slice_k_tile(self, first_k_tile, tile_count, tile_index, row_block):
        """The k-tile of the CTA's ``tile_index``-th tile of its k-slice.

        With ``rotate_k_tiles`` the slice is walked from offset
        ``row_block`` (mod ``tile_count``): the grid's CTAs run in near
        lockstep, and walking every row block's slice from the same end
        has them all read / write the same 256-column band of A / A' at
        once; the rotation spreads the simultaneous accesses over the
        whole slice instead. The producer and the
        output warp map a tile the same way; the consumers and the MMA
        warp only count tiles.
        """
        if cutlass.const_expr(self.rotate_k_tiles):
            return first_k_tile + (tile_index + row_block) % tile_count
        return first_k_tile + tile_index

    @cute.jit
    def _produce_factors_only(
        self,
        tma_f1,
        tma_f2,
        tFsF1,
        tFgF1,
        tFsF2,
        tFgF2,
        factor_pipe,
        f2_pipe,
        row_block,
        first_k_tile,
        tile_count,
    ):
        """The producer body that skips empty input tiles: factor stages, no A."""
        factor_write_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.factor_stages
        )
        f2_write_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.factor_stages
        )
        for tile_index in cutlass.range(tile_count, unroll=1):
            factor_write_state, f2_write_state = self._produce_factor_tile(
                tma_f1,
                tma_f2,
                tFsF1,
                tFgF1,
                tFsF2,
                tFgF2,
                factor_pipe,
                f2_pipe,
                factor_write_state,
                f2_write_state,
                self._slice_k_tile(first_k_tile, tile_count, tile_index, row_block),
            )

    @cute.jit
    def _produce_factors_and_a(
        self,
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
    ):
        """Load A half-tiles (own ring) and F1/F2 factor stages (factor pipes)."""
        row_halves = self.rows // HALF_TILE_ROWS
        row_block = first_row_half // row_halves
        a_write_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.a_pipe_stages if self.a_tile_pipe else self.a_stage_count,
        )
        if cutlass.const_expr(self.load_mode == NoiseLoadMode.RESIDENT):
            for half_tile_index in cutlass.range(row_halves * tile_count, unroll=1):
                a_pipe.producer_acquire(a_write_state)
                self._copy_a_rows(
                    tma_aq,
                    tma_as,
                    tAsAq,
                    tAgAq,
                    tAsAs,
                    tAgAs,
                    first_row_half + half_tile_index % row_halves,
                    self._slice_k_tile(
                        first_k_tile, tile_count, half_tile_index // row_halves, row_block
                    ),
                    a_write_state.index,
                    a_pipe.producer_get_barrier(a_write_state),
                )
                a_pipe.producer_commit(a_write_state)
                a_write_state.advance()

        factor_write_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.factor_stages
        )
        f2_write_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.factor_stages
        )
        for tile_index in cutlass.range(tile_count, unroll=1):
            k_tile = self._slice_k_tile(first_k_tile, tile_count, tile_index, row_block)
            if cutlass.const_expr(self.a_before_factors):
                a_write_state = self._produce_a_tile(
                    tma_aq,
                    tma_as,
                    tAsAq,
                    tAgAq,
                    tAsAs,
                    tAgAs,
                    a_pipe,
                    a_write_state,
                    first_row_half,
                    k_tile,
                )
            factor_write_state, f2_write_state = self._produce_factor_tile(
                tma_f1,
                tma_f2,
                tFsF1,
                tFgF1,
                tFsF2,
                tFgF2,
                factor_pipe,
                f2_pipe,
                factor_write_state,
                f2_write_state,
                k_tile,
            )
            if cutlass.const_expr(not self.a_before_factors):
                a_write_state = self._produce_a_tile(
                    tma_aq,
                    tma_as,
                    tAsAq,
                    tAgAq,
                    tAsAs,
                    tAgAs,
                    a_pipe,
                    a_write_state,
                    first_row_half,
                    k_tile,
                )

    @cute.jit
    def _produce_a_tile(
        self,
        tma_aq,
        tma_as,
        tAsAq,
        tAgAq,
        tAsAs,
        tAgAs,
        a_pipe,
        a_write_state,
        first_row_half,
        k_tile,
    ):
        """Stage one tile's A on the streaming load modes (RESIDENT loads A
        ahead of the tile loop). Returns the advanced write state (see
        ``_produce_factor_tile``)."""
        row_halves = self.rows // HALF_TILE_ROWS
        if cutlass.const_expr(self.a_tile_load):
            a_pipe.producer_acquire(a_write_state)
            self._copy_a_rows(
                tma_aq,
                tma_as,
                tAsAq,
                tAgAq,
                tAsAs,
                tAgAs,
                first_row_half // row_halves,
                k_tile,
                a_write_state.index,
                a_pipe.producer_get_barrier(a_write_state),
            )
            a_pipe.producer_commit(a_write_state)
            a_write_state.advance()
        elif cutlass.const_expr(self.a_tile_pipe):
            a_pipe.producer_acquire(a_write_state)
            a_barrier = a_pipe.producer_get_barrier(a_write_state)
            for row_half in cutlass.range_constexpr(row_halves):
                self._copy_a_rows(
                    tma_aq,
                    tma_as,
                    tAsAq,
                    tAgAq,
                    tAsAs,
                    tAgAs,
                    first_row_half + row_half,
                    k_tile,
                    a_write_state.index * row_halves + row_half,
                    a_barrier,
                )
            a_pipe.producer_commit(a_write_state)
            a_write_state.advance()
        elif cutlass.const_expr(self.load_mode == NoiseLoadMode.RING):
            for row_half in cutlass.range_constexpr(row_halves):
                a_pipe.producer_acquire(a_write_state)
                self._copy_a_rows(
                    tma_aq,
                    tma_as,
                    tAsAq,
                    tAgAq,
                    tAsAs,
                    tAgAs,
                    first_row_half + row_half,
                    k_tile,
                    a_write_state.index,
                    a_pipe.producer_get_barrier(a_write_state),
                )
                a_pipe.producer_commit(a_write_state)
                a_write_state.advance()
        return a_write_state

    @cute.jit
    def _run_producer_warp(
        self,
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
    ):
        """Produce factor stages, and A half-tiles where the CTA has any.

        ``has_a`` is CTA-uniform; normal mode compiles the unguarded path,
        so its producer is untouched. Architecture-neutral: the TMA producer
        is the same on every family.
        """
        if cutlass.const_expr(self.nonce_tail_only):
            if has_a:
                self._produce_factors_and_a(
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
                )
            else:
                self._produce_factors_only(
                    tma_f1,
                    tma_f2,
                    tFsF1,
                    tFgF1,
                    tFsF2,
                    tFgF2,
                    factor_pipe,
                    f2_pipe,
                    first_row_half // (self.rows // HALF_TILE_ROWS),
                    first_k_tile,
                    tile_count,
                )
        else:
            self._produce_factors_and_a(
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
            )

    @cute.jit
    def _run_output_warp(
        self,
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
    ):
        """Generate E1 (unless the consumers own it), then drain A'.

        Architecture-neutral: the E1 operand image differs per family only
        through ``_e1_operand_row``.
        """
        if cutlass.const_expr(not self.consumer_e1):
            parts = max(1, 32 // self.rows) if self.share_e1_rows else 1
            for row_sweep in cutlass.range_constexpr((self.rows + 31) // 32):
                self._generate_e1_rows(
                    mE1, mKey, sE1, sE1B, 32 * row_sweep, lane, k_slice, row_block, parts
                )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier_arrive(
                barrier_id=_NamedBarrier.E1_READY,
                number_of_threads=self.e1_ready_threads,
            )
        read_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.out_stages
        )
        # Release each stage as soon as its store has read smem. Lagging
        # the release behind the next store issue (the usual epilogue
        # pattern) would tie the release of tile t's stage to the full
        # barrier of tile t+1, i.e. to the slowest consumer warp's next
        # tile, and no out_stages depth could decouple the consumers from
        # each other.
        for store_index in cutlass.range(tile_count, unroll=1):
            output_pipe.consumer_wait(read_state)
            cute.copy(
                tma_q,
                tQsQ[(None, read_state.index)],
                tQgQ[
                    (
                        None,
                        row_block,
                        self._slice_k_tile(first_k_tile, tile_count, store_index, row_block),
                    )
                ],
            )
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            output_pipe.consumer_release(read_state)
            read_state.advance()

    @cute.jit
    def _arrive_k_slice_counter(self, mCnt, completion_flag, thread_idx, row_block):
        """Count this k-slice in on the row block's counter (thread 0). The
        last arrival sets ``completion_flag`` and resets the counter for the
        next launch."""
        counter_ptr = mCnt.iterator + row_block
        if thread_idx == 0:
            previous_count = cute.arch.atomic_add(
                counter_ptr,
                cutlass.Int32(1),
                sem="acq_rel",
                scope="gpu",
            )
            if previous_count == self.ksplit - 1:
                completion_flag[0] = cutlass.Int32(1)
                cute.arch.store(
                    counter_ptr,
                    cutlass.Int32(0),
                    sem="relaxed",
                    scope="gpu",
                )
            else:
                completion_flag[0] = cutlass.Int32(0)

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
        """The k-slice rendezvous (``ksplit > 1``): after this CTA's AF2
        partial is in ``mPart``, the last-arriving CTA of the row block
        writes the bit-exact beta * E1 half and reduces the partials in
        increasing k-slice order. A 128-thread construct (one warpgroup).
        """
        row_halves = self.rows // HALF_TILE_ROWS
        cute.arch.barrier(
            barrier_id=_NamedBarrier.CONSUMER,
            number_of_threads=WG_THREADS,
        )
        self._arrive_k_slice_counter(mCnt, completion_flag, thread_idx, row_block)
        cute.arch.barrier(
            barrier_id=_NamedBarrier.CONSUMER,
            number_of_threads=WG_THREADS,
        )
        if completion_flag[0] == 1:  # noqa: SIM102 (DSL dynamic Boolean)
            if thread_idx < self.rows:
                global_row = row_block * self.rows + thread_idx
                row_tile = cute.local_tile(
                    mPeel, (16, PEEL_COLS), (row_block * row_halves + thread_idx // 16, 0)
                )
                self._write_e1_peel_row(sE1, sBeta, row_tile, thread_idx)
                peel_reduction = cute.make_rmem_tensor(R, Float32)
                self._reduce_ordered_k_slices(
                    mPart,
                    peel_reduction,
                    row_tile,
                    global_row,
                    thread_idx % 16,
                )
