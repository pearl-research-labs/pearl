# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Derived from the CUTLASS CuTe DSL examples
# ``blackwell/blockwise_gemm/blockwise_gemm.py`` (mainloop, scale path,
# accumulator pipeline, epilogue) and ``blackwell/grouped_gemm.py`` (static
# group schedule), modified for M-grouped (MoE) operands described by an
# ``m_indptr`` prefix-sum array and addressed through launch-wide TMA
# descriptors with ragged row bounds instead of per-group descriptor updates.
"""SM100 grouped FP8 GEMM in CuTe DSL.

Computes, for every group ``g``::

    out[m_indptr[g]:m_indptr[g+1]] = (a[rows] * sfa) @ (b[g] * sfb[g]).T

with e4m3 inputs, 1x128 (A) / 128x128 (B) FP32 scale factors constant along K
(the K-block-0 scales are applied once) and a BF16 output.
Terminology: this module says *group*; a group is one expert's rows (the
runtime says *expert*). The design follows CUTLASS' ``KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100``
/``2SmSm100`` kernels: a ``tile_m`` x ``tile_n`` x 128 CTA tile (``tile_m``
128, or 64 on the small 1-SM full-K tile; ``tile_n`` 128, 256 or 512; 2-CTA
MMA for ``mma_sm=2``), TMA-fed A/B stages, cp.async-fed scale stages, one TMEM
accumulator per output tile chained over all of K, a direct TMEM-to-epilogue
scale, and an epilogue that stores C from registers on the 128-wide tile (its
shared memory funds A/B stages) or through SMEM and TMA on the wide tiles. Grouping is
descriptor-free: A is described by one launch-wide TMA descriptor over its
real rows and a group is a row offset (a tile's rows past the group's end
read the next group's rows -- or zero-fill past A -- and are never stored or
published), B is addressed by its plain row offset, and C rows are
bounds-checked per thread or clipped by a ragged view (see ``_RAGGED_ROWS``). The
persistent tile schedule (scheduler warp) is either the SM90-style static
group schedule or a dynamic one fed by a global atomic tile counter; both
resolve linear tile indices against ``m_indptr`` with a warp-cooperative scan
(tiles rasterized along M within a group). With every group one cluster tile
of rows (``coord_tiles``) a tile is arithmetic in its index instead: each warp
computes its own and an idle fold warp publishes the tile list.

Warp roles (12 warps, 384 threads; indexed A adds warps 12-15):

* warps 0-3: accumulator-update warps: idle (they walk the tile pipeline);
  mining: fold + hash + publish of the pre-peel accumulator.
* warps 4-7: epilogue warps (TMEM -> registers -> global stores): they read
  the accumulator stage directly and apply the scale (``sfa*sfb`` or the
  mining unscale) themselves.
* warp 8: MMA warp
* warp 9: TMA load warp (A/B tiles)
* warp 10: scale load warp (cp.async SFA/SFB); indexed A: a gather warp
* warp 11: scheduler warp; ``coord_tiles``: idle (it only joins its
  warpgroup's ``setmaxnreg``)
* warps 12-15 (indexed A): gather warps (A's gather4 shares)
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Boolean, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from quack.utils import store_shared_remote

from .._utils._ptx import asm_n
from .._utils._stats_ops import _asm_u32
from ..mixed_gemm._kernel import _fold_register_groups, _thread_fold_cells, _word_of
from ..mixed_gemm._lottery import (
    _FOLD_MUL,
    _SEXT_PAD,
    DEFAULT_LTILE_COLS,
    DEFAULT_LTILE_ROWS,
    LANES,
    R2,
    SUPPORTED_LTILE_COLS,
    SUPPORTED_LTILE_ROWS,
    _HitGroup,
    _HitPublishMixin,
    _quad_transpose,
)
from ..tensor_hash_plus_stats._blake3_ops import SINGLE_BLOCK_KEYED_FLAGS, compress
from ._schedule import SCHEDULERS, GroupScheduleMixin
from ._swiglu_ops import group_amax, max_f32, scaled_e4m3x2, swiglu_bf16x2
from ._tma_gather import GATHER_ROW_BYTES, GATHER_ROWS, gather4_rows, make_row_gather_atom

# Segmented-lottery table (``mine``'s ``segments``): words per segment and
# their offsets -- first row, row count, real rows, the expert id the hit
# record names (``GROUP_ID``), 8-word key.
SEGMENT_WORDS = 12
_SEG_ROW0, _SEG_ROWS, _SEG_VALID, _SEG_EXPERT, _SEG_KEY = 0, 1, 2, 3, 4
# ``gemm_peel`` / ``gemm_route`` launch flags (int32 words, zero between
# launches): the F2 jobs' ready count, the finished-CTA count, the routed-expert
# count; the words a launch uses (``PEEL_FLAG_WORDS``, ``ROUTE_FLAG_WORDS``).
# ``signal_down`` (the route launch's ``down_flags``, same word layout) adds,
# from ``_DOWN_WORDS``: one word per group for the gate/up launch's stored CTA
# tiles (``stored_ready_words``), one word the launch raises to ``num_groups``
# once the down launch's routed tables are visible (``tables_ready_word``) and
# one done counter (``early_done_word``) for ``down_rows``, which resets those
# words itself; ``peel_flag_words`` in all.
_PEEL_READY, _CTAS_DONE, _ROUTE_COUNTED, _DOWN_WORDS = 0, 1, 2, 3
PEEL_FLAG_WORDS, ROUTE_FLAG_WORDS = 2, 3


def peel_flag_words(num_groups: int) -> int:
    """The ``down_flags`` words of a ``signal_down`` launch over ``num_groups`` groups."""
    return _DOWN_WORDS + num_groups + 2


def stored_ready_words(launch_flags, num_groups: int):
    """``signal_down``: word ``g`` counts the gate/up launch's stored CTA tiles
    for group ``g`` (ready at ``n_tiles * ceil(store_rows[g] / 128)``)."""
    return launch_flags[_DOWN_WORDS : _DOWN_WORDS + num_groups]


def tables_ready_word(num_groups: int) -> int:
    """``signal_down``: the flag word that reaches ``num_groups`` once the down
    launch's routed tables (``ordered``, the routed prefix) are visible."""
    return _DOWN_WORDS + num_groups


def early_done_word(num_groups: int) -> int:
    """``signal_down``: ``down_rows``'s finished-CTA counter."""
    return _DOWN_WORDS + num_groups + 1


# Router columns ``gemm_route`` reads per token, the most gathered tokens it
# routes (every group then fits one block; ``route_rows`` past it lets a group's
# routed rows overflow its block), and each routing warp's shared id map.
ROUTE_TOP_K = 8
_ROUTE_ONE_BLOCK_ROWS = 256
ROUTE_ROWS = (_ROUTE_ONE_BLOCK_ROWS, 512)
_ROUTE_MAP_BYTES = 288
# ``active_experts``: groups one mask word covers, and the fold warps' mask
# words after the first-tile route's chunk scratch (one per fold warp).
_ACTIVE_MAX_GROUPS = 32
_ROUTE_MASK_WORDS = 4


# Static-schedule tile list (``tile_list``): entries per CTA, the terminal
# (invalid) entry included. The host compiles the list only when its tile
# bound fits (``tile_list_fits``) and the ring otherwise.
TILE_LIST_CAP = 32
# Ring entry words: (cta_tile_m, cta_tile_n, group, valid). A list entry adds
# the group's clamped rows the roles would otherwise each re-derive:
# (m_off, m_cnt, store_cnt, valid_rows).
_RING_INFO_WORDS = 4
_LIST_INFO_WORDS = 8
_INFO_M_OFF, _INFO_M_CNT, _INFO_STORE_CNT, _INFO_VALID_ROWS = 4, 5, 6, 7

# Mining mode: the accumulator-update warps (4 warps, 128 threads) hash one
# lottery message per thread, as the dense ``mixed_gemm`` epilogue warps do.
_ACC_THREADS = 128
# Register-store epilogue: the API's guaranteed C alignment (16-byte stores)
# and the 32-byte stores used when the row segment is 32-byte aligned.
_STORE_VECTOR_BYTES = 16
_WIDE_STORE_VECTOR_BYTES = 32

# FP8 output of the fused SwiGLU (``swiglu_fp8``): one FP32 scale per
# FP8_GROUP outputs, the down GEMM's 1x128 A scales; a 256-wide tile row is
# exactly one group, so a thread quantizes its own row.
FP8_GROUP = 128
_FP8_MAX = 448.0
# Fused SwiGLU epilogue (``swiglu``): B's rows interleave SWIGLU_INTERLEAVE
# gate rows then the matching SWIGLU_INTERLEAVE up rows, so each 32
# consecutive accumulator columns of a thread's row are 16 outputs.
SWIGLU_INTERLEAVE = 16
# TMA-store epilogue: deepest C staging ring worth funding from spare SMEM.
_MAX_C_STAGES = 4
# TMEM lanes an accumulator stage is read through (one lane per epilogue /
# fold thread), whatever the CTA tile height.
_ACC_VIEW_ROWS = 128
_TMEM_LANE_QUARTER = 32
# FP32 accumulator columns per CTA in tensor memory.
_TMEM_COLUMNS = 512
# Widest N of one ``tcgen05.mma`` instruction: a 512-wide tile is two N atoms
# per k-block, side by side in TMEM.
_UMMA_MAX_N = 256
# Epilogue subtile columns on the TMA-stored full-K tiles: twice the helper's
# default 32 (one 128 x 64 FP32 TMEM load, 16 KB C staging buffers, a full
# 128-byte C line per row per bulk store): half the subtile rounds -- which
# sit on the critical path of the single-stage 512-wide tile -- and half the
# bulk-store requests everywhere.
_STAGED_EPI_TILE_N = 64
# gemm_peel tile lists: each CTA's first peel entry (the first stored tile's, in
# the next tile's ring) sits after this K tile instead of ``_peel_ring_slot``'s,
# and the TMA warp waits for the F2 jobs there (through the list publisher's
# F2-ready barrier) instead of every role waiting for them before tile-list
# entry 1. It is due once the F2 jobs' A_peel rows are, not one ring depth into
# the second tile.
_FIRST_PEEL_SLOT = 30
# K tiles per B ring stage on the 64-row tile: one TMA box then requests 256
# contiguous bytes of every B row (DRAM row locality); the 8 KB A stages leave
# the shared memory for a 32 KB B stage ring. Other tiles keep one K tile.
_WIDE_B_STAGE_K_TILES = 2
# Rows per A TMA box on the 1-SM tile without A multicast: a tile issues only
# the boxes that reach its group's rows, so a group shorter than the tile
# fills that much less shared memory per K tile. Rows past the last box keep
# stale data: their accumulator rows are never stored, and the lottery
# messages they fold into are excluded before publication.
_A_BOX_ROWS = 16
# gemm_peel: source rows per CTA of an F2 job (a cluster's job covers 2x as many),
# and its K tiles per ring entry: K tile ``j`` of an entry fills row block ``j`` of
# the A stage and of the B stage, so one ring cycle holds the whole job.
_F2_ROWS = 32
_F2_PACK = 4
# Flag-polling and wave-balance schedule (bit-exact):
# - launch flags are polled with relaxed loads + nanosleep and one acquire fence
#   on exit (avoids tight LDG.STRONG+CCTL.IVALL loops), and 0-tile CTAs skip the waits;
# - under active_experts, total_tiles spread over ceil(total_tiles / waves)
#   clusters so F2/route clusters drop out cleanly with 0 tiles and active waves
#   stay balanced;
# - under active_experts, ``_route_row`` outputs are cached and out-of-bounds
#   chunks skipped.
_QUIET_POLL_NS = 256
# Indexed A's issuing warps: the TMA warp, the scale warp and four extra
# warps. Extra warps come as a whole warpgroup: past 384 threads ptxas
# launches at 65536 / 512 registers, only a full 512-thread pool holds the
# fold and epilogue warps' 256/168 split, and setmaxnreg takes one value per
# warpgroup (warps 8..11 stay at 64, so the extra warpgroup runs at the 24
# that leaves).
_GATHER_WARPS = 6
# Global-memory line warmed per lane when prefetching the group tables.
_L2_LINE_BYTES = 128
# K tiles of B at the head of a CTA's first tile loaded with L2 evict_last (a
# static-schedule CTA's first tile repeats across launches of one shape); every
# other B load is evict_unchanged. The mining output variant, which also keeps
# B_peel resident, pins fewer head tiles to stay within the persisting L2 set-aside.
_HEAD_L2_RESIDENT_K_TILES = 8
_HEAD_L2_RESIDENT_K_TILES_WITH_PEEL = 2


def _l2_eviction_policy(priority: str) -> Int64:
    """``createpolicy`` L2 cache policy (``evict_last`` / ``evict_normal`` / ...) for TMA cache hints."""
    return asm_n(f"createpolicy.fractional.L2::{priority}.b64 $0, 1.0;", "=l", 1, Int64)[0]


def _warp_exit():
    """``exit`` for a warp whose role is done: ptxas then sees nothing live past
    it, so values the later roles use need no register through its code."""
    asm_n("exit;", "", 0, None)


def _nanosleep(ns: int):
    nvvm.nanosleep(Int32(ns).ir_value())


def _red_release_add1(addr: Int64):
    asm_n("red.release.gpu.global.add.s32 [$0], 1;", "l", 0, None, Int64(addr))


def _fold_word_shf(folded, word):
    """``_fold_word`` as one ``mad.lo`` and one ``shf.l.wrap`` (``rotr 19 == rotl 13``)."""
    return _asm_u32(
        "{\n\t.reg .b32 t;\n\t"
        f"mad.lo.u32 t, $1, {_FOLD_MUL:#x}, $2;\n\t"
        "shf.l.wrap.b32 $0, t, t, 13;\n\t}",
        "=r,r,r",
        Uint32(folded),
        Uint32(word),
    )


def _rotl13(word):
    """A word's first fold step (``folded == 0``): ``rotl(word, 13)``."""
    return _asm_u32("shf.l.wrap.b32 $0, $1, $1, 13;", "=r,r", Uint32(word))


class GroupedGemmSm100(GroupScheduleMixin, _HitPublishMixin):
    """Grouped e4m3 x e4m3 -> bf16 GEMM with 1x128 / 128x128 FP32 scales.

    ``mining=True`` compiles the MoE mining variant: the scales are gone, warps
    0-3 fold the pre-peel TMEM accumulator of every lottery tile into a 64-byte
    message, hash it with keyed BLAKE3 and publish the first winner into the
    process-wide hit signal (``pow._hit_signal``), and -- ``emit_output``
    -- the MMA warp adds the BF16 rank-2r peel before the epilogue warps read
    the accumulator, apply the protocol's per-row ``1/alpha_a`` and per-column
    ``inv_alpha_b`` unscale and TMA-store the BF16 tile. ``emit_output=False``
    is the lottery-only variant: mainloop, fold, hash, publish; no peel, no
    output.
    """

    def __init__(  # noqa: C901 (one check per variant flag)
        self,
        *,
        scale_major_k: bool,
        mma_sm: int,
        mining: bool = False,
        emit_output: bool = True,
        snapshot_payload: bool = False,
        ltile_rows: int = DEFAULT_LTILE_ROWS,
        ltile_cols: int = DEFAULT_LTILE_COLS,
        scheduler: str = "static",
        has_group_order: bool = False,
        tile_n: int = 128,
        cluster_n: int = 1,
        tile_m: int = 128,
        swiglu: bool = False,
        swiglu_fp8: bool = False,
        segmented: bool = False,
        a_gather: bool = False,
        store_rows: bool = False,
        peel_half: bool = False,
        tile_list: bool = False,
        lottery: bool = True,
        gemm_peel: bool = False,
        gemm_route: bool = False,
        const_blocks: bool = False,
        peel_ordered: bool = False,
        active_experts: bool = False,
        signal_down: bool = False,
        reduce_combine: bool = False,
        route_rows: int = _ROUTE_ONE_BLOCK_ROWS,
    ):
        # The caller guarantees A_peel's first R columns are zero ([0 | A' F2^T]
        # rows and zero-nonce pad planes): the peel issues only the second half
        # of its K.
        self.peel_half = peel_half
        # ``lottery=False`` (an unmined serve of B': the mining output variant
        # without its lottery): no fold, hash or publish; each tile's peel
        # entry follows its own K tiles and the peel UMMA chains straight into
        # its accumulator (the same operations in the same order, so the same
        # output), which the epilogue then stores.
        if not lottery and not (
            mining
            and emit_output
            and not segmented
            and not store_rows
            and not snapshot_payload
            and not self.peel_half
            and cluster_n == 1
        ):
            raise ValueError(
                "lottery=False needs the plain mining output variant (no segments, store_rows, "
                "payload, half peel or N pair)"
            )
        self.lottery = lottery or not mining
        self._validate_variant(mma_sm, mining, ltile_rows, ltile_cols, tile_n, cluster_n, tile_m)
        self._validate_scheduler(scheduler, mma_sm, cluster_n, mining, tile_list)
        # Persistent tile schedule. ``static``: cluster ``c`` owns linear tiles
        # ``c, c + P, c + 2P, ...`` (P = clusters in the grid). ``dynamic``:
        # the same first tile, then every next tile is claimed from a global
        # counter (``sched_counter[0]``); the last cluster to finish resets
        # the counters so a launch is graph-replayable without a host memset.
        self.dynamic_sched = scheduler == "dynamic"
        # Static schedule only: the scheduler warp (``coord_tiles``: the list
        # publisher) resolves every tile of its CTA into a shared-memory list (``TILE_LIST_CAP`` entries, one full
        # barrier each) instead of handing each tile through the tile-info
        # ring: it never waits for consumers, and they read entries with no
        # release or proxy fence.
        self.tile_list = tile_list
        self.info_words = _LIST_INFO_WORDS if tile_list else _RING_INFO_WORDS
        # Optional group visiting order: the linear tile index runs over
        # ``group_order[0], group_order[1], ...`` instead of ``0, 1, ...``.
        self.has_group_order = has_group_order
        self.mining = mining
        self.emit_output = emit_output if mining else True
        self.snapshot_payload = snapshot_payload and mining
        # Segmented lottery (per-source MoE commitments): each group's
        # rows split into segments, each with its own lottery lattice, real
        # row count and jackpot key (see ``_segment_of``). Payload-less only.
        self.segmented = segmented and mining
        # Indexed A (mining, without the N pair): A is the
        # unpermuted source and permuted row ``r`` is source row
        # ``a_rows[r]``; every row is loaded per four by TMA gather4. One
        # warp's gather4 issue rate falls short of a 128-row stage's MMA rate,
        # so ``_GATHER_WARPS`` warps split each stage's rows: the TMA warp (the
        # smallest share: it also issues B), the scale warp (idle when mining),
        # then the extra warpgroup. The peel entry's A_peel is gathered by
        # index too and the row scale read by index, so no A-side operand is
        # permuted.
        self._validate_a_gather(a_gather, mining, mma_sm, cluster_n, tile_m)
        self.a_gather = a_gather
        self.gather_warps = _GATHER_WARPS if a_gather else 1
        # Mining output on the TMA-stored tile (tile_n > 128): the epilogue
        # stores only each group's first ``store_rows[g]`` rows; the rest are
        # pad rows no one reads. Their accumulators are still folded and hashed.
        if store_rows and (not mining or not emit_output or swiglu or tile_n <= 128):
            raise ValueError(
                "store_rows needs the mining output variant on a TMA-stored tile "
                "(tile_n > 128) without the fused SwiGLU"
            )
        self.store_rows = store_rows
        # The real rows' peel operand computed in the launch (``gemm_peel``): before
        # its tiles, the grid's first ``ceil(rows / 64)`` clusters (which run the
        # fewest tiles) each run one F2 job, an N = R UMMA of 64 consecutive source
        # rows of A' against F2 (``(R, k)`` e4m3), whose epilogue writes those rows'
        # A_peel ``[0 | bf16(A' F2^T)]`` and counts the ready word ``_PEEL_READY``;
        # the TMA warp waits for every job before its first peel entry. The epilogue
        # derives a stored row's ``alpha_a`` from its fp32 ``x_scale``. F2 jobs are
        # never folded, hashed or stored.
        if gemm_peel and not (store_rows and a_gather and mma_sm == 2 and tile_n > 128):
            raise ValueError("gemm_peel needs the 2-CTA indexed-A store_rows output variant")
        self.gemm_peel = gemm_peel
        # The launch routes its own rows (``gemm_route``): every group's block
        # is ``tile_m * mma_sm`` rows (``m_indptr`` / ``m_valid`` constant), and at t =
        # 0 one epilogue warp per group in the grid's first CTAs routes it from the
        # gathered router ids and writes its slice of the routed tables (``mine``'s
        # ``route_*`` operands), then raises its ready flag. Every CTA routes its first tile's group
        # itself (``_coord_route_first``); the list publisher releases the later
        # entries once every group has counted.
        if gemm_route and not (
            segmented and a_gather and store_rows and tile_list and scheduler == "static"
            and not has_group_order and cluster_n == 1
        ):  # fmt: skip
            raise ValueError(
                "gemm_route needs the indexed-A segmented store_rows tile list on the "
                "static schedule in expert order, unpaired"
            )
        self.gemm_route = gemm_route
        # Per-warp tile coordinates: with every group a whole cluster tile of rows
        # (``const_blocks``, which ``gemm_route`` implies: it lays groups out at
        # ``tile_m * mma_sm`` rows) a list entry is arithmetic in its index, so each
        # role computes its own tiles; an idle fold warp publishes the list's routed
        # words (``_coord_publish_list``) and the schedule warp idles.
        self.coord_tiles = (
            tile_list and (gemm_route or const_blocks) and scheduler == "static"
            and not has_group_order and cluster_n == 1
        )  # fmt: skip
        # The down launch's in-launch peel over its routed rows (``peel_ordered``):
        # F2 job row ``s`` is source row ``ordered[s]`` (gathered by index), their
        # count the routed rows' prefix's last word (``x_scale``), read at run time;
        # a stored row's ``alpha_a`` is read as given. Each F2 CTA counts the one
        # ``_PEEL_READY`` word; the idle schedule warp waits for every job and then
        # arrives on a shared-memory barrier the TMA warp waits on at its first
        # peel entry.
        if peel_ordered and not (gemm_peel and self.coord_tiles and not gemm_route):
            raise ValueError("peel_ordered needs gemm_peel on per-warp tile coordinates")
        self.peel_ordered = peel_ordered
        # Only the groups with routed rows are mined (``active_experts``): the tile
        # list enumerates the set bits of a 32-group mask, built by the fold warps'
        # first-tile route from the router ids (``gemm_route``) or read from
        # ``store_rows``; an empty group runs no tile and streams no B.
        if active_experts and not (self.coord_tiles and store_rows):
            raise ValueError("active_experts needs per-warp tile coordinates with store_rows")
        self.active_experts = active_experts
        # Per-expert stored-tile and tables-ready signaling into the down launch's
        # flags (``signal_down``): allows ``down_rows`` (and ``w2``) to start each
        # expert as soon as its gate/up tiles are stored.
        if signal_down and not (gemm_route and self.coord_tiles and store_rows):
            raise ValueError(
                "signal_down needs gemm_route with store_rows on per-warp tile coordinates"
            )
        self.signal_down = signal_down
        # ``gemm_route``'s most gathered tokens (a compile variant). Past one
        # block (256) a group can route more rows than its block holds: the
        # router keeps the first block's worth (token order), stores and mines
        # only those, and marks the rest's router slots dropped (``down_positions``).
        if route_rows not in ROUTE_ROWS or (route_rows != _ROUTE_ONE_BLOCK_ROWS and not gemm_route):
            raise ValueError(
                f"route_rows must be one of {ROUTE_ROWS}, past 256 only with gemm_route"
            )
        self.route_rows = route_rows
        if self.segmented and snapshot_payload:
            raise ValueError("the segmented lottery publishes payload-less records only")
        self.ltile_rows = ltile_rows
        self.ltile_cols = ltile_cols
        self.scale_major_k = scale_major_k
        # Every K tile chains into one TMEM accumulator (never restarted within
        # an output tile), committed once per tile and handed straight to the
        # epilogue warps, which apply the K-block-0 scales once (scale released
        # after the last TMEM load) -- the accumulation order the pearl mining
        # lottery requires. Only valid for scales constant along K.
        self.acc_dtype: type[cutlass.Numeric] = cutlass.Float32
        self.use_2cta_instrs = mma_sm == 2
        self.tile_n = tile_n
        self.cluster_n = cluster_n
        # The cluster's N dimension multicasts A across CTAs that share an M
        # tile (B is multicast across the 2-CTA pair's M dimension).
        self.cluster_shape_mn = (mma_sm, cluster_n)
        # Dynamic schedule in a cluster of two (the 2-CTA pair or the 1-SM N
        # pair): cluster rank 0 claims the tile index and relays it to rank 1
        # through a DSMEM mailbox, so both CTAs always work on the same
        # cluster tile (A / B multicast requires it).
        self.has_mailbox = self.dynamic_sched and mma_sm * cluster_n == 2
        # Mining in the 1-SM N pair: the pair's CTAs hash their tiles in
        # lockstep (A multicast), so which of the two publishes first would be
        # a coin flip; cluster rank 1 publishes a tile only after rank 0 has
        # decided its own (a DSMEM token per tile, acknowledged by rank 1
        # before rank 0 arms the next). This orders publication within the
        # pair, not across clusters.
        self.publish_token = mining and cluster_n == 2
        # Rows per CTA tile: 128, or 64 for the 1-SM full-K tile when every
        # group has at most 64 rows (an M=64 UMMA; A stages halve to 8 KB and
        # the A/B ring deepens). The accumulator is always addressed through
        # the 128-lane TMEM view (see ``acc_view_shape_mnk``).
        self.tile_m = tile_m
        # K dimension is deferred in _setup_attributes
        # ``tile_m`` is pinned to ``CTA_TILE_M`` for the 2-CTA instruction, so
        # this is the cluster tile either way.
        self.mma_tiler = (tile_m * mma_sm, tile_n, 1)
        # The UMMA instruction shape: the tile's M, and its N up to the
        # instruction's cap (a 512-wide tile is two N atoms per k-block).
        self.mma_inst_tiler_mn = (self.mma_tiler[0], min(tile_n, _UMMA_MAX_N))
        # TMEM: 128 x tile_n FP32 per accumulator stage per CTA out of 512
        # columns, read in place by the epilogue. 128-wide tiles keep three
        # stages; wider tiles fill TMEM -- two stages at 256 wide, a single one
        # at 512 wide.
        self.num_acc_stage = _TMEM_COLUMNS // tile_n if tile_n > 128 else 3
        # 128-wide mining output tiles land the BF16 peel in a separate TMEM
        # stage (columns 384-511) added in registers to match the reference
        # rounding. Wider tiles have no spare columns and peel in place.
        self.peel_stage = self.mining and self.emit_output and tile_n == 128
        # A single stage is handed over per UMMA N atom (``acc_atom_handoff``):
        # the epilogue releases each atom's columns after their last TMEM
        # load, and the next tile's mainloop runs its first ring depth of K
        # tiles on atom 0 alone while atom 1 is still being drained. The
        # accumulator pipeline then has one barrier pair per atom.
        self.num_acc_atoms = tile_n // self.mma_inst_tiler_mn[1]
        self.acc_atom_handoff = self.num_acc_stage == 1
        self.num_acc_slots = self.num_acc_atoms if self.acc_atom_handoff else self.num_acc_stage
        # 128-wide tiles store directly from registers to save SMEM for an A/B
        # ring stage. Wider tiles stage C in SMEM and issue bulk TMA stores to
        # coalesce L2 writes; ``store_rows`` tiles store few rows per expert
        # and also write directly from registers.
        self.direct_store_epi = (
            self.emit_output
            and self.mining
            and self.store_rows
            and not swiglu
            and not self.acc_atom_handoff
            and tile_m == _ACC_VIEW_ROWS
            and tile_n > 128
        )
        if reduce_combine and not (self.direct_store_epi and a_gather and not gemm_route):
            raise ValueError(
                "reduce_combine needs the indexed-A direct-store store_rows mining output variant"
            )
        self.reduce_combine = reduce_combine
        self.tma_store_c = (
            self.emit_output and not swiglu and tile_n > 128 and not self.direct_store_epi
        )
        # Fused SwiGLU: C is the bf16 ``(cum_m, n/2)`` silu(gate) * up of the
        # interleaved accumulator (``SWIGLU_INTERLEAVE``), stored from registers.
        if swiglu and not self.emit_output:
            raise ValueError("swiglu needs an output variant")
        self.swiglu = swiglu
        # ``swiglu_fp8``: C is the e4m3 SwiGLU and ``swiglu_scales`` its 1x128
        # FP32 scales (FP8_GROUP); one tile row is one group.
        if swiglu_fp8 and not (swiglu and tile_n == 2 * FP8_GROUP):
            raise ValueError(f"swiglu_fp8 needs swiglu and tile_n={2 * FP8_GROUP}")
        self.swiglu_fp8 = swiglu_fp8
        # B ring stage span in K tiles (``_WIDE_B_STAGE_K_TILES`` on the
        # 64-row tile). A stages always span one K tile: the ring's entry
        # sequence is in K tiles, a B stage is released after its last one.
        self.b_stage_k_tiles = _WIDE_B_STAGE_K_TILES if tile_m == 64 else 1

        self.cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE

        self.occupancy = 1
        # SW128 operand stages need 1 KB alignment.
        self.buffer_align_bytes = 1024
        self.acc_update_warp_id = (0, 1, 2, 3)
        self.epilog_warp_id = (4, 5, 6, 7)
        self.mma_warp_id = 8
        self.tma_warp_id = 9
        self.scale_warp_id = 10
        self.sched_warp_id = 11
        # Warps that exist only to issue indexed A's gather4.
        self.gather_extra_warp_id = tuple(range(12, 16)) if self.gather_warps == 6 else ()
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (
                *self.acc_update_warp_id,
                *self.epilog_warp_id,
                self.mma_warp_id,
                self.tma_warp_id,
                self.scale_warp_id,
                self.sched_warp_id,
                *self.gather_extra_warp_id,
            )
        )
        self.threads_wo_sched = self.threads_per_warp * len(
            (
                *self.acc_update_warp_id,
                *self.epilog_warp_id,
                self.mma_warp_id,
                self.tma_warp_id,
                self.scale_warp_id,
                *self.gather_extra_warp_id,
            )
        )
        self.num_regs_uniform_warps = 64
        # The extra warpgroup of the six-warp gather: what the 256/168/64
        # split leaves of the 512-thread pool (setmaxnreg's floor).
        self.num_regs_gather_warps = 24
        self.num_regs_sched_warps = 64
        self.num_regs_epilogue_warps = 168
        self.num_regs_acc_update_warps = 256

        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=32 * len(self.epilog_warp_id),
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=32
            * len((self.mma_warp_id, *self.epilog_warp_id, *self.acc_update_warp_id)),
        )
        # Every TMEM user (MMA producer, acc-update readers/writers, epilogue
        # owners) joins this barrier before the allocator frees the
        # accumulator. The MMA warp arrives only after its ``producer_tail``,
        # i.e. after every acc-update TMEM read has been released; the tile
        # pipelines alone do not order the last tile's MMA/fold against the
        # epilogue reaching ``free``. Under ``peel_ordered`` the schedule warp
        # arrives once its peel poll is done, so no CTA counts ``_CTAS_DONE`` (whose
        # last count zeroes the flags) while its schedule warp still polls them.
        self.tmem_free_barrier = pipeline.NamedBarrier(
            barrier_id=5,
            num_threads=32
            * len(
                (
                    self.mma_warp_id,
                    *self.epilog_warp_id,
                    *self.acc_update_warp_id,
                    *((self.sched_warp_id,) if self.peel_ordered else ()),
                )
            ),
        )
        self.sched_sync_barrier = pipeline.NamedBarrier(
            barrier_id=3,
            num_threads=self.threads_per_warp,
        )
        # Mining: the accumulator-update warps publish staged lottery words
        # (and the column unscale slice) to each other through this barrier.
        # gemm_peel: the TMA warp lets the gather helpers past the F2 job's ring
        # entries once it holds the last of them.
        self.f2_sync_barrier = pipeline.NamedBarrier(
            barrier_id=6,
            num_threads=self.threads_per_warp * max(self.gather_warps, 1),
        )
        self.acc_sync_barrier = pipeline.NamedBarrier(
            barrier_id=4,
            num_threads=self.threads_per_warp * len(self.acc_update_warp_id),
        )
        # Lottery geometry (mining only). One message per acc-update thread:
        # each accumulator row contributes its words to its lottery row's
        # message, and thread i hashes message i. The lottery tile lattice is
        # in ``ltile_rows x ltile_cols`` units regardless of the CTA tile, so
        # a 256-wide CTA tile holds twice the column tiles of a 128-wide one
        # and a 64-row tile half the row tiles of a 128-row one.
        cta_m, cta_n = tile_m, tile_n
        self.words_per_row = LANES // ltile_rows
        self.column_tiles = cta_n // ltile_cols
        self.msgs_cta = (cta_m // ltile_rows) * self.column_tiles
        assert self.msgs_cta <= _ACC_THREADS
        # The hit publish ballots whole warps, so the hashing gate is rounded
        # up to warp granularity; sub-warp tails are excluded per lane.
        self.hash_threads = -(-self.msgs_cta // 32) * 32
        # 4x64 lottery on 128x256 CTA tiles: every 4-thread quad produces and
        # hashes its own 4 messages, so an in-warp quad transpose replaces sExt
        # (8.7 KB SMEM) and both acc_sync_barrier rounds.
        self.fold_quad = (
            self.mining
            and self.lottery
            and ltile_rows == 4
            and ltile_cols == 64
            and cta_m == 128
            and cta_n == 256
        )
        # Routing finishes before any epilogue writes sAlB, so the two 288-byte
        # id-map copies and 64-byte chunk scratch alias sAlB (1 KB).
        self.alias_route_smem = (
            self.fold_quad
            and self.gemm_route
            and self.emit_output
            and cta_n * 4 >= 2 * _ROUTE_MAP_BYTES + 4 * self._route_chunk_words()
        )
        self.num_smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")

    def _route_chunk_words(self) -> int:
        """The first-tile route's chunk scratch: per-chunk hit count and last token,
        then under ``active_experts`` the fold warps' group-mask words."""
        return 2 * (self.route_rows // 32) + (_ROUTE_MASK_WORDS if self.active_experts else 0)

    @staticmethod
    def _validate_scheduler(scheduler, mma_sm, cluster_n, mining, tile_list):
        if scheduler not in SCHEDULERS:
            raise ValueError(f"scheduler must be one of {SCHEDULERS}, got {scheduler!r}")
        if scheduler == "dynamic" and mma_sm * cluster_n > 2:
            # The claim is relayed leader -> peer through one DSMEM mailbox
            # (``has_mailbox``), which spans a cluster of two -- the M pair or
            # the N pair. In a cluster of four the peers would claim
            # independently and diverge.
            raise ValueError("dynamic scheduling requires a cluster of at most two CTAs")
        if scheduler == "dynamic" and mining and cluster_n == 2:
            # The N pair's publish token is one arrive and one wait per tile,
            # so the pair's ranks have to run the same tile count. The static
            # schedule fixes that count per cluster; the dynamic one claims
            # until the counter is drained, and a rank that leaves the loop
            # while its peer still waits desynchronises the token.
            raise ValueError("the mining N pair requires the static schedule")
        if tile_list and scheduler == "dynamic":
            raise ValueError("tile_list needs the static schedule")

    @staticmethod
    def _validate_variant(mma_sm, mining, ltile_rows, ltile_cols, tile_n, cluster_n, tile_m):
        if mma_sm not in (1, 2):
            raise ValueError("mma_sm must be 1 or 2")
        if tile_n not in (128, 256, 512):
            raise ValueError("tile_n must be 128, 256 or 512")
        if cluster_n not in (1, 2):
            raise ValueError("cluster_n must be 1 or 2")
        if tile_m not in (64, 128):
            raise ValueError("tile_m must be 64 or 128")
        # The 64-row tile is the 1-SM 128-wide kernel with an M=64 UMMA; the
        # 2-CTA pair and the wide tiles keep their 128-row CTA tile.
        if tile_m == 64 and (mma_sm != 1 or tile_n != 128):
            raise ValueError("tile_m=64 requires mma_sm=1 and tile_n=128")
        # The 512-wide tile is the 2-CTA pair's (its whole TMEM is one
        # accumulator stage; on one SM the tile would fill A twice per MAC for
        # nothing).
        if tile_n == 512 and mma_sm != 2:
            raise ValueError("tile_n=512 requires mma_sm=2")
        if mining:
            GroupedGemmSm100._validate_mining_variant(
                mma_sm, ltile_rows, ltile_cols, tile_n, cluster_n, tile_m
            )

    @staticmethod
    def _validate_mining_variant(mma_sm, ltile_rows, ltile_cols, tile_n, cluster_n, tile_m):
        # The lottery's per-CTA geometry (one message per acc-update thread,
        # one accumulator row per thread) holds for either CTA tile height,
        # either UMMA shape, either tile width and with or without the
        # N-pair's A multicast (the peel entry's A_peel is loaded whole per
        # CTA; every observable is per CTA tile), as long as the tile is a
        # whole number of lottery rows.
        if tile_m % ltile_rows:
            raise ValueError(f"tile_m={tile_m} is not a multiple of ltile_rows={ltile_rows}")
        # The publish token orders exactly two ranks: rank 0 arrives once per
        # tile on a single-count barrier and every other rank waits on it, so
        # a cluster of four leaves two ranks waiting on an arrival that never
        # comes. ``select_cluster_n`` only pairs the 1-SM tile, so this is
        # unreachable through ``auto``; rejecting it keeps a directly
        # constructed kernel from hanging instead of failing.
        if cluster_n == 2 and mma_sm != 1:
            raise ValueError(
                "the mining N pair requires mma_sm=1 (the publish token spans two CTAs)"
            )
        # The in-place peel chains into the previous tile's accumulator stage
        # while the next tile's mainloop runs on another; the 512-wide tile
        # has a single stage.
        if tile_n > _UMMA_MAX_N:
            raise NotImplementedError("the mining variant supports tile_n <= 256 only")
        if ltile_rows not in SUPPORTED_LTILE_ROWS:
            raise ValueError(f"unsupported lottery tile rows: {ltile_rows}")
        if ltile_cols not in SUPPORTED_LTILE_COLS[ltile_rows]:
            raise ValueError(f"unsupported lottery tile cols: {ltile_rows}x{ltile_cols}")

    @staticmethod
    def _validate_a_gather(
        a_gather: bool, mining: bool, mma_sm: int, cluster_n: int, tile_m: int
    ) -> None:
        if not a_gather:
            return
        if not mining or mma_sm not in (1, 2) or cluster_n != 1:
            raise ValueError("a_gather needs the mining variant without the N pair")
        ops = tile_m // GATHER_ROWS
        if ops - (_GATHER_WARPS - 1) * -(-ops // _GATHER_WARPS) < 0:
            raise ValueError(f"a_gather: {_GATHER_WARPS} warps cannot split {tile_m}-row tiles")

    def _setup_attributes(self):
        """Set up configurations that are dependent on GEMM inputs."""
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_inst_tiler_mn,
        )

        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.mma_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        # One B ring stage: ``b_stage_k_tiles`` consecutive K tiles of B.
        self.b_stage_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            self.mma_tiler[2] * self.b_stage_k_tiles,
        )
        self.cluster_tile_shape_mn = (
            self.cta_tile_shape_mnk[0] * self.cluster_shape_mn[0],
            self.cta_tile_shape_mnk[1] * self.cluster_shape_mn[1],
        )
        self._setup_acc_view(tiled_mma)

        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )

        self.scale_granularity_m = 1
        self.scale_granularity_n = 128
        self.scale_granularity_k = 128
        self.scale_m_per_tile = self.cta_tile_shape_mnk[0] // self.scale_granularity_m
        self.scale_n_per_tile = self.cta_tile_shape_mnk[1] // self.scale_granularity_n
        self.scale_k_per_tile = self.cta_tile_shape_mnk[2] // self.scale_granularity_k

        if self.scale_k_per_tile != 1:
            raise ValueError("scale_k_per_tile must be 1")
        if self.scale_m_per_tile != self.cta_tile_shape_mnk[0]:
            raise ValueError("scale_m_per_tile must be cta_tile_m")
        if self.scale_n_per_tile * self.scale_granularity_n != self.cta_tile_shape_mnk[1]:
            raise ValueError("cta_tile_n must be a multiple of the N scale granularity")

        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        # A arrives per ``_A_BOX_ROWS`` box on the 1-SM tile without multicast;
        # the multicast and 2-CTA partitions load the MMA tile whole, and
        # indexed A gathers whole stages (its rows past a group zero-filled).
        self.a_box_load = not self.is_a_mcast and not self.use_2cta_instrs and not self.a_gather
        self.a_boxes_per_tile = self.cta_tile_shape_mnk[0] // _A_BOX_ROWS

        self.epi_tile = self._epilogue_tile()
        # Per-atom handoff: two N atoms, subtiles inside an atom, plain only.
        assert not self.acc_atom_handoff or (
            self.num_acc_atoms == 2
            and not self.mining
            and self.mma_inst_tiler_mn[1] % cute.size(self.epi_tile[1]) == 0
        )

        # Scale stages: one per output tile (a tile of lookahead beyond the
        # accumulator stages the MMA warp can run ahead by). Mining has none
        # (the lottery-word block and the column unscale slice take their
        # place); its peel operands travel through the A/B ring, one entry per
        # tile.
        self.num_scale_stage = 0 if self.mining else self.num_acc_stage + 2
        self.num_tile_stage = 2
        self.num_info_entries = TILE_LIST_CAP if self.tile_list else self.num_tile_stage

        # TMEM: ``num_acc_stage`` tile_n-column accumulator stages, then the
        # ``peel_stage``; 512 columns are allocated either way (the allocation
        # granularity is a power of two).
        assert (self.num_acc_stage + self.peel_stage) * self.mma_tiler[1] <= _TMEM_COLUMNS

        self.sfa_smem_layout_staged = None
        self.sfb_smem_layout_staged = None
        if not self.mining:
            self.sfa_smem_layout_staged = cute.make_layout(
                (
                    (self.scale_granularity_m, self.scale_m_per_tile),
                    (self.scale_granularity_k, self.scale_k_per_tile),
                    self.num_scale_stage,
                ),
                stride=(
                    (0, self.scale_k_per_tile),
                    (0, 1),
                    self.scale_k_per_tile * self.scale_m_per_tile,
                ),
            )
            self.sfb_smem_layout_staged = cute.make_layout(
                (
                    (self.scale_granularity_n, self.scale_n_per_tile),
                    (self.scale_granularity_k, self.scale_k_per_tile),
                    self.num_scale_stage,
                ),
                stride=(
                    (0, self.scale_k_per_tile),
                    (0, 1),
                    self.scale_k_per_tile * self.scale_n_per_tile,
                ),
            )

        # The A/B ring takes every entry the exact shared-memory footprint of
        # the variant admits (the B stage count follows the entry count,
        # ``_b_stages``); everything else (barriers, tile info, scale or
        # lottery blocks, one C staging buffer where C is TMA-stored) is
        # fixed and small. Whatever is left then deepens the C staging ring.
        self._set_c_stages(1 if self.tma_store_c else 0)
        num_ab_stage = 1
        while self._smem_bytes(tiled_mma, num_ab_stage + 1) <= self.num_smem_capacity:
            num_ab_stage += 1
        self._set_ab_stages(tiled_mma, num_ab_stage)
        if self.tma_store_c:
            num_c_stage = 1
            while (
                num_c_stage < _MAX_C_STAGES
                and self._smem_bytes(tiled_mma, num_ab_stage, num_c_stage + 1)
                <= self.num_smem_capacity
            ):
                num_c_stage += 1
            self._set_c_stages(num_c_stage)

        self.num_tmem_alloc_cols = 512

    def _epilogue_tile(self) -> tuple:
        """Epilogue subtile: the CUTLASS helper's ``128 x 32`` for BF16 C; twice as
        wide (``_STAGED_EPI_TILE_N``) where C is staged and TMA-stored by the
        full-K epilogue, whose rounds -- TMEM load, staging barriers, bulk store
        -- then each move twice the columns; the C stages grow to match. The
        mining fold keeps the helper's tile (its TMEM copies are
        ``32x32b.x32`` atoms)."""
        epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.acc_view_shape_mnk,
            self.use_2cta_instrs,
            self.c_layout,
            self.c_dtype,
        )
        if self.tma_store_c or self.direct_store_epi:
            epi_tile = (epi_tile[0], _STAGED_EPI_TILE_N)
        return epi_tile

    def _fold_tile(self) -> tuple:
        """The mining fold's TMEM subtile: ``128 x 64`` (four ``32x32b.x64``
        loads, matching one 64-column lottery tile per load) when ``fold_quad``
        is active, otherwise the CUTLASS helper's ``128 x 32``."""
        ft = sm100_utils.compute_epilogue_tile_shape(
            self.acc_view_shape_mnk,
            self.use_2cta_instrs,
            self.c_layout,
            self.c_dtype,
        )
        if self.fold_quad:
            return (ft[0], 64)
        return ft

    def _setup_acc_view(self, tiled_mma: cute.TiledMma):
        """The 128-lane TMEM view the epilogue and fold warps read the accumulator through.

        Whatever the tile height, one lane is one thread: the M=64 UMMA lands
        tile row ``r`` in lane ``r % 16 + 32 * (r // 16)``, so a 64-row tile
        occupies 16 lanes of every 32-lane quarter and the other 16 hold
        nothing; ``_tile_row`` maps a lane back to its row. The MMA warp
        addresses the same TMEM columns through the UMMA's own layout.
        """
        self.acc_view_shape_mnk = (_ACC_VIEW_ROWS, *self.cta_tile_shape_mnk[1:])
        self.acc_view_mma_tiler = (
            _ACC_VIEW_ROWS * cute.size(tiled_mma.thr_id.shape),
            *self.mma_tiler[1:],
        )
        self.tiled_mma_view = tiled_mma
        if self.cta_tile_shape_mnk[0] != _ACC_VIEW_ROWS:
            self.tiled_mma_view = sm100_utils.make_trivial_tiled_mma(
                self.a_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.acc_dtype,
                self.cta_group,
                (self.acc_view_mma_tiler[0], self.mma_inst_tiler_mn[1]),
            )

    def _smem_bytes(
        self, tiled_mma: cute.TiledMma, num_ab_stage: int, num_c_stage: int | None = None
    ) -> int:
        """Exact shared-memory footprint of the variant at the given stage counts."""
        self._set_ab_stages(tiled_mma, num_ab_stage)
        if num_c_stage is not None:
            self._set_c_stages(num_c_stage)
        return self._make_shared_storage().size_in_bytes()

    def _set_c_stages(self, num_c_stage: int):
        """Bind the C staging depth (TMA-stored variants only; 0 otherwise)."""
        self.num_c_stage = num_c_stage
        self.c_smem_layout_staged = None
        if num_c_stage:
            self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, num_c_stage
            )

    def _b_stages(self, num_ab_stage: int) -> int:
        """B ring stages for an entry ring of ``num_ab_stage`` K tiles.

        A B stage is released after its last K tile, so the producer, at most
        ``num_ab_stage`` entries ahead of the MMA, can have one more B stage
        in flight than the entries span; with that stage it never waits on a B
        stage the MMA is still reading (a peel entry, one per tile, may cost a
        short wait).
        """
        if self.b_stage_k_tiles == 1:
            return num_ab_stage
        return -(-num_ab_stage // self.b_stage_k_tiles) + 1

    def _set_ab_stages(self, tiled_mma: cute.TiledMma, num_ab_stage: int):
        """Bind the A/B ring depth and every layout staged over it."""
        self.num_ab_stage = num_ab_stage
        self.num_b_stage = self._b_stages(num_ab_stage)
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.num_ab_stage,
        )
        # The same A stages addressed per box: box ``b`` of stage ``s`` is
        # entry ``s * a_boxes_per_tile + b`` (rows ``b * _A_BOX_ROWS`` on, the
        # SW128 K-major stage is row-major in 1 KB atoms).
        self.a_box_smem_layout_staged = None
        if self.a_box_load:
            self.a_box_smem_layout_staged = sm100_utils.make_smem_layout(
                self.a_major_mode,
                (_A_BOX_ROWS, self.mma_tiler[2]),
                self.a_dtype,
                self.a_boxes_per_tile * self.num_ab_stage,
            )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.b_stage_tiler,
            self.b_dtype,
            self.num_b_stage,
        )
        self.tiled_mma_peel = None
        self.pa_smem_layout_staged = None
        self.pb_smem_layout_staged = None
        if self.mining and self.emit_output:
            self._setup_peel_layouts(tiled_mma)
        self.tiled_mma_f2, self.f2_smem_layout_staged, self.f2_stage_tiler = None, None, None
        if self.gemm_peel:
            self._setup_f2_layouts()

    def _setup_f2_layouts(self):
        """``gemm_peel``: the F2 job's N = R UMMA and its B operand view, the first
        R rows of each B stage (per CTA: half of them) under the B stages' swizzle
        and strides, so its loads and UMMAs use a corner of the ring's B stages.
        Its accumulator is the first R columns of accumulator stage 0."""
        assert self.b_stage_k_tiles == 1 and not self.acc_atom_handoff
        f2_n = R2 // 2
        self.tiled_mma_f2 = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            (self.mma_tiler[0], f2_n),
        )
        self.f2_stage_tiler = (self.mma_tiler[0], f2_n, self.mma_tiler[2])
        f2 = sm100_utils.make_smem_layout_b(
            self.tiled_mma_f2, self.f2_stage_tiler, self.b_dtype, self.num_b_stage
        )
        self.f2_smem_layout_staged = cute.make_composed_layout(
            f2.inner,
            0,
            cute.make_layout(f2.outer.shape, stride=self.b_smem_layout_staged.outer.stride),
        )

    def _f2_a_smem_layout_staged(self):
        """``gemm_peel``: the A stages per ``_F2_ROWS``-row box; box 0 of stage
        ``s`` (entry ``s * cta_m / _F2_ROWS``) is the stage's first rows."""
        return sm100_utils.make_smem_layout(
            self.a_major_mode,
            (_F2_ROWS, self.mma_tiler[2]),
            self.a_dtype,
            self.cta_tile_shape_mnk[0] // _F2_ROWS * self.num_ab_stage,
        )

    def _setup_peel_layouts(self, tiled_mma: cute.TiledMma):
        """Peel UMMA and its operand layouts, aliased onto the A/B ring stages.

        A BF16 ``tile_m x R2`` (``tile_n x R2``) peel operand occupies exactly
        the bytes of one e4m3 ``tile_m x 128`` (``tile_n x 128``) K tile under
        the same 128-byte swizzle, so a peel entry is loaded and consumed like
        a K tile: A_peel in the entry's A stage, B_peel in the first K tile of
        a B stage (``pb_smem_layout_staged`` is staged per K tile of the B
        ring, ``b_stage_k_tiles`` per B stage).
        """
        bf16 = cutlass.BFloat16
        # Same instruction M/N (and CTA group) as the FP8 mainloop, so the
        # peel accumulates into the identical TMEM layout.
        self.tiled_mma_peel = sm100_utils.make_trivial_tiled_mma(
            bf16,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )
        assert self.tiled_mma_peel.partition_shape_C(
            self.mma_tiler[:2]
        ) == tiled_mma.partition_shape_C(self.mma_tiler[:2]), (
            "peel UMMA must share the mainloop accumulator TMEM layout"
        )
        peel_tiler = (self.mma_tiler[0], self.mma_tiler[1], R2)
        self.pa_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma_peel, peel_tiler, bf16, self.num_ab_stage
        )
        self.pb_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma_peel, peel_tiler, bf16, self.num_b_stage * self.b_stage_k_tiles
        )
        for peel_layout, ab_layout, ab_dtype in (
            (self.pa_smem_layout_staged, self.a_smem_layout_staged, self.a_dtype),
            (self.pb_smem_layout_staged, self.b_smem_layout_staged, self.b_dtype),
        ):
            assert cute.size_in_bytes(bf16, peel_layout) == cute.size_in_bytes(
                ab_dtype, ab_layout
            ), "peel operand stages must alias the A/B ring stages byte for byte"

    @cute.jit
    def mine(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor | None,
        m_indptr: cute.Tensor,
        m_valid: cute.Tensor,
        sched_counter: cute.Tensor | None,
        group_order: cute.Tensor | None,
        a_peel: cute.Tensor | None,
        b_peel: cute.Tensor | None,
        alpha_a: cute.Tensor | None,
        inv_alpha_b: cute.Tensor | None,
        pow_key: cute.Tensor,
        threshold: cute.Tensor,
        record: cute.Tensor,
        lock: cute.Tensor,
        hash_b: cute.Tensor,
        codes_src: cute.Tensor | None,
        scales_src: cute.Tensor | None,
        codes_dst: cute.Tensor | None,
        scales_dst: cute.Tensor | None,
        n: Int32,
        layer_id: Int32,
        record_hits: Int32,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        swiglu_scales: cute.Tensor | None = None,
        segments: cute.Tensor | None = None,
        a_rows: cute.Tensor | None = None,
        store_rows: cute.Tensor | None = None,
        f2: cute.Tensor | None = None,
        x_scale: cute.Tensor | None = None,
        launch_flags: cute.Tensor | None = None,
        route_ids: cute.Tensor | None = None,
        route_id_map: cute.Tensor | None = None,
        route_pad_key: cute.Tensor | None = None,
        route_down_key: cute.Tensor | None = None,
        route_real_rows: Int32 | None = None,
        route_down_real_rows: Int32 | None = None,
        route_pad_valid: cute.Tensor | None = None,
        route_down_segments: cute.Tensor | None = None,
        route_down_a_rows: cute.Tensor | None = None,
        route_down_positions: cute.Tensor | None = None,
        route_ordered: cute.Tensor | None = None,
        route_indptr: cute.Tensor | None = None,
        peel_order: cute.Tensor | None = None,
        down_flags: cute.Tensor | None = None,
        combine_tokens: cute.Tensor | None = None,
        route_overflow: cute.Tensor | None = None,
    ):
        """Launch the MoE mining variant.

        :param a: (cum_m, k) e4m3 noisy A' rows, permuted so every group's rows
            are contiguous and in ascending token order
        :param b: (num_groups * n, k) e4m3 noisy B' (experts stacked along rows)
        :param c: (cum_m, n) bf16 unscaled peeled output (``None`` lottery-only)
        :param m_indptr: (num_groups + 1,) int32 exclusive prefix sums (no alignment)
        :param m_valid: (num_groups,) int32 real token count per group; lottery
            tiles reaching past it (pad rows, or the trailing partial tile of an
            unpadded group) are hashed but never published
        :param a_peel: (cum_m, 2R) bf16, :param b_peel: (num_groups * n, 2R) bf16
        :param alpha_a: (cum_m,) bf16 row scale, :param inv_alpha_b: (num_groups * n,) f32
        :param pow_key: (8,) u32 keyed-BLAKE3 key (= cA), :param threshold: (8,) u32 LE
        :param record: (64,) u32 mapped pinned hit record, :param lock: (1,) i32 latch
        :param hash_b: (8,) u32 commitment hash B stamped into hits
        :param codes_src: flat u32 view of the permuted (cum_m, k) int8 codes plane,
            :param scales_src: of the permuted (cum_m, k/8) bf16 scales plane; the
            winning group's rows are snapshotted into ``codes_dst`` / ``scales_dst``
            when they fit (decided at run time), otherwise the record is payload-less
        :param sched_counter: / :param group_order: as in ``__call__``
        :param segments: (segmented variant only) flat u32 segment table: words
            ``[0, G]`` are each group's first segment index (exclusive prefix,
            ``G + 1`` entries), then ``SEGMENT_WORDS`` words per segment: its first
            permuted row (a multiple of ``ltile_rows`` past the group's start),
            its row count, its real row count, its expert id and its 8-word
            jackpot key. ``pow_key`` is then unused.
        :param a_rows: (``a_gather`` variant only) (cum_m,) int32 source row of
            every permuted row; ``a`` is then the unpermuted (rows, k) source
        :param store_rows: (``store_rows`` variant only) (num_groups,) int32:
            the rows of each group whose output is stored, its first ones
            (clamped to the group); later rows of ``c`` are left unwritten
        :param f2: / :param x_scale: / :param launch_flags: (``gemm_peel`` only) the
            layer's (R, k) e4m3 F2, the first source rows' (m,) fp32 per-row scale
            (any stride) and ``PEEL_FLAG_WORDS`` int32 words, zero before the
            first launch (the launch leaves them zero): the launch writes source rows ``[0, m)`` of
            ``a_peel`` as ``[0 | bf16(A' F2^T)]`` and reads a stored row's
            ``alpha_a`` as ``bf16(1 / x_scale)``
        :param route_ids: ... / :param route_indptr: (``gemm_route`` only) the
            gathered (T, top_k) int32 router ids (any row stride), the
            ``(global experts + 1,)`` id map, the pad and down pad jackpot keys
            ((8,) u32), both pad planes' first source rows, and the tables the
            launch writes besides ``a_rows`` / ``segments`` / ``store_rows``:
            ``pad_valid``, the down launch's ``segments`` / ``a_rows`` /
            ``positions``, ``ordered`` and the routed rows' prefix
            (the down launch's routed layout); ``launch_flags`` then holds
            ``ROUTE_FLAG_WORDS`` words
        :param peel_order: (``peel_ordered`` only) the routed rows' (slots,) int32
            source rows (``ordered``); ``x_scale`` is then the routed rows' (G + 1,)
            int32 prefix, whose last word counts them, and ``launch_flags`` holds
            ``peel_flag_words(G)`` words
        """
        assert self.mining, "``mine`` is the mining variant's entry point"
        assert (store_rows is not None) == self.store_rows
        assert (segments is not None) == self.segmented
        assert (a_rows is not None) == self.a_gather
        assert all((t is not None) == self.gemm_peel for t in (f2, x_scale))
        assert (launch_flags is not None) == (self.gemm_peel or self.gemm_route)
        route = (
            route_ids, route_id_map, route_pad_key, route_down_key, route_real_rows,
            route_down_real_rows, route_pad_valid, route_down_segments, route_down_a_rows,
            route_down_positions, route_ordered, route_indptr,
        )  # fmt: skip
        assert all((t is not None) == self.gemm_route for t in route)
        assert (peel_order is not None) == self.peel_ordered
        assert (down_flags is not None) == self.signal_down
        assert (combine_tokens is not None) == self.reduce_combine
        assert (route_overflow is not None) == (self.route_rows > _ROUTE_ONE_BLOCK_ROWS)
        output_tensors = (c, a_peel, b_peel, alpha_a, inv_alpha_b)
        assert all((t is not None) == self.emit_output for t in output_tensors), (
            "output, peel, and unscale tensor presence must match the compiled output variant"
        )
        payload_tensors = (codes_src, scales_src, codes_dst, scales_dst)
        assert all((t is not None) == self.snapshot_payload for t in payload_tensors), (
            "payload tensor presence must match the compiled snapshot variant"
        )
        self._launch(
            a,
            b,
            c,
            None,
            None,
            m_indptr,
            n,
            max_active_clusters,
            stream,
            sched_counter=sched_counter,
            group_order=group_order,
            m_valid=m_valid,
            a_peel=a_peel,
            b_peel=b_peel,
            alpha_a=alpha_a,
            inv_alpha_b=inv_alpha_b,
            pow_key=pow_key,
            threshold=threshold,
            record=record,
            lock=lock,
            hash_b=hash_b,
            codes_src=codes_src,
            scales_src=scales_src,
            codes_dst=codes_dst,
            scales_dst=scales_dst,
            layer_id=layer_id,
            record_hits=record_hits,
            swiglu_scales=swiglu_scales,
            segments=segments,
            a_rows=a_rows,
            store_rows=store_rows,
            f2=f2,
            x_scale=x_scale,
            launch_flags=launch_flags,
            route=route if self.gemm_route else None,
            peel_order=peel_order,
            down_flags=down_flags,
            combine_tokens=combine_tokens,
            route_overflow=route_overflow,
        )

    def _launch(  # noqa: C901 (trace-time setup shared by both entry points)
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor | None,
        sfa: cute.Tensor | None,
        sfb: cute.Tensor | None,
        m_indptr: cute.Tensor,
        n,
        max_active_clusters,
        stream: cuda.CUstream,
        *,
        sched_counter=None,
        group_order=None,
        m_valid=None,
        a_peel=None,
        b_peel=None,
        alpha_a=None,
        inv_alpha_b=None,
        pow_key=None,
        threshold=None,
        record=None,
        lock=None,
        hash_b=None,
        codes_src=None,
        scales_src=None,
        codes_dst=None,
        scales_dst=None,
        layer_id=None,
        record_hits=None,
        swiglu_scales=None,
        segments=None,
        a_rows=None,
        store_rows=None,
        f2=None,
        x_scale=None,
        launch_flags=None,
        route=None,
        peel_order=None,
        down_flags=None,
        combine_tokens=None,
        route_overflow=None,
    ):
        k = a.shape[1]
        # Launch-wide TMA views. A is bounded by its real rows and a group is a
        # row offset; not the ragged view, whose loads touch memory past A (a
        # few-row A ending at unmapped memory faults). B is addressed by its
        # group row offset.
        a3 = self._rows_view(a)
        b3 = cute.make_tensor(
            b.iterator,
            cute.make_layout((b.shape[0], b.shape[1], 1), stride=(b.stride[0], 1, 0)),
        )
        # The fused SwiGLU stores C itself; its epilogue tiles as for bf16 C.
        if c is not None and not self.swiglu:
            self.c_dtype: type[cutlass.Numeric] = c.element_type
        else:
            self.c_dtype = cutlass.BFloat16
        self.a_dtype: type[cutlass.Numeric] = a.element_type
        self.b_dtype: type[cutlass.Numeric] = b.element_type
        self.sfa_dtype: type[cutlass.Numeric] = sfa.element_type if sfa is not None else Float32
        self.sfb_dtype: type[cutlass.Numeric] = sfb.element_type if sfb is not None else Float32
        self.a_major_mode = cute.nvgpu.OperandMajorMode.K
        self.b_major_mode = cute.nvgpu.OperandMajorMode.K
        self.c_layout = utils.LayoutEnum.ROW_MAJOR

        if cutlass.const_expr(self.a_dtype != self.b_dtype):
            raise TypeError(f"Type must match: {self.a_dtype} != {self.b_dtype}")
        assert (sched_counter is not None) == self.dynamic_sched, (
            "sched_counter presence must match the compiled scheduler"
        )
        assert (group_order is not None) == self.has_group_order, (
            "group_order presence must match the compiled variant"
        )

        self._setup_attributes()
        # Coordinate template of one MMA tile through the 128-lane view: the
        # accumulator / epilogue register partitions are shaped from it
        # (never dereferenced).
        c_tile3 = cute.make_identity_tensor((*self.acc_view_mma_tiler[:2], 1))

        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_inst_tiler_mn,
        )
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_op = self._get_tma_atom_kind(atom_thr_size, self.is_a_mcast)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a3,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        # Partial tiles load A per ``_A_BOX_ROWS`` box through a second
        # descriptor over the same tensor (the coordinate tensor is the
        # same); full tiles keep the single whole-tile box.
        tma_atom_a_box = None
        if self.a_box_load:
            a_box_tiler = (_A_BOX_ROWS, self.mma_tiler[2])
            tma_atom_a_box, _ = cpasync.make_tiled_tma_atom(
                a_op,
                a3,
                cute.slice_(self.a_box_smem_layout_staged, (None, None, 0)),
                cute.composition(cute.make_identity_layout(a3.shape), a_box_tiler),
            )

        # Indexed A: one-row SW128 boxes of the source, and of a 128-byte-row
        # (e4m3) view of the BF16 (rows, 2R) peel source for the peel entry.
        tma_atom_a_gather = tma_atom_pa_gather = None
        if cutlass.const_expr(self.a_gather):
            if cutlass.const_expr(self.mma_tiler[2] * self.a_dtype.width // 8 != GATHER_ROW_BYTES):
                raise ValueError("indexed A needs 128-byte K tiles")
            tma_atom_a_gather = make_row_gather_atom(a)
        # Indexed A: the peel entry's A_peel rows gathered the same way.
        if cutlass.const_expr(self.a_gather and a_peel is not None):
            tma_atom_pa_gather = make_row_gather_atom(
                cute.make_tensor(
                    cute.recast_ptr(a_peel.iterator, dtype=cutlass.Float8E4M3FN),
                    cute.make_layout(
                        (a_peel.shape[0], 2 * a_peel.shape[1]), stride=(2 * a_peel.stride[0], 1)
                    ),
                )
            )

        b_op = self._get_tma_atom_kind(atom_thr_size, self.is_b_mcast)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b3,
            b_smem_layout,
            self.b_stage_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        # Transaction bytes of a ring entry: A's K tile (per box where A is
        # box-loaded), plus a whole B stage on the entry that opens one; a
        # peel entry carries A_peel and B_peel (one K tile of B each).
        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        self.num_tma_a_bytes = a_copy_size * atom_thr_size
        self.num_tma_a_box_bytes = a_copy_size // self.a_boxes_per_tile
        self.num_tma_b_bytes = b_copy_size * atom_thr_size
        self.num_tma_load_bytes = self.num_tma_a_bytes + self.num_tma_b_bytes
        # F2 jobs: B is F2 through a descriptor of its own (rows past F2 read as zeros).
        tma_atom_f2, tma_tensor_f2, tma_atom_f2a = None, None, None
        self.num_tma_f2_bytes = 0
        if self.gemm_peel:
            f2_3 = cute.make_tensor(
                f2.iterator,
                cute.make_layout((f2.shape[0], f2.shape[1], 1), stride=(f2.stride[0], 1, 0)),
            )
            f2_smem_layout = cute.slice_(self.f2_smem_layout_staged, (None, None, None, 0))
            tma_atom_f2, tma_tensor_f2 = cute.nvgpu.make_tiled_tma_atom_B(
                b_op,
                f2_3,
                f2_smem_layout,
                self.f2_stage_tiler,
                self.tiled_mma_f2,
                self.cluster_layout_vmnk.shape,
            )
            self.f2_slice_bytes = cute.size_in_bytes(self.b_dtype, f2_smem_layout)
            self.num_tma_f2_bytes = self.f2_slice_bytes * atom_thr_size
            tma_atom_f2a, _ = cpasync.make_tiled_tma_atom(
                self._get_tma_atom_kind(atom_thr_size, False),
                a3,
                cute.slice_(self._f2_a_smem_layout_staged(), (None, None, 0)),
                cute.composition(
                    cute.make_identity_layout(a3.shape), (_F2_ROWS, self.mma_tiler[2])
                ),
            )
            self.num_tma_f2_bytes += _F2_ROWS * self.mma_tiler[2] * atom_thr_size
        self.num_tma_peel_b_bytes = (b_copy_size // self.b_stage_k_tiles) * atom_thr_size
        self.num_tma_peel_bytes = (
            a_copy_size + b_copy_size // self.b_stage_k_tiles
        ) * atom_thr_size

        # C: a TMA-stored variant goes through a ragged-row descriptor (rows
        # past a group's end are outside its bounds and clip); the register
        # store addresses the plain tensor.
        tma_atom_c, mC = None, c
        if self.tma_store_c:
            c3 = self._ragged_rows_view(c)
            tma_atom_c, mC = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                c3,
                cute.slice_(self.c_smem_layout_staged, (None, None, 0)),
                cute.composition(cute.make_identity_layout(c3.shape), self.epi_tile),
            )

        # Mining output mode: BF16 peel operands through global descriptors.
        # Groups use row-offset coordinates (no descriptor rewrite). Rows past
        # a group's end are suppressed by the bounded C descriptor where C is
        # TMA-stored and by the register epilogue's per-row validity where it
        # is not. Wide B/B-peel loads may overhang its columns; stores and
        # lottery publication exclude those columns.
        tma_atom_pa, tma_tensor_pa, tma_atom_pb, tma_tensor_pb = (None,) * 4
        if self.mining and self.emit_output:
            pa3 = cute.make_tensor(
                a_peel.iterator,
                cute.make_layout(
                    (a_peel.shape[0], a_peel.shape[1], 1), stride=(a_peel.stride[0], 1, 0)
                ),
            )
            pb3 = cute.make_tensor(
                b_peel.iterator,
                cute.make_layout(
                    (b_peel.shape[0], b_peel.shape[1], 1), stride=(b_peel.stride[0], 1, 0)
                ),
            )
            peel_tiler = (self.mma_tiler[0], self.mma_tiler[1], R2)
            tma_atom_pa, tma_tensor_pa = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
                pa3,
                cute.slice_(self.pa_smem_layout_staged, (None, None, None, 0)),
                peel_tiler,
                self.tiled_mma_peel,
                self.cluster_layout_vmnk.shape,
            )
            tma_atom_pb, tma_tensor_pb = cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
                pb3,
                cute.slice_(self.pb_smem_layout_staged, (None, None, None, 0)),
                peel_tiler,
                self.tiled_mma_peel,
                self.cluster_layout_vmnk.shape,
            )

        # Grid: persistent, one CTA per SM (as the CUTLASS group scheduler
        # does when problem shapes live on device), capped by an upper bound
        # on the tile count that needs no device sync.
        cum_m = a_rows.shape[0] if cutlass.const_expr(self.a_gather) else a.shape[0]
        num_groups = m_indptr.shape[0] - 1
        cluster_tile_m, cluster_tile_n = self.cluster_tile_shape_mn
        n_tiles = (n + cluster_tile_n - 1) // cluster_tile_n
        m_tiles_bound = (cum_m + cluster_tile_m - 1) // cluster_tile_m + num_groups
        tiles_bound = m_tiles_bound * n_tiles
        num_clusters = cutlass.min(Int32(max_active_clusters), tiles_bound)
        grid = (num_clusters * self.cluster_shape_mn[0], self.cluster_shape_mn[1], 1)

        self.shared_storage = self._make_shared_storage()

        self.kernel(
            tiled_mma,
            self.tiled_mma_view,
            self.tiled_mma_peel,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_a_box,
            tma_atom_b,
            tma_tensor_b,
            b3,
            tma_atom_c,
            mC,
            tma_atom_pa,
            tma_tensor_pa,
            tma_atom_pb,
            tma_tensor_pb,
            c_tile3,
            k,
            n,
            Int32(cum_m),
            sfa,
            sfb,
            m_indptr,
            m_valid,
            sched_counter,
            group_order,
            alpha_a,
            inv_alpha_b,
            pow_key,
            threshold,
            record,
            lock,
            hash_b,
            codes_src,
            scales_src,
            codes_dst,
            scales_dst,
            layer_id,
            record_hits,
            swiglu_scales,
            segments,
            tma_atom_a_gather,
            a_rows,
            tma_atom_pa_gather,
            store_rows,
            tma_atom_f2,
            tma_tensor_f2,
            tma_atom_f2a,
            a_peel if self.gemm_peel else None,
            x_scale,
            launch_flags,
            *(route if route is not None else (None,) * 12),
            peel_order,
            down_flags,
            combine_tokens,
            route_overflow,
            self.tiled_mma_f2,
            self.f2_smem_layout_staged,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.a_box_smem_layout_staged,
            self.b_smem_layout_staged,
            self.c_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.pa_smem_layout_staged,
            self.pb_smem_layout_staged,
            self.epi_tile,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )
        return

    def _make_shared_storage(self):  # noqa: C901 (three struct variants, conditional members)
        """The CTA's shared-memory struct for the compiled variant."""
        align = self.buffer_align_bytes
        a_size = cute.cosize(self.a_smem_layout_staged.outer)
        b_size = cute.cosize(self.b_smem_layout_staged.outer)
        num_ab, num_acc, num_tile = self.num_ab_stage, self.num_acc_slots, self.num_tile_stage
        # Ring: a full/empty pair per stage. List: one full barrier per entry.
        info_size = self.info_words * self.num_info_entries
        num_info_mbar = TILE_LIST_CAP if self.tile_list else num_tile * 2
        if self.peel_ordered:
            num_info_mbar = TILE_LIST_CAP + 1  # the shared peel-ready barrier
        elif self._late_first_peel():
            num_info_mbar += 1  # the F2-ready barrier, entry TILE_LIST_CAP
        info_align = 16 if self.tile_list else 1
        # B stages spanning several K tiles are released on their own barriers.
        has_b_mbar = self.b_stage_k_tiles > 1
        num_b = self.num_b_stage
        # 2-CTA dynamic schedule: the leader relays each fetched linear tile
        # index to its peer through this mailbox (data + full/empty barriers).
        has_mailbox = self.has_mailbox
        publish_token = self.publish_token
        stage_c = self.tma_store_c
        c_size = cute.cosize(self.c_smem_layout_staged.outer) if stage_c else 0
        gemm_peel = self.gemm_peel
        gemm_route = self.gemm_route
        route_smem = gemm_route and not self.alias_route_smem
        route_chunk_words = self._route_chunk_words()

        if not self.mining:
            num_scale = self.num_scale_stage

            @cute.struct
            class SharedStorage:
                # tile info (``_RING_INFO_WORDS`` / ``_LIST_INFO_WORDS``)
                sInfo: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, info_size], info_align]
                if has_mailbox:
                    sFetch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, num_tile], 16]
                    fetch_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_tile * 2]
                ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_ab * 2]
                if has_b_mbar:
                    b_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_b * 2]
                scale_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_scale * 2]
                acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_acc * 2]
                tile_info_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_info_mbar]
                tmem_dealloc_mbar_ptr: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                # cp.async scale stages (16-byte aligned; no swizzle)
                sSFA: cute.struct.Align[
                    cute.struct.MemRange[self.sfa_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                    16,
                ]
                sSFB: cute.struct.Align[
                    cute.struct.MemRange[self.sfb_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                    16,
                ]
                if stage_c:
                    # (EPI_TILE_M, EPI_TILE_N, STAGE)
                    sC: cute.struct.Align[cute.struct.MemRange[self.c_dtype, c_size], align]
                # (MMA, MMA_M, MMA_K, STAGE)
                sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, a_size], align]
                # (MMA, MMA_N, MMA_K, STAGE)
                sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, b_size], align]

            return SharedStorage

        sext_size = 0 if self.fold_quad else self.msgs_cta * _SEXT_PAD
        has_sext = sext_size > 0
        if self.emit_output:
            salb_size = self.cta_tile_shape_mnk[1]

            @cute.struct
            class SharedStorage:
                sInfo: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, info_size], info_align]
                if has_mailbox:
                    sFetch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, num_tile], 16]
                    fetch_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_tile * 2]
                ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_ab * 2]
                if has_b_mbar:
                    b_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_b * 2]
                acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_acc * 2]
                tile_info_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_info_mbar]
                # the peeled accumulator (UMMA commit -> epilogue release), one
                # slot per accumulator stage
                peel_acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
                if gemm_peel:
                    # the F2 job's accumulator (UMMA commit -> epilogue release)
                    f2_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                if route_smem:
                    # each routing warp's copy of the id map, then the fold warps'
                    sIdMap: cute.struct.Align[
                        cute.struct.MemRange[cutlass.Int8, 5 * _ROUTE_MAP_BYTES], 16
                    ]
                    # the fold warps' first-tile route (``_route_chunk_words``)
                    sRouteChunks: cute.struct.Align[
                        cute.struct.MemRange[cutlass.Int32, route_chunk_words], 16
                    ]
                if publish_token:
                    publish_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                tmem_dealloc_mbar_ptr: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                # staged lottery words, one padded 16-word row per message
                if has_sext:
                    sExt: cute.struct.Align[cute.struct.MemRange[Uint32, sext_size], 16]
                # this tile's column unscale slice
                sAlB: cute.struct.Align[cute.struct.MemRange[Float32, salb_size], 16]
                if stage_c:
                    sC: cute.struct.Align[cute.struct.MemRange[self.c_dtype, c_size], align]
                # the BF16 peel operands alias one A stage and one K tile of a B stage
                sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, a_size], align]
                sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, b_size], align]

            return SharedStorage

        @cute.struct
        class SharedStorage:
            sInfo: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, info_size], info_align]
            if has_mailbox:
                sFetch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, num_tile], 16]
                fetch_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_tile * 2]
            ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_ab * 2]
            if has_b_mbar:
                b_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_b * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_acc * 2]
            tile_info_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_info_mbar]
            if publish_token:
                publish_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            if has_sext:
                sExt: cute.struct.Align[cute.struct.MemRange[Uint32, sext_size], 16]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, a_size], align]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, b_size], align]

        return SharedStorage

    @cute.jit
    def _prefetch_lines_l2(self, table: cute.Tensor, lane_idx: Int32):
        """Warm the L2 lines of a small 1-D table, one line per lane (whole warp)."""
        elems_per_line = _L2_LINE_BYTES // (table.element_type.width // 8)
        num_elems = cute.size(table)
        for elem in cutlass.range(
            lane_idx * elems_per_line, num_elems, cute.arch.WARP_SIZE * elems_per_line
        ):
            cute.arch.prefetch((table.iterator + elem).llvm_ptr, cache_level="L2")

    @staticmethod
    def _rows_view(t: cute.Tensor) -> cute.Tensor:
        """Rank-4 view of a row-major ``(rows, cols)`` tensor with the ragged
        view's mode order and unit extra modes: the same coordinate tensor
        layout, bounded by the real rows."""
        row = t.stride[0]
        return cute.make_tensor(
            t.iterator,
            cute.make_layout((t.shape[0], t.shape[1], 1, 1), stride=(row, 1, row, row)),
        )

    # ------------------------------------------------------------------
    # Tile scheduler helpers (scheduler warp only)
    # ------------------------------------------------------------------

    @cute.jit
    def _make_group_sfa(
        self, sfa: cute.Tensor, m_off: Int32, m_cnt: Int32, k_blocks: Int32
    ) -> cute.Tensor:
        """SFA of one group viewed as ((1, m), (128, k/128), 1)."""
        if cutlass.const_expr(self.scale_major_k):
            # (cum_m, k/128) row-major
            ptr = cute.domain_offset((m_off, 0), sfa).iterator
            stride_m = sfa.stride[0]
            stride_k = 1
        else:
            # (k/128, cum_m) row-major
            ptr = cute.domain_offset((0, m_off), sfa).iterator
            stride_m = 1
            stride_k = sfa.stride[0]
        return cute.make_tensor(
            ptr,
            cute.make_layout(
                (
                    (self.scale_granularity_m, m_cnt),
                    (self.scale_granularity_k, k_blocks),
                    1,
                ),
                stride=((0, stride_m), (0, stride_k), 0),
            ),
        )

    @cute.jit
    def _make_group_sfb(
        self, sfb: cute.Tensor, group_idx: Int32, n_blocks: Int32, k_blocks: Int32
    ) -> cute.Tensor:
        """SFB of one group viewed as ((128, n/128), (128, k/128), 1)."""
        ptr = cute.domain_offset((group_idx, 0, 0), sfb).iterator
        if cutlass.const_expr(self.scale_major_k):
            # (num_groups, n/128, k/128)
            stride_n = sfb.stride[1]
            stride_k = 1
        else:
            # (num_groups, k/128, n/128)
            stride_n = 1
            stride_k = sfb.stride[1]
        return cute.make_tensor(
            ptr,
            cute.make_layout(
                (
                    (self.scale_granularity_n, n_blocks),
                    (self.scale_granularity_k, k_blocks),
                    1,
                ),
                stride=((0, stride_n), (0, stride_k), 0),
            ),
        )

    @cute.kernel
    def kernel(  # noqa: C901
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_view: cute.TiledMma,
        tiled_mma_peel: cute.TiledMma | None,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_a_box: cute.CopyAtom | None,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        mB_raw: cute.Tensor,
        tma_atom_c: cute.CopyAtom | None,
        mC_mnl: cute.Tensor | None,
        tma_atom_pa: cute.CopyAtom | None,
        mPa_mkl: cute.Tensor | None,
        tma_atom_pb: cute.CopyAtom | None,
        mPb_nkl: cute.Tensor | None,
        cTile_mnl: cute.Tensor,
        k: Int32,
        n: Int32,
        cum_m: Int32,
        mSFA: cute.Tensor | None,
        mSFB: cute.Tensor | None,
        m_indptr: cute.Tensor,
        m_valid: cute.Tensor | None,
        mSched: cute.Tensor | None,
        mOrder: cute.Tensor | None,
        mAlA: cute.Tensor | None,
        mAlB: cute.Tensor | None,
        mKey: cute.Tensor | None,
        mThr: cute.Tensor | None,
        mRecord: cute.Tensor | None,
        mLock: cute.Tensor | None,
        mHashB: cute.Tensor | None,
        mCodesSrc: cute.Tensor | None,
        mScalesSrc: cute.Tensor | None,
        mCodesDst: cute.Tensor | None,
        mScalesDst: cute.Tensor | None,
        layer_id: Int32 | None,
        record_hits: Int32 | None,
        mSwScales: cute.Tensor | None,
        mSeg: cute.Tensor | None,
        tma_atom_a_gather: cute.CopyAtom | None,
        mARows: cute.Tensor | None,
        tma_atom_pa_gather: cute.CopyAtom | None,
        mStoreRows: cute.Tensor | None,
        tma_atom_f2: cute.CopyAtom | None,
        mF2_nkl: cute.Tensor | None,
        tma_atom_f2a: cute.CopyAtom | None,
        mPeelA: cute.Tensor | None,
        mXs: cute.Tensor | None,
        mFlags: cute.Tensor | None,
        mRIds: cute.Tensor | None,
        mRIdMap: cute.Tensor | None,
        mRPadKey: cute.Tensor | None,
        mRDKey: cute.Tensor | None,
        r_real_rows: Int32 | None,
        r_d_real_rows: Int32 | None,
        mRPadValid: cute.Tensor | None,
        mRDSeg: cute.Tensor | None,
        mRDARows: cute.Tensor | None,
        mRDPos: cute.Tensor | None,
        mROrdered: cute.Tensor | None,
        mRIndptr: cute.Tensor | None,
        mPeelOrd: cute.Tensor | None,
        mDownFlags: cute.Tensor | None,
        mCombineTokens: cute.Tensor | None,
        mROverflow: cute.Tensor | None,
        tiled_mma_f2: cute.TiledMma | None,
        f2_smem_layout_staged: cute.ComposedLayout | None,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        a_box_smem_layout_staged: cute.ComposedLayout | None,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged: cute.ComposedLayout | None,
        sfa_smem_layout_staged: cute.Layout | None,
        sfb_smem_layout_staged: cute.Layout | None,
        pa_smem_layout_staged: cute.ComposedLayout | None,
        pb_smem_layout_staged: cute.ComposedLayout | None,
        epi_tile: cute.Tile,
    ):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        lane_idx = cute.arch.lane_idx()
        mining = cutlass.const_expr(self.mining)
        emit_output = cutlass.const_expr(self.emit_output)
        has_peel = cutlass.const_expr(self.mining and self.emit_output)
        tma_store_c = cutlass.const_expr(self.tma_store_c)
        acc_atom_handoff = cutlass.const_expr(self.acc_atom_handoff)
        if cutlass.const_expr(mining):
            # The extents ``_HitPublishMixin`` stamps into hit records.
            self.problem_n, self.problem_k = n, k

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            if cutlass.const_expr(self.a_box_load):
                cpasync.prefetch_descriptor(tma_atom_a_box)
            if cutlass.const_expr(self.a_gather):
                cpasync.prefetch_descriptor(tma_atom_a_gather)
            if cutlass.const_expr(tma_atom_pa_gather is not None):
                cpasync.prefetch_descriptor(tma_atom_pa_gather)
            cpasync.prefetch_descriptor(tma_atom_b)
            if cutlass.const_expr(tma_store_c):
                cpasync.prefetch_descriptor(tma_atom_c)
            if cutlass.const_expr(has_peel):
                cpasync.prefetch_descriptor(tma_atom_pa)
                cpasync.prefetch_descriptor(tma_atom_pb)
            if cutlass.const_expr(self.gemm_peel):
                cpasync.prefetch_descriptor(tma_atom_f2)
                cpasync.prefetch_descriptor(tma_atom_f2a)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        #
        # Setup cta/thread coordinates
        #
        bidx, bidy, bidz = cute.arch.block_idx()
        grid_dim = cute.arch.grid_dim()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()

        # Problem dimensions shared by all groups.
        num_groups = m_indptr.shape[0] - 1
        k_blocks = k // self.scale_granularity_k
        n_blocks = n // self.scale_granularity_n
        k_tile_cnt = cute.ceil_div(k, self.cta_tile_shape_mnk[2])

        #
        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        #
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        # B stages spanning ``b_stage_k_tiles`` entries: their bytes complete
        # on the opening entry's barrier, so only the empty side is used (the
        # MMA commits a stage after its last K tile, the producer acquires it
        # before reloading). One B stage per entry needs no second ring.
        b_pipeline = None
        if cutlass.const_expr(self.b_stage_k_tiles > 1):
            b_pipeline = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.b_mbar_ptr.data_ptr(),
                num_stages=self.num_b_stage,
                producer_group=ab_pipeline_producer_group,
                consumer_group=ab_pipeline_consumer_group,
                tx_count=0,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

        scale_pipeline = None
        if cutlass.const_expr(not mining):
            scale_pipeline_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.threads_per_warp * 1,
            )
            scale_pipeline_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.threads_per_warp * len(self.epilog_warp_id),
            )
            scale_pipeline = pipeline.PipelineCpAsync.create(
                barrier_storage=storage.scale_mbar_ptr.data_ptr(),
                num_stages=self.num_scale_stage,
                producer_group=scale_pipeline_producer_group,
                consumer_group=scale_pipeline_consumer_group,
                defer_sync=True,
            )

        # Accumulator stage consumers: one elected release per consuming warp
        # (per CTA of the pair for 2-CTA UMMA): the epilogue warps, and when
        # mining the fold warps.
        # With a peel the epilogue reads the stage through
        # ``peel_acc_pipeline`` instead, and the fold's release is what admits
        # the peel UMMA.
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_warps = 0
        if cutlass.const_expr(mining):
            num_acc_consumer_warps += len(self.acc_update_warp_id)
        if cutlass.const_expr(emit_output and not has_peel):
            num_acc_consumer_warps += len(self.epilog_warp_id)
        num_acc_consumer_threads = num_acc_consumer_warps * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_slots,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Mining output mode: the peeled accumulator the epilogue reads is
        # committed by the MMA warp's peel UMMA into the accumulator stage
        # itself (one slot per stage) and released by one elected thread per
        # epilogue warp (per CTA of the pair). The peel operands arrive
        # through the A/B ring, one entry per tile.
        peel_acc_pipeline = None
        if cutlass.const_expr(has_peel):
            peel_acc_pipeline = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.peel_acc_mbar_ptr.data_ptr(),
                num_stages=self.num_acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    len(self.epilog_warp_id) * (2 if use_2cta_instrs else 1),
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

        # gemm_peel: the F2 job's accumulator, committed by the MMA warp and released
        # by one elected thread per epilogue warp (per CTA of the pair).
        f2_pipeline = None
        if cutlass.const_expr(self.gemm_peel):
            f2_pipeline = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.f2_mbar_ptr.data_ptr(),
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    len(self.epilog_warp_id) * (2 if use_2cta_instrs else 1),
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

        if cutlass.const_expr(self.tile_list):
            # One barrier per list entry, one arrive each (the scheduler
            # warp's lane 0, once the entry is written).
            tile_info_pipeline = storage.tile_info_mbar_ptr.data_ptr()
            num_entry_mbar = TILE_LIST_CAP + int(self.peel_ordered)
            if warp_idx == 0:
                with cute.arch.elect_one():
                    for entry in cutlass.range_constexpr(
                        num_entry_mbar + (1 if self._late_first_peel() else 0)
                    ):
                        cute.arch.mbarrier_init(tile_info_pipeline + entry, 1)
        else:
            tile_info_pipeline_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.threads_per_warp * 1,
            )
            tile_info_pipeline_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.threads_wo_sched,
            )
            tile_info_pipeline = pipeline.PipelineAsync.create(
                barrier_storage=storage.tile_info_mbar_ptr.data_ptr(),
                num_stages=self.num_tile_stage,
                producer_group=tile_info_pipeline_producer_group,
                consumer_group=tile_info_pipeline_consumer_group,
                defer_sync=True,
            )

        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )

        if cutlass.const_expr(self.has_mailbox):  # noqa: SIM102 (trace-time guard over a runtime predicate)
            # Leader -> peer tile-index mailbox: full barriers (one remote
            # arrive + 4 tx bytes) live in the peer, empty barriers (one
            # remote arrive per read) in the leader; both CTAs init both.
            if warp_idx == 0:
                with cute.arch.elect_one():
                    for stage in cutlass.range_constexpr(self.num_tile_stage):
                        cute.arch.mbarrier_init(storage.fetch_mbar_ptr.data_ptr() + stage, 1)
                        cute.arch.mbarrier_init(
                            storage.fetch_mbar_ptr.data_ptr() + self.num_tile_stage + stage, 1
                        )

        if cutlass.const_expr(self.publish_token):  # noqa: SIM102 (trace-time guard over a runtime predicate)
            # A one-slot rank 0 -> rank 1 pipeline: the token barrier (one
            # remote arrive per tile) lives in rank 1, its ack (one remote
            # arrive per consumed token) in rank 0; both CTAs init both.
            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(storage.publish_mbar_ptr.data_ptr(), 1)
                    cute.arch.mbarrier_init(storage.publish_mbar_ptr.data_ptr() + 1, 1)

        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        #
        # Setup smem tensor A/B/C/Scale
        #
        sC = None
        if cutlass.const_expr(tma_store_c):
            sC = storage.sC.get_tensor(
                c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner
            )
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sA_box = None  # the A stages per TMA box (producer side)
        if cutlass.const_expr(self.a_box_load):
            sA_box = storage.sA.get_tensor(
                a_box_smem_layout_staged.outer, swizzle=a_box_smem_layout_staged.inner
            )
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA, sSFB = None, None
        if cutlass.const_expr(not mining):
            sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
            sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sExt, sAlB, sPa, sPb = None, None, None, None
        if cutlass.const_expr(mining and not self.fold_quad):
            # Padded stride: compress reads sExt[msg, c] bank-conflict-free.
            sExt = storage.sExt.get_tensor(
                cute.make_layout((self.msgs_cta, LANES), stride=(_SEXT_PAD, 1))
            )
        if cutlass.const_expr(has_peel):
            sAlB = storage.sAlB.get_tensor(cute.make_layout(self.cta_tile_shape_mnk[1]))
            # BF16 views of the A/B ring stages for the peel entries.
            sPa = storage.sA.get_tensor(
                pa_smem_layout_staged.outer,
                swizzle=pa_smem_layout_staged.inner,
                dtype=cutlass.BFloat16,
            )
            sPb = storage.sB.get_tensor(
                pb_smem_layout_staged.outer,
                swizzle=pb_smem_layout_staged.inner,
                dtype=cutlass.BFloat16,
            )
        info_layout = cute.make_layout(
            (self.info_words, self.num_info_entries), stride=(1, self.info_words)
        )
        sInfo = storage.sInfo.get_tensor(info_layout)

        #
        # Compute multicast mask for A/B buffer full
        #
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

        #
        # Partition the one-tile coordinate template for TiledMMA_C through
        # the 128-lane accumulator view: the epilogue / fold register and
        # TMEM partitions take their shapes from it.
        #
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_view = tiled_mma_view.get_slice(mma_tile_coord_v)
        # (bM, bN, 1, 1, 1)
        gC_tile = cute.local_tile(
            cTile_mnl, cute.slice_(self.acc_view_mma_tiler, (None, None, 0)), (None, None, None)
        )
        tCgC = thr_mma_view.partition_C(gC_tile)

        # CTA layouts of the A / B TMA multicast groups (per-tile partitions
        # are built in the TMA warp from the group's coordinate view).
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)

        # Scales viewed as the C tile's 128-lane view. Lane ``v`` reads the
        # scale of tile row ``_tile_row(v)``; a 64-row tile's empty lanes
        # alias their quarter's first rows (in bounds, never used).
        sSFA_view_as_C, sSFB_view_as_C = None, None
        if cutlass.const_expr(not mining):
            rows_per_quarter = self.cta_tile_shape_mnk[0] // (_ACC_VIEW_ROWS // _TMEM_LANE_QUARTER)
            sSFA_view_as_C_layout = cute.make_layout(
                (
                    (
                        self.scale_granularity_m,
                        (
                            (rows_per_quarter, _TMEM_LANE_QUARTER // rows_per_quarter),
                            _ACC_VIEW_ROWS // _TMEM_LANE_QUARTER,
                        ),
                    ),
                    self.cta_tile_shape_mnk[1],
                    self.num_scale_stage,
                ),
                stride=((0, ((1, 0), rows_per_quarter)), 0, self.scale_m_per_tile),
            )
            sSFB_view_as_C_layout = cute.make_layout(
                (
                    _ACC_VIEW_ROWS,
                    (self.scale_granularity_n, self.scale_n_per_tile),
                    self.num_scale_stage,
                ),
                stride=(0, (0, 1), self.scale_n_per_tile),
            )
            sSFA_view_as_C = cute.make_tensor(sSFA.iterator, sSFA_view_as_C_layout)
            sSFB_view_as_C = cute.make_tensor(sSFB.iterator, sSFB_view_as_C_layout)

        #
        # Tiled copies for scaleA/scaleB (one 32-bit cp.async per lane per element)
        #
        tiled_copy_sfa, tiled_copy_sfb, tAsSFA, tBsSFB = None, None, None, None
        if cutlass.const_expr(not mining):
            atom_copy = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(),
                mSFA.element_type,
                num_bits_per_copy=mSFA.element_type.width,
            )
            tiled_copy_sfa = cute.make_tiled_copy_tv(
                atom_copy, cute.make_layout((32,)), cute.make_layout((1,))
            )
            tiled_copy_sfb = cute.make_tiled_copy_tv(
                atom_copy, cute.make_layout((32,)), cute.make_layout((1,))
            )
            thr_copy_sfa = tiled_copy_sfa.get_slice(lane_idx)
            thr_copy_sfb = tiled_copy_sfb.get_slice(lane_idx)
            tAsSFA = thr_copy_sfa.partition_D(sSFA)
            tBsSFB = thr_copy_sfb.partition_D(sSFB)

        #
        # Partition shared/tensor memory tensor for TiledMMA_A/B/C
        #
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        # Accumulator stages, ``tile_n`` columns each. The MMA warp addresses
        # a stage through the UMMA's own layout, offset from stage 0 by
        # ``_tmem_stage`` (the M=64 layout cannot carry a stage mode); the
        # epilogue / fold warps read the same columns through the 128-lane
        # view.
        tCtAccStage_fake = tiled_mma.make_fragment_C(
            tiled_mma.partition_shape_C(self.mma_tiler[:2])
        )
        tCtAccView_fake = self._span_n_atoms(
            tiled_mma_view.make_fragment_C(
                cute.append(
                    tiled_mma_view.partition_shape_C(self.acc_view_mma_tiler[:2]),
                    self.num_acc_stage + self.peel_stage,
                )
            )
        )
        # Peel operands: smem-descriptor fragments and the TMA partitions of
        # the (row-offset) global peel tensors, tile coordinates per launch.
        tCrPa, tCrPb, thr_mma_peel = None, None, None
        if cutlass.const_expr(has_peel):
            thr_mma_peel = tiled_mma_peel.get_slice(mma_tile_coord_v)
            tCrPa = tiled_mma_peel.make_fragment_A(sPa)
            tCrPb = tiled_mma_peel.make_fragment_B(sPb)
        # gemm_peel: the F2 job's B view of the ring and its UMMA fragments.
        sF2, sF2A, tCrA_f2, tCrF2, tCtAccF2_fake = None, None, None, None, None
        if cutlass.const_expr(self.gemm_peel):
            sF2 = storage.sB.get_tensor(
                f2_smem_layout_staged.outer, swizzle=f2_smem_layout_staged.inner
            )
            f2_pack = self._f2_pack()
            tCrA_f2 = [
                tiled_mma_f2.make_fragment_A(
                    cute.make_tensor(sA.iterator + j * _F2_ROWS * self.mma_tiler[2], sA.layout)
                )
                for j in range(f2_pack)
            ]
            tCrF2 = [
                tiled_mma_f2.make_fragment_B(
                    cute.make_tensor(sF2.iterator + j * self.f2_slice_bytes, sF2.layout)
                )
                for j in range(f2_pack)
            ]
            tCtAccF2_fake = tiled_mma_f2.make_fragment_C(
                tiled_mma_f2.partition_shape_C(self.f2_stage_tiler[:2])
            )
            sF2A = storage.sA.get_tensor(
                self._f2_a_smem_layout_staged().outer,
                swizzle=self._f2_a_smem_layout_staged().inner,
            )

        #
        # Cluster wait before tensor memory alloc
        #
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        # Programmatic dependent launch: everything above touches only this CTA's
        # shared memory, barriers and parameters; every warp waits here before its
        # first global access, and the dependent grid is released at once.
        #
        # The group tables are the first reads after the wait and DRAM misses
        # at every launch head (the B stream has swept L2). Warming their lines
        # observes no value, so a predecessor's writes still land coherently.
        # ``coord_tiles`` reads neither ``m_indptr`` nor a group order, and under
        # ``gemm_route`` ``store_rows`` is written in the launch.
        if warp_idx == self.sched_warp_id:
            if cutlass.const_expr(not self.coord_tiles):
                self._prefetch_lines_l2(m_indptr, lane_idx)
                if cutlass.const_expr(mOrder is not None):
                    self._prefetch_lines_l2(mOrder, lane_idx)
            if cutlass.const_expr(m_valid is not None):
                self._prefetch_lines_l2(m_valid, lane_idx)
            if cutlass.const_expr(mStoreRows is not None and not self.gemm_route):
                self._prefetch_lines_l2(mStoreRows, lane_idx)
        if cutlass.const_expr(self.gemm_peel and self.peel_ordered):  # noqa: SIM102 (DSL dynamic Boolean)
            # F2 is constant weights and mPeelOrd / mXs were written by the
            # gate/up launch, so warming their L2 lines overlaps down_rows' tail.
            if warp_idx == self.tma_warp_id and bidx < 16:
                gF2_pf = cute.local_tile(
                    mF2_nkl, cute.slice_(self.f2_stage_tiler, (0, None, None)), (0, None, 0)
                )
                _, tF2gB_pf = cpasync.tma_partition(
                    tma_atom_f2,
                    block_in_cluster_coord_vmnk[1],
                    b_cta_layout,
                    cute.group_modes(sF2, 0, 3),
                    cute.group_modes(
                        tiled_mma_f2.get_slice(mma_tile_coord_v).partition_B(gF2_pf), 0, 3
                    ),
                )
                with cute.arch.elect_one():
                    for k_pf in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        cute.prefetch(tma_atom_f2, tF2gB_pf[(None, k_pf)])
                self._prefetch_lines_l2(mPeelOrd, lane_idx)
                self._prefetch_lines_l2(mXs, lane_idx)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        if cutlass.const_expr(self.coord_tiles):
            num_clusters_c = grid_dim[0] // self.cluster_shape_mn[0]
            cluster_id_c = bidx // self.cluster_shape_mn[0]
            lin0 = Int32(cluster_id_c)
            if cutlass.const_expr(self.gemm_peel):
                # As the list builder orders it: the F2 / route clusters run the fewest tiles.
                lin0 = Int32(num_clusters_c - 1 - cluster_id_c)
            self._coord = (
                lin0,
                Int32(num_clusters_c),
                Int32(bidx % self.cluster_shape_mn[0]),
                (n + self.cluster_tile_shape_mn[1] - 1) // self.cluster_tile_shape_mn[1],
                num_groups,
                mStoreRows,
                m_valid,
                mFlags,
                lane_idx,
                mXs,
            )

        #
        # Specialized Schedule warp (``coord_tiles``: no tiles to resolve; setmaxnreg
        # is per warpgroup, so it still joins)
        #
        if warp_idx == self.sched_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_sched_warps)
            if cutlass.const_expr(self.peel_ordered):
                self._poll_peel_groups(tile_info_pipeline, mXs, mFlags, lane_idx)
                self.tmem_free_barrier.arrive()
        if cutlass.const_expr(not self.coord_tiles):  # noqa: SIM102 (trace-time guard)
            if warp_idx == self.sched_warp_id:
                # Persistent group schedule over the linear cluster-tile index
                # (groups in visiting order, N tiles outer, M tiles fastest).
                # The index -> (group, m tile, n tile) lookup is a warp-cooperative
                # scan of ``m_indptr`` with a cached current-group window, so a
                # tile in the same group as the previous one skips the scan.
                cluster_shape_m = self.cluster_shape_mn[0]
                cluster_shape_n = self.cluster_shape_mn[1]
                cluster_tile_n = self.cluster_tile_shape_mn[1]
                num_clusters = grid_dim[0] // cluster_shape_m
                cluster_id = bidx // cluster_shape_m
                cta_m_in_cluster = bidx % cluster_shape_m
                cta_n_in_cluster = bidy
                n_tiles = (n + cluster_tile_n - 1) // cluster_tile_n
                has_mailbox = cutlass.const_expr(self.has_mailbox)
                is_mailbox_leader = cta_rank_in_cluster == 0

                linear_idx = Int32(cluster_id)
                if cutlass.const_expr(self.gemm_peel and self.tile_list):
                    # The grid's first clusters run the fewest tiles: they run the F2 jobs
                    # first.
                    linear_idx = Int32(num_clusters - 1 - cluster_id)
                # Cached window: group position ``pos`` owns linear tiles
                # [tiles_before, group_end); zero-width so the first tile scans.
                pos = Int32(0)
                tiles_before = Int32(0)
                group_end = Int32(0)
                m_tiles_g = Int32(1)

                tile_info_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_tile_stage
                )
                fetch_full_mbar, fetch_empty_mbar, sFetch = None, None, None
                fetch_producer_state, fetch_consumer_state = None, None
                if cutlass.const_expr(has_mailbox):
                    fetch_full_mbar = storage.fetch_mbar_ptr.data_ptr()
                    fetch_empty_mbar = fetch_full_mbar + self.num_tile_stage
                    sFetch = storage.sFetch.get_tensor(cute.make_layout(self.num_tile_stage))
                    fetch_producer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_tile_stage
                    )
                    fetch_consumer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.num_tile_stage
                    )

                list_idx = Int32(0)
                keep_going = Boolean(True)
                while keep_going:
                    pos, tiles_before, group_end, m_tiles_g = self._locate_group(
                        linear_idx,
                        pos,
                        tiles_before,
                        group_end,
                        m_tiles_g,
                        m_indptr,
                        mOrder,
                        num_groups,
                        cum_m,
                        n_tiles,
                        lane_idx,
                    )

                    is_valid = pos < num_groups
                    cta_tile_m = Int32(0)
                    cta_tile_n = Int32(0)
                    group_idx = Int32(pos)
                    if is_valid:
                        local_idx = linear_idx - tiles_before
                        m_tile = local_idx % m_tiles_g
                        n_tile = local_idx // m_tiles_g
                        cta_tile_m = m_tile * cluster_shape_m + cta_m_in_cluster
                        cta_tile_n = n_tile * cluster_shape_n + cta_n_in_cluster
                        if cutlass.const_expr(mOrder is not None):
                            group_idx = self._clamp_group(mOrder[pos], num_groups)

                    valid_code = Int32(is_valid)
                    if cutlass.const_expr(self.tile_list):
                        # The group's rows, resolved once here for every role.
                        m_off_s, m_cnt_s = Int32(0), Int32(0)
                        store_cnt_s, valid_rows_s = Int32(0), Int32(0)
                        if is_valid:
                            m_off_s, m_cnt_s = self._group_rows(m_indptr, group_idx, cum_m)
                            store_cnt_s = m_cnt_s
                            if cutlass.const_expr(self.store_rows):
                                store_cnt_s = cutlass.min(
                                    m_cnt_s, cutlass.max(mStoreRows[group_idx], Int32(0))
                                )
                                if (cta_tile_m // cluster_shape_m) * (
                                    self.cta_tile_shape_mnk[0] * cluster_shape_m
                                ) >= store_cnt_s:
                                    valid_code = Int32(-1)
                            if cutlass.const_expr(m_valid is not None):
                                valid_rows_s = cutlass.min(
                                    cutlass.max(m_valid[group_idx], Int32(0)), m_cnt_s
                                )
                        # The last entry is always terminal. The host's bound keeps
                        # every tile of a well-formed table below it; a malformed
                        # one (overlapping groups) only computes less.
                        if list_idx == TILE_LIST_CAP - 1:
                            is_valid = Boolean(False)
                            valid_code = Int32(0)
                        if cutlass.const_expr(self._f2_wait_in_sched()):  # noqa: SIM102
                            # The first peel entry rides the second entry's ring: its
                            # readers find the F2 jobs' A_peel rows written.
                            if list_idx == 1:
                                self._wait_f2_jobs(mFlags, mXs, lane_idx)
                        if lane_idx == 0:
                            words = (
                                cta_tile_m, cta_tile_n, group_idx, valid_code,
                                m_off_s, m_cnt_s, store_cnt_s, valid_rows_s,
                            )  # fmt: skip
                            for w in cutlass.range_constexpr(_LIST_INFO_WORDS):
                                sInfo[(w, list_idx)] = words[w]
                            # Release (mbarrier.arrive's default): the entry's
                            # stores are visible to whoever waits.
                            cute.arch.mbarrier_arrive(tile_info_pipeline + list_idx)
                        list_idx = list_idx + 1
                        linear_idx = linear_idx + num_clusters
                        keep_going = is_valid
                    else:
                        if cutlass.const_expr(self.store_rows):  # noqa: SIM102 (trace-time guard)
                            if is_valid:  # noqa: SIM102 (DSL dynamic Boolean)
                                _, m_cnt_s = self._group_rows(m_indptr, group_idx, cum_m)
                                store_cnt_s = cutlass.min(
                                    m_cnt_s, cutlass.max(mStoreRows[group_idx], Int32(0))
                                )
                                if (cta_tile_m // cluster_shape_m) * (
                                    self.cta_tile_shape_mnk[0] * cluster_shape_m
                                ) >= store_cnt_s:
                                    valid_code = Int32(-1)

                        tile_info_pipeline.producer_acquire(tile_info_producer_state)

                        with cute.arch.elect_one():
                            sInfo[(0, tile_info_producer_state.index)] = cta_tile_m
                            sInfo[(1, tile_info_producer_state.index)] = cta_tile_n
                            sInfo[(2, tile_info_producer_state.index)] = group_idx
                            sInfo[(3, tile_info_producer_state.index)] = valid_code

                        cute.arch.fence_proxy(
                            "async.shared",
                            space="cta",
                        )
                        self.sched_sync_barrier.arrive_and_wait()
                        tile_info_pipeline.producer_commit(tile_info_producer_state)
                        tile_info_producer_state.advance()

                        if cutlass.const_expr(not self.dynamic_sched):
                            linear_idx = linear_idx + num_clusters
                        else:
                            if is_valid:
                                if cutlass.const_expr(not has_mailbox):
                                    linear_idx = self._fetch_next_tile(
                                        mSched, num_clusters, lane_idx
                                    )
                                else:
                                    if is_mailbox_leader:
                                        linear_idx = self._fetch_next_tile(
                                            mSched, num_clusters, lane_idx
                                        )
                                        # Relay to the peer: wait for its previous read
                                        # of this slot, then st.async the index into its
                                        # mailbox against its full barrier.
                                        cute.arch.mbarrier_wait(
                                            fetch_empty_mbar + fetch_producer_state.index,
                                            fetch_producer_state.phase,
                                        )
                                        if lane_idx == 0:
                                            cute.arch.mbarrier_arrive_and_expect_tx(
                                                fetch_full_mbar + fetch_producer_state.index,
                                                4,
                                                Int32(1),
                                            )
                                            store_shared_remote(
                                                linear_idx,
                                                sFetch.iterator + fetch_producer_state.index,
                                                fetch_full_mbar + fetch_producer_state.index,
                                                Int32(1),
                                            )
                                        fetch_producer_state.advance()
                                    else:
                                        cute.arch.mbarrier_wait(
                                            fetch_full_mbar + fetch_consumer_state.index,
                                            fetch_consumer_state.phase,
                                        )
                                        linear_idx = sFetch[fetch_consumer_state.index]
                                        cute.arch.sync_warp()
                                        if lane_idx == 0:
                                            cute.arch.mbarrier_arrive(
                                                fetch_empty_mbar + fetch_consumer_state.index,
                                                Int32(0),
                                            )
                                        fetch_consumer_state.advance()
                        keep_going = is_valid

                if cutlass.const_expr(not self.tile_list):
                    tile_info_pipeline.producer_tail(tile_info_producer_state)
                if cutlass.const_expr(self.dynamic_sched):
                    if cutlass.const_expr(has_mailbox):  # noqa: SIM102 (trace-time guard over a runtime predicate)
                        if is_mailbox_leader:
                            # Drain: every relayed index has been read by the peer
                            # before this CTA (and its mailbox barriers) retire.
                            for _ in cutlass.range_constexpr(self.num_tile_stage):
                                cute.arch.mbarrier_wait(
                                    fetch_empty_mbar + fetch_producer_state.index,
                                    fetch_producer_state.phase,
                                )
                                fetch_producer_state.advance()
                    # One retirement per cluster: in the N pair both CTAs are MMA
                    # leaders, so ``is_leader_cta`` would count the cluster twice.
                    if cta_rank_in_cluster == 0:
                        self._retire_cluster(mSched, num_clusters, lane_idx)

        #
        # Specialized TMA load warp
        #
        if warp_idx == self.tma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_uniform_warps)

            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            b_producer_state = None
            if cutlass.const_expr(b_pipeline is not None):
                b_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_b_stage
                )
            # gemm_peel: the F2 job first, before (and independent of) the tile list.
            if cutlass.const_expr(self.gemm_peel):
                # Zero trips past the F2 jobs' clusters (no ring state in a branch).
                ab_producer_state = self._load_f2_job(
                    ab_pipeline,
                    ab_producer_state,
                    tma_atom_f2a,
                    mA_mkl,
                    tma_atom_f2,
                    mF2_nkl,
                    sF2A,
                    sF2,
                    mma_tile_coord_v,
                    tiled_mma_f2.get_slice(mma_tile_coord_v),
                    block_in_cluster_coord_vmnk,
                    b_cta_layout,
                    b_full_mcast_mask,
                    self._f2_job(bidx, mXs),
                    self._f2_k_cnt(bidx, mXs, k_tile_cnt),
                    _l2_eviction_policy("evict_last"),
                    (tma_atom_a_gather, mPeelOrd, mXs, storage.sA.data_ptr(), lane_idx)
                    if self.peel_ordered
                    else None,
                )
                if cutlass.const_expr(self.a_gather and self.gather_warps > 1):
                    self.f2_sync_barrier.arrive()

            tile_info_consumer_state = self._tile_info_state()

            tile_info = self._tile_info_regs()
            tile_info_consumer_state = self._next_tile_info(
                tile_info_pipeline, sInfo, tile_info_consumer_state, tile_info
            )
            is_valid_tile = tile_info[3] != 0

            # Peel entry bookkeeping: the entry's ring position, whether this
            # tile issues one and whose operands it carries (the previous
            # tile's, so its coordinates are carried over).
            peel_slot, ring_steps = None, k_tile_cnt
            peel_row_a, peel_row_b, has_pending_peel = None, None, None
            peel_row_end = None
            own_peel = cutlass.const_expr(has_peel and not self.lottery)
            if cutlass.const_expr(has_peel):
                peel_slot = self._first_peel_slot(k_tile_cnt, self._peel_ring_slot(k_tile_cnt))
                if cutlass.const_expr(own_peel):
                    # The tile's own peel entry follows its last K tile.
                    peel_slot = k_tile_cnt - 1
                peel_row_a, peel_row_b, peel_row_end = Int32(0), Int32(0), Int32(0)
                has_pending_peel = Boolean(False)
            pa_index = None
            if cutlass.const_expr(self.a_gather and tma_atom_pa_gather is not None):
                # Indexed A gathers the whole peel entry's A_peel by index.
                pa_index = (
                    tma_atom_pa_gather,
                    mARows,
                    lane_idx,
                    storage.sA.data_ptr(),
                    mma_tile_coord_v,
                )
            # B's L2 priority (see ``_HEAD_L2_RESIDENT_K_TILES``): the head of
            # the first tile and every B_peel slice stay resident, the sweep
            # is hinted neutral.
            resident_b_policy = _l2_eviction_policy("evict_last")
            body_b_policy = _l2_eviction_policy("evict_unchanged")
            head_k_tiles = _HEAD_L2_RESIDENT_K_TILES
            if cutlass.const_expr(has_peel):
                head_k_tiles = _HEAD_L2_RESIDENT_K_TILES_WITH_PEEL
            is_first_tile = Boolean(True)
            # gemm_peel: whether this warp has seen every F2 job's A_peel rows written.
            peel_ready = Boolean(not self.gemm_peel)

            while is_valid_tile:
                cur_group_idx = tile_info[2]
                m_off, m_cnt = self._tile_rows(tile_info, m_indptr, cum_m)
                mma_tile_coord_mnl = (
                    tile_info[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[1],
                    0,
                )

                # This group's A rows and its B rows as plain row offsets
                # through the launch-wide descriptors: A rows past ``m_cnt``
                # are the next group's (zero past A), their accumulator rows
                # are never stored or published. n % 128 == 0 keeps
                # 128-wide B tiles inside the group; a 256-wide tile may
                # overhang into the next group's rows (or zero-fill), and the
                # epilogue never stores those columns.
                tAsA_box = None
                mA_g = cute.domain_offset((m_off, 0), mA_mkl[(None, None, 0, 0)])
                # (bM, bK, loopK)
                gA_mk = cute.local_tile(
                    mA_g,
                    cute.slice_(self.mma_tiler, (None, 0, None)),
                    (mma_tile_coord_mnl[0], None),
                )
                mB_g = cute.domain_offset((cur_group_idx * n, 0, 0), mB_nkl)
                # (bN, bK * b_stage_k_tiles, loop over B stages)
                gB_nk = cute.local_tile(
                    mB_g,
                    cute.slice_(self.b_stage_tiler, (0, None, None)),
                    (mma_tile_coord_mnl[1], None, 0),
                )
                # ((atom_v, rest_v), loopK)
                tAsA, tAgA_slice = cpasync.tma_partition(
                    tma_atom_a,
                    block_in_cluster_coord_vmnk[2],
                    a_cta_layout,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(thr_mma.partition_A(gA_mk), 0, 3),
                )
                # A per box, ((atom_v, rest_v), box, 1, loopK): a tile whose
                # rows end before the last box issues only the boxes that
                # reach them; a full tile keeps the single whole-tile box.
                a_tx = Int32(self.num_tma_a_bytes)
                a_boxes, a_partial, a_whole = None, Boolean(False), Boolean(not self.a_gather)
                tAgA_box = None
                if cutlass.const_expr(self.a_box_load):
                    cta_m = self.cta_tile_shape_mnk[0]
                    tile_rows = m_cnt - mma_tile_coord_mnl[0] * cta_m
                    tile_rows = cutlass.min(cutlass.max(tile_rows, Int32(1)), Int32(cta_m))
                    a_boxes = (tile_rows + (_A_BOX_ROWS - 1)) // _A_BOX_ROWS
                    a_partial = a_boxes < self.a_boxes_per_tile
                    a_whole = a_boxes == self.a_boxes_per_tile
                    if a_partial:
                        a_tx = a_boxes * Int32(self.num_tma_a_box_bytes)
                    tAsA_box, tAgA_box = cpasync.tma_partition(
                        tma_atom_a_box,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sA_box, 0, 2),
                        cute.tiled_divide(gA_mk, (_A_BOX_ROWS, self.mma_tiler[2])),
                    )
                tBsB, tBgB_slice = cpasync.tma_partition(
                    tma_atom_b,
                    block_in_cluster_coord_vmnk[1],
                    b_cta_layout,
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(thr_mma.partition_B(gB_nk), 0, 3),
                )
                # Indexed A: this warp loads share 0 of the CTA's tile rows.
                share_issues, share_rows = None, None
                if cutlass.const_expr(self.a_gather):
                    share_issues, share_rows = self._gather_share_rows(
                        mARows, m_off, m_cnt, mma_tile_coord_mnl[0], mma_tile_coord_v, 0, lane_idx
                    )

                ab_producer_state.reset_count()
                # Peel entry: the PREVIOUS tile's operands (none on the first
                # tile). Operands are the MMA tile's rows of A_peel (this CTA's
                # half of them for the 2-CTA pair) and rows [group * n + tile_n
                # * cta_n, +cta_n) of B_peel, addressed through the global
                # descriptors by coordinate offset.
                load_peel = Boolean(True)
                row_a, row_b = None, None
                tile_stores = tile_info[3] == 1
                if cutlass.const_expr(has_peel):
                    row_a = m_off + mma_tile_coord_mnl[0] * self.mma_tiler[0]
                    row_b = cur_group_idx * n + tile_info[1] * self.cta_tile_shape_mnk[1]
                    load_peel = has_pending_peel
                    if cutlass.const_expr(own_peel):
                        peel_row_a, peel_row_b, peel_row_end = row_a, row_b, m_off + m_cnt
                        load_peel = Boolean(True)
                ring_steps = k_tile_cnt
                if cutlass.const_expr(has_peel):  # noqa: SIM102 (trace-time guard)
                    if load_peel:
                        ring_steps = k_tile_cnt + 1
                peek_ab_empty_status = Boolean(1)
                if ab_producer_state.count < ring_steps:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)

                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    a_stage = ab_producer_state.index
                    tma_bar = ab_pipeline.producer_get_barrier(ab_producer_state)

                    # The entry opening a B stage also carries the stage's
                    # bytes and must own the stage before the box is issued.
                    if cutlass.const_expr(b_pipeline is None):
                        tBsB_pipe = tBsB[(None, a_stage)]
                        ab_pipeline.producer_acquire(
                            ab_producer_state,
                            peek_ab_empty_status,
                            expected_tx=a_tx + Int32(self.num_tma_b_bytes),
                        )
                    else:
                        opens_b = k_tile % self.b_stage_k_tiles == 0
                        tBsB_pipe = tBsB[(None, b_producer_state.index)]
                        entry_tx = a_tx
                        if opens_b:
                            entry_tx = a_tx + Int32(self.num_tma_b_bytes)
                        ab_pipeline.producer_acquire(
                            ab_producer_state, peek_ab_empty_status, expected_tx=entry_tx
                        )
                        if opens_b:
                            b_pipeline.producer_acquire(b_producer_state)

                    ab_producer_state.advance()
                    peek_ab_empty_status = Boolean(1)
                    if ab_producer_state.count < ring_steps:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)

                    if cutlass.const_expr(self.a_box_load):  # noqa: SIM102 (trace-time guard)
                        if a_partial:
                            for box in cutlass.range(a_boxes, unroll=1):
                                cute.copy(
                                    tma_atom_a_box,
                                    tAgA_box[(None, box, 0, k_tile)],
                                    tAsA_box[(None, a_stage * self.a_boxes_per_tile + box)],
                                    tma_bar_ptr=tma_bar,
                                )
                    if a_whole:
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, k_tile)],
                            tAsA[(None, a_stage)],
                            tma_bar_ptr=tma_bar,
                            mcast_mask=a_full_mcast_mask,
                        )
                    b_policy = body_b_policy
                    if is_first_tile:  # noqa: SIM102 (DSL dynamic Boolean)
                        if k_tile < head_k_tiles:
                            b_policy = resident_b_policy
                    if cutlass.const_expr(b_pipeline is None):
                        cute.copy(
                            tma_atom_b,
                            tBgB_slice[(None, k_tile)],
                            tBsB_pipe,
                            tma_bar_ptr=tma_bar,
                            mcast_mask=b_full_mcast_mask,
                            cache_policy=b_policy,
                        )
                    else:
                        if opens_b:
                            cute.copy(
                                tma_atom_b,
                                tBgB_slice[(None, k_tile // self.b_stage_k_tiles)],
                                tBsB_pipe,
                                tma_bar_ptr=tma_bar,
                                mcast_mask=b_full_mcast_mask,
                                cache_policy=b_policy,
                            )
                            b_producer_state.advance()
                    # Indexed A after B: the B stream is the latency-bound load.
                    if cutlass.const_expr(self.a_gather):
                        self._gather_share(
                            tma_atom_a_gather,
                            storage.sA.data_ptr(),
                            a_stage,
                            tma_bar,
                            k_tile,
                            0,
                            lane_idx,
                            share_issues,
                            share_rows,
                        )

                    if cutlass.const_expr(has_peel):  # noqa: SIM102 (trace-time guard)
                        if k_tile == peel_slot:  # noqa: SIM102 (DSL dynamic Boolean)
                            if load_peel:
                                if cutlass.const_expr(self.peel_ordered):
                                    if not peel_ready:
                                        self._wait_peel_ready(tile_info_pipeline)
                                        peel_ready = Boolean(True)
                                elif cutlass.const_expr(self.gemm_peel):  # noqa: SIM102
                                    if not peel_ready:
                                        if cutlass.const_expr(self._f2_wait_in_sched()):
                                            cute.arch.fence_proxy("async.global")
                                        elif cutlass.const_expr(self._late_first_peel()):
                                            self._wait_f2_ready_bar(tile_info_pipeline)
                                        else:
                                            self._wait_f2_jobs(mFlags, mXs, lane_idx)
                                        peel_ready = Boolean(True)
                                        if cutlass.const_expr(self._late_first_peel()):
                                            peel_slot = self._peel_ring_slot(k_tile_cnt)
                                self._load_peel_entry(
                                    ab_pipeline,
                                    ab_producer_state,
                                    peek_ab_empty_status,
                                    b_pipeline,
                                    b_producer_state,
                                    tma_atom_pa,
                                    mPa_mkl,
                                    tma_atom_pb,
                                    mPb_nkl,
                                    sPa,
                                    sPb,
                                    thr_mma_peel,
                                    peel_row_a,
                                    peel_row_b,
                                    resident_b_policy,
                                    peel_row_end,
                                    pa_index,
                                )
                                ab_producer_state.advance()
                                if cutlass.const_expr(b_pipeline is not None):
                                    b_producer_state.advance()
                                peek_ab_empty_status = Boolean(1)
                                if ab_producer_state.count < ring_steps:
                                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                                        ab_producer_state
                                    )

                is_first_tile = Boolean(False)
                if cutlass.const_expr(has_peel and not own_peel):
                    # This tile's peel rides the next tile's ring, or the tail
                    # entry after the last tile.
                    peel_row_a, peel_row_b = row_a, row_b
                    peel_row_end = m_off + m_cnt
                    if cutlass.const_expr(self.store_rows):
                        peel_row_end = m_off + self._tile_store_cnt(tile_info, mStoreRows, m_cnt)
                    has_pending_peel = tile_stores

                tile_info_consumer_state = self._next_tile_info(
                    tile_info_pipeline, sInfo, tile_info_consumer_state, tile_info
                )
                is_valid_tile = tile_info[3] != 0

            if cutlass.const_expr(has_peel):  # noqa: SIM102 (trace-time guard)
                if has_pending_peel:
                    ab_producer_state.reset_count()
                    if cutlass.const_expr(self.peel_ordered):
                        if not peel_ready:
                            self._wait_peel_ready(tile_info_pipeline)
                    elif cutlass.const_expr(self.gemm_peel):  # noqa: SIM102 (trace-time guard)
                        if not peel_ready:
                            if cutlass.const_expr(self._f2_wait_in_sched()):
                                cute.arch.fence_proxy("async.global")
                            elif cutlass.const_expr(self._late_first_peel()):
                                self._wait_f2_ready_bar(tile_info_pipeline)
                            else:
                                self._wait_f2_jobs(mFlags, mXs, lane_idx)
                    self._load_peel_entry(
                        ab_pipeline,
                        ab_producer_state,
                        ab_pipeline.producer_try_acquire(ab_producer_state),
                        b_pipeline,
                        b_producer_state,
                        tma_atom_pa,
                        mPa_mkl,
                        tma_atom_pb,
                        mPb_nkl,
                        sPa,
                        sPb,
                        thr_mma_peel,
                        peel_row_a,
                        peel_row_b,
                        resident_b_policy,
                        peel_row_end,
                        pa_index,
                    )
                    ab_producer_state.advance()
                    if cutlass.const_expr(b_pipeline is not None):
                        b_producer_state.advance()
            ab_pipeline.producer_tail(ab_producer_state)
            if cutlass.const_expr(b_pipeline is not None):
                b_pipeline.producer_tail(b_producer_state)

        #
        # Specialized Scale load warp
        #
        if cutlass.const_expr(mining):  # noqa: SIM102 (trace-time guard over a runtime predicate)
            if warp_idx == self.scale_warp_id:
                # Mining has no scales: the warp only keeps its place
                # in the tile-info pipeline (it is one of its consumers), or
                # loads indexed A's share 1. Its count matches the rest of its
                # warpgroup (MMA, TMA, scheduler): setmaxnreg is per warpgroup.
                cute.arch.setmaxregister_decrease(self.num_regs_uniform_warps)
                if cutlass.const_expr(self._rolled_gather_shares()):
                    pass  # its share runs the rolled helper below
                elif cutlass.const_expr(self.gather_warps > 1):
                    self._gather_helper(
                        1, tile_info_pipeline, sInfo, ab_pipeline, m_indptr, cum_m,
                        k_tile_cnt, mARows, tma_atom_a_gather, storage.sA.data_ptr(),
                        mma_tile_coord_v, lane_idx, mStoreRows, self._f2_entries(bidx, mXs, k_tile_cnt),
                        (bidx, mPeelOrd, mXs) if self._f2_helper_gather() else None,
                    )  # fmt: skip
                else:
                    self._walk_tile_info(tile_info_pipeline, sInfo)
            if cutlass.const_expr(self._rolled_gather_shares()):
                # One copy of the helper for the scale warp's share and every
                # extra gather warp's, with a runtime share: the per-share
                # trace-time copies cost instruction cache and registers.
                extra0 = self.gather_extra_warp_id[0]
                in_share = warp_idx >= extra0 and warp_idx <= self.gather_extra_warp_id[-1]
                if in_share:
                    cute.arch.setmaxregister_decrease(self.num_regs_gather_warps)
                share = 2 + (warp_idx - extra0)
                if warp_idx == self.scale_warp_id:
                    in_share = Boolean(True)
                    share = Int32(1)
                if in_share:
                    self._gather_helper(
                        share, tile_info_pipeline, sInfo, ab_pipeline, m_indptr, cum_m,
                        k_tile_cnt, mARows, tma_atom_a_gather, storage.sA.data_ptr(),
                        mma_tile_coord_v, lane_idx, mStoreRows, self._f2_entries(bidx, mXs, k_tile_cnt),
                        (bidx, mPeelOrd, mXs) if self._f2_helper_gather() else None,
                    )  # fmt: skip
                    _warp_exit()
            else:
                for extra in cutlass.range_constexpr(len(self.gather_extra_warp_id)):
                    if warp_idx == self.gather_extra_warp_id[extra]:
                        cute.arch.setmaxregister_decrease(self.num_regs_gather_warps)
                        self._gather_helper(
                            2 + extra, tile_info_pipeline, sInfo, ab_pipeline, m_indptr, cum_m,
                            k_tile_cnt, mARows, tma_atom_a_gather, storage.sA.data_ptr(),
                            mma_tile_coord_v, lane_idx, mStoreRows, self._f2_entries(bidx, mXs, k_tile_cnt),
                            (bidx, mPeelOrd, mXs) if self._f2_helper_gather() else None,
                        )  # fmt: skip
                        _warp_exit()

        if cutlass.const_expr(not mining):  # noqa: SIM102 (trace-time guard)
            if warp_idx == self.scale_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_uniform_warps)

                scale_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_scale_stage
                )
                tile_info_consumer_state = self._tile_info_state()

                tile_info = self._tile_info_regs()
                tile_info_consumer_state = self._next_tile_info(
                    tile_info_pipeline, sInfo, tile_info_consumer_state, tile_info
                )
                is_valid_tile = tile_info[3] != 0

                while is_valid_tile:
                    cur_group_idx = tile_info[2]
                    m_off, m_cnt = self._tile_rows(tile_info, m_indptr, cum_m)
                    mSFA_g = self._make_group_sfa(mSFA, m_off, m_cnt, k_blocks)
                    mSFB_g = self._make_group_sfb(mSFB, cur_group_idx, n_blocks, k_blocks)

                    # (bM, bK, loopM, loopK, loopL)
                    gSFA_mkl = cute.local_tile(
                        mSFA_g,
                        cute.slice_(self.cta_tile_shape_mnk, (None, 0, None)),
                        (None, None, None),
                    )
                    # (bN, bK, loopN, loopK, loopL)
                    gSFB_nkl = cute.local_tile(
                        mSFB_g,
                        cute.slice_(self.cta_tile_shape_mnk, (0, None, None)),
                        (None, None, None),
                    )
                    cSFA_mkl = cute.make_identity_tensor(cute.shape(mSFA_g))
                    cSFB_nkl = cute.make_identity_tensor(cute.shape(mSFB_g))
                    cSFA = cute.local_tile(
                        cSFA_mkl,
                        cute.slice_(self.cta_tile_shape_mnk, (None, 0, None)),
                        (None, None, None),
                    )
                    cSFB = cute.local_tile(
                        cSFB_nkl,
                        cute.slice_(self.cta_tile_shape_mnk, (0, None, None)),
                        (None, None, None),
                    )
                    tAgSFA_mkl = thr_copy_sfa.partition_S(gSFA_mkl)
                    tAcSFA = thr_copy_sfa.partition_S(cSFA)
                    tBgSFB_nkl = thr_copy_sfb.partition_S(gSFB_nkl)
                    tBcSFB = thr_copy_sfb.partition_S(cSFB)

                    tApSFA = cute.make_rmem_tensor(
                        cute.make_layout(
                            cute.filter_zeros(cute.slice_(tAsSFA, (None, None, None, 0))).shape
                        ),
                        cutlass.Boolean,
                    )
                    tBpSFB = cute.make_rmem_tensor(
                        cute.make_layout(
                            cute.filter_zeros(cute.slice_(tBsSFB, (None, None, None, 0))).shape
                        ),
                        cutlass.Boolean,
                    )

                    # One scale stage per output tile: K-block 0's scales.
                    scale_iters = Int32(1)

                    scale_producer_state.reset_count()
                    peek_scale_empty_status = Boolean(1)
                    if scale_producer_state.count < scale_iters:
                        peek_scale_empty_status = scale_pipeline.producer_try_acquire(
                            scale_producer_state
                        )

                    for k_tile in cutlass.range(0, scale_iters, 1, unroll=1):  # noqa: B007 (DSL loop; count carried by pipeline state)
                        tAsSFA_pipe = cute.filter_zeros(
                            tAsSFA[(None, None, None, scale_producer_state.index)]
                        )
                        tBsSFB_pipe = cute.filter_zeros(
                            tBsSFB[(None, None, None, scale_producer_state.index)]
                        )
                        tAgSFA_k = cute.filter_zeros(
                            tAgSFA_mkl[
                                (None, None, None, tile_info[0], scale_producer_state.count, 0)
                            ]
                        )
                        tBgSFB_k = cute.filter_zeros(
                            tBgSFB_nkl[
                                (None, None, None, tile_info[1], scale_producer_state.count, 0)
                            ]
                        )
                        tAcSFA_compact = cute.filter_zeros(
                            cute.slice_(
                                tAcSFA,
                                (None, None, None, tile_info[0], scale_producer_state.count, 0),
                            )
                        )
                        tBcSFB_compact = cute.filter_zeros(
                            cute.slice_(
                                tBcSFB,
                                (None, None, None, tile_info[1], scale_producer_state.count, 0),
                            )
                        )
                        for i in cutlass.range_constexpr(cute.size(tApSFA, mode=[1])):
                            tApSFA[((0, 0), i, (0, 0))] = cute.elem_less(
                                tAcSFA_compact[(i)][0], mSFA_g.shape[0]
                            )
                        for i in cutlass.range_constexpr(cute.size(tBpSFB, mode=[1])):
                            tBpSFB[((0, 0), i, (0, 0))] = cute.elem_less(
                                tBcSFB_compact[(i)][0], mSFB_g.shape[0]
                            )

                        scale_pipeline.producer_acquire(
                            scale_producer_state, peek_scale_empty_status
                        )

                        cute.copy(tiled_copy_sfa, tAgSFA_k, tAsSFA_pipe, pred=tApSFA)
                        cute.copy(tiled_copy_sfb, tBgSFB_k, tBsSFB_pipe, pred=tBpSFB)

                        scale_pipeline.producer_commit(scale_producer_state)

                        scale_producer_state.advance()
                        peek_scale_empty_status = Boolean(1)
                        if scale_producer_state.count < scale_iters:
                            peek_scale_empty_status = scale_pipeline.producer_try_acquire(
                                scale_producer_state
                            )

                    tile_info_consumer_state = self._next_tile_info(
                        tile_info_pipeline, sInfo, tile_info_consumer_state, tile_info
                    )
                    is_valid_tile = tile_info[3] != 0

                scale_pipeline.producer_tail(scale_producer_state)

        #
        # Specialized MMA warp
        #
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_uniform_warps)
            # One copy of the role per CTA of the MMA, ``leader`` a trace-time
            # constant in each: kept as a runtime flag across the tile loop it
            # spills (the warp is out of uniform registers there).
            for mma_cta in cutlass.range_constexpr(cute.size(tiled_mma.thr_id.shape)):
                leader_c = mma_cta == 0
                leader = Boolean(leader_c)
                if is_leader_cta == leader:
                    tmem.wait_for_alloc()

                    tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                    tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAccStage_fake.layout)

                    ab_consumer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.num_ab_stage
                    )
                    b_consumer_state = None
                    if cutlass.const_expr(b_pipeline is not None):
                        b_consumer_state = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Consumer, self.num_b_stage
                        )
                    acc_producer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_slots
                    )
                    tile_info_consumer_state = self._tile_info_state()
                    peel_acc_producer_state, peel_slot = None, None
                    peel_acc_commit_state, fold_done_state, pending_peel = None, None, None
                    pending_unpeeled = None
                    own_peel = cutlass.const_expr(has_peel and not self.lottery)
                    if cutlass.const_expr(has_peel):
                        peel_acc_producer_state = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer, self.num_acc_stage
                        )
                        peel_slot = self._first_peel_slot(
                            k_tile_cnt, self._peel_ring_slot(k_tile_cnt)
                        )
                        if cutlass.const_expr(own_peel):
                            peel_slot = k_tile_cnt - 1
                        # The previous tile's accumulator stage is peeled one tile
                        # late, so its commit slot and the fold warps' release of that
                        # stage (which admits the peel UMMA: a consumer-phase wait on
                        # the accumulator pipeline's empty barrier) trail the acquire
                        # state by one tile.
                        peel_acc_commit_state = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer, self.num_acc_stage
                        )
                        fold_done_state = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Consumer, self.num_acc_slots
                        )
                        pending_peel = Boolean(False)
                        pending_unpeeled = Boolean(False)
                        tiled_mma_peel.set(tcgen05.Field.ACCUMULATE, True)

                    # gemm_peel: the F2 job first, before (and independent of) the tile list.
                    if cutlass.const_expr(self.gemm_peel):
                        # Zero trips past the F2 jobs' leaders (no ring state in a branch).
                        ab_consumer_state = self._mma_f2_job(
                            ab_pipeline,
                            ab_consumer_state,
                            f2_pipeline,
                            tiled_mma_f2,
                            cute.make_tensor(tCtAcc_base.iterator, tCtAccF2_fake.layout),
                            tCrA_f2,
                            tCrF2,
                            cutlass.select_(
                                leader, self._f2_k_cnt(bidx, mXs, k_tile_cnt), Int32(0)
                            ),
                        )

                    tile_info = self._tile_info_regs()
                    tile_info_consumer_state = self._next_tile_info(
                        tile_info_pipeline, sInfo, tile_info_consumer_state, tile_info
                    )
                    is_valid_tile = tile_info[3] != 0
                    num_kblocks = cute.size(tCrA, mode=[2])

                    while is_valid_tile:
                        ab_consumer_state.reset_count()
                        # Ring entries this tile: its K tiles plus the peel entry
                        # (the previous tile's, none on the first tile).
                        ring_steps = k_tile_cnt
                        if cutlass.const_expr(own_peel):
                            ring_steps = k_tile_cnt + 1
                        elif cutlass.const_expr(has_peel):  # noqa: SIM102 (trace-time guard)
                            if pending_peel:
                                ring_steps = k_tile_cnt + 1
                        peek_ab_full_status = Boolean(1)
                        if ab_consumer_state.count < ring_steps and leader:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)

                        acc_producer_state.reset_count()
                        peek_acc_empty_status = Boolean(1)
                        if cutlass.const_expr(not has_peel):  # noqa: SIM102 (trace-time guard)
                            if ab_consumer_state.count < k_tile_cnt and leader:
                                peek_acc_empty_status = acc_pipeline.producer_try_acquire(
                                    acc_producer_state
                                )

                        # Full-K chain: one accumulator stage per output tile, acquired
                        # here and restarted (ACCUMULATE=False) only for its first
                        # k-block; every K tile then chains into it. With a peel the
                        # stage is free once the epilogue has stored its peeled
                        # contents (the fold's release admits only the peel UMMA).
                        if leader:
                            if cutlass.const_expr(has_peel):
                                peel_acc_pipeline.producer_acquire(peel_acc_producer_state)
                            else:
                                acc_pipeline.producer_acquire(
                                    acc_producer_state, peek_acc_empty_status
                                )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                        # Per-atom handoff (single-stage tile): the first ``k_start`` K
                        # tiles run atom 0 alone -- atom 1 may still be draining --
                        # then atom 1 catches up over the same entries and releases
                        # them; the loop below continues from ``k_start`` on both.
                        # Those entries stay held meanwhile, so only half the ring is
                        # used and the TMA warp keeps refilling the other half.
                        # The peer CTA issues nothing: every UMMA and ring wait or
                        # release below is the leader's, and no state the K loops
                        # advance is read outside them by the peer, so its loops run
                        # zero trips.
                        k_end = Int32(k_tile_cnt if leader_c else 0)
                        k_start = Int32(0)
                        acc_atom0_state = None
                        if cutlass.const_expr(acc_atom_handoff):
                            k_start = cutlass.min(Int32(self.num_ab_stage // 2), k_end)
                            ab_release_state = ab_consumer_state.clone()
                            acc_atom0_state = acc_producer_state.clone()
                            tCtAcc0 = self._tmem_stage(tCtAcc_base, Int32(0))
                            for _k_tile in cutlass.range(0, k_start, 1, unroll=1):
                                if leader:
                                    ab_pipeline.consumer_wait(
                                        ab_consumer_state, peek_ab_full_status
                                    )
                                    for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                                        cute.gemm(
                                            tiled_mma,
                                            tCtAcc0[(None, 0, 0)],
                                            tCrA[(None, 0, kblock_idx, ab_consumer_state.index)],
                                            tCrB[(None, 0, kblock_idx, ab_consumer_state.index)],
                                            tCtAcc0[(None, 0, 0)],
                                        )
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                ab_consumer_state.advance()
                                peek_ab_full_status = Boolean(1)
                                if ab_consumer_state.count < ring_steps:  # noqa: SIM102 (DSL dynamic Boolean)
                                    if leader:
                                        peek_ab_full_status = ab_pipeline.consumer_try_wait(
                                            ab_consumer_state
                                        )
                            acc_producer_state.advance()
                            if leader:
                                acc_pipeline.producer_acquire(acc_producer_state)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for _k_tile in cutlass.range(0, k_start, 1, unroll=1):
                                if leader:
                                    for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                                        cute.gemm(
                                            tiled_mma,
                                            tCtAcc0[(None, 0, 1)],
                                            tCrA[(None, 0, kblock_idx, ab_release_state.index)],
                                            tCrB[(None, 1, kblock_idx, ab_release_state.index)],
                                            tCtAcc0[(None, 0, 1)],
                                        )
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    ab_pipeline.consumer_release(ab_release_state)
                                ab_release_state.advance()

                        for k_tile in cutlass.range(k_start, k_end, 1, unroll=1):
                            # Handoff: the pipeline slot is the atom, the TMEM stage is 0.
                            acc_tmem_index = acc_producer_state.index
                            if cutlass.const_expr(acc_atom_handoff):
                                acc_tmem_index = Int32(0)
                            tCtAcc = self._tmem_stage(tCtAcc_base, acc_tmem_index)

                            # A B stage holds ``b_stage_k_tiles`` K tiles; this K tile
                            # reads its k-block span and the last one releases it.
                            b_stage_idx, b_kblock0, closes_b = ab_consumer_state.index, 0, None
                            if cutlass.const_expr(b_pipeline is not None):
                                b_stage_idx = b_consumer_state.index
                                b_kblock0 = (k_tile % self.b_stage_k_tiles) * cute.size(
                                    tCrA, mode=[2]
                                )
                                closes_b = (
                                    k_tile % self.b_stage_k_tiles == self.b_stage_k_tiles - 1
                                    or k_tile == k_tile_cnt - 1
                                )

                            if leader:
                                ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)

                                for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                                    cute.gemm(
                                        tiled_mma,
                                        tCtAcc,
                                        tCrA[(None, None, kblock_idx, ab_consumer_state.index)],
                                        tCrB[(None, None, b_kblock0 + kblock_idx, b_stage_idx)],
                                        tCtAcc,
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                                ab_pipeline.consumer_release(ab_consumer_state)
                                if cutlass.const_expr(b_pipeline is not None):  # noqa: SIM102 (trace-time guard)
                                    if closes_b:
                                        b_pipeline.consumer_release(b_consumer_state)

                            ab_consumer_state.advance()
                            if cutlass.const_expr(b_pipeline is not None):  # noqa: SIM102 (trace-time guard)
                                if closes_b:
                                    b_consumer_state.advance()
                            peek_ab_full_status = Boolean(1)
                            if ab_consumer_state.count < ring_steps:  # noqa: SIM102 (DSL dynamic Boolean)
                                if leader:
                                    peek_ab_full_status = ab_pipeline.consumer_try_wait(
                                        ab_consumer_state
                                    )

                            # The peel entry follows K tile ``peel_slot`` in the ring;
                            # its waits and issue slots hide under queued mainloop
                            # UMMAs instead of opening a gap between tiles.
                            if cutlass.const_expr(own_peel):  # noqa: SIM102 (trace-time guard)
                                if k_tile == peel_slot:  # noqa: SIM102 (DSL dynamic Boolean)
                                    # No fold reads the pre-peel stage: chain the peel
                                    # into it now and hand it to the epilogue.
                                    if leader:
                                        tCtPeel = tCtAcc
                                        if cutlass.const_expr(self.peel_stage):
                                            tCtPeel = self._acquire_peel_stage(
                                                tCtAcc_base,
                                                peel_acc_pipeline,
                                                peel_acc_commit_state,
                                            )
                                            tiled_mma_peel.set(tcgen05.Field.ACCUMULATE, False)
                                        tiled_mma_peel = self._peel_entry_umma(
                                            tiled_mma_peel,
                                            tCtPeel,
                                            tCrPa,
                                            tCrPb,
                                            ab_pipeline,
                                            b_pipeline,
                                            ab_consumer_state,
                                            b_consumer_state,
                                            peek_ab_full_status,
                                        )
                                        peel_acc_pipeline.producer_commit(peel_acc_commit_state)
                                    peel_acc_commit_state.advance()
                                    ab_consumer_state.advance()
                                    if cutlass.const_expr(b_pipeline is not None):
                                        b_consumer_state.advance()
                                    peek_ab_full_status = Boolean(1)
                            elif cutlass.const_expr(has_peel):  # noqa: SIM102 (trace-time guard)
                                if k_tile == peel_slot:  # noqa: SIM102 (DSL dynamic Boolean)
                                    if pending_peel:
                                        if leader:
                                            tiled_mma_peel = self._peel_in_place(
                                                tiled_mma_peel,
                                                tCtAcc_base,
                                                tCrPa,
                                                tCrPb,
                                                acc_pipeline,
                                                ab_pipeline,
                                                b_pipeline,
                                                peel_acc_pipeline,
                                                fold_done_state,
                                                ab_consumer_state,
                                                b_consumer_state,
                                                peek_ab_full_status,
                                                peel_acc_commit_state,
                                            )
                                        fold_done_state.advance()
                                        peel_acc_commit_state.advance()
                                        pending_peel = Boolean(False)
                                        if cutlass.const_expr(self._late_first_peel()):
                                            peel_slot = self._peel_ring_slot(k_tile_cnt)
                                        ab_consumer_state.advance()
                                        if cutlass.const_expr(b_pipeline is not None):
                                            b_consumer_state.advance()
                                        peek_ab_full_status = Boolean(1)
                                        if ab_consumer_state.count < ring_steps:  # noqa: SIM102 (DSL dynamic Boolean)
                                            if leader:
                                                peek_ab_full_status = ab_pipeline.consumer_try_wait(
                                                    ab_consumer_state
                                                )

                        if cutlass.const_expr(has_peel and self.store_rows):  # noqa: SIM102 (trace-time guard)
                            if pending_unpeeled:
                                if leader:
                                    acc_pipeline.producer_acquire(fold_done_state)
                                    peel_acc_pipeline.producer_commit(peel_acc_commit_state)
                                fold_done_state.advance()
                                peel_acc_commit_state.advance()
                                pending_unpeeled = Boolean(False)

                        if cutlass.const_expr(not own_peel):  # noqa: SIM102 (trace-time guard)
                            if leader:
                                if cutlass.const_expr(acc_atom_handoff):
                                    acc_pipeline.producer_commit(acc_atom0_state)
                                acc_pipeline.producer_commit(acc_producer_state)
                        acc_producer_state.advance()

                        if cutlass.const_expr(own_peel):
                            peel_acc_producer_state.advance()
                        elif cutlass.const_expr(has_peel):
                            peel_acc_producer_state.advance()
                            if cutlass.const_expr(self.store_rows):
                                pair_stores = tile_info[3] == 1
                                pending_peel = pair_stores
                                pending_unpeeled = not pair_stores
                            else:
                                pending_peel = Boolean(True)

                        tile_info_consumer_state = self._next_tile_info(
                            tile_info_pipeline, sInfo, tile_info_consumer_state, tile_info
                        )
                        is_valid_tile = tile_info[3] != 0

                    if cutlass.const_expr(has_peel):
                        # The last tile's peel has no following mainloop to hide under.
                        if pending_peel:
                            ab_consumer_state.reset_count()
                            if leader:
                                tiled_mma_peel = self._peel_in_place(
                                    tiled_mma_peel,
                                    tCtAcc_base,
                                    tCrPa,
                                    tCrPb,
                                    acc_pipeline,
                                    ab_pipeline,
                                    b_pipeline,
                                    peel_acc_pipeline,
                                    fold_done_state,
                                    ab_consumer_state,
                                    b_consumer_state,
                                    ab_pipeline.consumer_try_wait(ab_consumer_state),
                                    peel_acc_commit_state,
                                )
                            fold_done_state.advance()
                            peel_acc_commit_state.advance()
                            ab_consumer_state.advance()
                            if cutlass.const_expr(b_pipeline is not None):
                                b_consumer_state.advance()
                        elif cutlass.const_expr(self.store_rows):  # noqa: SIM102 (trace-time guard)
                            if pending_unpeeled:
                                if leader:
                                    acc_pipeline.producer_acquire(fold_done_state)
                                    peel_acc_pipeline.producer_commit(peel_acc_commit_state)
                                fold_done_state.advance()
                                peel_acc_commit_state.advance()
                        # Every fold release was consumed by a peel; only the
                        # epilogue's releases of the peeled stages remain outstanding.
                        peel_acc_pipeline.producer_tail(peel_acc_producer_state)
                    else:
                        acc_pipeline.producer_tail(acc_producer_state)
                    # Every accumulator stage has been released back to this warp:
                    # no MMA is in flight and no fold read of TMEM is outstanding.
                    self.tmem_free_barrier.arrive()

        #
        # Specialized acc update warps: mining (fold, hash, publish)
        #
        if cutlass.const_expr(mining and self.lottery):  # noqa: SIM102 (trace-time guard)
            if warp_idx <= self.acc_update_warp_id[-1]:
                cute.arch.setmaxregister_increase(self.num_regs_acc_update_warps)
                if cutlass.const_expr(self.coord_tiles and self.gemm_route):
                    # Waits on nothing outside the CTA: ahead of the TMEM allocation.
                    self._coord_route_first(
                        warp_idx, lane_idx, storage, mRIds, mRIdMap, mRPadKey, r_real_rows,
                        mARows, mSeg, mStoreRows,
                    )  # fmt: skip
                tmem.wait_for_alloc()
                if cutlass.const_expr(self.coord_tiles):  # noqa: SIM102 (trace-time guard)
                    # The tile list's publisher (after the TMEM allocation barrier, which
                    # the routing epilogue warps join first): it idles until its first
                    # accumulator anyway.
                    if warp_idx == self.acc_update_warp_id[-1]:
                        active = None
                        if cutlass.const_expr(self.active_experts):
                            active = self._active_groups(storage)
                        self._coord_publish_list(tile_info_pipeline, sInfo, active)

                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAccView_fake.layout)

                epi_tidx = tidx % 128
                fold_tile = self._fold_tile()
                tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.acc_update_tmem_copy_and_partition(
                    epi_tidx, tCtAcc_base, tCgC, fold_tile
                )

                # Static fold mapping (asserts whole-word ownership per thread),
                # the static subtile column of every t2r register, and the dynamic
                # accumulator row and word base this thread owns.
                cta_m, cta_n = self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1]
                view_m = self.acc_view_shape_mnk[0]
                fold_tile_n = cutlass.const_expr(cute.size(fold_tile[1]))
                fold_groups, quad = _fold_register_groups(
                    tiled_copy_t2r, self.words_per_row, self.ltile_cols
                )
                assert len(fold_groups) == 1 and not quad, (
                    "the mining variant expects one whole row per thread"
                )
                words_per_class = self.words_per_row
                fold_group = fold_groups[0]
                cAcc = cute.make_identity_tensor((view_m, cta_n))
                cAcc_epi = cute.flat_divide(cAcc, fold_tile)
                tTR_cAcc = tiled_copy_t2r.get_slice(epi_tidx).partition_D(cAcc_epi)
                tTR_cAcc = cute.group_modes(tTR_cAcc, 3, cute.rank(tTR_cAcc))
                subtile_cnt = cutlass.const_expr(cute.size(tTR_cAcc.shape, mode=[3]))
                tTR_cAcc_first = tTR_cAcc[(None, None, None, 0)]
                # This thread's accumulator row and whether its lane holds one.
                thread_row, lane_has_row = self._tile_row(tTR_cAcc_first[fold_group[0][0]][0])
                first_column = tTR_cAcc_first[fold_group[0][0]][1]
                word_base = (first_column >> 1) & (self.words_per_row - 1)
                row_shift = self.ltile_rows.bit_length() - 1  # ltile_rows is 4 or 16
                num_partials = self.column_tiles * words_per_class

                chaining_value = [mKey[i] for i in range(8)]
                threshold_words = [mThr[i] for i in range(8)]
                publish_phase = Int32(0)

                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_slots
                )
                tile_info_consumer_state = self._tile_info_state()

                tile_info = self._tile_info_regs()
                tile_info_consumer_state = self._next_tile_info(
                    tile_info_pipeline, sInfo, tile_info_consumer_state, tile_info
                )
                is_valid_tile = tile_info[3] != 0

                while is_valid_tile:
                    tile_m = tile_info[0]
                    tile_n = tile_info[1]
                    cur_group_idx = tile_info[2]
                    m_off, m_cnt = self._tile_rows(tile_info, m_indptr, cum_m)
                    # Real rows of the group, clamped into its block (host
                    # never reads m_valid; a value past the block is the block).
                    m_valid_g = self._tile_valid_rows(tile_info, m_valid, m_cnt)

                    tTR_tAcc = tTR_tAcc_base[
                        (None, None, None, None, None, acc_consumer_state.index)
                    ]
                    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                    # The lottery words' accumulators (no dependency on the stage).
                    partials = cute.make_rmem_tensor(num_partials, Uint32)
                    for word in cutlass.range_constexpr(num_partials):
                        partials[word] = Uint32(0)
                    # Fold the pre-peel accumulator into lottery words, then
                    # release the stage: in output mode that release admits
                    # the MMA warp's in-place peel UMMA into it; lottery-only
                    # reuses it for the next tile.
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    # Trace-time: the words whose first fold step was emitted.
                    started = set()
                    for subtile_idx in cutlass.range_constexpr(subtile_cnt):
                        cute.copy(
                            tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc
                        )
                        if cutlass.const_expr(self.fold_quad and subtile_idx == subtile_cnt - 1):
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_consumer_state)
                        for value, column_offset in fold_group:
                            # Trace-time: the partial this column feeds.
                            column = subtile_idx * fold_tile_n + column_offset
                            word = (column // self.ltile_cols) * words_per_class + _word_of(
                                column, self.words_per_row, self.ltile_cols
                            )
                            element = tTR_rAcc[value].bitcast(Uint32)
                            if cutlass.const_expr(word in started):
                                partials[word] = _fold_word_shf(partials[word], element)
                            else:
                                partials[word] = _rotl13(element)
                                started.add(word)
                    if cutlass.const_expr(not self.fold_quad):
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

                    words_direct = None
                    if cutlass.const_expr(self.fold_quad):
                        quad_lane = epi_tidx & Int32(3)
                        words_direct = [Uint32(0)] * LANES
                        for slot in cutlass.range_constexpr(4):
                            q = _quad_transpose(
                                [
                                    partials[0 * 4 + slot],
                                    partials[1 * 4 + slot],
                                    partials[2 * 4 + slot],
                                    partials[3 * 4 + slot],
                                ],
                                quad_lane,
                            )
                            for r in cutlass.range_constexpr(4):
                                words_direct[r * 4 + slot] = q[r]
                    else:
                        # Stage this thread's folded words into their messages'
                        # 64-byte blocks: word j of message (lottery row r, column
                        # tile ct) folds the j-th of 16 consecutive chunks of the
                        # row-major tile.
                        # A lane without an accumulator row (64-row tile) owns no
                        # message words.
                        if lane_has_row:
                            for column_tile in cutlass.range_constexpr(self.column_tiles):
                                message = (
                                    thread_row >> row_shift
                                ) * self.column_tiles + column_tile
                                for slot in cutlass.range_constexpr(words_per_class):
                                    lane = (
                                        self.words_per_row * (thread_row & (self.ltile_rows - 1))
                                        + word_base
                                        + slot
                                    )
                                    sExt[message, lane] = partials[
                                        column_tile * words_per_class + slot
                                    ]
                        # Publishes sExt across the four warps.
                        self.acc_sync_barrier.arrive_and_wait()

                    # Keyed BLAKE3 over the staged messages; it overlaps the
                    # next tile's mainloop (and, output mode, the epilogue).
                    # In the N pair, rank 1 hashes concurrently with rank 0
                    # and waits for rank 0's decision only before its own
                    # publish.
                    self._compress_and_publish(
                        sExt,
                        chaining_value,
                        threshold_words,
                        mRecord,
                        mLock,
                        mHashB,
                        mCodesSrc,
                        mScalesSrc,
                        mCodesDst,
                        mScalesDst,
                        layer_id,
                        record_hits,
                        tile_m,
                        tile_n,
                        cur_group_idx,
                        m_off,
                        m_cnt,
                        m_valid_g,
                        epi_tidx,
                        storage.publish_mbar_ptr.data_ptr() if self.publish_token else None,
                        cta_rank_in_cluster != 0,
                        publish_phase,
                        mSeg,
                        m_indptr.shape[0],
                        words_direct,
                    )
                    if cutlass.const_expr(self.publish_token):
                        publish_phase ^= 1

                    # Separates this tile's sExt reads from the next tile's staging
                    # (and, in rank 1, joins every hash thread's token wait).
                    if cutlass.const_expr(not self.fold_quad or self.publish_token):
                        self.acc_sync_barrier.arrive_and_wait()
                    if cutlass.const_expr(self.publish_token):  # noqa: SIM102 (trace-time guard over a runtime predicate)
                        if epi_tidx == 0:
                            if cta_rank_in_cluster == 0:
                                # An mbarrier phase must be observed before the
                                # next one is armed: wait for rank 1 to have
                                # consumed the previous token (the first wait,
                                # parity 1 on a fresh barrier, passes).
                                cute.arch.mbarrier_wait(
                                    storage.publish_mbar_ptr.data_ptr() + 1, publish_phase
                                )
                                cute.arch.mbarrier_arrive(
                                    storage.publish_mbar_ptr.data_ptr(), Int32(1)
                                )
                            else:
                                cute.arch.mbarrier_arrive(
                                    storage.publish_mbar_ptr.data_ptr() + 1, Int32(0)
                                )

                    tile_info_consumer_state = self._next_tile_info(
                        tile_info_pipeline, sInfo, tile_info_consumer_state, tile_info
                    )
                    is_valid_tile = tile_info[3] != 0
                if cutlass.const_expr(self.publish_token):  # noqa: SIM102 (trace-time guard over a runtime predicate)
                    if cta_rank_in_cluster == 0 and epi_tidx == 0:
                        # Drain: rank 1 has acked the last token, so its remote
                        # arrive never targets an exited CTA.
                        cute.arch.mbarrier_wait(
                            storage.publish_mbar_ptr.data_ptr() + 1, publish_phase ^ 1
                        )
                self.tmem_free_barrier.arrive()

        #
        # Specialized acc update warps without a lottery: no work besides
        # owning their share of the TMEM barrier and tile pipeline.
        #
        if cutlass.const_expr(not mining or not self.lottery):  # noqa: SIM102 (trace-time guard)
            if warp_idx <= self.acc_update_warp_id[-1]:
                cute.arch.setmaxregister_increase(self.num_regs_acc_update_warps)
                if cutlass.const_expr(self.coord_tiles and self.gemm_route):
                    # Waits on nothing outside the CTA: ahead of the TMEM allocation.
                    self._coord_route_first(
                        warp_idx, lane_idx, storage, mRIds, mRIdMap, mRPadKey, r_real_rows,
                        mARows, mSeg, mStoreRows,
                    )  # fmt: skip
                tmem.wait_for_alloc()
                if cutlass.const_expr(self.coord_tiles):  # noqa: SIM102 (trace-time guard)
                    # The tile list's publisher (after the TMEM allocation barrier, which
                    # the routing epilogue warps join first): it idles until its first
                    # accumulator anyway.
                    if warp_idx == self.acc_update_warp_id[-1]:
                        active = None
                        if cutlass.const_expr(self.active_experts):
                            active = self._active_groups(storage)
                        self._coord_publish_list(tile_info_pipeline, sInfo, active)
                self._walk_tile_info(tile_info_pipeline, sInfo)
                self.tmem_free_barrier.arrive()

        #
        # Specialized epilogue warps: lottery-only has no output to store, but
        # these warps own the TMEM allocation and consume the tile pipeline.
        #
        if cutlass.const_expr(not emit_output):  # noqa: SIM102 (trace-time guard)
            if warp_idx <= self.epilog_warp_id[-1] and warp_idx >= self.epilog_warp_id[0]:
                cute.arch.setmaxregister_increase(self.num_regs_epilogue_warps)
                tmem.allocate(self.num_tmem_alloc_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                self._walk_tile_info(tile_info_pipeline, sInfo)
                tmem.relinquish_alloc_permit()
                # The tile pipeline ends before the last tile's MMA and fold
                # do; wait for every TMEM user before deallocating.
                self.tmem_free_barrier.arrive_and_wait()
                self._tmem_free(tmem_ptr, storage, use_2cta_instrs)

        #
        # Specialized epilogue warps. Each committed
        # accumulator stage is read straight from TMEM, scaled (``sfa*sfb``
        # or the mining row/column unscale), converted and stored -- from
        # registers, or (wide tile) staged in SMEM and TMA-stored; the stage
        # is released right after its last TMEM load.
        #
        if cutlass.const_expr(emit_output):  # noqa: SIM102 (trace-time guard)
            if warp_idx <= self.epilog_warp_id[-1] and warp_idx >= self.epilog_warp_id[0]:
                cute.arch.setmaxregister_increase(self.num_regs_epilogue_warps)

                tmem.allocate(self.num_tmem_alloc_cols)
                tmem.wait_for_alloc()

                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base_ = cute.make_tensor(tmem_ptr, tCtAccView_fake.layout)
                # Before any tile-list wait: the list publisher's later entries wait
                # for every group's routing.
                if cutlass.const_expr(self.gemm_route):
                    # One epilogue warp per group in the grid's first CTAs (idle until
                    # their first accumulator; apart from the F2 jobs' last clusters).
                    warps = len(self.epilog_warp_id)
                    route_e = bidx * warps + (warp_idx - self.epilog_warp_id[0])
                    rt = (
                        mRIds, mRIdMap, mRPadKey, mRDKey, r_real_rows, r_d_real_rows,
                        mRPadValid, mRDSeg, mRDARows, mRDPos, mROrdered, mRIndptr,
                    )  # fmt: skip
                    if cutlass.const_expr(self.alias_route_smem):
                        s_map = cute.make_tensor(
                            cute.make_ptr(
                                cutlass.Int8,
                                storage.sAlB.data_ptr().toint(),
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            cute.make_layout(_ROUTE_MAP_BYTES),
                        )
                        if bidx * warps < num_groups:
                            epi_tid = (warp_idx - self.epilog_warp_id[0]) * 32 + lane_idx
                            map_len = mRIdMap.shape[0]
                            for i in cutlass.range_constexpr((_ROUTE_MAP_BYTES + 127) // 128):
                                idx = i * 128 + epi_tid
                                if idx < map_len:
                                    s_map[idx] = mRIdMap[idx].to(cutlass.Int8)
                            self.epilog_sync_barrier.arrive_and_wait()
                    else:
                        s_maps = storage.sIdMap.get_tensor(cute.make_layout((_ROUTE_MAP_BYTES, 5)))
                        s_map = s_maps[None, warp_idx - self.epilog_warp_id[0]]
                    if route_e >= 0 and route_e < num_groups:
                        self._route_expert(
                            route_e,
                            lane_idx,
                            rt,
                            mARows,
                            mSeg,
                            mStoreRows,
                            mFlags,
                            num_groups,
                            s_map,
                        )
                        # The down rows' tables now: these warps idle until their
                        # first accumulator.
                        self._route_ordered(
                            route_e,
                            lane_idx,
                            rt,
                            mARows,
                            mStoreRows,
                            mFlags,
                            num_groups,
                            s_map,
                            mDownFlags,
                            mROverflow,
                        )

                epi_tidx = tidx % 128
                (
                    tiled_copy_t2r,
                    tTR_tAcc_base,
                    tTR_rAcc,
                ) = self.epilog_tmem_copy_and_partition(
                    epi_tidx, tCtAcc_base_, tCgC, epi_tile, use_2cta_instrs
                )
                tiled_copy_r2s, tRS_rC, tRS_sC, bSG_sC, c_pipeline = (None,) * 5
                if cutlass.const_expr(tma_store_c):
                    tiled_copy_r2s, tRS_rC, tRS_sC, bSG_sC, c_pipeline = self._c_store_setup(
                        tiled_copy_t2r,
                        tTR_rAcc,
                        epi_tidx,
                        sC,
                        mC_mnl,
                        tma_atom_c,
                        thr_mma,
                        epi_tile,
                    )
                cta_m, cta_n = self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1]
                epi_tile_n = cutlass.const_expr(cute.size(epi_tile[1]))
                tTR_tAcc_stage0 = tTR_tAcc_base[(None, None, None, None, None, 0)]
                tTR_tAcc_stage0 = cute.group_modes(tTR_tAcc_stage0, 3, cute.rank(tTR_tAcc_stage0))
                subtile_cnt = cutlass.const_expr(cute.size(tTR_tAcc_stage0.shape, mode=[3]))
                # Peeled store_rows mining tiles go through one compact
                # epilogue: a subtile loop that is not unrolled (the epilogue body costs the
                # whole kernel instruction-cache space), output by the first epilogue warp
                # alone when every stored row of the CTA tile sits in its TMEM lane quarter.
                compact_epi = cutlass.const_expr(
                    has_peel
                    and mining
                    and self.store_rows
                    and tma_store_c
                    and not acc_atom_handoff
                    and not self.swiglu
                    and not self.swiglu_fp8
                    and self.cta_tile_shape_mnk[0] == _ACC_VIEW_ROWS
                )
                compact_stg_epi = cutlass.const_expr(
                    has_peel and mining and self.store_rows and self.direct_store_epi
                )

                # Every lane of the 128-lane view is one thread; a lane that
                # holds an accumulator row owns that row's ``epi_tile_n``
                # consecutive columns per subtile. The row index drives the
                # ragged store bound (and the mining row unscale).
                reg_columns = self._register_columns(tiled_copy_t2r)
                assert reg_columns == list(range(epi_tile_n)), (
                    "t2r registers must hold the subtile's consecutive columns"
                )
                cAcc = cute.make_identity_tensor((self.acc_view_shape_mnk[0], cta_n))
                cAcc_epi = cute.flat_divide(cAcc, epi_tile)
                tTR_cAcc = tiled_copy_t2r.get_slice(epi_tidx).partition_D(cAcc_epi)
                tTR_cAcc = cute.group_modes(tTR_cAcc, 3, cute.rank(tTR_cAcc))
                thread_row, lane_has_row = self._tile_row(tTR_cAcc[(None, None, None, 0)][0][0])

                # Scale operands. Non-mining: the K-block-0 ``sfa``/``sfb``
                # stage viewed as C and partitioned like the accumulator.
                # Mining: this thread's row (``alpha_a``) and the static
                # subtile column of each t2r register (``sAlB``).
                tTR_sSFA, tTR_sSFB, scale_atom_copy = None, None, None
                if cutlass.const_expr(not mining):
                    thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
                    tTR_sSFA = thr_copy_t2r.partition_D(cute.flat_divide(sSFA_view_as_C, epi_tile))
                    tTR_sSFB = thr_copy_t2r.partition_D(cute.flat_divide(sSFB_view_as_C, epi_tile))
                    scale_atom_copy = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(),
                        self.acc_dtype,
                        num_bits_per_copy=self.acc_dtype.width,
                    )

                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_slots
                )
                scale_consumer_state = None
                if cutlass.const_expr(not mining):
                    scale_consumer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.num_scale_stage
                    )
                # Mining output mode: the accumulator stage arrives already
                # peeled through this pipeline.
                peel_acc_consumer_state = None
                if cutlass.const_expr(has_peel):
                    peel_acc_consumer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.num_acc_stage
                    )
                # ``peel_stage``: the peel is read next to the accumulator and added
                # in registers.
                tTR_tPeel, tTR_rPeel = None, None
                if cutlass.const_expr(self.peel_stage):
                    tTR_tPeel = tTR_tAcc_base[(None, None, None, None, None, self.num_acc_stage)]
                    tTR_tPeel = cute.group_modes(tTR_tPeel, 3, cute.rank(tTR_tPeel))
                    tTR_rPeel = cute.make_rmem_tensor(tTR_rAcc.shape, self.acc_dtype)

                # gemm_peel: the F2 job first, before (and independent of) the tile list.
                if cutlass.const_expr(self.gemm_peel):  # noqa: SIM102 (trace-time guard)
                    f2_job = self._f2_job(bidx, mXs)
                    if f2_job >= 0:
                        self._f2_job_epilogue(
                            f2_pipeline,
                            tTR_tAcc_base,
                            tTR_rAcc,
                            tiled_copy_t2r,
                            f2_job * 2 * _F2_ROWS + mma_tile_coord_v * _F2_ROWS + thread_row,
                            lane_has_row & (thread_row < _F2_ROWS),
                            mPeelA,
                            mXs,
                            mFlags,
                            epi_tidx,
                            mPeelOrd,
                        )

                tile_info_consumer_state = self._tile_info_state()

                tile_info = self._tile_info_regs()
                tile_info_consumer_state = self._next_tile_info(
                    tile_info_pipeline, sInfo, tile_info_consumer_state, tile_info
                )
                is_valid_tile = tile_info[3] != 0
                # TMA-stored C: staging buffers rotate across tiles.
                num_prev_subtiles = Int32(0)

                while is_valid_tile:
                    cur_group_idx = tile_info[2]
                    m_off, m_cnt = self._tile_rows(tile_info, m_indptr, cum_m)
                    store_cnt = m_cnt
                    # This thread's output row within the group and its first
                    # column of the tile. Rows past ``m_cnt`` belong to the
                    # next group and are never stored; a lane without a row
                    # (64-row tile) stores nothing.
                    row_local = tile_info[0] * cta_m + thread_row
                    row_valid = lane_has_row
                    if row_local >= m_cnt:
                        row_valid = Boolean(False)
                    cta_stores = Boolean(True)
                    if cutlass.const_expr(self.store_rows):  # noqa: SIM102 (trace-time guard)
                        store_cnt = self._tile_store_cnt(tile_info, mStoreRows, m_cnt)
                        cta_stores = tile_info[0] * cta_m < store_cnt
                    col_base = tile_info[1] * cta_n
                    if cta_stores:
                        bSG_gC = None
                        if cutlass.const_expr(tma_store_c):
                            bSG_gC = self._c_tile_partition(
                                mC_mnl,
                                m_off,
                                store_cnt,
                                tile_info,
                                tiled_mma,
                                thr_mma,
                                tma_atom_c,
                                epi_tile,
                                sC,
                            )

                        # Handoff: the pipeline slot is the atom, the TMEM stage is 0.
                        acc_tmem_index = acc_consumer_state.index
                        if cutlass.const_expr(acc_atom_handoff):
                            acc_tmem_index = Int32(0)
                        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_tmem_index)]
                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                        # Per-tile scale operands, fetched while the mainloop runs.
                        tTR_rSFA, tTR_rSFB = None, None
                        if cutlass.const_expr(not mining):
                            tTR_rSFA = cute.make_rmem_tensor(
                                cute.slice_(tTR_sSFA, (None, None, None, 0, None, 0)).shape,
                                self.acc_dtype,
                            )
                            tTR_rSFB = cute.make_rmem_tensor(
                                cute.slice_(tTR_sSFB, (None, None, None, 0, None, 0)).shape,
                                self.acc_dtype,
                            )
                            scale_pipeline.consumer_wait(scale_consumer_state)
                            cute.copy(
                                scale_atom_copy,
                                cute.slice_(
                                    tTR_sSFA,
                                    (None, None, None, 0, None, scale_consumer_state.index),
                                ),
                                tTR_rSFA,
                            )
                            cute.copy(
                                scale_atom_copy,
                                cute.slice_(
                                    tTR_sSFB,
                                    (None, None, None, 0, None, scale_consumer_state.index),
                                ),
                                tTR_rSFB,
                            )
                            scale_pipeline.consumer_release(scale_consumer_state)
                            scale_consumer_state.advance()
                        inv_alpha_row = Float32(1.0)
                        if cutlass.const_expr(mining):
                            # Stage this tile's column unscale slice (one element
                            # per thread) and fetch this thread's row scale; the
                            # barriers order the slot's reuse after every warp's
                            # reads of the previous tile and publish the new slice.
                            self.epilog_sync_barrier.arrive_and_wait()
                            for chunk in cutlass.range_constexpr(cta_n // 128):
                                column = chunk * 128 + epi_tidx
                                # The tile may overhang n; those columns are never
                                # stored, any finite value will do.
                                unscale = Float32(0.0)
                                if col_base + column < n:
                                    unscale = mAlB[cur_group_idx * n + col_base + column]
                                sAlB[column] = unscale
                            if row_valid:
                                if cutlass.const_expr(self.a_gather):
                                    # An index outside the source gathered zero A
                                    # rows (TMA out-of-bounds fill): store zeros.
                                    inv_alpha_row = Float32(0.0)
                                    src = mARows[m_off + row_local]
                                    if src >= 0:  # noqa: SIM102 (DSL dynamic Boolean)
                                        if src < mAlA.shape[0]:
                                            if cutlass.const_expr(self.reduce_combine):
                                                # Folded fp32 row scale (scale * w_r): avoids
                                                # bf16 reciprocal round-trip and MUFU.RCP.
                                                inv_alpha_row = mAlA[src]
                                            else:
                                                alpha_row = mAlA[src].to(Float32)
                                                if cutlass.const_expr(  # noqa: SIM102
                                                    self.gemm_peel and not self.peel_ordered
                                                ):
                                                    # A peeled row's alpha_a, bf16(1 / x_scale).
                                                    if src < mXs.shape[0]:
                                                        alpha_row = (
                                                            cute.arch.rcp_approx(mXs[src])
                                                            .to(cutlass.BFloat16)
                                                            .to(Float32)
                                                        )
                                                inv_alpha_row = cute.arch.rcp_approx(alpha_row)
                                else:
                                    inv_alpha_row = cute.arch.rcp_approx(
                                        mAlA[m_off + row_local].to(Float32)
                                    )
                            self.epilog_sync_barrier.arrive_and_wait()

                        if cutlass.const_expr(compact_epi):
                            solo = store_cnt - tile_info[0] * cta_m <= _TMEM_LANE_QUARTER
                            num_prev_subtiles = self._compact_epilogue_tile(
                                tTR_tAcc,
                                tTR_rAcc,
                                tiled_copy_t2r,
                                tiled_copy_r2s,
                                tRS_rC,
                                tRS_sC,
                                bSG_sC,
                                bSG_gC,
                                c_pipeline,
                                tma_atom_c,
                                peel_acc_pipeline,
                                peel_acc_consumer_state,
                                sAlB,
                                inv_alpha_row,
                                num_prev_subtiles,
                                warp_idx,
                                solo,
                                subtile_cnt,
                                epi_tile_n,
                            )
                            if cutlass.const_expr(self.signal_down):  # noqa: SIM102 (trace-time guard)
                                if warp_idx == self.epilog_warp_id[0]:
                                    cute.arch.cp_async_bulk_wait_group(0, read=False)
                                    cute.arch.fence_proxy("async.global")
                                    cute.arch.fence_acq_rel_gpu()
                                    cute.arch.sync_warp()
                                    if lane_idx == 0:
                                        _red_release_add1(
                                            Int64(
                                                (
                                                    mDownFlags.iterator
                                                    + (_DOWN_WORDS + cur_group_idx)
                                                ).toint()
                                            )
                                        )
                        elif cutlass.const_expr(compact_stg_epi):
                            solo = store_cnt - tile_info[0] * cta_m <= _TMEM_LANE_QUARTER
                            store_row_valid = row_valid & Boolean(row_local < store_cnt)
                            dst_row = m_off + row_local
                            if cutlass.const_expr(self.reduce_combine):  # noqa: SIM102
                                if store_row_valid:
                                    dst_row = mCombineTokens[m_off + row_local]
                                # An index outside ``out``'s rows adds nothing.
                                store_row_valid = (
                                    store_row_valid & (dst_row >= 0) & (dst_row < mC_mnl.shape[0])
                                )
                            self._compact_stg_epilogue_tile(
                                tTR_tAcc,
                                tTR_rAcc,
                                tiled_copy_t2r,
                                mC_mnl,
                                peel_acc_pipeline,
                                peel_acc_consumer_state,
                                sAlB,
                                inv_alpha_row,
                                dst_row,
                                col_base,
                                n,
                                store_row_valid,
                                warp_idx,
                                solo,
                                subtile_cnt,
                                epi_tile_n,
                                mDownFlags,
                                cur_group_idx,
                                num_groups,
                                lane_idx,
                            )
                        else:
                            # swiglu_fp8: the row's FP8_GROUP SwiGLU outputs as bf16x2
                            # words, quantized once the whole tile row is in.
                            rAct = None
                            if cutlass.const_expr(self.swiglu_fp8):
                                rAct = cute.make_rmem_tensor((cta_n // 4,), Uint32)
                            # The stage to read: the accumulator stage, or -- with a
                            # peel -- the already peeled accumulator stage. Under the
                            # per-atom handoff each atom's columns are waited for
                            # before their first TMEM load and handed back after their
                            # last, so the MMA warp restarts on atom 0 while atom 1
                            # is still being drained.
                            subtiles_per_slot = subtile_cnt
                            if cutlass.const_expr(acc_atom_handoff):
                                subtiles_per_slot = subtile_cnt // self.num_acc_atoms
                            if cutlass.const_expr(has_peel):
                                peel_acc_pipeline.consumer_wait(peel_acc_consumer_state)
                            else:
                                acc_pipeline.consumer_wait(acc_consumer_state)

                            for subtile_idx in cutlass.range_constexpr(subtile_cnt):
                                if cutlass.const_expr(
                                    subtile_idx > 0 and subtile_idx % subtiles_per_slot == 0
                                ):
                                    acc_pipeline.consumer_wait(acc_consumer_state)
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, subtile_idx)],
                                    tTR_rAcc,
                                )
                                if cutlass.const_expr(self.peel_stage):
                                    cute.copy(
                                        tiled_copy_t2r,
                                        tTR_tPeel[(None, None, None, subtile_idx)],
                                        tTR_rPeel,
                                    )
                                if cutlass.const_expr((subtile_idx + 1) % subtiles_per_slot == 0):
                                    # Last TMEM load of the slot: hand it back to the
                                    # MMA warp before converting and storing.
                                    cute.arch.fence_view_async_tmem_load()
                                    with cute.arch.elect_one():
                                        if cutlass.const_expr(has_peel):
                                            peel_acc_pipeline.consumer_release(
                                                peel_acc_consumer_state
                                            )
                                        else:
                                            acc_pipeline.consumer_release(acc_consumer_state)
                                    if cutlass.const_expr(subtile_idx < subtile_cnt - 1):
                                        acc_consumer_state.advance()

                                if cutlass.const_expr(not mining):
                                    scale = (
                                        tTR_rSFA[(None, None, None, subtile_idx)].load()
                                        * tTR_rSFB[(None, None, None, subtile_idx)].load()
                                    )
                                    tTR_rAcc.store(tTR_rAcc.load() * scale)
                                if cutlass.const_expr(self.peel_stage):
                                    tTR_rAcc.store(tTR_rAcc.load() + tTR_rPeel.load())
                                if cutlass.const_expr(mining):
                                    # One vector expression over the subtile's columns, so
                                    # the compiler pairs the multiplies into packed f32x2.
                                    sAlB_subtile = cute.make_tensor(
                                        sAlB.iterator + subtile_idx * epi_tile_n,
                                        cute.make_layout(tTR_rAcc.shape),
                                    )
                                    tTR_rAcc.store(
                                        tTR_rAcc.load() * inv_alpha_row * sAlB_subtile.load()
                                    )

                                if cutlass.const_expr(self.swiglu_fp8):
                                    self._swiglu_words(
                                        tTR_rAcc, rAct, subtile_idx * epi_tile_n // 4
                                    )
                                elif cutlass.const_expr(self.swiglu):
                                    self._store_swiglu_row(
                                        tTR_rAcc,
                                        mC_mnl,
                                        m_off + row_local,
                                        (col_base + subtile_idx * epi_tile_n) // 2,
                                        n // 2,
                                        row_valid,
                                    )
                                elif cutlass.const_expr(tma_store_c):
                                    num_prev_subtiles = self._stage_and_store_subtile(
                                        tTR_rAcc,
                                        tiled_copy_r2s,
                                        tRS_rC,
                                        tRS_sC,
                                        bSG_sC,
                                        bSG_gC,
                                        subtile_idx,
                                        num_prev_subtiles,
                                        c_pipeline,
                                        tma_atom_c,
                                        warp_idx,
                                    )
                                else:
                                    self._store_c_subtile(
                                        tTR_rAcc,
                                        mC_mnl,
                                        m_off + row_local,
                                        col_base + subtile_idx * epi_tile_n,
                                        n,
                                        row_valid,
                                    )

                            if cutlass.const_expr(self.swiglu_fp8):
                                self._store_fp8_group(
                                    rAct,
                                    mC_mnl,
                                    mSwScales,
                                    m_off + row_local,
                                    col_base // 2,
                                    n // 2,
                                    row_valid,
                                )
                            if cutlass.const_expr(self.signal_down):
                                if cutlass.const_expr(tma_store_c):
                                    if warp_idx == self.epilog_warp_id[0]:
                                        cute.arch.cp_async_bulk_wait_group(0, read=False)
                                        cute.arch.fence_proxy("async.global")
                                        cute.arch.fence_acq_rel_gpu()
                                        cute.arch.sync_warp()
                                        if lane_idx == 0:
                                            _red_release_add1(
                                                Int64(
                                                    (
                                                        mDownFlags.iterator
                                                        + (_DOWN_WORDS + cur_group_idx)
                                                    ).toint()
                                                )
                                            )
                                else:
                                    cute.arch.fence_acq_rel_gpu()
                                    self.epilog_sync_barrier.arrive_and_wait()
                                    if warp_idx == self.epilog_warp_id[0] and lane_idx == 0:
                                        _red_release_add1(
                                            Int64(
                                                (
                                                    mDownFlags.iterator
                                                    + (_DOWN_WORDS + cur_group_idx)
                                                ).toint()
                                            )
                                        )
                    else:
                        if cutlass.const_expr(has_peel):
                            peel_acc_pipeline.consumer_wait(peel_acc_consumer_state)
                            with cute.arch.elect_one():
                                peel_acc_pipeline.consumer_release(peel_acc_consumer_state)
                        else:
                            acc_pipeline.consumer_wait(acc_consumer_state)
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    if cutlass.const_expr(has_peel):
                        peel_acc_consumer_state.advance()

                    tile_info_consumer_state = self._next_tile_info(
                        tile_info_pipeline, sInfo, tile_info_consumer_state, tile_info
                    )
                    is_valid_tile = tile_info[3] != 0

                tmem.relinquish_alloc_permit()
                # Joins the other epilogue warps' last TMEM loads and the
                # MMA/fold warps' last stage before deallocating.
                self.tmem_free_barrier.arrive_and_wait()
                self._tmem_free(tmem_ptr, storage, use_2cta_instrs)
                # gemm_peel / gemm_route: the last CTA to finish leaves every
                # launch flag zeroed for the next launch (every flag wait
                # precedes its CTA's last stored stage).
                if cutlass.const_expr(self.gemm_peel or self.gemm_route):  # noqa: SIM102
                    if epi_tidx < cute.arch.WARP_SIZE:
                        done = Int32(0)
                        if epi_tidx == 0:
                            done = cute.arch.atomic_add(
                                mFlags.iterator + _CTAS_DONE, Int32(1), sem="acq_rel", scope="gpu"
                            )
                        done = cute.arch.shuffle_sync(done, 0)
                        if done == grid_dim[0] * grid_dim[1] - 1:  # noqa: SIM102
                            words = ROUTE_FLAG_WORDS if self.gemm_route else PEEL_FLAG_WORDS
                            if epi_tidx < words:
                                mFlags[epi_tidx] = Int32(0)
                if cutlass.const_expr(tma_store_c):
                    c_pipeline.producer_tail()

    # ------------------------------------------------------------------
    # Mining helpers
    # ------------------------------------------------------------------

    @cute.jit
    def _load_f2_job(  # noqa: C901 (one producer loop per F2 job variant)
        self,
        ab_pipeline: pipeline.PipelineTmaUmma,
        ab_state: pipeline.PipelineState,
        tma_atom_f2a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_f2: cute.CopyAtom,
        mF2_nkl: cute.Tensor,
        sF2A: cute.Tensor,
        sF2: cute.Tensor,
        cta_v: Int32,
        thr_mma_f2: cute.ThrMma,
        block_in_cluster_coord_vmnk: tuple,
        b_cta_layout: cute.Layout,
        b_mcast_mask,
        f2_job: Int32,
        k_tile_cnt: Int32,
        cache_policy: Int64,
        ordered: tuple | None = None,
    ) -> pipeline.PipelineState:
        """``gemm_peel``: the TMA warp's F2 job, one ring entry per K tile: this
        CTA's ``_F2_ROWS`` source rows (``[2 _F2_ROWS f2_job + _F2_ROWS cta_v, +)``)
        into the first rows of the A stage (the rest of the stage is stale and
        its accumulator rows unused) and that K tile of F2. ``peel_ordered``
        (``ordered`` = the row gather atom, ``ordered``, ``x_scale``, the A stages
        and the lane): those rows are routed rows, gathered by index four per lane
        (past the routed rows zero-filled). Returns the advanced ring state."""
        g_issues, g_rows = Boolean(False), None
        if cutlass.const_expr(self.peel_ordered and not self._f2_helper_gather()):
            g_atom, mPeelOrd, mXs, sA_base, lane = ordered
            g_issues = lane < _F2_ROWS // GATHER_ROWS
            first = f2_job * 2 * _F2_ROWS + cta_v * _F2_ROWS + lane * GATHER_ROWS
            live = cutlass.min(self._f2_rows(mXs), mPeelOrd.shape[0])
            rows = []
            for i in cutlass.range_constexpr(GATHER_ROWS):
                src = Int32(-1)
                if g_issues:  # noqa: SIM102 (DSL dynamic Boolean)
                    if first + i < live:
                        src = mPeelOrd[first + i]
                rows.append(src)
            g_rows = tuple(rows)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_f2a,
            0,
            cute.make_layout(1),
            cute.group_modes(sF2A, 0, 2),
            cute.tiled_divide(mA_mkl[(None, None, 0, 0)], (_F2_ROWS, self.mma_tiler[2])),
        )
        box_m = f2_job * 2 + cta_v
        stage_boxes = self.cta_tile_shape_mnk[0] // _F2_ROWS
        gF2_nk = cute.local_tile(
            mF2_nkl, cute.slice_(self.f2_stage_tiler, (0, None, None)), (0, None, 0)
        )
        tF2sB, tF2gB = [], None
        f2_pack = self._f2_pack()
        for j in cutlass.range_constexpr(f2_pack):
            tF2sB_j, tF2gB = cpasync.tma_partition(
                tma_atom_f2,
                block_in_cluster_coord_vmnk[1],
                b_cta_layout,
                cute.group_modes(
                    cute.make_tensor(sF2.iterator + j * self.f2_slice_bytes, sF2.layout), 0, 3
                ),
                cute.group_modes(thr_mma_f2.partition_B(gF2_nk), 0, 3),
            )
            tF2sB.append(tF2sB_j)
        for entry in cutlass.range(0, (k_tile_cnt + f2_pack - 1) // f2_pack, 1, unroll=1):
            stage = ab_state.index
            k0 = entry * f2_pack
            ab_pipeline.producer_acquire(
                ab_state,
                expected_tx=cutlass.min(k_tile_cnt - k0, Int32(f2_pack))
                * Int32(self.num_tma_f2_bytes),
            )
            tma_bar = ab_pipeline.producer_get_barrier(ab_state)
            for j in cutlass.range_constexpr(f2_pack):
                k_tile = k0 + j
                if k_tile < k_tile_cnt:
                    self._load_f2_k_tile(
                        tma_atom_f2a, tAgA, tAsA, tma_atom_f2, tF2gB, tF2sB[j], tma_bar,
                        b_mcast_mask, cache_policy, box_m, stage, stage_boxes, j, k_tile,
                        g_issues, g_rows, ordered,
                    )  # fmt: skip
            ab_state.advance()
        return ab_state

    @cute.jit
    def _load_f2_k_tile(
        self, tma_atom_f2a, tAgA, tAsA, tma_atom_f2, tF2gB, tF2sB, tma_bar, b_mcast_mask,
        cache_policy, box_m, stage, stage_boxes, j: cutlass.Constexpr, k_tile, g_issues, g_rows,
        ordered,
    ):  # fmt: skip
        """One K tile of the F2 job into row block ``j`` of ring stage ``stage``."""
        if cutlass.const_expr(self.peel_ordered):
            if cutlass.const_expr(not self._f2_helper_gather()):
                g_atom, sA_base, lane = ordered[0], ordered[3], ordered[4]
                if g_issues:
                    cta_m = self.cta_tile_shape_mnk[0]
                    dst = sA_base + (
                        stage * (cta_m * GATHER_ROW_BYTES)
                        + (j * _F2_ROWS + lane * GATHER_ROWS) * GATHER_ROW_BYTES
                    )
                    gather4_rows(
                        g_atom,
                        dst,
                        tma_bar,
                        k_tile * self.mma_tiler[2],
                        g_rows,
                        self.use_2cta_instrs,
                    )
        else:
            cute.copy(
                tma_atom_f2a,
                tAgA[(None, box_m, k_tile)],
                tAsA[(None, stage * stage_boxes + j)],
                tma_bar_ptr=tma_bar,
            )
        cute.copy(
            tma_atom_f2,
            tF2gB[(None, k_tile)],
            tF2sB[(None, stage)],
            tma_bar_ptr=tma_bar,
            mcast_mask=b_mcast_mask,
            cache_policy=cache_policy,
        )

    def _f2_job(self, bidx: Int32, mXs: cute.Tensor | None) -> Int32:
        """``gemm_peel``: this cluster's F2 job (source rows ``[2 _F2_ROWS job, +)``),
        -1 past the jobs. Each warp role derives it where it uses it: a value kept
        from kernel entry is live through every role, the 24-register gather
        warps' included, and spills."""
        if cutlass.const_expr(not self.gemm_peel):
            return Int32(-1)
        job = bidx // self.cluster_shape_mn[0]
        return cutlass.select_(job < self._f2_jobs(mXs), job, Int32(-1))

    def _f2_jobs(self, mXs: cute.Tensor) -> Int32:
        """``gemm_peel``: the F2 jobs, one per cluster, capped at the grid's clusters
        (the host bounds the rows; the cap keeps every waited-for job running)."""
        jobs = (self._f2_rows(mXs) + 2 * _F2_ROWS - 1) // (2 * _F2_ROWS)
        return cutlass.min(jobs, Int32(cute.arch.grid_dim()[0] // self.cluster_shape_mn[0]))

    def _f2_rows(self, mXs: cute.Tensor) -> Int32:
        """``gemm_peel``: the source rows the F2 jobs peel: ``x_scale``'s rows, or
        under ``peel_ordered`` the routed rows' count (its prefix's last word)."""
        if cutlass.const_expr(self.peel_ordered):
            return cutlass.max(mXs[mXs.shape[0] - 1], Int32(0))
        return Int32(mXs.shape[0])

    def _f2_k_cnt(self, bidx: Int32, mXs: cute.Tensor | None, k_tile_cnt: Int32) -> Int32:
        """The F2 job's K tiles: zero past the F2 jobs' clusters (no ring state in a branch)."""
        return cutlass.select_(self._f2_job(bidx, mXs) >= 0, k_tile_cnt, Int32(0))

    def _f2_helper_gather(self) -> bool:
        """Whether the gather helper warps split the F2 job's A' gather4 ops."""
        return self.peel_ordered and self.a_gather and self.gather_warps > 1

    def _f2_pack(self) -> int:
        """K tiles packed per F2 ring entry: 1 under ``peel_ordered`` (avoids 4x SASS
        unrolling in the down-projection launch once helpers split the gathers)."""
        return 1 if self.peel_ordered else _F2_PACK

    def _f2_entries(self, bidx: Int32, mXs: cute.Tensor | None, k_tile_cnt: Int32) -> Int32:
        """The F2 job's ring entries (``_f2_pack()`` K tiles each)."""
        p = self._f2_pack()
        return (self._f2_k_cnt(bidx, mXs, k_tile_cnt) + p - 1) // p

    def _tmem_free(self, tmem_ptr: cute.Pointer, storage, use_2cta_instrs: bool):
        """Free the accumulator's TMEM."""
        utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
            num_allocated_columns=self.num_tmem_alloc_cols,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
            initialize_mbarrier=False,
        ).free(tmem_ptr)

    def _late_first_peel(self) -> bool:
        """``gemm_peel`` per-warp tile lists: the first peel entry at ``_FIRST_PEEL_SLOT``
        and the F2 wait there, so no role waits for the F2 jobs at tile-list entry 1. Not
        under ``peel_ordered``, whose tiles wait on their own group's peel-ready barrier."""
        return (
            self.gemm_peel and self.coord_tiles and self.lottery
            and not self.peel_ordered
        )  # fmt: skip

    def _wait_f2_ready_bar(self, tile_info_pipeline):
        """``_late_first_peel``: the list publisher arrives on this CTA barrier once every F2 job
        has written its A_peel rows (its acquire, then the arrive's release)."""
        cute.arch.mbarrier_wait(tile_info_pipeline + TILE_LIST_CAP, 0)
        cute.arch.fence_proxy("async.global")

    def _first_peel_slot(self, k_tile_cnt: Int32, peel_slot: Int32) -> Int32:
        """K tile after which the launch's first peel entry sits (``_FIRST_PEEL_SLOT``)."""
        if cutlass.const_expr(not self._late_first_peel()):
            return peel_slot
        return cutlass.max(cutlass.min(Int32(_FIRST_PEEL_SLOT), k_tile_cnt - 1), peel_slot)

    def _f2_wait_in_sched(self) -> bool:
        """``gemm_peel``: the list's writer (the schedule warp, or under
        ``coord_tiles`` the list publisher) waits for the F2 jobs before it
        publishes the second tile-list entry, whose ring carries the first peel
        entry (the previous tile's), so the TMA warp never stalls on the flag's
        round trip mid-tile. Off under ``_late_first_peel``, whose first peel entry is
        placed after the F2 jobs are due: the CTAs' tile-0 K loops end before them."""
        return (
            self.gemm_peel and self.tile_list and self.mining and self.emit_output and self.lottery
            and not self._late_first_peel() and not self.peel_ordered
        )  # fmt: skip

    @cute.jit
    def _wait_f2_jobs(self, mFlags: cute.Tensor, mXs: cute.Tensor, lane_idx: Int32):
        """Wait (whole warp) until every F2 job's CTAs have written their A_peel
        rows: each counts ``launch_flags[0]`` after its stores (release); the
        acquire read and the async-proxy fence order them before this warp's
        A_peel TMA reads."""
        expect = self._f2_jobs(mXs) * self.cluster_shape_mn[0]
        if lane_idx == 0:
            flag = mFlags.iterator + _PEEL_READY
            seen = cute.arch.load(flag, Int32, sem="relaxed", scope="gpu")
            while seen < expect:
                _nanosleep(_QUIET_POLL_NS)
                seen = cute.arch.load(flag, Int32, sem="relaxed", scope="gpu")
            cute.arch.fence_acq_rel_gpu()
        cute.arch.sync_warp()
        cute.arch.fence_proxy("async.global")

    @cute.jit
    def _poll_peel_groups(
        self, tile_info_pipeline, mXs: cute.Tensor, mFlags: cute.Tensor, lane_idx: Int32
    ):
        """``peel_ordered`` (the schedule warp, idle under ``coord_tiles``): lane 0
        waits until every F2 job's CTAs have counted ``_PEEL_READY`` (acquire,
        backing off), then arrives on the shared peel-ready barrier (release). A
        launch whose first list entry is empty (``active_experts``) has no peel to
        wait for."""
        has_tile0 = Boolean(True)
        if cutlass.const_expr(self.active_experts):
            entry0 = self._tile_info_regs()
            self._coord_tile_info(Int32(0), entry0, False, self._active_groups(None))
            has_tile0 = entry0[3] != 0
        if has_tile0 and lane_idx == 0:
            expect = self._f2_jobs(mXs) * self.cluster_shape_mn[0]
            self._wait_group_word(mFlags, Int32(_PEEL_READY), expect)
            cute.arch.mbarrier_arrive(tile_info_pipeline + TILE_LIST_CAP)

    @cute.jit
    def _wait_group_word(self, mFlags: cute.Tensor, word: Int32, expect: Int32):
        """This thread waits until launch-flag ``word`` reaches ``expect`` (acquire,
        backing off); at once for ``expect <= 0``."""
        flag = mFlags.iterator + word
        if expect > 0:
            seen = cute.arch.load(flag, Int32, sem="relaxed", scope="gpu")
            while seen < expect:
                _nanosleep(_QUIET_POLL_NS)
                seen = cute.arch.load(flag, Int32, sem="relaxed", scope="gpu")
            cute.arch.fence_acq_rel_gpu()

    @cute.jit
    def _wait_peel_ready(self, tile_info_pipeline):
        """``peel_ordered``: wait for the shared peel-ready barrier (every F2 job's
        A_peel rows written); the async-proxy fence orders them before this warp's
        TMA reads."""
        cute.arch.mbarrier_wait(tile_info_pipeline + TILE_LIST_CAP, 0)
        cute.arch.fence_proxy("async.global")

    @cute.jit
    def _mma_f2_job(
        self,
        ab_pipeline: pipeline.PipelineTmaUmma,
        ab_state: pipeline.PipelineState,
        f2_pipeline: pipeline.PipelineUmmaAsync,
        tiled_mma_f2: cute.TiledMma,
        tCtAccF2: cute.Tensor,
        tCrA_f2: list,
        tCrF2: list,
        k_tile_cnt: Int32,
    ) -> pipeline.PipelineState:
        """``gemm_peel``: the leader MMA warp's F2 job, N = R UMMAs over the job's
        ring entries (``_F2_PACK`` K tiles each, one per row block, in K order; the
        fragments are per row block) into the first R columns of accumulator stage 0, committed to
        the epilogue; returns once the epilogue has read them (the first tile
        reuses the stage)."""
        f2_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        f2_pack = self._f2_pack()
        if k_tile_cnt > 0:
            f2_pipeline.producer_acquire(f2_state)
        for entry in cutlass.range(0, (k_tile_cnt + f2_pack - 1) // f2_pack, 1, unroll=1):
            ab_pipeline.consumer_wait(ab_state)
            for j in cutlass.range_constexpr(f2_pack):
                k_tile = entry * f2_pack + j
                if k_tile < k_tile_cnt:
                    for kblock_idx in cutlass.range_constexpr(cute.size(tCrA_f2[j], mode=[2])):
                        if cutlass.const_expr(kblock_idx == 0):
                            tiled_mma_f2.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                        cute.gemm(
                            tiled_mma_f2,
                            tCtAccF2,
                            tCrA_f2[j][(None, None, kblock_idx, ab_state.index)],
                            tCrF2[j][(None, None, kblock_idx, ab_state.index)],
                            tCtAccF2,
                        )
                        tiled_mma_f2.set(tcgen05.Field.ACCUMULATE, True)
            ab_pipeline.consumer_release(ab_state)
            ab_state.advance()
        if k_tile_cnt > 0:
            f2_pipeline.producer_commit(f2_state)
            f2_state.advance()
            f2_pipeline.producer_tail(f2_state)
        return ab_state

    @cute.jit
    def _f2_job_epilogue(  # noqa: C901 (trace-time branches per peel variant)
        self,
        f2_pipeline: pipeline.PipelineUmmaAsync,
        tTR_tAcc_base: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        tiled_copy_t2r: cute.TiledCopy,
        row: Int32,
        lane_has_row: Boolean,
        mPeelA: cute.Tensor,
        mXs: cute.Tensor,
        mFlags: cute.Tensor,
        epi_tidx: Int32,
        mPeelOrd: cute.Tensor | None,
    ):
        """``gemm_peel``: the epilogue's F2 job. Source row ``row`` (this thread's
        accumulator row; ``peel_ordered``: source row ``ordered[row]``) gets A_peel
        ``[0 | bf16(A' F2^T)]`` when it is one of the first ``m`` rows; after every
        epilogue thread's stores one thread counts the ready flag (release)."""
        f2_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, 0)]
        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
        # Preload row destination and group bounds while waiting on the F2 UMMA.
        live_rows = self._f2_rows(mXs)
        if cutlass.const_expr(self.peel_ordered):
            live_rows = cutlass.min(live_rows, mPeelOrd.shape[0])
        dst = row
        if cutlass.const_expr(self.peel_ordered):  # noqa: SIM102 (DSL dynamic Boolean)
            if lane_has_row:  # noqa: SIM102 (DSL dynamic Boolean)
                if row < live_rows:
                    dst = mPeelOrd[row]
        f2_pipeline.consumer_wait(f2_state)
        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0)], tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        with cute.arch.elect_one():
            f2_pipeline.consumer_release(f2_state)
        r = R2 // 2
        if lane_has_row:  # noqa: SIM102 (DSL dynamic Boolean)
            if row < live_rows:
                # The row [0 | peel] as 16-byte chunks. The zero head is viewed as
                # bytes so the rolled loop's chunk address stays one IMAD.WIDE.
                gRow = mPeelA[dst, None]
                gZero = cute.zipped_divide(cute.recast_tensor(gRow, cutlass.Uint8), (16,))
                rZero = cute.make_rmem_tensor((16,), cutlass.Uint8)
                rZero.fill(0)
                for chunk in cutlass.range(0, r // 8, 1, unroll=1):
                    cute.autovec_copy(rZero, gZero[None, chunk])
                rPeel = cute.make_rmem_tensor((r,), cutlass.BFloat16)
                rAccHead = cute.local_tile(cute.coalesce(tTR_rAcc), (r,), (0,))
                rPeel.store(rAccHead.load().to(cutlass.BFloat16))
                gPeel = cute.zipped_divide(cute.local_tile(gRow, (r,), (1,)), (8,))
                rPeelChunks = cute.zipped_divide(rPeel, (8,))
                for chunk in cutlass.range_constexpr(r // 8):
                    cute.autovec_copy(rPeelChunks[None, chunk], gPeel[None, chunk])
        cute.arch.fence_acq_rel_gpu()
        self.epilog_sync_barrier.arrive_and_wait()
        if cutlass.const_expr(self.peel_ordered):
            if epi_tidx == 0:
                cute.arch.red(
                    (mFlags.iterator + _PEEL_READY).llvm_ptr,
                    Int32(1),
                    op="add",
                    dtype=Int32,
                    sem="release",
                    scope="gpu",
                )
        elif epi_tidx == 0:
            cute.arch.atomic_add(
                mFlags.iterator + _PEEL_READY, Int32(1), sem="release", scope="gpu"
            )

    @cute.jit
    def _route_ordered(  # noqa: C901 (the down launch's every routed table)
        self, e: Int32, lane_idx: Int32, rt: tuple, mARows: cute.Tensor, mStoreRows: cute.Tensor,
        mFlags: cute.Tensor, num_groups: Int32, s_map: cute.Tensor,
        mDownFlags: cute.Tensor | None = None, mROverflow: cute.Tensor | None = None,
    ):  # fmt: skip
        """``gemm_route``, after the CTA's tiles: once every expert has counted,
        expert ``e``'s ``ordered`` slice and the routed rows' prefix (the down
        rows' tables). ``mROverflow`` (the 512-row variant): the routes an
        overflowing expert dropped are added to its word."""
        (mIds, mIdMap, _, mDKey, _, d_real_rows, mPadValid, mDSeg, mDARows, mDPos, mOrdered,
         mRIndptr) = rt  # fmt: skip
        top_k = cutlass.const_expr(ROUTE_TOP_K)
        block = self.mma_tiler[0]
        base = e * block
        t_rows = mIds.shape[0]
        map_len = mIdMap.shape[0]
        r_e = mStoreRows[e]
        rr_e = (r_e + self.ltile_rows - 1) // self.ltile_rows * self.ltile_rows
        p_e = block - rr_e
        # The down launch's tables: its real rows at the gate/up launch rows.
        for j in cutlass.range(lane_idx, block, 32, unroll=1):
            mDARows[base + j] = cutlass.select_(
                j < rr_e, base + cutlass.min(j, r_e - 1), d_real_rows + j - rr_e
            )
        self._route_segments(mDSeg, mDKey, e, base, rr_e, p_e, num_groups, lane_idx)
        if lane_idx == 0:
            pad_valid = p_e
            if cutlass.const_expr(self.active_experts):
                # An unmined group credits no pad rows.
                pad_valid = cutlass.select_(r_e > 0, p_e, Int32(0))
            mPadValid[e] = pad_valid
        ids = cute.make_rmem_tensor((top_k,), Int32)
        for j0 in cutlass.range(lane_idx, r_e, 32, unroll=1):
            t = mARows[base + j0]
            for j in cutlass.range_constexpr(top_k):
                ids[j] = mIds[t, j]
            hit = self._route_hit(e, ids, s_map, map_len, num_groups, Boolean(True))
            mDPos[t * top_k + hit] = base + j0
        if cutlass.const_expr(self.route_rows > _ROUTE_ONE_BLOCK_ROWS):  # noqa: SIM102 (trace-time guard)
            # A full block may have overflowed: its routes past the block's rows
            # (in token order, as the router kept them) read as dropped.
            if r_e >= block:
                lt = cute.arch.lanemask_lt()
                seen = Int32(0)
                for c in cutlass.range(0, (t_rows + 31) // 32, 1, unroll=1):
                    t = c * 32 + lane_idx
                    tt = cutlass.min(t, t_rows - 1)
                    for j in cutlass.range_constexpr(top_k):
                        ids[j] = mIds[tt, j]
                    hit = self._route_hit(e, ids, s_map, map_len, num_groups, t < t_rows)
                    m = Uint32(cute.arch.vote_ballot_sync(hit >= 0))
                    if (hit >= 0) & (seen + Int32(cute.arch.popc(m & lt)) >= block):
                        mDPos[t * top_k + hit] = Int32(0x3FFFFFFF)
                    seen = seen + Int32(cute.arch.popc(m))
                if (lane_idx == 0) & (seen > block):
                    cute.arch.atomic_add(
                        mROverflow.iterator, seen - block, sem="relaxed", scope="gpu"
                    )
        if e == 0:
            for t in cutlass.range(lane_idx, t_rows, 32, unroll=1):
                for j in cutlass.range_constexpr(top_k):
                    ids[j] = mIds[t, j]
                xs = self._route_row(ids, s_map, map_len, num_groups)
                for j in cutlass.range_constexpr(top_k):
                    if xs[j] == num_groups:
                        mDPos[t * top_k + j] = Int32(0x3FFFFFFF)
        if lane_idx == 0:
            flag_rc = mFlags.iterator + _ROUTE_COUNTED
            seen = cute.arch.load(flag_rc, Int32, sem="relaxed", scope="gpu")
            while seen < num_groups:
                _nanosleep(_QUIET_POLL_NS)
                seen = cute.arch.load(flag_rc, Int32, sem="relaxed", scope="gpu")
            cute.arch.fence_acq_rel_gpu()
        cute.arch.sync_warp()
        lo = Int32(0)
        routed = Int32(0)
        for u0 in cutlass.range(0, num_groups, 32, unroll=1):
            u = u0 + lane_idx
            r_u = Int32(0)
            if u < num_groups:
                r_u = mStoreRows[u]
            lo = lo + cute.arch.warp_redux_sync(cutlass.select_(u < e, r_u, Int32(0)), "add")
            routed = routed + cute.arch.warp_redux_sync(r_u, "add")
        for j in cutlass.range(lane_idx, r_e, 32, unroll=1):
            mOrdered[lo + j] = base + j
        if lane_idx == 0:
            mRIndptr[e] = lo
            if e == num_groups - 1:
                mRIndptr[num_groups] = routed
        if e == 0:
            for s in cutlass.range(routed + lane_idx, t_rows * top_k, 32, unroll=1):
                mOrdered[s] = Int32(0)
        if cutlass.const_expr(self.signal_down):
            cute.arch.fence_acq_rel_gpu()
            cute.arch.sync_warp()
            if lane_idx == 0:
                _red_release_add1(
                    Int64((mDownFlags.iterator + tables_ready_word(num_groups)).toint())
                )

    @cute.jit
    def _route_expert(  # noqa: C901 (one expert's every routed table)
        self,
        e: Int32,
        lane_idx: Int32,
        rt: tuple,
        mARows: cute.Tensor,
        mSeg: cute.Tensor,
        mStoreRows: cute.Tensor,
        mFlags: cute.Tensor,
        num_groups: Int32,
        s_map: cute.Tensor,
    ):
        """``gemm_route``: one warp routes local expert ``e`` (whose block is
        launch rows ``[256 e, 256 e + 256)``) and writes its slice of the routed
        tables (``mine``'s ``route_*`` operands), then counts
        ``flags[_ROUTE_COUNTED]`` (release). Tokens are scanned 32 at a time in order, so ranks are
        the stable sort's; a row repeating a local expert or naming one out of
        range routes to experts ``0..top_k-1`` (``_canonical_experts``). Once
        every expert has counted, the warp writes its ``ordered`` slice and
        prefix (the down rows' tables; the GEMM reads neither)."""
        (mIds, mIdMap, mPadKey, mDKey, real_rows, d_real_rows, mPadValid, mDSeg, mDARows,
         mDPos, mOrdered, mRIndptr) = rt  # fmt: skip
        top_k = cutlass.const_expr(ROUTE_TOP_K)
        block = self.mma_tiler[0]
        t_rows = mIds.shape[0]
        map_len = mIdMap.shape[0]
        base = e * block
        lt = cute.arch.lanemask_lt()
        # One memory round trip: the id map (into this warp's shared slice) and
        # every token's ids, all issued before the scan.
        # The scan is one rolled chunk body over the tokens present: it runs once
        # per launch, so every instruction of an unrolled copy is a cold
        # instruction-cache miss. Each chunk's ids load one chunk ahead.
        if cutlass.const_expr(not self.alias_route_smem):
            nmap = cutlass.const_expr((_ROUTE_MAP_BYTES + 31) // 32)
            mvals = cute.make_rmem_tensor((nmap,), Int32)
            for i in cutlass.range_constexpr(nmap):
                mvals[i] = mIdMap[cutlass.min(i * 32 + lane_idx, map_len - 1)]
        chunks = cutlass.min((t_rows + 31) // 32, Int32(self.route_rows // 32))
        nxt = cute.make_rmem_tensor((top_k,), Int32)
        tt0 = cutlass.min(lane_idx, t_rows - 1)
        for j in cutlass.range_constexpr(top_k):
            nxt[j] = mIds[tt0, j]
        if cutlass.const_expr(not self.alias_route_smem):
            for i in cutlass.range_constexpr(nmap):
                if i * 32 + lane_idx < map_len:
                    s_map[i * 32 + lane_idx] = mvals[i].to(cutlass.Int8)
            cute.arch.sync_warp()
        cur = Int32(0)
        last = Int32(0)
        for c in cutlass.range(0, chunks, 1, unroll=1):
            t = c * 32 + lane_idx
            ids = cute.make_rmem_tensor((top_k,), Int32)
            for j in cutlass.range_constexpr(top_k):
                ids[j] = nxt[j]
            tt = cutlass.min(t + 32, t_rows - 1)
            for j in cutlass.range_constexpr(top_k):
                nxt[j] = mIds[tt, j]
            hit = self._route_hit(e, ids, s_map, map_len, num_groups, t < t_rows)
            m = Uint32(cute.arch.vote_ballot_sync(hit >= 0))
            if cutlass.const_expr(self.route_rows > _ROUTE_ONE_BLOCK_ROWS):
                # An overflowing group keeps its block's first rows.
                pos = cur + Int32(cute.arch.popc(m & lt))
                if (hit >= 0) & (pos < block):
                    mARows[base + pos] = t
            else:
                if hit >= 0:
                    mARows[base + cur + Int32(cute.arch.popc(m & lt))] = t
            if m != Uint32(0):
                last = cute.arch.shuffle_sync(t, Int32(31) - Int32(cute.arch.clz(m)))
            cur = cur + Int32(cute.arch.popc(m))
        r_e = cur
        if cutlass.const_expr(self.route_rows > _ROUTE_ONE_BLOCK_ROWS):
            # Clamped to the block (it then holds no filler, so ``last`` is unused).
            r_e = cutlass.min(cur, Int32(block))
        rr_e = (r_e + self.ltile_rows - 1) // self.ltile_rows * self.ltile_rows
        p_e = block - rr_e
        for j in cutlass.range(r_e + lane_idx, rr_e, 32, unroll=1):
            mARows[base + j] = last
        for j in cutlass.range(rr_e + lane_idx, block, 32, unroll=1):
            mARows[base + j] = real_rows + j - rr_e
        self._route_segments(mSeg, mPadKey, e, base, rr_e, p_e, num_groups, lane_idx)
        if lane_idx == 0:
            mStoreRows[e] = r_e
        cute.arch.fence_acq_rel_gpu()
        cute.arch.sync_warp()
        if lane_idx == 0:
            cute.arch.atomic_add(
                mFlags.iterator + _ROUTE_COUNTED, Int32(1), sem="release", scope="gpu"
            )
        cute.arch.sync_warp()

    @cute.jit
    def _route_hit(self, e, ids, s_map, map_len, num_groups, live):
        """The router column of a token's ids (``ids``, an rmem row) that routes
        to local expert ``e``, or -1: ``_canonical_experts``' mapping (a row
        repeating a local expert or naming one out of range routes to experts
        ``0..top_k-1``)."""
        top_k = cutlass.const_expr(ROUTE_TOP_K)
        xs = self._route_row(ids, s_map, map_len, num_groups)
        hit = Int32(-1)
        for j in cutlass.range_constexpr(top_k):
            hit = cutlass.select_(live & (xs[j] == e), Int32(j), hit)
        return hit

    @cute.jit
    def _route_row(self, ids, s_map, map_len, num_groups):
        """A token's canonical local experts (``num_groups``: dropped)."""
        top_k = cutlass.const_expr(ROUTE_TOP_K)
        xs = cute.make_rmem_tensor((top_k,), Int32)
        bits = Uint32(0)
        dup = Boolean(False)
        ok = Boolean(True)
        for j in cutlass.range_constexpr(top_k):
            g = ids[j]
            g = cutlass.select_(g < 0, g + map_len, g)
            x = s_map[cutlass.min(cutlass.max(g, Int32(0)), map_len - 1)].to(Int32)
            xs[j] = x
            ok = ok & (x >= 0) & (x <= num_groups)
            bit = cutlass.select_(
                (x >= 0) & (x < num_groups), Uint32(1) << Uint32(x & 31), Uint32(0)
            )
            dup = dup | ((bits & bit) != Uint32(0))
            bits = bits | bit
        ok = ok & ~dup
        for j in cutlass.range_constexpr(top_k):
            xs[j] = cutlass.select_(ok, xs[j], Int32(j))
        return xs

    @cute.jit
    def _route_segments(self, mSeg, mKey, e, base, rr_e, p_e, num_groups, lane_idx):
        """Expert ``e``'s segment records (real, then pad keyed by ``mKey``) and
        the header words ``e`` and ``e + 1``."""
        if lane_idx < SEGMENT_WORDS:
            w = lane_idx
            real_word = cutlass.select_(
                w == _SEG_ROW0, base, cutlass.select_(w == _SEG_ROWS, rr_e, Int32(0))
            )
            real_word = cutlass.select_(w == _SEG_EXPERT, e, real_word)
            pad_head = cutlass.select_(
                w == _SEG_ROW0,
                base + rr_e,
                cutlass.select_((w == _SEG_ROWS) | (w == _SEG_VALID), p_e, e),
            )
            key_w = cutlass.max(w - _SEG_KEY, Int32(0))
            pad_word = cutlass.select_(w < _SEG_KEY, pad_head, mKey[key_w].to(Int32))
            rec = num_groups + 1 + e * 2 * SEGMENT_WORDS + w
            mSeg[rec] = Uint32(real_word)
            mSeg[rec + SEGMENT_WORDS] = Uint32(pad_word)
        if lane_idx == 0:
            for g2 in cutlass.range_constexpr(2):
                mSeg[e + g2] = Uint32(2 * (e + g2))

    @cute.jit
    def _peel_ring_slot(self, k_tile_cnt: Int32) -> Int32:
        """K tile after which the PREVIOUS tile's peel entry sits in the A/B ring.

        One ring depth in, once that tile's fold has released its accumulator
        stage. The entry always follows the last K tile of a B stage, so
        producer and MMA agree on the B stage its B_peel takes.
        """
        slot = cutlass.min(Int32(self.num_ab_stage), k_tile_cnt - 1)
        if cutlass.const_expr(self.b_stage_k_tiles > 1):
            b_k = self.b_stage_k_tiles
            slot = cutlass.min(slot - slot % b_k + (b_k - 1), k_tile_cnt - 1)
        return slot

    @cute.jit
    def _load_peel_entry(
        self,
        ab_pipeline: pipeline.PipelineTmaUmma,
        ab_producer_state: pipeline.PipelineState,
        peek_ab_empty_status: Boolean,
        b_pipeline: pipeline.PipelineTmaUmma | None,
        b_producer_state: pipeline.PipelineState | None,
        tma_atom_pa: cute.CopyAtom,
        mPa_mkl: cute.Tensor,
        tma_atom_pb: cute.CopyAtom,
        mPb_nkl: cute.Tensor,
        sPa: cute.Tensor,
        sPb: cute.Tensor,
        thr_mma_peel: cute.ThrMma,
        row_a: Int32,
        row_b: Int32,
        pb_policy: Int64,
        row_end: Int32 | None = None,
        pa_index: tuple | None = None,
    ):
        """TMA-load one tile's BF16 peel operands into the acquired ring entry.

        A_peel takes the entry's A stage, B_peel the first K tile of a B stage
        (acquired here when B stages have their own ring); both complete on
        the entry's transaction barrier. B_peel is loaded under ``pb_policy``
        (per-layer constant, L2-resident across launches; A_peel is per token
        and not hinted). The caller advances the states. With ``pa_index``
        (indexed A) every A_peel row of
        this CTA's half of the tile is gathered by index (past ``row_end``
        zero-filled).
        """
        gPa = cute.local_tile(
            cute.domain_offset((row_a, 0, 0), mPa_mkl),
            (self.mma_tiler[0], R2),
            (0, None, None),
        )
        gPb = cute.local_tile(
            cute.domain_offset((row_b, 0, 0), mPb_nkl),
            (self.mma_tiler[1], R2),
            (0, None, None),
        )
        tPsPa, tPgPa = cpasync.tma_partition(
            tma_atom_pa,
            0,
            cute.make_layout(1),
            cute.group_modes(sPa, 0, 3),
            cute.group_modes(thr_mma_peel.partition_A(gPa), 0, 3),
        )
        tPsPb, tPgPb = cpasync.tma_partition(
            tma_atom_pb,
            0,
            cute.make_layout(1),
            cute.group_modes(sPb, 0, 3),
            cute.group_modes(thr_mma_peel.partition_B(gPb), 0, 3),
        )
        tma_bar = ab_pipeline.producer_get_barrier(ab_producer_state)
        peel_tx = Int32(self.num_tma_peel_bytes)
        active_peel_ops = None
        if cutlass.const_expr(pa_index is not None):
            active_rows = cutlass.min(
                cutlass.max(row_end - row_a, Int32(0)), Int32(self.mma_tiler[0])
            )
            active_peel_ops = (active_rows + (GATHER_ROWS - 1)) // GATHER_ROWS
            peel_tx = active_peel_ops * Int32(GATHER_ROWS * GATHER_ROW_BYTES) + Int32(
                self.num_tma_peel_b_bytes
            )
        ab_pipeline.producer_acquire(ab_producer_state, peek_ab_empty_status, expected_tx=peel_tx)
        pb_stage_idx = ab_producer_state.index
        if cutlass.const_expr(b_pipeline is not None):
            b_pipeline.producer_acquire(b_producer_state)
            pb_stage_idx = b_producer_state.index * self.b_stage_k_tiles
        if cutlass.const_expr(pa_index is not None):
            self._gather_peel_rows(
                pa_index, row_a, row_end, active_peel_ops, ab_producer_state.index, tma_bar
            )
        else:
            cute.copy(
                tma_atom_pa,
                tPgPa[(None, 0, 0)],
                tPsPa[(None, ab_producer_state.index)],
                tma_bar_ptr=tma_bar,
            )
        cute.copy(
            tma_atom_pb,
            tPgPb[(None, 0, 0)],
            tPsPb[(None, pb_stage_idx)],
            tma_bar_ptr=tma_bar,
            cache_policy=pb_policy,
        )

    @cute.jit
    def _gather_peel_rows(
        self,
        pa_index: tuple,
        row_a: Int32,
        row_end: Int32,
        active_ops: Int32,
        stage: Int32,
        tma_bar: cute.Pointer,
    ):
        """Indexed A's peel entry: lane ``l`` gathers A_peel rows ``4l .. 4l + 3``
        of this CTA's half of the tile into A stage ``stage`` up to ``row_end``
        (trailing rows in the last 4-row op zero-filled; ops wholly at or past
        ``row_end`` are skipped, as those rows are never stored)."""
        pa_atom, mRows, lane, sa_ptr, cta_v = pa_index
        cta_m = self.cta_tile_shape_mnk[0]
        ops_per_cta = cta_m // GATHER_ROWS
        cta_ops = cutlass.min(
            cutlass.max(active_ops - cta_v * ops_per_cta, Int32(0)),
            Int32(ops_per_cta),
        )
        if lane < cta_ops:
            first = row_a + cta_v * cta_m + lane * GATHER_ROWS
            rows = []
            for i in cutlass.range_constexpr(GATHER_ROWS):
                src = Int32(-1)
                if first + i < row_end:
                    src = mRows[first + i]
                rows.append(src)
            dst = sa_ptr + (
                stage * (cta_m * GATHER_ROW_BYTES) + lane * (GATHER_ROWS * GATHER_ROW_BYTES)
            )
            gather4_rows(pa_atom, dst, tma_bar, Int32(0), tuple(rows), self.use_2cta_instrs)

    @cute.jit
    def _peel_entry_umma(
        self,
        tiled_mma_peel: cute.TiledMma,
        tCtPeel: cute.Tensor,
        tCrPa: cute.Tensor,
        tCrPb: cute.Tensor,
        ab_pipeline: pipeline.PipelineTmaUmma,
        b_pipeline: pipeline.PipelineTmaUmma | None,
        ab_consumer_state: pipeline.PipelineState,
        b_consumer_state: pipeline.PipelineState | None,
        peek_ab_full_status: Boolean,
    ) -> cute.TiledMma:
        """Run the peel UMMA over a ring entry's operands and release the entry.

        A_peel sits in the entry's A stage, B_peel in the first K tile of its
        B stage; the entry and (own ring) the B stage are released after the
        last k-block. ACCUMULATE is set after the first k-block; the caller
        rebinds the returned MMA and advances the states.
        """
        ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)
        pb_stage_idx = ab_consumer_state.index
        if cutlass.const_expr(b_pipeline is not None):
            pb_stage_idx = b_consumer_state.index * self.b_stage_k_tiles
        num_peel_kblocks = cute.size(tCrPa, mode=[2])
        first_kblock = 0
        if cutlass.const_expr(self.peel_half):
            first_kblock = num_peel_kblocks // 2
        for kblock_idx in cutlass.range(first_kblock, num_peel_kblocks, unroll_full=True):
            cute.gemm(
                tiled_mma_peel,
                tCtPeel,
                tCrPa[(None, None, kblock_idx, ab_consumer_state.index)],
                tCrPb[(None, None, kblock_idx, pb_stage_idx)],
                tCtPeel,
            )
            tiled_mma_peel.set(tcgen05.Field.ACCUMULATE, True)
        ab_pipeline.consumer_release(ab_consumer_state)
        if cutlass.const_expr(b_pipeline is not None):
            b_pipeline.consumer_release(b_consumer_state)
        return tiled_mma_peel

    @cute.jit
    def _acquire_peel_stage(
        self,
        tCtAcc_base: cute.Tensor,
        peel_acc_pipeline: pipeline.PipelineUmmaAsync,
        peel_acc_commit_state: pipeline.PipelineState,
    ) -> cute.Tensor:
        """``peel_stage``: the peel stage, once the epilogue has read the previous
        tile's peel out of it. That read ends with the epilogue's release of the
        previous tile's peeled stage, which the commit state's producer wait
        ``num_acc_stage - 1`` tiles ahead observes."""
        prev_release = peel_acc_commit_state.clone()
        for _ in cutlass.range_constexpr(self.num_acc_stage - 1):
            prev_release.advance()
        peel_acc_pipeline.producer_acquire(prev_release)
        return self._tmem_stage(tCtAcc_base, Int32(self.num_acc_stage))

    @cute.jit
    def _peel_in_place(
        self,
        tiled_mma_peel: cute.TiledMma,
        tCtAcc_base: cute.Tensor,
        tCrPa: cute.Tensor,
        tCrPb: cute.Tensor,
        acc_pipeline: pipeline.PipelineUmmaAsync,
        ab_pipeline: pipeline.PipelineTmaUmma,
        b_pipeline: pipeline.PipelineTmaUmma | None,
        peel_acc_pipeline: pipeline.PipelineUmmaAsync,
        fold_done_state: pipeline.PipelineState,
        ab_consumer_state: pipeline.PipelineState,
        b_consumer_state: pipeline.PipelineState | None,
        peek_ab_full_status: Boolean,
        peel_acc_commit_state: pipeline.PipelineState,
    ) -> cute.TiledMma:
        """Accumulate the BF16 peel into a finished accumulator stage, or into the
        ``peel_stage`` (MMA leader).

        Waits for the fold warps' release of the stage (their pre-peel TMEM
        read) and for the ring entry carrying the peel operands, chains the
        peel UMMA into the same TMEM columns, releases the ring entry and
        commits the peeled stage to the epilogue warps. ``tiled_mma_peel``
        must already have ACCUMULATE set (it is never restarted in place) and
        is returned for the caller to rebind; the caller advances the states.
        """
        tCtPeel = self._tmem_stage(tCtAcc_base, fold_done_state.index)
        if cutlass.const_expr(self.peel_stage):
            tCtPeel = self._acquire_peel_stage(
                tCtAcc_base, peel_acc_pipeline, peel_acc_commit_state
            )
            tiled_mma_peel.set(tcgen05.Field.ACCUMULATE, False)
        acc_pipeline.producer_acquire(fold_done_state)
        tiled_mma_peel = self._peel_entry_umma(
            tiled_mma_peel,
            tCtPeel,
            tCrPa,
            tCrPb,
            ab_pipeline,
            b_pipeline,
            ab_consumer_state,
            b_consumer_state,
            peek_ab_full_status,
        )
        peel_acc_pipeline.producer_commit(peel_acc_commit_state)
        return tiled_mma_peel

    def _rolled_gather_shares(self) -> bool:
        """Whether the helper gather shares (the scale warp's and the extra
        warps') run one copy of the helper with a runtime share: indexed A
        with extra gather warps, every helper share issuing the same op count."""
        return (
            self.gather_warps > 2
            and len({self._share_ops(sh)[1] for sh in range(1, self.gather_warps)}) == 1
        )

    def _share_ops(self, share) -> tuple:
        """Gather share ``share``'s first gather4 op of a CTA stage and its op
        count (op ``o`` = tile rows ``4o .. 4o + 3``): every warp past the TMA
        warp takes ``ceil(ops / gather_warps)``, the TMA warp the rest. A
        runtime ``share`` (> 0, the rolled helper shares) gives a runtime first op."""
        ops = self.cta_tile_shape_mnk[0] // GATHER_ROWS
        helper = -(-ops // self.gather_warps)
        first_helper = ops - (self.gather_warps - 1) * helper
        if not isinstance(share, int):
            return first_helper + (share - 1) * helper, helper
        if share == 0:
            return 0, first_helper
        return first_helper + (share - 1) * helper, helper

    @cute.jit
    def _gather_share_rows(
        self,
        mARows: cute.Tensor,
        m_off: Int32,
        m_cnt: Int32,
        mma_tile_m: Int32,
        cta_v: Int32,
        share,
        lane_idx: Int32,
    ):
        """Indexed A: whether lane ``lane_idx`` of gather share ``share``
        issues, and the source rows of its four tile rows (``-1`` past the
        group: the TMA unit zero-fills them, as never-stored rows may be).
        Lane ``l`` loads the share's op ``l`` (:meth:`_share_ops`)."""
        first_op, n_ops = self._share_ops(share)
        issues = lane_idx < n_ops
        first = (
            mma_tile_m * self.mma_tiler[0]
            + cta_v * self.cta_tile_shape_mnk[0]
            + (first_op + lane_idx) * GATHER_ROWS
        )
        rows = []
        for i in cutlass.range_constexpr(GATHER_ROWS):
            src = Int32(-1)
            if issues:  # noqa: SIM102 (DSL dynamic Boolean)
                if first + i < m_cnt:
                    src = mARows[m_off + first + i]
            rows.append(src)
        return issues, tuple(rows)

    @cute.jit
    def _gather_share(
        self,
        atom: cute.CopyAtom,
        sA_base: cute.Pointer,
        a_stage: Int32,
        tma_bar: cute.Pointer,
        k_tile: Int32,
        share,
        lane_idx: Int32,
        issues: Boolean,
        rows: tuple,
    ):
        """Issue this lane's gather4 of share ``share`` into A stage ``a_stage``
        (rows in stage order, so the SW128 stage matches a whole-tile load)."""
        if issues:
            cta_m = self.cta_tile_shape_mnk[0]
            row = (self._share_ops(share)[0] + lane_idx) * GATHER_ROWS
            dst = sA_base + (a_stage * (cta_m * GATHER_ROW_BYTES) + row * GATHER_ROW_BYTES)
            gather4_rows(atom, dst, tma_bar, k_tile * self.mma_tiler[2], rows, self.use_2cta_instrs)

    @cute.jit
    def _gather_helper(  # noqa: C901 (the ring walk mirrors the TMA warp's, peel entries included)
        self,
        share,
        tile_info_pipeline,
        sInfo: cute.Tensor,
        ab_pipeline: pipeline.PipelineTmaUmma,
        m_indptr: cute.Tensor,
        cum_m: Int32,
        k_tile_cnt: Int32,
        mARows: cute.Tensor,
        atom: cute.CopyAtom,
        sA_base: cute.Pointer,
        cta_v: Int32,
        lane_idx: Int32,
        mStoreRows: cute.Tensor | None = None,
        f2_entries: Int32 | None = None,
        f2_ordered: tuple | None = None,
    ):
        """Indexed A share ``share`` (> 0) from the scale warp or an extra warp.

        Walks the tile info and the A/B ring entry by entry as the
        TMA warp does -- one entry per K tile, plus the previous tile's peel
        entry after K tile ``_peel_ring_slot`` from the second tile on (under
        ``lottery=False`` the tile's own, after its last K tile), which it
        skips -- and fills its rows of each K tile's stage once the stage
        is empty. The bytes complete on the stage's full barrier (the pair
        leader's), whose transaction the TMA warp's acquire sets for the
        whole tile; a completion may land before that arrive, as the 2-CTA
        peer's loads already do."""
        has_peel = cutlass.const_expr(self.mining and self.emit_output)
        mma_sm = 2 if self.use_2cta_instrs else 1
        if cutlass.const_expr(self.tile_list):
            # Without the hint ptxas keeps the count in a vector register in
            # this warp-selected region, and the K loops' control and ring
            # state with it.
            k_tile_cnt = cute.arch.make_warp_uniform(k_tile_cnt)
        ab_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_ab_stage
        )
        if cutlass.const_expr(self._f2_helper_gather()):
            bidx_f, mPeelOrd_f, mXs_f = f2_ordered
            f2_job = self._f2_job(bidx_f, mXs_f)
            if f2_job >= 0:
                n_helpers = self.gather_warps - 1
                f2_ops = _F2_ROWS // GATHER_ROWS
                per = (f2_ops + n_helpers - 1) // n_helpers
                op = (share - 1) * per + lane_idx
                g_issues = (lane_idx < per) & (op < f2_ops)
                first = f2_job * 2 * _F2_ROWS + cta_v * _F2_ROWS + op * GATHER_ROWS
                live = cutlass.min(self._f2_rows(mXs_f), mPeelOrd_f.shape[0])
                rows = []
                for i in cutlass.range_constexpr(GATHER_ROWS):
                    src = Int32(-1)
                    if g_issues:  # noqa: SIM102 (DSL dynamic Boolean)
                        if first + i < live:
                            src = mPeelOrd_f[first + i]
                    rows.append(src)
                g_rows = tuple(rows)
                cta_m = self.cta_tile_shape_mnk[0]
                f2_pack = self._f2_pack()
                for entry in cutlass.range(0, f2_entries, 1, unroll=1):
                    ab_pipeline.sync_object_empty.wait(ab_state.index, ab_state.phase)
                    stage = ab_state.index
                    tma_bar = ab_pipeline.producer_get_barrier(ab_state)
                    k0 = entry * f2_pack
                    if g_issues:
                        for j in cutlass.range_constexpr(f2_pack):
                            k_tile = k0 + j
                            if k_tile < k_tile_cnt:
                                dst = sA_base + (
                                    stage * (cta_m * GATHER_ROW_BYTES)
                                    + (j * _F2_ROWS + op * GATHER_ROWS) * GATHER_ROW_BYTES
                                )
                                gather4_rows(
                                    atom,
                                    dst,
                                    tma_bar,
                                    k_tile * self.mma_tiler[2],
                                    g_rows,
                                    self.use_2cta_instrs,
                                )
                    ab_state.advance()
            self.f2_sync_barrier.arrive_and_wait()
        elif cutlass.const_expr(self.gemm_peel):
            # The TMA warp alone fills the F2 job's entries, ahead of every tile's.
            # Skip them once it has acquired the last one: the ring is then within
            # one cycle of this warp's first own entry, so its parity waits are
            # unambiguous (per-entry waits could trail, and no wait run ahead, by
            # whole cycles).
            self.f2_sync_barrier.arrive_and_wait()
            for _ in cutlass.range(0, f2_entries, 1, unroll=1):
                ab_state.advance()
        info_state = self._tile_info_state()
        own_peel = cutlass.const_expr(has_peel and not self.lottery)
        peel_slot = Int32(-1)
        if cutlass.const_expr(has_peel):
            peel_slot = self._first_peel_slot(k_tile_cnt, self._peel_ring_slot(k_tile_cnt))
            if cutlass.const_expr(own_peel):
                peel_slot = k_tile_cnt - 1
        pending_peel = Boolean(own_peel)

        tile_info = self._tile_info_regs()
        info_state = self._next_tile_info(tile_info_pipeline, sInfo, info_state, tile_info)
        is_valid_tile = tile_info[3] != 0

        while is_valid_tile:
            m_off, m_cnt = self._tile_rows(tile_info, m_indptr, cum_m)
            issues, rows = self._gather_share_rows(
                mARows, m_off, m_cnt, tile_info[0] // mma_sm, cta_v, share, lane_idx
            )
            ab_state = self._gather_tile_k_tiles(
                ab_pipeline, ab_state, atom, sA_base, k_tile_cnt, peel_slot, pending_peel,
                share, lane_idx, issues, rows,
            )  # fmt: skip
            if cutlass.const_expr(self._late_first_peel()):  # noqa: SIM102 (trace-time guard)
                if pending_peel:
                    peel_slot = self._peel_ring_slot(k_tile_cnt)
            if cutlass.const_expr(has_peel and self.store_rows):
                pending_peel = tile_info[3] == 1
            else:
                pending_peel = Boolean(True)

            info_state = self._next_tile_info(tile_info_pipeline, sInfo, info_state, tile_info)
            is_valid_tile = tile_info[3] != 0

    @cute.jit
    def _gather_tile_k_tiles(  # noqa: C901 (two loop shapes over one K-tile body)
        self, ab_pipeline, ab_state, atom, sA_base, k_tile_cnt, peel_slot, pending_peel,
        share, lane_idx, issues, rows,
    ):  # fmt: skip
        """A helper gather share's K tiles of one tile, skipping the pending
        peel entry after K tile ``peel_slot``; returns the advanced ring state."""
        has_peel = cutlass.const_expr(self.mining and self.emit_output)
        if cutlass.const_expr(self.tile_list):
            # The skipped peel entry splits the K loop in two (through K tile
            # ``peel_slot``, then the rest), so the skip is one advance per
            # tile instead of a predicated one in every K tile.
            split = k_tile_cnt
            if cutlass.const_expr(has_peel):  # noqa: SIM102 (trace-time guard)
                if pending_peel:
                    split = peel_slot + 1
            for k_tile in cutlass.range(0, split, 1, unroll=1):
                ab_state = self._gather_k_tile(
                    ab_pipeline, ab_state, atom, sA_base, k_tile, share, lane_idx, issues, rows
                )
            if cutlass.const_expr(has_peel):  # noqa: SIM102 (trace-time guard)
                if pending_peel:
                    ab_state.advance()
            for k_tile in cutlass.range(split, k_tile_cnt, 1, unroll=1):
                ab_state = self._gather_k_tile(
                    ab_pipeline, ab_state, atom, sA_base, k_tile, share, lane_idx, issues, rows
                )
        else:
            for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                ab_state = self._gather_k_tile(
                    ab_pipeline, ab_state, atom, sA_base, k_tile, share, lane_idx, issues, rows
                )
                if cutlass.const_expr(has_peel):  # noqa: SIM102 (trace-time guard)
                    if pending_peel:  # noqa: SIM102 (DSL dynamic Boolean)
                        if k_tile == peel_slot:
                            ab_state.advance()
        return ab_state

    def _gather_k_tile(
        self, ab_pipeline, ab_state, atom, sA_base, k_tile, share, lane_idx, issues, rows
    ):
        """One K tile of a helper gather share: wait for the stage, issue, advance."""
        ab_pipeline.sync_object_empty.wait(ab_state.index, ab_state.phase)
        self._gather_share(
            atom,
            sA_base,
            ab_state.index,
            ab_pipeline.producer_get_barrier(ab_state),
            k_tile,
            share,
            lane_idx,
            issues,
            rows,
        )
        ab_state.advance()
        return ab_state

    def _tile_info_state(self):
        """A consumer's tile-info position: the ring's pipeline state, or the list index."""
        if cutlass.const_expr(self.tile_list):
            return Int32(0)
        return pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)

    def _tile_info_regs(self) -> cute.Tensor:
        return cute.make_rmem_tensor((self.info_words,), cutlass.Int32)

    def _next_tile_info(self, tile_info_pipeline, sInfo, state, tile_info):
        """Read the next tile's info into ``tile_info``; returns the advanced position.

        Ring: wait for the stage, copy it, release it. List: wait for the
        entry's own barrier (written long before a later tile needs it, so a
        single poll); nothing is released.
        """
        if cutlass.const_expr(self.tile_list):
            cute.arch.mbarrier_wait(tile_info_pipeline + state, 0)
            for idx in range(self.info_words):
                tile_info[idx] = sInfo[(idx, state)]
            return state + 1
        tile_info_pipeline.consumer_wait(state)
        for idx in range(self.info_words):
            tile_info[idx] = sInfo[(idx, state.index)]
        cute.arch.fence_proxy("async.shared", space="cta")
        tile_info_pipeline.consumer_release(state)
        state.advance()
        return state

    @cute.jit
    def _coord_tile_info(  # noqa: C901 (one closed form per scheduling variant)
        self, idx: Int32, tile_info: cute.Tensor, routed: cutlass.Constexpr, active=None
    ):
        """Tile-list entry ``idx`` of this CTA in closed form (the list builder's
        words). ``routed``: also resolve ``valid_code``'s non-storing case,
        ``store_cnt`` and ``valid_rows`` (under ``gemm_route`` the caller
        orders those reads after the group's routing); otherwise a valid entry
        reads as storing, all rows. ``active`` (``active_experts``): the group
        mask whose set bits, in order, are the list's groups."""
        lin0, num_clusters, cta_m, n_tiles, num_groups, mStoreRows, m_valid, mFlags, lane_idx, _ = (
            self._coord
        )
        block = self.cta_tile_shape_mnk[0] * self.cluster_shape_mn[0]
        listed = num_groups
        total = num_groups * n_tiles
        stride = num_clusters
        if cutlass.const_expr(self.active_experts):
            listed = Int32(cute.arch.popc(active))
            total = listed * n_tiles
            # Wave balance: spread the tiles evenly over the waves they need.
            if total > 0:
                waves = (total + num_clusters - 1) // num_clusters
                stride = (total + waves - 1) // waves
        lin = lin0 + idx * stride
        is_valid = (lin0 < stride) & (lin < total) & (idx < TILE_LIST_CAP - 1)
        group = Int32(0)
        n_tile = Int32(0)
        valid_code = Int32(0)
        store_cnt = Int32(0)
        valid_rows = Int32(0)
        if is_valid:
            rank = lin // n_tiles
            n_tile = lin - rank * n_tiles
            group = rank
            if cutlass.const_expr(self.active_experts):
                group = self._nth_group(active, rank)
            valid_code = Int32(1)
            store_cnt = Int32(block)
            if cutlass.const_expr(routed):
                if cutlass.const_expr(self.store_rows):
                    store_cnt = cutlass.min(Int32(block), cutlass.max(mStoreRows[group], Int32(0)))
                    if store_cnt <= 0:
                        valid_code = Int32(-1)
                if cutlass.const_expr(m_valid is not None):
                    valid_rows = cutlass.min(cutlass.max(m_valid[group], Int32(0)), Int32(block))
        words = (
            cta_m,
            n_tile,
            group,
            valid_code,
            group * block,
            Int32(block),
            store_cnt,
            valid_rows,
        )
        for w in cutlass.range_constexpr(_LIST_INFO_WORDS):
            tile_info[w] = words[w]

    @cute.jit
    def _coord_publish_list(self, tile_info_pipeline, sInfo: cute.Tensor, active=None):  # noqa: C901 (one warp-cooperative list build)
        """Per-warp coordinates: one warp (an idle fold warp) publishes the CTA's
        whole tile list ahead of its readers, lane ``j`` entry ``j``: under
        ``gemm_route`` entry 0 at once (this CTA's fold warps routed its group,
        ``_coord_route_first``), the rest once every group has counted (one
        batch of loads); otherwise all at once. Under ``gemm_peel`` it then waits
        for every F2 job's A_peel rows and arrives on the F2-ready barrier the TMA
        warp waits on at its first peel entry (``_late_first_peel``), or, with that
        placement off, waits for them before entry 1. The list's routed words stay
        off the producers' tile boundaries (their reads are shared-memory hits).
        ``active``: the group mask (``_active_groups``)."""
        lane_idx, mFlags = self._coord[8], self._coord[7]
        entry = self._tile_info_regs()
        self._coord_tile_info(lane_idx, entry, False, active)
        if lane_idx == 0:
            self._coord_publish_entry(tile_info_pipeline, sInfo, lane_idx, entry, active)
        has_tile0 = Boolean(True)
        if cutlass.const_expr(self.active_experts):
            has_tile0 = cute.arch.shuffle_sync(entry[3], 0) != 0
        if has_tile0:
            if cutlass.const_expr(self.gemm_route):
                if lane_idx == 0:
                    flag_rc = mFlags.iterator + _ROUTE_COUNTED
                    seen = cute.arch.load(flag_rc, Int32, sem="relaxed", scope="gpu")
                    while seen < self._coord[4]:
                        _nanosleep(_QUIET_POLL_NS)
                        seen = cute.arch.load(flag_rc, Int32, sem="relaxed", scope="gpu")
                    cute.arch.fence_acq_rel_gpu()
                cute.arch.sync_warp()
            if cutlass.const_expr(self._f2_wait_in_sched()):
                self._wait_f2_jobs(mFlags, self._coord[9], lane_idx)
            if lane_idx > 0:
                self._coord_publish_entry(tile_info_pipeline, sInfo, lane_idx, entry, active)
            if cutlass.const_expr(self._late_first_peel()):
                self._wait_f2_jobs(mFlags, self._coord[9], lane_idx)
                if lane_idx == 0:
                    cute.arch.mbarrier_arrive(tile_info_pipeline + TILE_LIST_CAP)

    def _route_first_smem(self, storage):
        """``(s_map, s_chunks)``: the fold warps' id map copy and chunk scratch
        (``_route_chunk_words``)."""
        if self.alias_route_smem:
            salb_addr = storage.sAlB.data_ptr().toint()
            s_map = cute.make_tensor(
                cute.make_ptr(
                    cutlass.Int8,
                    salb_addr + _ROUTE_MAP_BYTES,
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout(_ROUTE_MAP_BYTES),
            )
            s_chunks = cute.make_tensor(
                cute.make_ptr(
                    cutlass.Int32,
                    salb_addr + 2 * _ROUTE_MAP_BYTES,
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout(self._route_chunk_words()),
            )
        else:
            s_map = storage.sIdMap.get_tensor(cute.make_layout((_ROUTE_MAP_BYTES, 5)))[None, 4]
            s_chunks = storage.sRouteChunks.get_tensor(cute.make_layout(self._route_chunk_words()))
        return s_map, s_chunks

    @cute.jit
    def _route_first_load(self, tid, fw, lane_idx, mIds, mIdMap, s_map, ids: cute.Tensor):
        """The first-tile route's one memory round trip: the id map (into ``s_map``)
        and every chunk's ids (into ``ids``), then a barrier of the fold warps."""
        top_k = cutlass.const_expr(ROUTE_TOP_K)
        warps = cutlass.const_expr(len(self.acc_update_warp_id))
        rounds = cutlass.const_expr((self.route_rows // 32 + warps - 1) // warps)
        threads = cutlass.const_expr(32 * warps)
        t_rows = mIds.shape[0]
        map_len = mIdMap.shape[0]
        nmap = cutlass.const_expr((_ROUTE_MAP_BYTES + threads - 1) // threads)
        mvals = cute.make_rmem_tensor((nmap,), Int32)
        for i in cutlass.range_constexpr(nmap):
            mvals[i] = mIdMap[cutlass.min(i * threads + tid, map_len - 1)]
        for r in cutlass.range_constexpr(rounds):
            c = r * warps + fw
            if c * 32 < t_rows:
                tt = cutlass.min(c * 32 + lane_idx, t_rows - 1)
                for j in cutlass.range_constexpr(top_k):
                    ids[r * top_k + j] = mIds[tt, j]
        for i in cutlass.range_constexpr(nmap):
            if i * threads + tid < map_len:
                s_map[i * threads + tid] = mvals[i].to(cutlass.Int8)
        self.acc_sync_barrier.arrive_and_wait()

    @cute.jit
    def _route_first_mask(self, fw, lane_idx, t_rows, map_len, num_groups, s_map, s_chunks, ids):
        """``active_experts`` under ``gemm_route``: OR every token's local groups
        (``_route_row``'s, so a group is set exactly when the router counts rows
        for it) into this fold warp's mask word, then a barrier of the fold warps."""
        top_k = cutlass.const_expr(ROUTE_TOP_K)
        warps = cutlass.const_expr(len(self.acc_update_warp_id))
        rounds = cutlass.const_expr((self.route_rows // 32 + warps - 1) // warps)
        bits = Uint32(0)
        for r in cutlass.range_constexpr(rounds):
            c = r * warps + fw
            if c * 32 < t_rows:
                t = c * 32 + lane_idx
                row = cute.make_rmem_tensor((top_k,), Int32)
                for j in cutlass.range_constexpr(top_k):
                    row[j] = ids[r * top_k + j]
                xs = self._route_row(row, s_map, map_len, num_groups)
                for j in cutlass.range_constexpr(top_k):
                    ids[r * top_k + j] = xs[j]
                    bits = bits | cutlass.select_(
                        (t < t_rows) & (xs[j] >= 0) & (xs[j] < num_groups),
                        Uint32(1) << Uint32(xs[j] & (_ACTIVE_MAX_GROUPS - 1)),
                        Uint32(0),
                    )
        bits = Uint32(cute.arch.warp_redux_sync(bits, "or"))
        if lane_idx == 0:
            s_chunks[2 * (self.route_rows // 32) + fw] = Int32(bits)
        self.acc_sync_barrier.arrive_and_wait()

    @cute.jit
    def _active_groups(self, storage):
        """``active_experts``: the group mask (bit ``g``: group ``g`` has routed rows).
        Under ``gemm_route`` the fold warps' words (``_route_first_mask``, which this
        warp's barrier ordered); otherwise ``store_rows`` (whole warp, converged)."""
        num_groups, mStoreRows, lane_idx = self._coord[4], self._coord[5], self._coord[8]
        mask = Uint32(0)
        if cutlass.const_expr(self.gemm_route):
            _, s_chunks = self._route_first_smem(storage)
            for w in cutlass.range_constexpr(len(self.acc_update_warp_id)):
                mask = mask | Uint32(s_chunks[2 * (self.route_rows // 32) + w])
        else:
            rows = mStoreRows[cutlass.min(lane_idx, num_groups - 1)]
            mask = Uint32(cute.arch.vote_ballot_sync((lane_idx < num_groups) & (rows > 0)))
        return mask

    @cute.jit
    def _nth_group(self, mask: Uint32, rank: Int32) -> Int32:
        """The bit index of ``mask``'s ``rank``-th set bit (``rank < popc(mask)``)."""
        group = Int32(0)
        rest = rank
        bits = mask
        for i in cutlass.range_constexpr(_ACTIVE_MAX_GROUPS.bit_length() - 1):
            width = (_ACTIVE_MAX_GROUPS // 2) >> i
            low = Int32(cute.arch.popc(bits & Uint32((1 << width) - 1)))
            skip = rest >= low
            rest = cutlass.select_(skip, rest - low, rest)
            group = cutlass.select_(skip, group + width, group)
            bits = cutlass.select_(skip, bits >> Uint32(width), bits)
        return group

    @cute.jit
    def _coord_route_first(  # noqa: C901 (entry 0's group's every GEMM-read table)
        self, warp_idx, lane_idx, storage, mIds, mIdMap, mPadKey, real_rows, mARows, mSeg,
        mStoreRows,
    ):  # fmt: skip
        """``gemm_route``, every CTA: the fold warps route the group of this CTA's
        first tile themselves, ``_route_expert``'s scan split one 32-token chunk
        per warp, and write that group's tables the GEMM reads (its ``a_rows``
        block, ``store_rows`` and segment records). The values are the router's
        own, so the grid's router and the other CTAs of the group store the same
        words. Ends on a barrier of the fold warps: their stores are ordered
        before the publisher's entry 0 (released on its mbarrier), so the CTA's
        first tile never waits on the grid's routing. Under ``active_experts`` the
        same loads first build the group mask, which picks that group."""
        top_k = cutlass.const_expr(ROUTE_TOP_K)
        warps = cutlass.const_expr(len(self.acc_update_warp_id))
        assert warps <= _ROUTE_MASK_WORDS
        nchunk = cutlass.const_expr(self.route_rows // 32)
        rounds = cutlass.const_expr((nchunk + warps - 1) // warps)
        threads = cutlass.const_expr(32 * warps)
        block = self.mma_tiler[0]
        num_groups = self._coord[4]
        t_rows = mIds.shape[0]
        map_len = mIdMap.shape[0]
        fw = warp_idx - self.acc_update_warp_id[0]
        tid = fw * 32 + lane_idx
        s_map, s_chunks = self._route_first_smem(storage)
        ids = cute.make_rmem_tensor((rounds * top_k,), Int32)
        first = self._tile_info_regs()
        if cutlass.const_expr(self.active_experts):
            self._route_first_load(tid, fw, lane_idx, mIds, mIdMap, s_map, ids)
            self._route_first_mask(fw, lane_idx, t_rows, map_len, num_groups, s_map, s_chunks, ids)
            self._coord_tile_info(Int32(0), first, False, self._active_groups(storage))
        else:
            self._coord_tile_info(Int32(0), first, False)
        g0 = first[2]
        if first[3] != 0:
            base = g0 * block
            lt = cute.arch.lanemask_lt()
            if cutlass.const_expr(not self.active_experts):
                self._route_first_load(tid, fw, lane_idx, mIds, mIdMap, s_map, ids)
            hits = cute.make_rmem_tensor((rounds,), Int32)
            masks = cute.make_rmem_tensor((rounds,), Uint32)
            for r in cutlass.range_constexpr(rounds):
                c = r * warps + fw
                t = c * 32 + lane_idx
                if cutlass.const_expr(self.active_experts):
                    hit = Int32(-1)
                    if c * 32 < t_rows:
                        for j in cutlass.range_constexpr(top_k):
                            hit = cutlass.select_(
                                (t < t_rows) & (ids[r * top_k + j] == g0), Int32(j), hit
                            )
                else:
                    row = cute.make_rmem_tensor((top_k,), Int32)
                    for j in cutlass.range_constexpr(top_k):
                        row[j] = ids[r * top_k + j]
                    hit = self._route_hit(g0, row, s_map, map_len, num_groups, t < t_rows)
                m = Uint32(cute.arch.vote_ballot_sync(hit >= 0))
                hits[r] = hit
                masks[r] = m
                src = cutlass.select_(m != Uint32(0), Int32(31) - Int32(cute.arch.clz(m)), Int32(0))
                last_c = cute.arch.shuffle_sync(t, src)
                if lane_idx == 0:
                    s_chunks[c] = Int32(cute.arch.popc(m))
                    s_chunks[nchunk + c] = cutlass.select_(m != Uint32(0), last_c, Int32(-1))
            self.acc_sync_barrier.arrive_and_wait()
            r_e = Int32(0)
            last = Int32(0)
            for c in cutlass.range_constexpr(nchunk):
                cnt = s_chunks[c]
                r_e = r_e + cnt
                last = cutlass.select_(cnt > 0, s_chunks[nchunk + c], last)
            for r in cutlass.range_constexpr(rounds):
                c = r * warps + fw
                off = Int32(0)
                for c2 in cutlass.range_constexpr(nchunk):
                    off = off + cutlass.select_(Int32(c2) < c, s_chunks[c2], Int32(0))
                if cutlass.const_expr(self.route_rows > _ROUTE_ONE_BLOCK_ROWS):
                    pos = off + Int32(cute.arch.popc(masks[r] & lt))
                    if (hits[r] >= 0) & (pos < block):
                        mARows[base + pos] = c * 32 + lane_idx
                else:
                    if hits[r] >= 0:
                        mARows[base + off + Int32(cute.arch.popc(masks[r] & lt))] = (
                            c * 32 + lane_idx
                        )
            if cutlass.const_expr(self.route_rows > _ROUTE_ONE_BLOCK_ROWS):
                r_e = cutlass.min(r_e, Int32(block))
            rr_e = (r_e + self.ltile_rows - 1) // self.ltile_rows * self.ltile_rows
            p_e = block - rr_e
            for j in cutlass.range(r_e + tid, rr_e, threads, unroll=1):
                mARows[base + j] = last
            for j in cutlass.range(rr_e + tid, block, threads, unroll=1):
                mARows[base + j] = real_rows + j - rr_e
            if fw == 0:
                self._route_segments(mSeg, mPadKey, g0, base, rr_e, p_e, num_groups, lane_idx)
                if lane_idx == 0:
                    mStoreRows[g0] = r_e
            cute.arch.fence_acq_rel_cta()
            self.acc_sync_barrier.arrive_and_wait()

    @cute.jit
    def _coord_publish_entry(
        self, tile_info_pipeline, sInfo, idx: Int32, entry: cute.Tensor, active=None
    ):
        """Entry ``idx`` with its routed words into ``sInfo``, then its barrier (release)."""
        self._coord_tile_info(idx, entry, True, active)
        for w in cutlass.range_constexpr(_LIST_INFO_WORDS):
            sInfo[(w, idx)] = entry[w]
        cute.arch.mbarrier_arrive(tile_info_pipeline + idx)

    def _tile_rows(self, tile_info, m_indptr, cum_m):
        """(m_off, m_cnt) of the tile's group: from the list entry, else from ``m_indptr``."""
        if cutlass.const_expr(self.tile_list):
            return tile_info[_INFO_M_OFF], tile_info[_INFO_M_CNT]
        return self._group_rows(m_indptr, tile_info[2], cum_m)

    def _tile_store_cnt(self, tile_info, mStoreRows, m_cnt):
        """The group's stored rows (``store_rows``), clamped into its block."""
        if cutlass.const_expr(self.tile_list):
            return tile_info[_INFO_STORE_CNT]
        return cutlass.min(m_cnt, cutlass.max(mStoreRows[tile_info[2]], Int32(0)))

    def _tile_valid_rows(self, tile_info, m_valid, m_cnt):
        """The group's real rows (``m_valid``), clamped into its block."""
        if cutlass.const_expr(self.tile_list):
            return tile_info[_INFO_VALID_ROWS]
        return cutlass.min(cutlass.max(m_valid[tile_info[2]], Int32(0)), m_cnt)

    def _walk_tile_info(self, tile_info_pipeline, sInfo: cute.Tensor):
        """Consume the tile-info ring to its end without doing any work (the
        list has no consumer count to keep: nothing to do)."""
        if cutlass.const_expr(not self.tile_list):
            self._walk_tile_ring(tile_info_pipeline, sInfo)

    @cute.jit
    def _walk_tile_ring(self, tile_info_pipeline: pipeline.PipelineAsync, sInfo: cute.Tensor):
        tile_info_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_tile_stage
        )
        is_valid_tile = Boolean(True)
        while is_valid_tile:
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            is_valid_tile = sInfo[(3, tile_info_consumer_state.index)] != 0
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

    @cute.jit
    def _compress_and_publish(
        self,
        sExt: cute.Tensor,
        chaining_value,
        threshold,
        mRecord: cute.Tensor,
        mLock: cute.Tensor,
        mHashB: cute.Tensor,
        mCodesSrc: cute.Tensor | None,
        mScalesSrc: cute.Tensor | None,
        mCodesDst: cute.Tensor | None,
        mScalesDst: cute.Tensor | None,
        layer_id: Int32,
        record_hits: Int32,
        tile_m: Int32,
        tile_n: Int32,
        group_idx: Int32,
        m_off: Int32,
        m_cnt: Int32,
        m_valid_g: Int32,
        tidx: Int32,
        publish_mbar_ptr,
        waits_for_publish_token: Boolean,
        publish_phase: Int32,
        mSeg: cute.Tensor | None = None,
        indptr_len: Int32 | None = None,
        words_direct=None,
    ):
        """Hash one staged message per acc-update thread and publish the winner.

        Hits publish with group semantics through ``_HitPublishMixin``. A
        publishable lottery tile lies wholly inside the group's real rows
        (tiles reaching into pad rows ``>= m_valid`` do not exist in the
        protocol) and inside ``n`` (a wide CTA tile may overhang it).

        With a publish token (the mining N pair) the waiting rank blocks on
        ``publish_mbar_ptr`` after its digest and before its claim.
        """
        if tidx < self.hash_threads:
            # The publish ballot needs a convergent warp, so a sub-warp
            # message tail keeps its whole warp hashing: excess lanes rehash
            # the last message and are excluded from the ballot.
            if cutlass.const_expr(self.msgs_cta % 32 == 0):
                is_message = Boolean(True)
                message = tidx
            else:
                is_message = Boolean(tidx < self.msgs_cta)
                message = cutlass.min(tidx, self.msgs_cta - 1)
            tile_row = (
                tile_m * (self.cta_tile_shape_mnk[0] // self.ltile_rows)
                + message // self.column_tiles
            )
            tile_column = tile_n * self.column_tiles + message % self.column_tiles
            if cutlass.const_expr(words_direct is not None):
                words = words_direct
            else:
                words = [sExt[message, column].to(Uint32) for column in range(LANES)]
            key = list(chaining_value)
            publish_row = tile_row
            row_ok = Boolean((tile_row + 1) * self.ltile_rows <= m_valid_g)
            hit_group = _HitGroup(group_idx, m_off, m_cnt)
            if cutlass.const_expr(self.segmented):
                # This message's segment: its key, its own lattice (the row
                # within the segment) and its real rows. Lane-local -- only the
                # ballot leader writes the record, and the segmented variant
                # has no warp-cooperative payload copy.
                _, seg_row0, seg_rows, seg_valid, key_base, expert = self._segment_of(
                    mSeg, indptr_len, group_idx, m_off + tile_row * self.ltile_rows
                )
                # A group with no record has key_base 0: in bounds, never published.
                key_step = Int32(key_base > 0)
                key = [mSeg[key_base + key_step * i] for i in range(8)]
                row0 = m_off + tile_row * self.ltile_rows
                publish_row = (row0 - seg_row0) // self.ltile_rows
                # Raw device tables must keep the segment and tile within
                # this expert; widen untrusted offsets before subtracting.
                seg_offset = Int64(seg_row0) - Int64(m_off)
                row_ok = (
                    Boolean(seg_offset >= 0)
                    & Boolean(seg_rows > 0)
                    & Boolean(seg_offset + Int64(seg_rows) <= Int64(m_cnt))
                    & Boolean((tile_row + 1) * self.ltile_rows <= m_cnt)
                    & Boolean(row0 >= seg_row0)
                    & Boolean((row0 - seg_row0) % self.ltile_rows == 0)
                    & Boolean((publish_row + 1) * self.ltile_rows <= seg_valid)
                )
                # Attribute the hit to the table's B group; the segment's key
                # (the record's HASH_A) names its A commitment.
                hit_group = _HitGroup(expert, seg_row0, seg_rows)
            digest = compress(
                key,
                words,
                64,
                SINGLE_BLOCK_KEYED_FLAGS,
            )
            local_hit = self._digest_below_threshold(digest, threshold) & is_message
            in_bounds = row_ok & Boolean((tile_column + 1) * self.ltile_cols <= self.problem_n)
            if cutlass.const_expr(publish_mbar_ptr is not None):  # noqa: SIM102 (trace-time guard over a runtime predicate)
                if waits_for_publish_token:
                    cute.arch.mbarrier_wait(publish_mbar_ptr, publish_phase)
            self._publish_hit(
                publish_row,
                tile_column,
                in_bounds,
                key,
                threshold,
                mRecord,
                mLock,
                mHashB,
                mCodesSrc,
                mScalesSrc,
                mCodesDst,
                mScalesDst,
                layer_id,
                record_hits,
                local_hit,
                hit_group,
            )

    @cute.jit
    def _segment_of(self, mSeg: cute.Tensor, indptr_len: Int32, group_idx: Int32, row: Int32):
        """``(record, first row, rows, real rows, key word 0, expert id)`` of the
        segment of ``group_idx`` holding permuted
        ``row``: the last of the group's segments starting at or before it
        (its first when none does). Real rows are clamped into ``[0, rows]``.

        The header is trusted for nothing: its range is clamped into the
        table's records, and a group with no record reads only word 0 and
        reports 0 real rows, so it publishes nothing (no host check)."""
        records = (cute.size(mSeg) - indptr_len) // SEGMENT_WORDS
        first = cutlass.min(cutlass.max(mSeg[group_idx].to(Int32), Int32(0)), records)
        last = cutlass.min(cutlass.max(mSeg[group_idx + 1].to(Int32), first), records)
        has = Int32(first < last)
        seg = first
        for i in cutlass.range(first + 1, last, unroll=1):
            if mSeg[indptr_len + i * SEGMENT_WORDS + _SEG_ROW0].to(Int32) <= row:
                seg = i
        # Every index is 0 (the header's first word) when the group has none.
        base = has * (indptr_len + seg * SEGMENT_WORDS)
        seg_row0 = has * mSeg[base + has * _SEG_ROW0].to(Int32)
        seg_rows = has * mSeg[base + has * _SEG_ROWS].to(Int32)
        seg_valid = has * cutlass.min(
            cutlass.max(mSeg[base + has * _SEG_VALID].to(Int32), Int32(0)), seg_rows
        )
        expert = mSeg[base + has * _SEG_EXPERT].to(Int32)
        return seg, seg_row0, seg_rows, seg_valid, base + has * _SEG_KEY, expert

    @staticmethod
    def _span_n_atoms(tC: cute.Tensor) -> cute.Tensor:
        """View a C partition ``((M, N_inst), MMA_M, MMA_N, ...)`` with ``MMA_N`` folded into N.

        A tile wider than one UMMA instruction is several N atoms whose
        columns follow each other in TMEM and in C, so the epilogue reads the
        tile as one column span (its subtiles then count across the atoms).
        """
        (rows, cols), mma_m, mma_n, *rest = tC.shape
        if mma_n == 1:
            return tC
        (row_stride, col_stride), mma_m_stride, mma_n_stride, *rest_strides = tC.layout.stride
        if isinstance(mma_n_stride, int):
            assert mma_n_stride == cols * col_stride, "N atoms must be column-adjacent"
        return cute.make_tensor(
            tC.iterator,
            cute.make_layout(
                ((rows, cols * mma_n), mma_m, 1, *rest),
                stride=((row_stride, col_stride), mma_m_stride, 0, *rest_strides),
            ),
        )

    @cute.jit
    def _tmem_stage(self, tCtAcc_stage0: cute.Tensor, stage: Int32) -> cute.Tensor:
        """Accumulator stage ``stage`` in the UMMA's layout: stage 0 moved ``tile_n`` columns per stage."""
        return cute.make_tensor(
            tCtAcc_stage0.iterator + stage * self.cta_tile_shape_mnk[1], tCtAcc_stage0.layout
        )

    @cute.jit
    def _tile_row(self, view_row: Int32) -> tuple[Int32, Boolean]:
        """Tile row behind TMEM lane ``view_row`` of the 128-lane view, and whether it holds one.

        The M=128 UMMA fills every lane (identity). The M=64 UMMA puts tile row
        ``r`` in lane ``r % 16 + 32 * (r // 16)``: the first 16 lanes of every
        32-lane quarter hold rows, the other 16 hold nothing.
        """
        rows_per_quarter = self.cta_tile_shape_mnk[0] // (_ACC_VIEW_ROWS // _TMEM_LANE_QUARTER)
        lane = view_row % _TMEM_LANE_QUARTER
        row = (view_row // _TMEM_LANE_QUARTER) * rows_per_quarter + lane
        return row, lane < rows_per_quarter

    def _register_columns(self, tiled_copy_t2r: cute.TiledCopy) -> list[int]:
        """Subtile column of each t2r register, asserted thread-invariant.

        The 128-row CTA tile's TMEM loads give every thread one accumulator
        row with the same column set, so the epilogue can store a thread's
        row segment contiguously and the mining column unscale can index the
        staged slice with static offsets.
        """
        cells = _thread_fold_cells(tiled_copy_t2r, 0)
        assert len(cells) == 1, "the epilogue expects one accumulator row per thread"
        pairs = next(iter(cells.values()))
        for thread in range(1, cute.size(tiled_copy_t2r.layout_dst_tv_tiled, mode=[0])):
            other = next(iter(_thread_fold_cells(tiled_copy_t2r, thread).values()))
            assert other == pairs, "t2r register columns must be thread-invariant"
        columns = [0] * len(pairs)
        for value, column in pairs:
            columns[value] = column
        return columns

    def acc_update_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
    ) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """The mining fold's TMEM load tiled copy and partitions."""
        # One lane per thread over the 128-lane view (``_tile_row`` maps a lane
        # back to its tile row), whatever the UMMA's M.
        rep = cute.size(epi_tile[1])
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(rep)), self.acc_dtype
        )
        tAcc_epi = cute.flat_divide(tAcc[((None, None), 0, 0, None)], epi_tile)
        tiled_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tAcc_epi[(None, None, 0, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)

        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
        gC_mnl_epi = cute.flat_divide(gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile)
        tTR_gC = thr_copy_t2r.partition_D(gC_mnl_epi)
        tTR_rAcc = cute.make_rmem_tensor(
            tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
        )
        return tiled_copy_t2r, tTR_tAcc, tTR_rAcc

    @cute.jit
    def _compact_epilogue_tile(
        self,
        tTR_tAcc: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        tiled_copy_t2r: cute.TiledCopy,
        tiled_copy_r2s: cute.TiledCopy,
        tRS_rC: cute.Tensor,
        tRS_sC: cute.Tensor,
        bSG_sC: cute.Tensor,
        bSG_gC: cute.Tensor,
        c_pipeline: pipeline.PipelineTmaStore,
        tma_atom_c: cute.CopyAtom,
        peel_acc_pipeline: pipeline.PipelineUmmaAsync,
        peel_acc_consumer_state: pipeline.PipelineState,
        sAlB: cute.Tensor,
        inv_alpha_row: Float32,
        num_prev_subtiles: Int32,
        warp_idx: Int32,
        solo: Boolean,
        subtile_cnt: cutlass.Constexpr,
        epi_tile_n: cutlass.Constexpr,
    ) -> Int32:
        """Output one peeled tile through a subtile loop that is not unrolled.

        The epilogue's code footprint costs the whole kernel (the warp roles
        share the SM's instruction cache), so the subtiles share one body. With
        ``solo`` (every stored row in lane quarter 0) only the first epilogue
        warp reads and stores, synchronizing itself around the staging buffer,
        and the other warps release the stage without reading it. Returns the
        advanced subtile count that selects the staging buffer.
        """
        works = warp_idx == self.epilog_warp_id[0] or not solo
        peel_acc_pipeline.consumer_wait(peel_acc_consumer_state)
        if works:
            for subtile_idx in cutlass.range(subtile_cnt, unroll=1):
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                if subtile_idx == subtile_cnt - 1:
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        peel_acc_pipeline.consumer_release(peel_acc_consumer_state)
                # One vector expression over the subtile's columns, so the
                # compiler pairs the multiplies into packed f32x2.
                sAlB_subtile = cute.make_tensor(
                    sAlB.iterator + subtile_idx * epi_tile_n, cute.make_layout(tTR_rAcc.shape)
                )
                tTR_rAcc.store(tTR_rAcc.load() * inv_alpha_row * sAlB_subtile.load())
                tRS_rC.store(tiled_copy_r2s.retile(tTR_rAcc).load().to(self.c_dtype))
                c_buffer = num_prev_subtiles % self.num_c_stage
                cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                cute.arch.fence_proxy("async.shared", space="cta")
                if solo:
                    cute.arch.sync_warp()
                else:
                    self.epilog_sync_barrier.arrive_and_wait()
                if warp_idx == self.epilog_warp_id[0]:
                    cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                    c_pipeline.producer_commit()
                    c_pipeline.producer_acquire()
                if solo:
                    cute.arch.sync_warp()
                else:
                    self.epilog_sync_barrier.arrive_and_wait()
                num_prev_subtiles = num_prev_subtiles + 1
        else:
            with cute.arch.elect_one():
                peel_acc_pipeline.consumer_release(peel_acc_consumer_state)
        return num_prev_subtiles

    @cute.jit
    def _compact_stg_epilogue_tile(
        self,
        tTR_tAcc: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        tiled_copy_t2r: cute.TiledCopy,
        mC_mnl: cute.Tensor,
        peel_acc_pipeline: pipeline.PipelineUmmaAsync,
        peel_acc_consumer_state: pipeline.PipelineState,
        sAlB: cute.Tensor,
        inv_alpha_row: Float32,
        row: Int32,
        col_base: Int32,
        n: Int32,
        store_row_valid: Boolean,
        warp_idx: Int32,
        solo: Boolean,
        subtile_cnt: cutlass.Constexpr,
        epi_tile_n: cutlass.Constexpr,
        mDownFlags: cute.Tensor | None = None,
        cur_group_idx: Int32 | None = None,
        num_groups: Int32 | None = None,
        lane_idx: Int32 | None = None,
    ):
        """Compact register-store epilogue: no SMEM staging and no TMA store round trips."""
        works = warp_idx == self.epilog_warp_id[0] or not solo
        peel_acc_pipeline.consumer_wait(peel_acc_consumer_state)
        if works:
            for subtile_idx in cutlass.range(subtile_cnt, unroll=1):
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                if subtile_idx == subtile_cnt - 1:
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        peel_acc_pipeline.consumer_release(peel_acc_consumer_state)
                sAlB_subtile = cute.make_tensor(
                    sAlB.iterator + subtile_idx * epi_tile_n, cute.make_layout(tTR_rAcc.shape)
                )
                tTR_rAcc.store(tTR_rAcc.load() * inv_alpha_row * sAlB_subtile.load())
                if cutlass.const_expr(self.reduce_combine):
                    self._reduce_add_c_subtile(
                        tTR_rAcc,
                        mC_mnl,
                        row,
                        col_base + subtile_idx * epi_tile_n,
                        n,
                        store_row_valid,
                    )
                else:
                    self._store_c_subtile(
                        tTR_rAcc,
                        mC_mnl,
                        row,
                        col_base + subtile_idx * epi_tile_n,
                        n,
                        store_row_valid,
                    )
            if cutlass.const_expr(self.signal_down):
                cute.arch.fence_acq_rel_gpu()
        else:
            with cute.arch.elect_one():
                peel_acc_pipeline.consumer_release(peel_acc_consumer_state)
        if cutlass.const_expr(self.signal_down):
            if not solo:
                self.epilog_sync_barrier.arrive_and_wait()
            elif warp_idx == self.epilog_warp_id[0]:
                cute.arch.sync_warp()
            if warp_idx == self.epilog_warp_id[0] and lane_idx == 0:
                _red_release_add1(
                    Int64((mDownFlags.iterator + (_DOWN_WORDS + cur_group_idx)).toint())
                )

    @cute.jit
    def _c_store_setup(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        tTR_rAcc: cute.Tensor,
        tidx: Int32,
        sC: cute.Tensor,
        mC_mnl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        thr_mma: cute.ThrMma,
        epi_tile: cute.Tile,
    ):
        """Tile-invariant state of the TMA-stored C path.

        The register -> SMEM copy and the SMEM side of the bulk store are the
        same for every tile; the GMEM side is rebuilt per tile
        (``_c_tile_partition``). Returns ``(tiled_copy_r2s, tRS_rC, tRS_sC,
        bSG_sC, c_pipeline)``.
        """
        tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
        tiled_copy_r2s, tRS_rC, tRS_sC = self.epilog_smem_copy_and_partition(
            tiled_copy_t2r, tTR_rC, tidx, sC
        )
        gC_any = cute.local_tile(
            self._ragged_group(mC_mnl, Int32(0), Int32(0)),
            cute.slice_(self.mma_tiler, (None, None, 0)),
            (0, 0),
        )
        bSG_sC, _ = self.epilog_gmem_copy_and_partition(
            tma_atom_c, self._span_n_atoms(thr_mma.partition_C(gC_any)), epi_tile, sC
        )
        c_pipeline = pipeline.PipelineTmaStore.create(
            num_stages=self.num_c_stage,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 32 * len(self.epilog_warp_id)
            ),
        )
        return tiled_copy_r2s, tRS_rC, tRS_sC, bSG_sC, c_pipeline

    @cute.jit
    def _c_tile_partition(
        self,
        mC_mnl: cute.Tensor,
        m_off: Int32,
        m_cnt: Int32,
        tile_info: cute.Tensor,
        tiled_mma: cute.TiledMma,
        thr_mma: cute.ThrMma,
        tma_atom_c: cute.CopyAtom,
        epi_tile: cute.Tile,
        sC: cute.Tensor,
    ) -> cute.Tensor:
        """GMEM side of this tile's bulk C store, ``((ATOM_V, REST_V), subtile)``.

        Through the group's ragged C view: rows past ``m_cnt`` are outside the
        descriptor and never stored.
        """
        gC_mn = cute.local_tile(
            self._ragged_group(mC_mnl, m_off, m_cnt),
            cute.slice_(self.mma_tiler, (None, None, 0)),
            (tile_info[0] // cute.size(tiled_mma.thr_id.shape), tile_info[1]),
        )
        _, bSG_gC = self.epilog_gmem_copy_and_partition(
            tma_atom_c, self._span_n_atoms(thr_mma.partition_C(gC_mn)), epi_tile, sC
        )
        return cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))

    @cute.jit
    def _stage_and_store_subtile(
        self,
        tTR_rAcc: cute.Tensor,
        tiled_copy_r2s: cute.TiledCopy,
        tRS_rC: cute.Tensor,
        tRS_sC: cute.Tensor,
        bSG_sC: cute.Tensor,
        bSG_gC: cute.Tensor,
        subtile_idx: cutlass.Constexpr,
        num_prev_subtiles: Int32,
        c_pipeline: pipeline.PipelineTmaStore,
        tma_atom_c: cute.CopyAtom,
        warp_idx: Int32,
    ) -> Int32:
        """Convert one subtile, stage it in the next C buffer and bulk-store it.

        The first barrier publishes every warp's staging writes to the storing
        warp; the second hands the buffer the store just retired
        (``producer_acquire``) back to all warps. Returns the advanced subtile
        count that selects the staging buffer.
        """
        tRS_rC.store(tiled_copy_r2s.retile(tTR_rAcc).load().to(self.c_dtype))
        c_buffer = num_prev_subtiles % self.num_c_stage
        cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
        cute.arch.fence_proxy("async.shared", space="cta")
        self.epilog_sync_barrier.arrive_and_wait()
        if warp_idx == self.epilog_warp_id[0]:
            cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
            c_pipeline.producer_commit()
            c_pipeline.producer_acquire()
        self.epilog_sync_barrier.arrive_and_wait()
        return num_prev_subtiles + 1

    @cute.jit
    def _store_swiglu_row(
        self,
        tTR_rAcc: cute.Tensor,
        mC_mnl: cute.Tensor,
        row: Int32,
        col0: Int32,
        n_out: Int32,
        row_valid: Boolean,
    ):
        """SwiGLU of this thread's subtile row segment into the bf16 C at output
        column ``col0``: every 32 accumulator columns (16 gate, 16 up) leave as
        one 32-byte store of 16 outputs (16-byte stores when the row is not
        32-byte aligned). Rows past the group's end and columns past ``n_out``
        are never written."""
        units = cute.size(tTR_rAcc) // (2 * SWIGLU_INTERLEAVE)
        rOut = cute.make_rmem_tensor((units * 8,), Uint32)
        self._swiglu_words(tTR_rAcc, rOut, 0)
        rOutC = cute.recast_tensor(rOut, self.c_dtype)
        if row_valid:
            if self._is_wide_aligned(mC_mnl, row, col0):
                self._store_row_chunks(
                    rOutC, mC_mnl, row, col0, n_out, _WIDE_STORE_VECTOR_BYTES, SWIGLU_INTERLEAVE
                )
            else:
                self._store_row_chunks(
                    rOutC, mC_mnl, row, col0, n_out, _STORE_VECTOR_BYTES, SWIGLU_INTERLEAVE
                )

    @cute.jit
    def _swiglu_words(self, tTR_rAcc: cute.Tensor, rOut: cute.Tensor, word0: cutlass.Constexpr):
        """The subtile row segment's SwiGLU as bf16x2 words into
        ``rOut[word0 :]``: every 32 accumulator columns (16 gate, 16 up) are
        8 words, 16 outputs."""
        units = cute.size(tTR_rAcc) // (2 * SWIGLU_INTERLEAVE)
        assert units * 2 * SWIGLU_INTERLEAVE == cute.size(tTR_rAcc), (
            "the epilogue subtile must hold whole gate/up blocks"
        )
        for u in cutlass.range_constexpr(units):
            base = u * 2 * SWIGLU_INTERLEAVE
            for w in cutlass.range_constexpr(8):
                rOut[word0 + u * 8 + w] = swiglu_bf16x2(
                    tTR_rAcc[base + 2 * w],
                    tTR_rAcc[base + SWIGLU_INTERLEAVE + 2 * w],
                    tTR_rAcc[base + 2 * w + 1],
                    tTR_rAcc[base + SWIGLU_INTERLEAVE + 2 * w + 1],
                )

    @cute.jit
    def _store_fp8_group(
        self,
        rAct: cute.Tensor,
        mC_mnl: cute.Tensor,
        mScales: cute.Tensor,
        row: Int32,
        col0: Int32,
        n_out: Int32,
        row_valid: Boolean,
    ):
        """One row's FP8_GROUP SwiGLU outputs (``rAct``, bf16x2 words) as
        per_token_group_quant_fp8 quantizes them: scale = max(amax, 1e-10) /
        448, codes = satfinite e4m3(y / scale) into the e4m3 C at output column
        ``col0``, the FP32 scale into ``mScales[row, col0 / FP8_GROUP]``."""
        words = FP8_GROUP // 2
        amax = Float32(1e-10)
        for g in cutlass.range_constexpr(words // 4):
            amax = max_f32(amax, group_amax(*(rAct[4 * g + w] for w in range(4))))
        scale = amax / Float32(_FP8_MAX)
        inv = Float32(1.0) / scale
        rCodes = cute.make_rmem_tensor((words // 2,), Uint32)
        for c in cutlass.range_constexpr(words // 2):
            lo = scaled_e4m3x2(rAct[2 * c], inv)
            hi = scaled_e4m3x2(rAct[2 * c + 1], inv)
            rCodes[c] = lo | (hi << Uint32(16))
        if row_valid and col0 < n_out:
            gRow = self._c_row(mC_mnl, row, col0, _WIDE_STORE_VECTOR_BYTES)
            gCodes = cute.local_tile(cute.recast_tensor(gRow, Uint32), (words // 2,), (0,))
            cute.autovec_copy(rCodes, gCodes)
            mScales[row, col0 // FP8_GROUP] = scale

    @cute.jit
    def _c_row(
        self, mC_mnl: cute.Tensor, row: Int32, col0: Int32, align: cutlass.Constexpr = 0
    ) -> cute.Tensor:
        """C's row ``row`` from column ``col0`` on, its pointer assumed ``align``-byte
        aligned (the caller checked the address)."""
        gRow = cute.domain_offset((col0,), mC_mnl[row, None])
        if cutlass.const_expr(align == 0):
            return gRow
        ptr = cute.make_ptr(
            gRow.element_type, gRow.iterator.toint(), cute.AddressSpace.gmem, assumed_align=align
        )
        return cute.make_tensor(ptr, gRow.layout)

    @cute.jit
    def _is_wide_aligned(self, mC_mnl: cute.Tensor, row: Int32, col0: Int32) -> Boolean:
        return self._c_row(mC_mnl, row, col0).iterator.toint() % _WIDE_STORE_VECTOR_BYTES == 0

    @cute.jit
    def _reduce_add_c_subtile(
        self,
        tTR_rAcc: cute.Tensor,
        mC_mnl: cute.Tensor,
        row: Int32,
        col0: Int32,
        n: Int32,
        row_valid: Boolean,
    ):
        """Fold-weighted direct hardware combine: convert this thread's subtile
        row segment to packed bf16x8 and issue fire-and-forget L2 atomic
        reduce-add (``REDG.E.ADD.BF16x8.RN.STRONG.GPU``) into pre-zeroed
        ``combined[row, col0:]``."""
        if row_valid and col0 < n:
            row_base = mC_mnl.iterator.toint() + (Int64(row) * mC_mnl.stride[0] + Int64(col0)) * 2
            for j in cutlass.range_constexpr(cute.size(tTR_rAcc) // 8):
                packed = []
                for p in cutlass.range_constexpr(4):
                    c0 = j * 8 + p * 2
                    packed.append(
                        _asm_u32(
                            "cvt.rn.bf16x2.f32 $0, $1, $2;",
                            "=r,f,f",
                            Float32(tTR_rAcc[c0 + 1]),
                            Float32(tTR_rAcc[c0]),
                        )
                    )
                asm_n(
                    "red.relaxed.gpu.global.add.noftz.v4.bf16x2 [$0], {$1, $2, $3, $4};",
                    "l,r,r,r,r",
                    0,
                    None,
                    row_base + Int64(j * 16),
                    *packed,
                )

    @cute.jit
    def _store_c_subtile(
        self,
        tTR_rAcc: cute.Tensor,
        mC_mnl: cute.Tensor,
        row: Int32,
        col0: Int32,
        n: Int32,
        row_valid: Boolean,
    ):
        """Convert this thread's subtile row to C's dtype and store it to global memory.

        ``tTR_rAcc`` holds the thread's ``epi_tile_n`` consecutive columns of
        one accumulator row; they leave as vector stores straight from
        registers (no shared-memory staging): 32-byte stores when the row
        segment is 32-byte aligned (every torch allocation is; the API only
        promises 16), 16-byte stores otherwise. Each 32-byte store is one L2
        sector, half the request count of the 16-byte path. Rows past the group's end and column chunks past ``n`` are never
        written.
        """
        rC = cute.make_rmem_tensor(cute.size(tTR_rAcc), self.c_dtype)
        rC.store(tTR_rAcc.load().to(self.c_dtype))
        if row_valid:
            if self._is_wide_aligned(mC_mnl, row, col0):
                self._store_row_chunks(rC, mC_mnl, row, col0, n, _WIDE_STORE_VECTOR_BYTES)
            else:
                self._store_row_chunks(rC, mC_mnl, row, col0, n, _STORE_VECTOR_BYTES)

    @cute.jit
    def _store_row_chunks(
        self,
        rC: cute.Tensor,
        mC_mnl: cute.Tensor,
        row: Int32,
        col0: Int32,
        n: Int32,
        vector_bytes: cutlass.Constexpr,
        chunk: cutlass.Constexpr = 0,
    ):
        """Store ``rC`` (C's row ``row`` from column ``col0``) as ``chunk``-column pieces
        that start inside ``n``, each in ``vector_bytes``-wide stores (``chunk`` 0: one
        store each)."""
        if cutlass.const_expr(chunk == 0):
            chunk = vector_bytes * 8 // self.c_dtype.width
        rChunks = cute.zipped_divide(rC, (chunk,))
        gChunks = cute.zipped_divide(self._c_row(mC_mnl, row, col0, vector_bytes), (chunk,))
        for j in cutlass.range_constexpr(cute.size(rC) // chunk):
            if col0 + j * chunk < n:
                cute.autovec_copy(rChunks[None, j], gChunks[None, j])
