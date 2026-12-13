# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Derived from the CUTLASS CuTe DSL examples
# ``blackwell/blockwise_gemm/blockwise_gemm.py`` (mainloop, scale path,
# accumulator pipeline, epilogue) and ``blackwell/grouped_gemm.py`` (static
# group schedule), modified for M-grouped (MoE) operands described by an
# ``m_indptr`` prefix-sum array and addressed through launch-wide TMA
# descriptors with ragged row bounds instead of per-group descriptor updates.
"""SM100 grouped blockwise-scaled FP8 GEMM in CuTe DSL (the blockwise accumulation order).

``grouped_fp8_gemm``'s default (``full_k_acc=False``) order: the TMEM accumulator
restarts every 128-wide K tile and the partials are rescaled per K block. The full-K
order, the wider tiles and the MoE mining variant live in ``_kernel.py``.

Computes, for every group ``g``::

    out[m_indptr[g]:m_indptr[g+1]] = (a[rows] * sfa) @ (b[g] * sfb[g]).T

with e4m3 inputs, 1x128 (A) / 128x128 (B) FP32 scale factors and a BF16 output.
Terminology: this module says *group*; a group is one expert's rows (the
runtime says *expert*). The design follows CUTLASS' ``KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100``
/``2SmSm100`` kernels: a 128 x 128 x 128 CTA tile (2-CTA MMA for
``mma_sm=2``), TMA-fed A/B stages, cp.async-fed scale stages, a TMEM
accumulator pipeline, a register scale-accumulate pass and a TMA-store
epilogue. Grouping is descriptor-free: A and C are described by one launch-wide TMA descriptor each
with a ragged row mode (see ``_RAGGED_ROWS``) so a group is a coordinate
offset whose rows past the group's end fall outside the descriptor (loads
zero-fill, stores clip), and B is addressed by its plain row offset. The
persistent tile schedule (scheduler warp) is either the SM90-style static
group schedule or a dynamic one fed by a global atomic tile counter; both
resolve linear tile indices against ``m_indptr`` with a warp-cooperative scan
(tiles rasterized along M within a group).

Warp roles (12 warps, 384 threads):

* warps 0-3: accumulator-update warps: TMEM -> registers, ``acc*sfa*sfb``
  accumulated across K tiles, final accumulator back to a dedicated TMEM
  region.
* warps 4-7: epilogue warps (final TMEM region -> registers -> SMEM -> TMA
  store).
* warp 8: MMA warp
* warp 9: TMA load warp (A/B tiles)
* warp 10: scale load warp (cp.async SFA/SFB)
* warp 11: scheduler warp
"""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Boolean, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from quack.utils import store_shared_remote

from ._schedule import (
    CTA_TILE_M,
    SCHEDULERS,
    GroupScheduleMixin,
)


class GroupedGemmSm100(GroupScheduleMixin):
    """Grouped e4m3 x e4m3 -> bf16 GEMM with 1x128 / 128x128 FP32 scales,
    blockwise accumulation order, 128-wide CTA tile."""

    # The blockwise order has no mining variant.
    mining = False

    def __init__(
        self,
        *,
        scale_major_k: bool,
        mma_sm: int,
        scheduler: str = "static",
        has_group_order: bool = False,
        cluster_n: int = 1,
    ):
        if mma_sm not in (1, 2):
            raise ValueError("mma_sm must be 1 or 2")
        if cluster_n not in (1, 2):
            raise ValueError("cluster_n must be 1 or 2")
        if scheduler not in SCHEDULERS:
            raise ValueError(f"scheduler must be one of {SCHEDULERS}, got {scheduler!r}")
        if scheduler == "dynamic" and cluster_n != 1:
            # The claim is shared across the M pair only (the leader -> peer
            # tile mailbox); N peers would claim independently and diverge.
            raise ValueError("dynamic scheduling requires cluster_n=1")
        # Persistent tile schedule. ``static``: cluster ``c`` owns linear tiles
        # ``c, c + P, c + 2P, ...`` (P = clusters in the grid). ``dynamic``:
        # the same first tile, then every next tile is claimed from a global
        # counter (``sched_counter[0]``); the last cluster to finish resets
        # the counters so a launch is graph-replayable without a host memset.
        self.dynamic_sched = scheduler == "dynamic"
        # Optional group visiting order: the linear tile index runs over
        # ``group_order[0], group_order[1], ...`` instead of ``0, 1, ...``.
        self.has_group_order = has_group_order
        self.scale_major_k = scale_major_k
        self.acc_dtype: type[cutlass.Numeric] = cutlass.Float32
        self.use_2cta_instrs = mma_sm == 2
        self.tile_n = 128
        self.cluster_n = cluster_n
        # The cluster's N dimension multicasts A across CTAs that share an M
        # tile (B is multicast across the 2-CTA pair's M dimension).
        self.cluster_shape_mn = (mma_sm, cluster_n)
        # K dimension is deferred in _setup_attributes
        self.mma_tiler = (CTA_TILE_M * mma_sm, self.tile_n, 1)
        # TMEM: three 128-column FP32 accumulator stages per CTA; columns
        # 384-511 hold the final accumulator region.
        self.num_acc_stage = 3

        self.cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE

        self.occupancy = 1
        self.acc_update_warp_id = (0, 1, 2, 3)
        self.epilog_warp_id = (4, 5, 6, 7)
        self.mma_warp_id = 8
        self.tma_warp_id = 9
        self.scale_warp_id = 10
        self.sched_warp_id = 11
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (
                *self.acc_update_warp_id,
                *self.epilog_warp_id,
                self.mma_warp_id,
                self.tma_warp_id,
                self.scale_warp_id,
                self.sched_warp_id,
            )
        )
        self.threads_wo_sched = self.threads_per_warp * len(
            (
                *self.acc_update_warp_id,
                *self.epilog_warp_id,
                self.mma_warp_id,
                self.tma_warp_id,
                self.scale_warp_id,
            )
        )
        self.num_regs_uniform_warps = 64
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
        # pipelines alone do not order the last tile's MMA against the
        # epilogue reaching ``free``.
        self.tmem_free_barrier = pipeline.NamedBarrier(
            barrier_id=5,
            num_threads=32
            * len((self.mma_warp_id, *self.epilog_warp_id, *self.acc_update_warp_id)),
        )
        self.sched_sync_barrier = pipeline.NamedBarrier(
            barrier_id=3,
            num_threads=self.threads_per_warp,
        )
        self.num_smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        # TMEM offset of the blockwise kernel's final accumulator region
        self.tmem_final_offset = 384

    def _setup_attributes(self):
        """Set up configurations that are dependent on GEMM inputs."""
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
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
        # The epilogue's TMEM view is the whole CTA tile.
        self.acc_view_shape_mnk = self.cta_tile_shape_mnk
        self.cluster_tile_shape_mn = (
            self.cta_tile_shape_mnk[0] * self.cluster_shape_mn[0],
            self.cta_tile_shape_mnk[1] * self.cluster_shape_mn[1],
        )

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

        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            self.use_2cta_instrs,
            self.c_layout,
            self.c_dtype,
        )

        (
            self.num_ab_stage,
            self.num_c_stage,
            self.num_scale_stage,
            self.num_tile_stage,
        ) = self._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.b_dtype,
            self.epi_tile,
            self.c_dtype,
            self.c_layout,
            self.sfa_dtype,
            self.sfb_dtype,
            self.scale_m_per_tile * self.scale_k_per_tile,
            self.scale_n_per_tile * self.scale_k_per_tile,
            self.num_smem_capacity,
            self.occupancy,
        )

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler,
            self.b_dtype,
            self.num_ab_stage,
        )
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            self.c_layout,
            self.epi_tile,
            self.num_c_stage,
        )
        self.sfa_smem_layout_staged = None
        self.sfb_smem_layout_staged = None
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

        self.num_tmem_alloc_cols = 512

    def _launch(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        m_indptr: cute.Tensor,
        n,
        max_active_clusters,
        stream: cuda.CUstream,
        *,
        sched_counter=None,
        group_order=None,
    ):
        k = a.shape[1]
        # Launch-wide TMA views. A and C get a ragged row mode: each group is a
        # coordinate offset and rows past its end fall outside the descriptor
        # (A zero-fills, C stores clip). B is addressed by its group row offset.
        a3 = self._ragged_rows_view(a)
        b3 = cute.make_tensor(
            b.iterator,
            cute.make_layout((b.shape[0], b.shape[1], 1), stride=(b.stride[0], 1, 0)),
        )
        c3 = self._ragged_rows_view(c)
        self.c_dtype: type[cutlass.Numeric] = c.element_type
        # Coordinate template of one MMA tile: the accumulator / epilogue
        # register partitions are shaped from it (never dereferenced).
        c_tile3 = cute.make_identity_tensor((self.mma_tiler[0], self.mma_tiler[1], 1))

        self.a_dtype: type[cutlass.Numeric] = a.element_type
        self.b_dtype: type[cutlass.Numeric] = b.element_type
        self.sfa_dtype: type[cutlass.Numeric] = sfa.element_type
        self.sfb_dtype: type[cutlass.Numeric] = sfb.element_type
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

        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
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

        b_op = self._get_tma_atom_kind(atom_thr_size, self.is_b_mcast)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b3,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size

        c_cta_v_layout = cute.composition(cute.make_identity_layout(c3.shape), self.epi_tile)
        epi_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            c3,
            epi_smem_layout,
            c_cta_v_layout,
        )

        # Grid: persistent, one CTA per SM (as the CUTLASS group scheduler
        # does when problem shapes live on device), capped by an upper bound
        # on the tile count that needs no device sync.
        cum_m = a.shape[0]
        num_groups = m_indptr.shape[0] - 1
        cluster_tile_m, cluster_tile_n = self.cluster_tile_shape_mn
        n_tiles = (n + cluster_tile_n - 1) // cluster_tile_n
        m_tiles_bound = (cum_m + cluster_tile_m - 1) // cluster_tile_m + num_groups
        tiles_bound = m_tiles_bound * n_tiles
        num_clusters = cutlass.min(Int32(max_active_clusters), tiles_bound)
        grid = (num_clusters * self.cluster_shape_mn[0], self.cluster_shape_mn[1], 1)

        self.buffer_align_bytes = 1024

        self.shared_storage = self._make_shared_storage()

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c,
            c_tile3,
            k,
            n,
            Int32(cum_m),
            sfa,
            sfb,
            m_indptr,
            sched_counter,
            group_order,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.c_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_tile,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )
        return

    def _make_shared_storage(self):
        """The CTA's shared-memory struct for the compiled variant."""
        align = self.buffer_align_bytes
        a_size = cute.cosize(self.a_smem_layout_staged.outer)
        b_size = cute.cosize(self.b_smem_layout_staged.outer)
        num_ab, num_acc, num_tile = self.num_ab_stage, self.num_acc_stage, self.num_tile_stage
        # 2-CTA dynamic schedule: the leader relays each fetched linear tile
        # index to its peer through this mailbox (data + full/empty barriers).
        has_mailbox = self.dynamic_sched and self.use_2cta_instrs

        c_smem_size = cute.cosize(self.c_smem_layout_staged.outer)
        num_scale = self.num_scale_stage

        @cute.struct
        class SharedStorage:
            # (cta_tile_m, cta_tile_n, group, valid)
            sInfo: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4 * num_tile], 1]
            if has_mailbox:
                sFetch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, num_tile], 16]
                fetch_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_tile * 2]
            ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_ab * 2]
            scale_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_scale * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_acc * 2]
            tile_info_mbar_ptr: cute.struct.MemRange[cutlass.Int64, num_tile * 2]
            epi_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 1 * 2]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            # (EPI_TILE_M, EPI_TILE_N, STAGE)
            sC: cute.struct.Align[cute.struct.MemRange[self.c_dtype, c_smem_size], align]
            # (MMA, MMA_M, MMA_K, STAGE)
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, a_size], align]
            # (MMA, MMA_N, MMA_K, STAGE)
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, b_size], align]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sfa_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                align,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sfb_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                align,
            ]

        return SharedStorage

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
            ptr = sfa.iterator + Int64(m_off) * Int64(sfa.stride[0])
            stride_m = sfa.stride[0]
            stride_k = 1
        else:
            # (k/128, cum_m) row-major
            ptr = sfa.iterator + Int64(m_off)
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
        ptr = sfb.iterator + Int64(group_idx) * Int64(sfb.stride[0])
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
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cTile_mnl: cute.Tensor,
        k: Int32,
        n: Int32,
        cum_m: Int32,
        mSFA: cute.Tensor,
        mSFB: cute.Tensor,
        m_indptr: cute.Tensor,
        mSched: cute.Tensor | None,
        mOrder: cute.Tensor | None,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged: cute.Layout | cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_tile: cute.Tile,
    ):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        lane_idx = cute.arch.lane_idx()

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)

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

        scale_pipeline = None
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

        # Accumulator stage consumers: one elected release per accumulator-
        # update warp (per CTA of the pair for 2-CTA UMMA); there are as many
        # of them as epilogue warps.
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_warps = len(self.epilog_warp_id)
        num_acc_consumer_threads = num_acc_consumer_warps * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # The accumulator-update warps hand the scaled tile to the epilogue
        # through the final TMEM region.
        epi_pipeline = None
        epi_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * len(self.acc_update_warp_id),
        )
        epi_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * len(self.epilog_warp_id),
        )
        epi_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.epi_mbar_ptr.data_ptr(),
            num_stages=1,
            producer_group=epi_pipeline_producer_group,
            consumer_group=epi_pipeline_consumer_group,
            defer_sync=True,
        )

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

        if cutlass.const_expr(self.dynamic_sched and use_2cta_instrs):  # noqa: SIM102 (trace-time guard over a runtime predicate)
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

        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        #
        # Setup smem tensor A/B/C/Scale
        #
        sC = storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        info_layout = cute.make_layout((4, self.num_tile_stage), stride=(1, 4))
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
        # Partition the one-tile coordinate template for TiledMMA_C: the
        # accumulator-side register / TMEM partitions take their shapes from it.
        #
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        # (bM, bN, 1, 1, 1)
        gC_tile = cute.local_tile(
            cTile_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        tCgC = thr_mma.partition_C(gC_tile)

        # CTA layouts of the A / B TMA multicast groups (per-tile partitions
        # are built in the TMA warp from the group's coordinate view).
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)

        # scale viewed as C tensor
        sSFA_view_as_C, sSFB_view_as_C = None, None
        sSFA_view_as_C_layout = cute.make_layout(
            (
                (self.scale_granularity_m, self.scale_m_per_tile),
                self.cta_tile_shape_mnk[1],
                self.num_scale_stage,
            ),
            stride=((0, 1), 0, self.scale_m_per_tile),
        )
        sSFB_view_as_C_layout = cute.make_layout(
            (
                self.cta_tile_shape_mnk[0],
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
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        #
        # Cluster wait before tensor memory alloc
        #
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        #
        # Specialized Schedule warp
        #
        if warp_idx == self.sched_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_sched_warps)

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
            has_mailbox = cutlass.const_expr(self.dynamic_sched and use_2cta_instrs)

            linear_idx = Int32(cluster_id)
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

                tile_info_pipeline.producer_acquire(tile_info_producer_state)

                with cute.arch.elect_one():
                    sInfo[(0, tile_info_producer_state.index)] = cta_tile_m
                    sInfo[(1, tile_info_producer_state.index)] = cta_tile_n
                    sInfo[(2, tile_info_producer_state.index)] = group_idx
                    sInfo[(3, tile_info_producer_state.index)] = Int32(is_valid)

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
                            linear_idx = self._fetch_next_tile(mSched, num_clusters, lane_idx)
                        else:
                            if is_leader_cta:
                                linear_idx = self._fetch_next_tile(mSched, num_clusters, lane_idx)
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
                                        fetch_empty_mbar + fetch_consumer_state.index, Int32(0)
                                    )
                                fetch_consumer_state.advance()
                keep_going = is_valid

            tile_info_pipeline.producer_tail(tile_info_producer_state)
            if cutlass.const_expr(self.dynamic_sched):
                if cutlass.const_expr(has_mailbox):  # noqa: SIM102 (trace-time guard over a runtime predicate)
                    if is_leader_cta:
                        # Drain: every relayed index has been read by the peer
                        # before this CTA (and its mailbox barriers) retire.
                        for _ in cutlass.range_constexpr(self.num_tile_stage):
                            cute.arch.mbarrier_wait(
                                fetch_empty_mbar + fetch_producer_state.index,
                                fetch_producer_state.phase,
                            )
                            fetch_producer_state.advance()
                if is_leader_cta:
                    self._retire_cluster(mSched, num_clusters, lane_idx)

        #
        # Specialized TMA load warp
        #
        if warp_idx == self.tma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_uniform_warps)

            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(4, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()
            is_valid_tile = tile_info[3] == 1

            while is_valid_tile:
                cur_group_idx = tile_info[2]
                m_off, m_cnt = self._group_rows(m_indptr, cur_group_idx, cum_m)
                mma_tile_coord_mnl = (
                    tile_info[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[1],
                    0,
                )

                # This group's A rows as a ragged coordinate view (rows past
                # ``m_cnt`` zero-fill) and its B rows as a plain row offset,
                # both through the launch-wide descriptors. n % 128 == 0 keeps
                # 128-wide B tiles inside the group; a 256-wide tile may
                # overhang into the next group's rows (or zero-fill), and the
                # epilogue never stores those columns.
                mA_g = self._ragged_group(mA_mkl, m_off, m_cnt)
                # (bM, bK, loopK)
                gA_mk = cute.local_tile(
                    mA_g,
                    cute.slice_(self.mma_tiler, (None, 0, None)),
                    (mma_tile_coord_mnl[0], None),
                )
                mB_g = cute.domain_offset((cur_group_idx * n, 0, 0), mB_nkl)
                # (bN, bK, loopK)
                gB_nk = cute.local_tile(
                    mB_g,
                    cute.slice_(self.mma_tiler, (0, None, None)),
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
                tBsB, tBgB_slice = cpasync.tma_partition(
                    tma_atom_b,
                    block_in_cluster_coord_vmnk[1],
                    b_cta_layout,
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(thr_mma.partition_B(gB_nk), 0, 3),
                )

                ab_producer_state.reset_count()
                peek_ab_empty_status = Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)

                for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    tAgA_k = tAgA_slice[(None, ab_producer_state.count)]
                    tBgB_k = tBgB_slice[(None, ab_producer_state.count)]
                    tAsA_pipe = tAsA[(None, ab_producer_state.index)]
                    tBsB_pipe = tBsB[(None, ab_producer_state.index)]

                    tma_bar = ab_pipeline.producer_get_barrier(ab_producer_state)

                    ab_pipeline.producer_acquire(ab_producer_state, peek_ab_empty_status)

                    ab_producer_state.advance()
                    peek_ab_empty_status = Boolean(1)
                    if ab_producer_state.count < k_tile_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)

                    cute.copy(
                        tma_atom_a,
                        tAgA_k,
                        tAsA_pipe,
                        tma_bar_ptr=tma_bar,
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_k,
                        tBsB_pipe,
                        tma_bar_ptr=tma_bar,
                        mcast_mask=b_full_mcast_mask,
                    )

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

            ab_pipeline.producer_tail(ab_producer_state)

        #
        # Specialized Scale load warp
        #

        if warp_idx == self.scale_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_uniform_warps)

            scale_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_scale_stage
            )
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(4, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()
            is_valid_tile = tile_info[3] == 1

            while is_valid_tile:
                cur_group_idx = tile_info[2]
                m_off, m_cnt = self._group_rows(m_indptr, cur_group_idx, cum_m)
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

                # One scale stage per K tile.
                scale_iters = k_tile_cnt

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
                        tAgSFA_mkl[(None, None, None, tile_info[0], scale_producer_state.count, 0)]
                    )
                    tBgSFB_k = cute.filter_zeros(
                        tBgSFB_nkl[(None, None, None, tile_info[1], scale_producer_state.count, 0)]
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

                    scale_pipeline.producer_acquire(scale_producer_state, peek_scale_empty_status)

                    cute.copy(tiled_copy_sfa, tAgSFA_k, tAsSFA_pipe, pred=tApSFA)
                    cute.copy(tiled_copy_sfb, tBgSFB_k, tBsSFB_pipe, pred=tBpSFB)

                    scale_pipeline.producer_commit(scale_producer_state)

                    scale_producer_state.advance()
                    peek_scale_empty_status = Boolean(1)
                    if scale_producer_state.count < scale_iters:
                        peek_scale_empty_status = scale_pipeline.producer_try_acquire(
                            scale_producer_state
                        )

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

            scale_pipeline.producer_tail(scale_producer_state)

        #
        # Specialized MMA warp
        #
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_uniform_warps)
            tmem.wait_for_alloc()

            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(4, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()
            is_valid_tile = tile_info[3] == 1

            while is_valid_tile:
                ab_consumer_state.reset_count()
                peek_ab_full_status = Boolean(1)
                if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)

                acc_producer_state.reset_count()
                peek_acc_empty_status = Boolean(1)
                if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek_acc_empty_status = acc_pipeline.producer_try_acquire(acc_producer_state)

                for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]

                    # Blockwise: one accumulator stage per K tile, restarted
                    # every K tile.
                    if is_leader_cta:
                        acc_pipeline.producer_acquire(acc_producer_state, peek_acc_empty_status)

                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                    if is_leader_cta:
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)

                        num_kblocks = cute.size(tCrA, mode=[2])
                        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                            kblock_coord = (
                                None,
                                None,
                                kblock_idx,
                                ab_consumer_state.index,
                            )
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[kblock_coord],
                                tCrB[kblock_coord],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                        ab_pipeline.consumer_release(ab_consumer_state)

                    ab_consumer_state.advance()
                    peek_ab_full_status = Boolean(1)
                    if ab_consumer_state.count < k_tile_cnt:  # noqa: SIM102 (DSL dynamic Boolean)
                        if is_leader_cta:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)

                    if is_leader_cta:
                        acc_pipeline.producer_commit(acc_producer_state)

                    acc_producer_state.advance()
                    if acc_producer_state.count < k_tile_cnt:  # noqa: SIM102 (DSL dynamic Boolean)
                        if is_leader_cta:
                            peek_acc_empty_status = acc_pipeline.producer_try_acquire(
                                acc_producer_state
                            )

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

            acc_pipeline.producer_tail(acc_producer_state)
            # Every accumulator stage has been released back to this warp:
            # no MMA is in flight and no TMEM read is outstanding.
            self.tmem_free_barrier.arrive()

        #
        # Specialized acc update warps: blockwise scaling
        #
        if warp_idx <= self.acc_update_warp_id[-1]:
            cute.arch.setmaxregister_increase(self.num_regs_acc_update_warps)
            tmem.wait_for_alloc()

            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tCtAcc_final = cute.make_tensor(
                tCtAcc_base.iterator + self.tmem_final_offset, tCtAcc_base.layout
            )

            epi_tidx = tidx % 128
            (
                tiled_copy_t2r,
                tiled_copy_r2t,
                tTR_tAcc_base,
                tTR_rAcc,
                tTR_rAcc_final,
                tTR_sSFA,
                tTR_sSFB,
                tRT_rAcc,
                tRT_tAcc_base,
            ) = self.acc_update_tmem_copy_and_partition(
                epi_tidx,
                tCtAcc_base,
                tCtAcc_final,
                tCgC,
                sSFA_view_as_C,
                sSFB_view_as_C,
                epi_tile,
            )

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            scale_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_scale_stage
            )
            epi_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(4, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()
            is_valid_tile = tile_info[3] == 1

            while is_valid_tile:
                tTR_rAcc_final.fill(0.0)

                tTR_rSFA = cute.make_rmem_tensor(
                    cute.slice_(tTR_sSFA, (None, None, None, 0, None, 0)).shape,
                    self.acc_dtype,
                )
                tTR_rSFB = cute.make_rmem_tensor(
                    cute.slice_(tTR_sSFB, (None, None, None, 0, None, 0)).shape,
                    self.acc_dtype,
                )

                # One accumulator/scale stage consumed per K tile.
                acc_iters = k_tile_cnt

                scale_consumer_state.reset_count()
                peek_scale_full_status = Boolean(1)
                if scale_consumer_state.count < acc_iters:
                    peek_scale_full_status = scale_pipeline.consumer_try_wait(scale_consumer_state)

                acc_consumer_state.reset_count()
                peek_acc_full_status = Boolean(1)
                if acc_consumer_state.count < acc_iters:
                    peek_acc_full_status = acc_pipeline.consumer_try_wait(acc_consumer_state)

                for k_tile in cutlass.range(0, acc_iters, 1, unroll=1):  # noqa: B007 (DSL loop; count carried by pipeline state)
                    tTR_tAcc = tTR_tAcc_base[
                        (None, None, None, None, None, acc_consumer_state.index)
                    ]

                    scale_pipeline.consumer_wait(scale_consumer_state, peek_scale_full_status)

                    tTR_sSFA_slice = cute.slice_(
                        tTR_sSFA,
                        (None, None, None, 0, None, scale_consumer_state.index),
                    )
                    tTR_sSFB_slice = cute.slice_(
                        tTR_sSFB,
                        (None, None, None, 0, None, scale_consumer_state.index),
                    )

                    scale_atom_copy = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(),
                        self.acc_dtype,
                        num_bits_per_copy=self.acc_dtype.width,
                    )

                    cute.copy(scale_atom_copy, tTR_sSFA_slice, tTR_rSFA)
                    cute.copy(scale_atom_copy, tTR_sSFB_slice, tTR_rSFB)

                    acc_pipeline.consumer_wait(acc_consumer_state, peek_acc_full_status)

                    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                    subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                    for subtile_idx in cutlass.range(subtile_cnt):
                        tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
                        cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)

                        tTR_rAcc_subtile = tTR_rAcc_final[(None, None, None, subtile_idx)]
                        tTR_rSFA_subtile = tTR_rSFA[(None, None, None, subtile_idx)]
                        tTR_rSFB_subtile = tTR_rSFB[(None, None, None, subtile_idx)]

                        acc_vec = tTR_rAcc.load()
                        final_vec = tTR_rAcc_subtile.load()
                        scale_a = tTR_rSFA_subtile.load()
                        scale_b = tTR_rSFB_subtile.load()
                        scale = scale_a * scale_b
                        final_vec = acc_vec * scale + final_vec
                        tTR_rAcc_subtile.store(final_vec.to(self.acc_dtype))

                    scale_pipeline.consumer_release(scale_consumer_state)
                    scale_consumer_state.advance()

                    peek_scale_full_status = Boolean(1)
                    if scale_consumer_state.count < acc_iters:
                        peek_scale_full_status = scale_pipeline.consumer_try_wait(
                            scale_consumer_state
                        )

                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

                    peek_acc_full_status = Boolean(1)
                    if acc_consumer_state.count < acc_iters:
                        peek_acc_full_status = acc_pipeline.consumer_try_wait(acc_consumer_state)

                tRT_tAcc = tRT_tAcc_base[(None, None, None, None, None, 0)]
                tRT_tAcc = cute.group_modes(tRT_tAcc, 3, cute.rank(tRT_tAcc))

                epi_pipeline.producer_acquire(epi_producer_state)

                cute.copy(tiled_copy_r2t, tTR_rAcc_final, tRT_tAcc)
                cute.arch.fence_view_async_tmem_store()

                epi_pipeline.producer_commit(epi_producer_state)
                epi_producer_state.advance()

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            self.tmem_free_barrier.arrive()

        #
        # Specialized epilogue warps: blockwise (final TMEM region)
        #
        if warp_idx <= self.epilog_warp_id[-1] and warp_idx >= self.epilog_warp_id[0]:
            cute.arch.setmaxregister_increase(self.num_regs_epilogue_warps)

            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()

            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base_ = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tCtAcc_final = cute.make_tensor(
                tCtAcc_base_.iterator + self.tmem_final_offset, tCtAcc_base_.layout
            )

            epi_tidx = tidx % 128
            (
                tiled_copy_t2r,
                tTR_tAcc_base,
                tTR_rAcc,
            ) = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_final, tCgC, epi_tile, use_2cta_instrs
            )

            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            tiled_copy_r2s, tRS_rC, tRS_sC = self.epilog_smem_copy_and_partition(
                tiled_copy_t2r, tTR_rC, epi_tidx, sC
            )
            # Store partition and ragged C view: as in the direct epilogue.
            gC_any = cute.local_tile(
                self._ragged_group(mC_mnl, Int32(0), Int32(0)),
                cute.slice_(self.mma_tiler, (None, None, 0)),
                (0, 0),
            )
            bSG_sC, _ = self.epilog_gmem_copy_and_partition(
                tma_atom_c, thr_mma.partition_C(gC_any), epi_tile, sC
            )

            epi_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            c_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                32 * len(self.epilog_warp_id),
            )
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=c_producer_group,
            )

            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(4, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()
            is_valid_tile = tile_info[3] == 1

            num_prev_subtiles = Int32(0)

            while is_valid_tile:
                cur_group_idx = tile_info[2]
                m_off, m_cnt = self._group_rows(m_indptr, cur_group_idx, cum_m)
                mma_tile_coord_mnl = (
                    tile_info[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[1],
                    0,
                )
                mC_g = self._ragged_group(mC_mnl, m_off, m_cnt)
                gC_mn = cute.local_tile(
                    mC_g,
                    cute.slice_(self.mma_tiler, (None, None, 0)),
                    (mma_tile_coord_mnl[0], mma_tile_coord_mnl[1]),
                )
                # ((ATOM_V, REST_V), EPI_M, EPI_N)
                _, bSG_gC = self.epilog_gmem_copy_and_partition(
                    tma_atom_c, thr_mma.partition_C(gC_mn), epi_tile, sC
                )

                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, epi_consumer_state.index)]

                epi_pipeline.consumer_wait(epi_consumer_state)

                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))

                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                for subtile_idx in cutlass.range(subtile_cnt):
                    tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
                    cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)

                    acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                    tRS_rC.store(acc_vec.to(self.c_dtype))

                    num_prev_subtiles = num_prev_subtiles + 1
                    c_buffer = num_prev_subtiles % self.num_c_stage
                    cute.copy(
                        tiled_copy_r2s,
                        tRS_rC,
                        tRS_sC[(None, None, None, c_buffer)],
                    )
                    cute.arch.fence_proxy(
                        "async.shared",
                        space="cta",
                    )
                    self.epilog_sync_barrier.arrive_and_wait()

                    if warp_idx == self.epilog_warp_id[0]:
                        cute.copy(
                            tma_atom_c,
                            bSG_sC[(None, c_buffer)],
                            bSG_gC[(None, subtile_idx)],
                        )
                        c_pipeline.producer_commit()
                        c_pipeline.producer_acquire()
                    self.epilog_sync_barrier.arrive_and_wait()

                epi_pipeline.consumer_release(epi_consumer_state)
                epi_consumer_state.advance()

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

            tmem.relinquish_alloc_permit()
            # Joins the other epilogue warps' last TMEM loads and the
            # MMA warp's last stage before deallocating.
            self.tmem_free_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)
            c_pipeline.producer_tail()

    def acc_update_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        tAcc_final: cute.Tensor,
        gC_mnl: cute.Tensor,
        sSFA: cute.Tensor | None,
        sSFB: cute.Tensor | None,
        epi_tile: cute.Tile,
    ) -> tuple[
        cute.TiledCopy,
        cute.TiledCopy | None,
        cute.Tensor,
        cute.Tensor,
        cute.Tensor | None,
        cute.Tensor | None,
        cute.Tensor | None,
        cute.Tensor | None,
        cute.Tensor | None,
    ]:
        """TMEM load/store tiled copies and partitions for the acc-update warps."""
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)),
            self.acc_dtype,
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)),
            self.acc_dtype,
        )

        tAcc_epi = cute.flat_divide(tAcc[((None, None), 0, 0, None)], epi_tile)
        tiled_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tAcc_epi[(None, None, 0, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)

        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
        gC_mnl_epi = cute.flat_divide(gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile)
        tTR_gC = thr_copy_t2r.partition_D(gC_mnl_epi)
        tTR_sSFA, tTR_sSFB = None, None
        if cutlass.const_expr(sSFA is not None):
            sSFA_epi = cute.flat_divide(sSFA, epi_tile)
            sSFB_epi = cute.flat_divide(sSFB, epi_tile)
            tTR_sSFA = thr_copy_t2r.partition_D(sSFA_epi)
            tTR_sSFB = thr_copy_t2r.partition_D(sSFB_epi)
        tTR_rAcc = cute.make_rmem_tensor(
            tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
        )
        tAcc_final_epi = cute.flat_divide(tAcc_final[((None, None), 0, 0, None)], epi_tile)
        tiled_copy_r2t = tcgen05.make_tmem_copy(
            tmem_store_atom, tAcc_final_epi[(None, None, 0, 0, 0)]
        )
        thr_copy_r2t = tiled_copy_r2t.get_slice(tidx)

        tTR_rAcc_final_ = cute.make_rmem_tensor(
            tTR_gC[(None, None, None, None, None, 0, 0, 0)].shape, self.acc_dtype
        )
        tTR_rAcc_final = cute.group_modes(tTR_rAcc_final_, 3, cute.rank(tTR_rAcc_final_))

        tRT_gC = thr_copy_r2t.partition_S(gC_mnl_epi)
        tRT_tAcc_final = thr_copy_r2t.partition_D(tAcc_final_epi)
        tRT_rAcc_final_ = cute.make_rmem_tensor(
            tRT_gC[(None, None, None, None, None, 0, 0, 0)].shape, self.acc_dtype
        )
        tRT_rAcc_final = cute.group_modes(tRT_rAcc_final_, 3, cute.rank(tRT_rAcc_final_))

        return (
            tiled_copy_t2r,
            tiled_copy_r2t,
            tTR_tAcc,
            tTR_rAcc,
            tTR_rAcc_final,
            tTR_sSFA,
            tTR_sSFB,
            tRT_rAcc_final,
            tRT_tAcc_final,
        )

    @staticmethod
    def _compute_stages(
        tiled_mma: cute.TiledMma,
        mma_tiler_mnk: tuple[int, int, int],
        a_dtype: type[cutlass.Numeric],
        b_dtype: type[cutlass.Numeric],
        epi_tile: cute.Tile,
        c_dtype: type[cutlass.Numeric],
        c_layout: utils.LayoutEnum,
        sfa_dtype: type[cutlass.Numeric],
        sfb_dtype: type[cutlass.Numeric],
        sfa_count: int,
        sfb_count: int,
        num_smem_capacity: int,
        occupancy: int,
    ) -> tuple[int, int, int, int]:
        """Stage counts for the A/B, C, scale and tile-info pipelines."""
        num_c_stage = 2
        num_scale_stage = 10
        num_tile_stage = 2

        a_smem_layout_stage_one = sm100_utils.make_smem_layout_a(
            tiled_mma, mma_tiler_mnk, a_dtype, 1
        )
        b_smem_layout_staged_one = sm100_utils.make_smem_layout_b(
            tiled_mma, mma_tiler_mnk, b_dtype, 1
        )
        c_smem_layout_staged_one = sm100_utils.make_smem_layout_epi(c_dtype, c_layout, epi_tile, 1)

        ab_bytes_per_stage = cute.size_in_bytes(
            a_dtype, a_smem_layout_stage_one
        ) + cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
        # mbarriers, tile info, tmem holding buffer
        mbar_helpers_bytes = 1024
        c_bytes_per_stage = cute.size_in_bytes(c_dtype, c_smem_layout_staged_one)
        c_bytes = c_bytes_per_stage * num_c_stage
        sfa_bytes = sfa_count * (sfa_dtype.width // 8) * num_scale_stage
        sfb_bytes = sfb_count * (sfb_dtype.width // 8) * num_scale_stage
        scale_bytes = math.ceil((sfa_bytes + sfb_bytes) / 1024) * 1024

        num_ab_stage = (
            num_smem_capacity // occupancy - (mbar_helpers_bytes + c_bytes + scale_bytes)
        ) // ab_bytes_per_stage
        num_c_stage += (
            num_smem_capacity
            - occupancy * ab_bytes_per_stage * num_ab_stage
            - occupancy * (mbar_helpers_bytes + c_bytes + scale_bytes)
        ) // (occupancy * c_bytes_per_stage)
        return num_ab_stage, num_c_stage, num_scale_stage, num_tile_stage
