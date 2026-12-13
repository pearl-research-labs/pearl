"""Group schedule shared by the grouped GEMM kernels (``_kernel`` and
``_kernel_blockwise``): ragged-row TMA views over a row-grouped operand, the
persistent schedule's group lookup over ``m_indptr`` and the dynamic
scheduler's counters, and the TMA atom choice per multicast extent."""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Boolean, Int32
from cutlass.cute.nvgpu import cpasync, tcgen05

# Ragged-row TMA views (the Triton / Quack ``ragged_tma`` trick). A row-grouped
# operand is described to TMA by ONE descriptor whose row mode has the fixed
# extent ``_RAGGED_ROWS`` and two extra unit-box modes. For a group of
# ``length`` rows starting at ``offset``, the row coordinate is
# ``_RAGGED_ROWS - length + r`` and the extra coordinates are
# ``(_RAGGED_ROWS, offset + length)``; the strides are chosen so the address
# is ``base + (offset + r) * row_stride`` modulo 2**64 (the
# ``_RAGGED_ROWS * 2**34`` term wraps to zero) while every ``r >= length``
# is out of the descriptor's bounds: loads zero-fill, stores are dropped.
# Neither the base pointer nor a per-group descriptor rewrite is needed.
_RAGGED_ROWS = 2**30
_RAGGED_EXTRA = 2**31 - 1
_RAGGED_WRAP = 2**64 // _RAGGED_ROWS  # 2**34

SCHEDULERS = ("static", "dynamic")
# Output rows per CTA for either UMMA shape (the 2-CTA instruction spans the
# pair, so the cluster tile is ``CTA_TILE_M * mma_sm`` rows).
CTA_TILE_M = 128
# Dynamic scheduler state, one Int32 pair per device: [0] next linear tile to
# hand out (past the initial static assignment), [1] clusters that have
# finished fetching. Both are zero between launches (the kernel resets them).
SCHED_COUNTER_WORDS = 2
# Groups resolved per warp-cooperative ``m_indptr`` window scan (one lane
# per group, the last lane only supplies the window's end row).
_SCAN_GROUPS_PER_ITER = 31


class GroupScheduleMixin:
    """Group-schedule helpers, the launch entry and the epilogue copy partitions of
    both ``GroupedGemmSm100`` kernels; they read the kernel's ``cluster_tile_shape_mn``
    and ``acc_view_shape_mnk``."""

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        m_indptr: cute.Tensor,
        sched_counter: cute.Tensor | None,
        group_order: cute.Tensor | None,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Launch the grouped GEMM.

        :param a: (cum_m, k) e4m3, K-major
        :param b: (num_groups * n, k) e4m3, K-major (groups stacked along rows)
        :param c: (cum_m, n) bf16, N-major
        :param sfa: (k/128, cum_m) fp32 for MN-major scales, (cum_m, k/128) for K-major
        :param sfb: (num_groups, k/128, n/128) fp32 for MN-major, (num_groups, n/128, k/128) for K-major
        :param m_indptr: (num_groups + 1,) int32 exclusive prefix sums (no alignment)
        :param sched_counter: (2,) int32 zeroed dynamic-scheduler counters
            (``scheduler="dynamic"`` only, else ``None``)
        :param group_order: (num_groups,) int32 permutation giving the group
            visiting order (``has_group_order`` only, else ``None``)

        Contract (checked by the host wrapper ``grouped_fp8_gemm``, which
        raises ``TypeError`` for non-tensors and ``ValueError`` otherwise
        before anything is launched; this method itself performs no
        validation): every operand is contiguous, on one CUDA device and
        16-byte aligned (``m_indptr`` / ``group_order`` 4-byte); ``k`` is a
        multiple of 16 and ``n`` of 8, with 128-multiples required for the
        scale layouts; ``sfa`` / ``sfb`` are the 1x128 / 128x128 unit scale
        planes in the compiled major mode. ``m_indptr`` should be
        non-decreasing exclusive prefix sums ending at ``cum_m`` and
        ``group_order`` a permutation, but their *values* are never read on
        the host (no device sync): the kernel clamps every group's rows into
        ``[0, cum_m)`` and every ``group_order`` entry into
        ``[0, num_groups)`` (``_clamp_rows`` / ``_clamp_group``), so a
        malformed table cannot address memory outside the operands; what it
        computes is unspecified. All operands, including ``m_indptr``, are
        read asynchronously on ``stream`` -- the caller must not modify them
        until the launch completes (stream ordering).
        """
        assert not self.mining, "mining variants launch through ``mine``"
        self._launch(
            a,
            b,
            c,
            sfa,
            sfb,
            m_indptr,
            c.shape[1],
            max_active_clusters,
            stream,
            sched_counter=sched_counter,
            group_order=group_order,
        )

    def epilog_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        use_2cta_instrs: cutlass.Boolean | bool,
    ) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """TMEM load tiled copy and partitions for the epilogue warps (over the
        kernel's ``acc_view_shape_mnk``)."""
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.acc_view_shape_mnk,
            self.c_layout,
            self.c_dtype,
            self.acc_dtype,
            epi_tile,
            use_2cta_instrs,
        )
        tAcc_epi = cute.flat_divide(
            tAcc[((None, None), 0, 0, None)],
            epi_tile,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])

        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)

        gC_mnl_epi = cute.flat_divide(gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile)
        tTR_gC = thr_copy_t2r.partition_D(gC_mnl_epi)
        tTR_rAcc = cute.make_rmem_tensor(
            tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
        )
        return tiled_copy_t2r, tTR_tAcc, tTR_rAcc

    def epilog_smem_copy_and_partition(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        tTR_rC: cute.Tensor,
        tidx: cutlass.Int32,
        sC: cute.Tensor,
    ) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """Register -> SMEM tiled copy and partitions (TMA-stored C)."""
        copy_atom_r2s = sm100_utils.get_smem_store_op(
            self.c_layout, self.c_dtype, self.acc_dtype, tiled_copy_t2r
        )
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sC = thr_copy_r2s.partition_D(sC)
        tRS_rC = tiled_copy_r2s.retile(tTR_rC)
        return tiled_copy_r2s, tRS_rC, tRS_sC

    @cute.jit
    def _clamp_rows(self, row0: Int32, row1: Int32, cum_m: Int32):
        """``[row0, row1)`` clamped into ``[0, cum_m]`` with ``row1 >= row0``.

        The only in-kernel validation of ``m_indptr``: the host never reads
        it (no device sync), so a malformed table -- an offset outside A, a
        decreasing pair -- must still keep every group inside the operands.
        Clamping gives that (rows outside ``[0, cum_m)`` are never addressed
        and a decreasing pair is an empty group); what such a table computes
        is unspecified, only where it writes is bounded.
        """
        row0 = cutlass.min(cutlass.max(row0, Int32(0)), cum_m)
        row1 = cutlass.min(cutlass.max(row1, row0), cum_m)
        return row0, row1

    @cute.jit
    def _clamp_group(self, group_idx: Int32, num_groups: Int32) -> Int32:
        """A ``group_order`` entry clamped into ``[0, num_groups)`` (the host
        never reads the table; an entry outside it must not index past
        ``m_indptr``)."""
        return cutlass.min(cutlass.max(group_idx, Int32(0)), num_groups - 1)

    @cute.jit
    def _group_rows(self, m_indptr: cute.Tensor, group_idx: Int32, cum_m: Int32):
        """(row offset, row count) of ``group_idx``, clamped into ``[0, cum_m)``."""
        m_off, m_end = self._clamp_rows(m_indptr[group_idx], m_indptr[group_idx + 1], cum_m)
        return m_off, m_end - m_off

    @staticmethod
    def _ragged_rows_view(t: cute.Tensor) -> cute.Tensor:
        """Rank-4 ragged-row TMA view of a row-major ``(rows, cols)`` tensor.

        Shape ``(_RAGGED_ROWS, cols, _RAGGED_EXTRA, _RAGGED_EXTRA)`` with
        strides ``(row, 1, 2**34 - row, row)``; see ``_RAGGED_ROWS``. The
        descriptor covers ``cols`` exactly, so column overhang zero-fills /
        clips as with a plain descriptor.
        """
        row = t.stride[0]
        return cute.make_tensor(
            t.iterator,
            cute.make_layout(
                (_RAGGED_ROWS, t.shape[1], _RAGGED_EXTRA, _RAGGED_EXTRA),
                stride=(row, 1, _RAGGED_WRAP - row, row),
            ),
        )

    @staticmethod
    def _ragged_group(t4: cute.Tensor, m_off: Int32, m_cnt: Int32) -> cute.Tensor:
        """Rank-2 ``(rows, cols)`` coordinate view of one group of a ragged view.

        Row ``r`` of the result addresses global row ``m_off + r`` for
        ``r < m_cnt`` and is out of the TMA descriptor's bounds otherwise.
        """
        return cute.domain_offset(
            (_RAGGED_ROWS - m_cnt, 0), t4[(None, None, _RAGGED_ROWS, m_off + m_cnt)]
        )

    @cute.jit
    def _warp_prefix_sum(self, val: Int32, lane_idx: Int32) -> Int32:
        """Inclusive prefix sum of ``val`` across the warp."""
        for i in cutlass.range_constexpr(int(math.log2(cute.arch.WARP_SIZE))):
            offset = 1 << i
            partial = cute.arch.shuffle_sync_up(val, offset=offset, mask_and_clamp=0)
            if lane_idx >= offset:
                val = val + partial
        return val

    @cute.jit
    def _locate_group(  # noqa: C901 (one warp-cooperative scan; splitting it hides the data flow)
        self,
        linear_idx: Int32,
        pos: Int32,
        tiles_before: Int32,
        group_end: Int32,
        m_tiles_g: Int32,
        m_indptr: cute.Tensor,
        mOrder: cute.Tensor | None,
        num_groups: Int32,
        cum_m: Int32,
        n_tiles: Int32,
        lane_idx: Int32,
    ):
        """Resolve the group (position in visiting order) owning ``linear_idx``.

        ``(pos, tiles_before, group_end, m_tiles_g)`` is the cached window of
        the previously resolved group: it owns linear tiles
        ``[tiles_before, group_end)`` and has ``m_tiles_g`` M tiles. A cluster's
        linear indices never decrease, so an index past the window scans
        forward from ``pos``, ``_SCAN_GROUPS_PER_ITER`` groups per iteration
        (lane ``i`` owns group ``pos + i``; the last lane supplies the window's
        end row), with a warp prefix sum of the per-group tile counts and a
        ballot to pick the group. Returns the updated window; ``pos ==
        num_groups`` means the index is past the last tile.
        """
        cluster_tile_m = self.cluster_tile_shape_mn[0]
        scan_groups = _SCAN_GROUPS_PER_ITER
        if linear_idx >= group_end:
            win_start = Int32(pos)
            win_end = Int32(tiles_before)
            win_tiles = Int32(0)
            cum_tiles = Int32(0)
            lane_m_tiles = Int32(0)
            while win_end <= linear_idx:
                g = win_start + lane_idx
                row0 = Int32(0)
                row1 = Int32(0)
                if cutlass.const_expr(mOrder is None):
                    if g <= num_groups:
                        row0 = cutlass.min(cutlass.max(m_indptr[g], Int32(0)), cum_m)
                    row1 = cute.arch.shuffle_sync_down(row0, offset=1)
                    row1 = cutlass.max(row1, row0)
                else:
                    if g < num_groups:
                        src = self._clamp_group(mOrder[g], num_groups)
                        row0, row1 = self._clamp_rows(m_indptr[src], m_indptr[src + 1], cum_m)
                lane_m_tiles = Int32(0)
                if Boolean(g < num_groups) & Boolean(lane_idx < scan_groups):
                    lane_m_tiles = (row1 - row0 + cluster_tile_m - 1) // cluster_tile_m
                cum_tiles = self._warp_prefix_sum(lane_m_tiles * n_tiles, lane_idx)
                win_tiles = cute.arch.shuffle_sync(cum_tiles, cute.arch.WARP_SIZE - 1)
                win_end = win_end + win_tiles
                if win_end <= linear_idx:
                    win_start = win_start + scan_groups
                    if win_start >= num_groups:
                        win_start = Int32(num_groups)
                        win_end = linear_idx + 1
            pos = Int32(win_start)
            if win_start < num_groups:
                win_begin = win_end - win_tiles
                # Groups of the window whose tiles all precede linear_idx.
                in_win = cute.arch.popc(
                    cute.arch.vote_ballot_sync(win_begin + cum_tiles <= linear_idx)
                )
                pos = win_start + in_win
                prev_tiles = Int32(0)
                if in_win > 0:
                    prev_tiles = cute.arch.shuffle_sync(cum_tiles, in_win - 1)
                m_tiles_g = cute.arch.shuffle_sync(lane_m_tiles, in_win)
                tiles_before = win_begin + prev_tiles
                group_end = tiles_before + m_tiles_g * n_tiles
        return pos, tiles_before, group_end, m_tiles_g

    @cute.jit
    def _fetch_next_tile(self, mSched: cute.Tensor, num_clusters: Int32, lane_idx: Int32) -> Int32:
        """Claim the next linear tile index from the global counter (whole warp)."""
        next_idx = Int32(0)
        if lane_idx == 0:
            next_idx = num_clusters + cute.arch.atomic_add(
                mSched.iterator, Int32(1), sem="relaxed", scope="gpu"
            )
        return cute.arch.shuffle_sync(next_idx, 0)

    @cute.jit
    def _retire_cluster(self, mSched: cute.Tensor, num_clusters: Int32, lane_idx: Int32):
        """Count this cluster as done; the last one re-zeroes both counters.

        Every cluster's final fetch precedes its retire (release), so the last
        retiree (acquire) resets after all fetches of this launch, leaving the
        counters zero for the next launch without a host memset.
        """
        if lane_idx == 0:
            done = cute.arch.atomic_add(mSched.iterator + 1, Int32(1), sem="acq_rel", scope="gpu")
            if done == num_clusters - 1:
                mSched[0] = Int32(0)
                mSched[1] = Int32(0)

    def epilog_gmem_copy_and_partition(
        self,
        tma_atom_c: cute.CopyAtom,
        tCgC_tile: cute.Tensor,
        epi_tile: cute.Tile,
        sC: cute.Tensor,
    ) -> tuple[cute.Tensor, cute.Tensor]:
        """SMEM -> GMEM TMA store partitions of one (MMA, MMA_M, MMA_N) C tile."""
        # (EPI_M, EPI_N, restM, restN)
        gC_epi = cute.flat_divide(tCgC_tile[((None, None), 0, 0)], epi_tile)
        bSG_sC, bSG_gC = cpasync.tma_partition(
            tma_atom_c,
            0,
            cute.make_layout(1),
            cute.group_modes(sC, 0, 2),
            cute.group_modes(gC_epi, 0, 2),
        )
        return bSG_sC, bSG_gC

    @staticmethod
    def _get_tma_atom_kind(
        atom_sm_cnt: cutlass.Int32, mcast: cutlass.Boolean
    ) -> cpasync.CopyBulkTensorTileG2SMulticastOp | cpasync.CopyBulkTensorTileG2SOp:
        if atom_sm_cnt == 2 and mcast:
            return cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        elif atom_sm_cnt == 2 and not mcast:
            return cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        elif atom_sm_cnt == 1 and mcast:
            return cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.ONE)
        elif atom_sm_cnt == 1 and not mcast:
            return cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        raise ValueError(f"Invalid atom_sm_cnt: {atom_sm_cnt} and {mcast}")
