"""Single-grid activation hashing, block statistics, and v4 transcript finalization."""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float32, Int32, Uint32
from cutlass.cute.nvgpu import cpasync

from ._blake3 import (
    CHAINING_VALUE_SIZE_U32,
    CHUNK_END,
    CHUNK_START,
    FLAGS_INNER_NODE,
    FLAGS_ROOT,
    KEYED_HASH,
    MSG_BLOCK_SIZE,
    MSG_BLOCK_SIZE_U32,
    ROOT,
)
from ._blake3_lanes import (
    DUO_LANES,
    QUAD_CLAMP,
    QUAD_LANES,
    _duo_pick,
    _quad_lane_mask,
    _quad_pick,
    compress_duo_unrolled,
    compress_quad_rolled,
    compress_quad_unrolled,
)
from ._blake3_ops import SINGLE_BLOCK_KEYED_FLAGS, compress_rolled
from ._block_stats import _STATS_CODE_BYTES, _UNIT_CODE_WORDS, _msg_block_stats, _pairwise_sum
from ._decode_route import ROUTE_BLOBS, acquire_roots, route_cta, route_ctas
from ._finalize_kernel import (
    _JACKPOT_LABEL,
    _NOISE_LINE_LABEL,
    _SEED_A_KEY,
    LABEL_JACKPOT,
    LABEL_NOISE_LINE,
    P_A_BYTES,
    P_A_MOE_BYTES,
    _last_block_bytes,
)

THREADS_PER_CTA = 128
_QUADS_PER_CTA = THREADS_PER_CTA // QUAD_LANES
_MIN_LEAVES_PER_CTA = _QUADS_PER_CTA
_MAX_LEAVES_PER_CTA = 2 * _QUADS_PER_CTA
# Grid size up to which a slice stays at the narrowest (one leaf per quad)
# width; past it, wider slices halve the CTAs. A tuning threshold, not a
# device property: the digest is the same at any width.
_QUAD_GRID_LIMIT = 148
_VEC_WORDS = 4
_VEC_BITS = _VEC_WORDS * 32
_SCALE_WORDS_PER_MSG_BLOCK = MSG_BLOCK_SIZE_U32 // _UNIT_CODE_WORDS


@dataclass(frozen=True)
class LeafPlan:
    """How the kernel hashes its leaves (a compile-time parameter).

    ``leaf_bytes`` is the Merkle leaf (a cert-v4 chunk: 128, 256 or 512 bytes,
    so a 512-code statistics block holds whole leaves). ``lanes`` is the
    threads per leaf: ``4`` (128-byte leaves) hashes on quads, widened to
    duos once the quad grid would pass ``_QUAD_GRID_LIMIT`` CTAs; ``2`` hashes
    every leaf on a duo; ``1`` hashes one leaf per thread through the rolled
    compression and folds each leaf pair in-warp before the CTA tree.

    ``preload`` loads the whole leaf from shared memory into registers before
    its first compression, so no load waits between compressions; otherwise
    each 64-byte block is read at its step. Preloading unrolls the leaf's
    blocks (static register slices) and is used for two-block (128-byte)
    leaves; longer leaves stay rolled.
    """

    leaf_bytes: int = 128
    lanes: int = 4
    preload: bool = True

    def __post_init__(self) -> None:
        if self.leaf_bytes not in (128, 256, 512):
            raise ValueError(f"leaf_bytes must be 128, 256 or 512, got {self.leaf_bytes}")
        if self.lanes not in (4, 2, 1) or (self.lanes == 4 and self.leaf_bytes != 128):
            raise ValueError(f"lanes {self.lanes} cannot hash {self.leaf_bytes}-byte leaves")
        if self.preload and (self.lanes == 1 or self.msg_blocks != 2):
            raise ValueError(
                f"preload needs 128-byte leaves on quads or duos, got {self.leaf_bytes}"
                f" bytes with lanes={self.lanes}"
            )
        if not self.preload and self.lanes == 4:
            raise ValueError("quads always preload; use lanes=2 for per-step reads")

    @property
    def msg_blocks(self) -> int:
        return self.leaf_bytes // MSG_BLOCK_SIZE

    @property
    def words(self) -> int:
        return self.leaf_bytes // 4

    @property
    def chunks(self) -> int:
        return self.words // _VEC_WORDS

    @property
    def stats_leaves(self) -> int:
        return _STATS_CODE_BYTES // self.leaf_bytes


def plane_ctas(num_leaves: int, slice_size: int) -> int:
    return -(-num_leaves // slice_size)


def leaves_per_cta(plan: LeafPlan, codes_leaves: int, scales_leaves: int) -> int:
    """One leaf per thread (``lanes=1``), 64-leaf duos (``lanes=2``), or 32-leaf
    quads (``lanes=4``) widened to 64-leaf duos once the hash grid exceeds
    ``_QUAD_GRID_LIMIT`` CTAs."""
    if plan.lanes == 1:
        return THREADS_PER_CTA
    if plan.lanes == 2:
        return _MAX_LEAVES_PER_CTA
    slice_size = _MIN_LEAVES_PER_CTA
    while slice_size < _MAX_LEAVES_PER_CTA:
        wider = 2 * slice_size
        hash_ctas = plane_ctas(codes_leaves, slice_size) + plane_ctas(scales_leaves, slice_size)
        if (
            hash_ctas <= _QUAD_GRID_LIMIT
            or codes_leaves % wider
            or scales_leaves % wider
            or (scales_leaves // wider < 2)
        ):
            break
        slice_size = wider
    return slice_size


def cta_tree_levels(slice_size: int) -> int:
    return slice_size.bit_length() - 1


def threads_per_leaf(slice_size: int) -> int:
    return max(1, THREADS_PER_CTA // slice_size)


def stage_passes(plan: LeafPlan, slice_size: int) -> int:
    return slice_size * plan.chunks // THREADS_PER_CTA


def stage_words(plan: LeafPlan, slice_size: int) -> int:
    return slice_size * plan.words


def stats_ctas(plan: LeafPlan, codes_leaves: int) -> int:
    return -(-(codes_leaves // plan.stats_leaves) // THREADS_PER_CTA)


def grid_ctas(plan: LeafPlan, codes_leaves: int, scales_leaves: int) -> int:
    slice_size = leaves_per_cta(plan, codes_leaves, scales_leaves)
    return (
        plane_ctas(codes_leaves, slice_size)
        + plane_ctas(scales_leaves, slice_size)
        + stats_ctas(plan, codes_leaves)
    )


@cute.jit
def _load_tiles(mSrc: cute.Tensor, rDst, tile0: Int32, n_tiles: cutlass.Constexpr[int]):
    for i in cutlass.range_constexpr(n_tiles):
        cute.autovec_copy(
            cute.local_tile(mSrc, (_VEC_WORDS,), (tile0 + i,)),
            cute.local_tile(rDst, (_VEC_WORDS,), (i,)),
        )


def _plane_words(plan, mPlane: cute.Tensor, max_leaves: cutlass.Constexpr[int]) -> cute.Tensor:
    return cute.make_tensor(
        cute.recast_ptr(mPlane.iterator, dtype=Uint32),
        cute.make_layout(max_leaves * plan.words),
    )


def _stage_chunk(plan, leaf_local, sub):
    """Rotate 16-byte chunks by leaf index to distribute shared-memory banks."""
    return leaf_local * plan.chunks + (sub + leaf_local) % plan.chunks


@cute.jit
def _load_leaf_chunks(
    plan: cutlass.Constexpr,
    mWords: cute.Tensor,
    sStage,
    base_chunk: Int32,
    tidx: Int32,
    chunks: Int32,
    passes: cutlass.Constexpr[int],
):
    """Each warp stages the same contiguous leaf slab its teams consume."""
    atom = cute.make_copy_atom(cpasync.CopyG2SOp(), Uint32, num_bits_per_copy=_VEC_BITS)
    slab = passes * cute.arch.WARP_SIZE
    warp_base = tidx // cute.arch.WARP_SIZE * slab + tidx % cute.arch.WARP_SIZE
    for p in cutlass.range_constexpr(passes):
        chunk = warp_base + p * cute.arch.WARP_SIZE
        leaf_local = chunk // plan.chunks
        sub = chunk % plan.chunks
        if chunk < chunks:
            cute.copy(
                atom,
                cute.local_tile(mWords, (_VEC_WORDS,), (base_chunk + chunk,)),
                cute.local_tile(sStage, (_VEC_WORDS,), (_stage_chunk(plan, leaf_local, sub),)),
            )


@cute.jit
def _stage_leaves(
    plan: cutlass.Constexpr,
    mCodes: cute.Tensor,
    mScales: cute.Tensor,
    sStage,
    base_chunk: Int32,
    tidx: Int32,
    chunks: Int32,
    is_codes,
    max_leaves: cutlass.Constexpr[int],
    passes: cutlass.Constexpr[int],
):
    if is_codes:
        _load_leaf_chunks(
            plan, _plane_words(plan, mCodes, max_leaves), sStage, base_chunk, tidx, chunks, passes
        )
    else:
        _load_leaf_chunks(
            plan, _plane_words(plan, mScales, max_leaves), sStage, base_chunk, tidx, chunks, passes
        )
    cute.arch.cp_async_commit_group()


@cute.jit
def _await_leaves():
    """Every read belongs to this warp: the async wait needs only a warp join."""
    cute.arch.cp_async_wait_group(0)
    cute.arch.sync_warp()


@cute.jit
def _read_leaf(plan: cutlass.Constexpr, sStage, leaf_local: Int32):
    rLeaf = cute.make_rmem_tensor(plan.words, Uint32)
    for s in cutlass.range_constexpr(plan.chunks):
        cute.autovec_copy(
            cute.local_tile(sStage, (_VEC_WORDS,), (_stage_chunk(plan, leaf_local, Int32(s)),)),
            cute.local_tile(rLeaf, (_VEC_WORDS,), (s,)),
        )
    return rLeaf


@cute.jit
def _stats_cta(
    plan: cutlass.Constexpr,
    mCodes: cute.Tensor,
    mScales: cute.Tensor,
    mStats: cute.Tensor,
    tidx: Int32,
    local_bid: Int32,
    codes_leaves: cutlass.Constexpr[int],
):
    """One thread per 512-code block, with the generic balanced summation order."""
    n_leaf_tiles: cutlass.Constexpr = plan.words // _VEC_WORDS
    msg_blocks: cutlass.Constexpr = plan.msg_blocks
    stats_leaves: cutlass.Constexpr = plan.stats_leaves
    mCodesVec = _plane_words(plan, mCodes, codes_leaves)
    mScalesVec = cute.make_tensor(
        cute.recast_ptr(mScales.iterator, dtype=Uint32),
        cute.make_layout(codes_leaves * msg_blocks * _SCALE_WORDS_PER_MSG_BLOCK),
    )
    block = local_bid * THREADS_PER_CTA + tidx
    if block < codes_leaves // stats_leaves:
        sums = []
        absmax = Float32(0.0)
        for lf in cutlass.range_constexpr(stats_leaves):
            leaf = block * stats_leaves + lf
            rLeaf = cute.make_rmem_tensor(plan.words, Uint32)
            rScaleWords = cute.make_rmem_tensor(msg_blocks * _SCALE_WORDS_PER_MSG_BLOCK, Uint32)
            _load_tiles(mCodesVec, rLeaf, leaf * n_leaf_tiles, n_leaf_tiles)
            _load_tiles(mScalesVec, rScaleWords, leaf * msg_blocks, msg_blocks)
            for msg in cutlass.range_constexpr(msg_blocks):
                rChunk = cute.make_rmem_tensor(MSG_BLOCK_SIZE_U32, Uint32)
                rScales = cute.make_rmem_tensor(_SCALE_WORDS_PER_MSG_BLOCK, Uint32)
                for i in cutlass.range_constexpr(MSG_BLOCK_SIZE_U32):
                    rChunk[i] = rLeaf[msg * MSG_BLOCK_SIZE_U32 + i]
                for i in cutlass.range_constexpr(_SCALE_WORDS_PER_MSG_BLOCK):
                    rScales[i] = rScaleWords[msg * _SCALE_WORDS_PER_MSG_BLOCK + i]
                msg_ssq, msg_max = _msg_block_stats(rChunk, rScales, MSG_BLOCK_SIZE_U32)
                sums.append(msg_ssq)
                absmax = cute.arch.fmax(absmax, msg_max)
        rSt = cute.make_rmem_tensor(2, Float32)
        rSt[0] = _pairwise_sum(sums)
        rSt[1] = absmax.to(cutlass.BFloat16).to(Float32)
        cute.autovec_copy(rSt, cute.local_tile(mStats, (2,), (block,)))


@cute.jit
def _quad_tree_levels(sLeaves, rKey, tidx: Int32, live_in: Int32, levels: cutlass.Constexpr[int]):
    """The CTA's Merkle tree above its leaf columns (shared by every leaf
    plan): ``levels`` levels, each parent compression on a quad
    (four lanes) through shared memory. Hoists each quad's parent columns; all
    threads reach both level barriers."""
    quad = tidx // QUAD_LANES
    lane = tidx % QUAD_LANES
    max_pairs: cutlass.Constexpr = 1 << max(levels - 1, 0)
    src0 = Int32(0)
    if quad < max_pairs:
        src0 = 2 * quad
    live = live_in
    for _level in cutlass.range(levels, unroll=1):
        num_pairs = live >> 1
        active = quad < num_pairs
        rChunk = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32 * 2, Uint32)
        for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
            rChunk[i] = sLeaves[i, src0]
            rChunk[i + CHAINING_VALUE_SIZE_U32] = sLeaves[i, src0 + 1]
        cute.arch.barrier()
        if cute.arch.vote_ballot_sync(active) != 0:
            out = compress_quad_unrolled(
                [rKey[i] for i in range(CHAINING_VALUE_SIZE_U32)],
                [rChunk[i] for i in range(MSG_BLOCK_SIZE_U32)],
                Uint32(0),
                MSG_BLOCK_SIZE,
                Uint32(FLAGS_INNER_NODE),
                lane,
            )
            if active:
                sLeaves[lane, quad] = out[0]
                sLeaves[lane + QUAD_LANES, quad] = out[1]
        cute.arch.barrier()
        live = live >> 1


@cute.jit
def _quad_leaf_blocks(
    plan: cutlass.Constexpr,
    sLeaves,
    rKey,
    sStage,
    tidx: Int32,
    leaf: Int32,
    col: Int32,
    num_leaves: Int32,
):
    """Hash one 128-byte leaf per quad (quads always preload): two lanes'
    chaining words each, written after the last block."""
    lane = tidx % QUAD_LANES
    active = leaf < num_leaves
    counter = Uint32(leaf)
    sel = (_quad_lane_mask(lane, 1), _quad_lane_mask(lane, 3), _quad_lane_mask(lane, 7))
    cv0 = _quad_pick(rKey[0], rKey[1], rKey[2], rKey[3], sel)
    cv1 = _quad_pick(rKey[4], rKey[5], rKey[6], rKey[7], sel)
    rLeaf = _read_leaf(plan, sStage, col)
    for step in cutlass.range_constexpr(plan.msg_blocks):
        out = compress_quad_unrolled(
            [cv0, cv1],
            _block_words(plan, sStage, rLeaf, col, step),
            counter,
            MSG_BLOCK_SIZE,
            _block_flags(plan, step),
            lane,
        )
        cv0 = out[0]
        cv1 = out[1]
    if active:
        sLeaves[lane, col] = cv0
        sLeaves[lane + QUAD_LANES, col] = cv1


@cute.jit
def _read_block(plan: cutlass.Constexpr, sStage, leaf_local: Int32, blk):
    """The 16 words of 64-byte block ``blk`` of a staged leaf: the per-step
    read for the leaves not preloaded into registers (256 / 512 bytes)."""
    per_blk: cutlass.Constexpr = MSG_BLOCK_SIZE_U32 // _VEC_WORDS
    rBlk = cute.make_rmem_tensor(MSG_BLOCK_SIZE_U32, Uint32)
    for s in cutlass.range_constexpr(per_blk):
        cute.autovec_copy(
            cute.local_tile(
                sStage, (_VEC_WORDS,), (_stage_chunk(plan, leaf_local, blk * per_blk + s),)
            ),
            cute.local_tile(rBlk, (_VEC_WORDS,), (s,)),
        )
    return rBlk


def _block_words(plan, sStage, rLeaf, leaf_local, step):
    """Block ``step``'s 16 words: a static slice of the preloaded leaf, or a
    shared-memory read at its (possibly dynamic) step."""
    if cutlass.const_expr(plan.preload):
        return [rLeaf[step * MSG_BLOCK_SIZE_U32 + i] for i in range(MSG_BLOCK_SIZE_U32)]
    rBlk = _read_block(plan, sStage, leaf_local, step)
    return [rBlk[i] for i in range(MSG_BLOCK_SIZE_U32)]


def _block_flags(plan, step):
    """KEYED_HASH | CHUNK_START on block 0 | CHUNK_END on the leaf's last
    block: constant for an unrolled (Python int) step, computed otherwise."""
    if isinstance(step, int):
        first_flag = CHUNK_START if step == 0 else 0
        last_flag = CHUNK_END if step == plan.msg_blocks - 1 else 0
        return Uint32(KEYED_HASH | first_flag | last_flag)
    first = (step == 0).to(Uint32)
    last = (step == plan.msg_blocks - 1).to(Uint32)
    return Uint32(KEYED_HASH) | first * Uint32(CHUNK_START) | last * Uint32(CHUNK_END)


@cute.jit
def _duo_leaf_blocks(
    plan: cutlass.Constexpr,
    sLeaves,
    rKey,
    sStage,
    tidx: Int32,
    leaf: Int32,
    col: Int32,
    num_leaves: Int32,
):
    """Hash one leaf per duo: four chaining words per lane, written after the
    last block. ``plan.preload`` loads the leaf into registers first and
    unrolls its two blocks; otherwise a rolled loop reads each block at its
    step (longer leaves stay rolled)."""
    lane = tidx % DUO_LANES
    row = DUO_LANES * lane
    half: cutlass.Constexpr = CHAINING_VALUE_SIZE_U32 // 2
    active = leaf < num_leaves
    counter = Uint32(leaf)
    pick = _quad_lane_mask(lane, 1)
    cv0 = _duo_pick(rKey[0], rKey[2], pick)
    cv1 = _duo_pick(rKey[1], rKey[3], pick)
    cv2 = _duo_pick(rKey[4], rKey[6], pick)
    cv3 = _duo_pick(rKey[5], rKey[7], pick)
    if cutlass.const_expr(plan.preload):
        rLeaf = _read_leaf(plan, sStage, col)
        for step in cutlass.range_constexpr(plan.msg_blocks):
            out = _duo_block(plan, [cv0, cv1, cv2, cv3], sStage, rLeaf, col, step, counter, lane)
            cv0 = out[0]
            cv1 = out[1]
            cv2 = out[2]
            cv3 = out[3]
    else:
        for step in cutlass.range(plan.msg_blocks, unroll=1):
            out = _duo_block(plan, [cv0, cv1, cv2, cv3], sStage, None, col, step, counter, lane)
            cv0 = out[0]
            cv1 = out[1]
            cv2 = out[2]
            cv3 = out[3]
    if active:
        sLeaves[row, col] = cv0
        sLeaves[row + 1, col] = cv1
        sLeaves[half + row, col] = cv2
        sLeaves[half + row + 1, col] = cv3


def _duo_block(plan, cv, sStage, rLeaf, col, step, counter, lane):
    """Compress block ``step`` of a duo's leaf (both load strategies)."""
    words = _block_words(plan, sStage, rLeaf, col, step)
    return compress_duo_unrolled(cv, words, counter, MSG_BLOCK_SIZE, _block_flags(plan, step), lane)


@cute.jit
def _single_leaf_pairs(
    plan: cutlass.Constexpr, sLeaves, rKey, sStage, tidx: Int32, leaf: Int32, num_leaves: Int32
):
    """Each thread hashes leaf ``tidx`` of the slice on one lane (the rolled
    compression: one round body, small code for a kernel that starts with a
    cold instruction cache inside a mining chain), then even threads fold
    their pair -- the odd neighbour's chaining value by shuffle -- into
    column ``tidx // 2``. Slices hold a power of two of leaves, so every live
    leaf has its partner."""
    c0 = rKey[0]
    c1 = rKey[1]
    c2 = rKey[2]
    c3 = rKey[3]
    c4 = rKey[4]
    c5 = rKey[5]
    c6 = rKey[6]
    c7 = rKey[7]
    counter = Uint32(leaf)
    for step in cutlass.range(plan.msg_blocks, unroll=1):
        o = compress_rolled(
            [c0, c1, c2, c3, c4, c5, c6, c7],
            _block_words(plan, sStage, None, tidx, step),
            MSG_BLOCK_SIZE,
            _block_flags(plan, step),
            counter,
        )
        c0 = o[0]
        c1 = o[1]
        c2 = o[2]
        c3 = o[3]
        c4 = o[4]
        c5 = o[5]
        c6 = o[6]
        c7 = o[7]
    cv = [c0, c1, c2, c3, c4, c5, c6, c7]
    lane = tidx % cute.arch.WARP_SIZE
    right = [cute.arch.shuffle_sync(cv[i], lane ^ 1) for i in range(CHAINING_VALUE_SIZE_U32)]
    parent = compress_rolled(
        [rKey[i] for i in range(CHAINING_VALUE_SIZE_U32)],
        cv + right,
        MSG_BLOCK_SIZE,
        FLAGS_INNER_NODE,
    )
    if lane % 2 == 0 and leaf < num_leaves:
        for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
            sLeaves[i, tidx // 2] = parent[i]


@cute.jit
def _hash_cta(
    plan: cutlass.Constexpr,
    mRoots: cute.Tensor,
    sLeaves,
    sStage,
    rKey,
    tidx: Int32,
    leaf: Int32,
    leaf_local: Int32,
    local_bid: Int32,
    num_leaves: Int32,
    roots_slot_base: Int32,
    max_ctas: cutlass.Constexpr[int],
    slice_size: cutlass.Constexpr[int],
):
    """Fold a CTA subtree; thread zero publishes it before its release atomic."""
    live = Int32(slice_size)
    remainder = num_leaves - local_bid * slice_size
    if remainder < live:
        live = remainder
    if cutlass.const_expr(plan.lanes == 1):
        lf = local_bid * slice_size + tidx
        _single_leaf_pairs(plan, sLeaves, rKey, sStage, tidx, lf, num_leaves)
        cute.arch.barrier()
        # The leaf pairs were folded in-warp: live / 2 parents in columns 0..
        _quad_tree_levels(sLeaves, rKey, tidx, live >> 1, cta_tree_levels(slice_size) - 1)
    else:
        if cutlass.const_expr(threads_per_leaf(slice_size) == QUAD_LANES):
            _quad_leaf_blocks(plan, sLeaves, rKey, sStage, tidx, leaf, leaf_local, num_leaves)
        else:
            col = tidx // DUO_LANES
            lf = local_bid * slice_size + col
            _duo_leaf_blocks(plan, sLeaves, rKey, sStage, tidx, lf, col, num_leaves)
        cute.arch.barrier()
        _quad_tree_levels(sLeaves, rKey, tidx, live, cta_tree_levels(slice_size))
    tiles_per_root: cutlass.Constexpr = CHAINING_VALUE_SIZE_U32 // _VEC_WORDS
    if tidx == 0:
        sRoot = cute.make_tensor(sLeaves.iterator, cute.make_layout(CHAINING_VALUE_SIZE_U32))
        mRootsFlat = cute.make_tensor(
            cute.recast_ptr(mRoots.iterator, dtype=Uint32),
            cute.make_layout(max_ctas * CHAINING_VALUE_SIZE_U32),
        )
        slot = roots_slot_base + local_bid
        for t in cutlass.range_constexpr(tiles_per_root):
            cute.autovec_copy(
                cute.local_tile(sRoot, (_VEC_WORDS,), (t,)),
                cute.local_tile(mRootsFlat, (_VEC_WORDS,), (slot * tiles_per_root + t,)),
            )


@cute.jit
def _forest_first_level(
    sLeaves,
    mRootsFlat: cute.Tensor,
    rKey,
    tidx: Int32,
    codes_roots: cutlass.Constexpr[int],
    scales_roots: cutlass.Constexpr[int],
):
    """Compress adjacent published roots directly from global memory."""
    codes_pairs: cutlass.Constexpr = codes_roots // 2
    scales_pairs: cutlass.Constexpr = scales_roots // 2
    quad = tidx // QUAD_LANES
    lane = tidx % QUAD_LANES
    rChunk = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32 * 2, Uint32)
    active = Boolean(False)
    src0 = Int32(0)
    dst = Int32(0)
    is_final = Boolean(False)
    if quad < codes_pairs:
        active = Boolean(True)
        src0 = 2 * quad
        dst = quad
        is_final = Boolean(codes_pairs == 1)
    elif quad - codes_pairs < scales_pairs:
        pair = quad - Int32(codes_pairs)
        active = Boolean(True)
        src0 = Int32(codes_roots) + 2 * pair
        dst = Int32(codes_pairs) + pair
        is_final = Boolean(scales_pairs == 1)
    tiles_per_root: cutlass.Constexpr = CHAINING_VALUE_SIZE_U32 // _VEC_WORDS
    _load_tiles(mRootsFlat, rChunk, src0 * tiles_per_root, 2 * tiles_per_root)
    flags = Uint32(FLAGS_INNER_NODE)
    if is_final:
        flags = Uint32(FLAGS_ROOT)
    if cute.arch.vote_ballot_sync(active) != 0:
        out = compress_quad_rolled(
            [rKey[i] for i in range(CHAINING_VALUE_SIZE_U32)],
            [rChunk[i] for i in range(MSG_BLOCK_SIZE_U32)],
            Uint32(0),
            MSG_BLOCK_SIZE,
            flags,
            lane,
        )
        if active:
            sLeaves[lane, dst] = out[0]
            sLeaves[lane + QUAD_LANES, dst] = out[1]


@cute.jit
def _reduce_root_forest(  # noqa: C901
    sLeaves,
    rKey,
    tidx: Int32,
    codes_roots: cutlass.Constexpr[int],
    scales_roots: cutlass.Constexpr[int],
):
    """Fold both perfect forests together with fixed per-quad column addresses."""
    levels: cutlass.Constexpr = max(codes_roots, scales_roots).bit_length() - 1
    codes_max_pairs: cutlass.Constexpr = codes_roots // 2
    scales_max_pairs: cutlass.Constexpr = scales_roots // 2
    quad = tidx // QUAD_LANES
    lane = tidx % QUAD_LANES
    is_codes_quad = quad < codes_max_pairs
    job = Int32(codes_roots + scales_roots)
    src0 = Int32(0)
    dst = Int32(0)
    if quad < codes_max_pairs:
        job = quad
        src0 = 2 * quad
        dst = quad
    elif quad - codes_max_pairs < scales_max_pairs:
        pair = quad - Int32(codes_max_pairs)
        job = pair
        src0 = Int32(codes_roots) + 2 * pair
        dst = Int32(codes_roots) + pair
    codes_live = Int32(codes_roots)
    scales_live = Int32(scales_roots)
    for _level in cutlass.range(levels, unroll=1):
        rChunk = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32 * 2, Uint32)
        codes_pairs = codes_live >> 1
        scales_pairs = scales_live >> 1
        pairs = scales_pairs
        if is_codes_quad:
            pairs = codes_pairs
        active = job < pairs
        is_final = pairs == 1
        for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
            rChunk[i] = sLeaves[i, src0]
            rChunk[i + CHAINING_VALUE_SIZE_U32] = sLeaves[i, src0 + 1]
        cute.arch.barrier()
        flags = Uint32(FLAGS_INNER_NODE)
        if is_final:
            flags = Uint32(FLAGS_ROOT)
        if cute.arch.vote_ballot_sync(active) != 0:
            out = compress_quad_unrolled(
                [rKey[i] for i in range(CHAINING_VALUE_SIZE_U32)],
                [rChunk[i] for i in range(MSG_BLOCK_SIZE_U32)],
                Uint32(0),
                MSG_BLOCK_SIZE,
                flags,
                lane,
            )
            if active:
                sLeaves[lane, dst] = out[0]
                sLeaves[lane + QUAD_LANES, dst] = out[1]
        cute.arch.barrier()
        if codes_pairs > 0:
            codes_live = codes_pairs
        if scales_pairs > 0:
            scales_live = scales_pairs


def _forest_carry_schedule(codes_roots: int, scales_roots: int):
    codes_live, scales_live = (codes_roots, scales_roots)
    schedule = []
    while codes_live > 1 or scales_live > 1:
        schedule.append((codes_live, scales_live))
        if codes_live > 1:
            codes_live = (codes_live >> 1) + (codes_live & 1)
        if scales_live > 1:
            scales_live = (scales_live >> 1) + (scales_live & 1)
    return schedule


def _forest_fold_slots(codes_roots: int, scales_roots: int) -> int:
    return sum(
        (
            max(1, -(-((c >> 1) + (s >> 1)) // _QUADS_PER_CTA))
            for c, s in _forest_carry_schedule(codes_roots, scales_roots)
        )
    )


def _plane_blocks(num_roots: int) -> list[int]:
    exps = []
    while num_roots:
        exp = num_roots.bit_length() - 1
        exps.append(exp)
        num_roots -= 1 << exp
    return exps


def _forest_block_runs(codes_roots: int, scales_roots: int) -> list[tuple[int, int]]:
    runs = []
    for base, num_roots in ((0, codes_roots), (codes_roots, scales_roots)):
        column = base
        for exp in _plane_blocks(num_roots):
            runs.append((column, exp))
            column += 1 << exp
    runs.sort(key=lambda run: (-run[1], run[0]))
    return runs


def _forest_block_active(runs: list[tuple[int, int]], depth: int) -> list[int]:
    return [sum((1 for _, exp in runs if exp >= depth - slot)) for slot in range(depth)]


def _forest_blocks_fit(codes_roots: int, scales_roots: int) -> bool:
    """Use two perfect blocks per plane only when they need fewer fold slots."""
    if bin(codes_roots).count("1") != 2 or bin(scales_roots).count("1") != 2:
        return False
    runs = _forest_block_runs(codes_roots, scales_roots)
    depth = max((exp for _, exp in runs))
    if depth < 1:
        return False
    for slot, started in enumerate(_forest_block_active(runs, depth)):
        if started * (1 << depth - 1 - slot) > _QUADS_PER_CTA:
            return False
    return depth + 1 < _forest_fold_slots(codes_roots, scales_roots)


def _forest_block_active_packed(runs: list[tuple[int, int]], depth: int) -> int:
    packed = 0
    for slot, started in enumerate(_forest_block_active(runs, depth)):
        packed |= started << 3 * slot
    return packed


def _forest_block_region_cols(codes_roots: int, scales_roots: int) -> int:
    runs = _forest_block_runs(codes_roots, scales_roots)
    return len(runs) << max((exp for _, exp in runs))


def _forest_block_stage_steps(codes_roots: int, scales_roots: int) -> list[tuple[int, int]]:
    runs = _forest_block_runs(codes_roots, scales_roots)
    depth = max((exp for _, exp in runs))
    return sorted(((base, (block << depth) - base) for block, (base, _) in enumerate(runs)))


def _forest_block_combine(codes_roots: int, scales_roots: int):
    runs = _forest_block_runs(codes_roots, scales_roots)
    depth = max((exp for _, exp in runs))
    bases = {base: block << depth for block, (base, _) in enumerate(runs)}
    codes_far = 1 << _plane_blocks(codes_roots)[0]
    scales_far = codes_roots + (1 << _plane_blocks(scales_roots)[0])
    return (
        (bases[0], bases[codes_far], bases[0]),
        (bases[codes_roots], bases[scales_far], bases[codes_roots]),
    )


def _ragged_root_cols(codes_roots: int, scales_roots: int) -> tuple[int, int]:
    if _forest_blocks_fit(codes_roots, scales_roots):
        codes_combine, scales_combine = _forest_block_combine(codes_roots, scales_roots)
        return (codes_combine[2], scales_combine[2])
    return (0, codes_roots)


def commit_smem_bytes(plan: LeafPlan, codes_leaves: int, scales_leaves: int) -> int:
    """Shared memory one CTA allocates (``decode_commit_kernel``'s ``sBuf``,
    ``sClose`` and ``sStage``, with their alignment): the closer stages every
    CTA root, so it grows with the grid and caps the sizes a plan can take."""
    slice_size = leaves_per_cta(plan, codes_leaves, scales_leaves)
    roots = commit_smem_cols(plan, codes_leaves, scales_leaves) * CHAINING_VALUE_SIZE_U32 * 4
    close = -(-(roots + 4) // 16) * 16
    return close + stage_words(plan, slice_size) * 4


def commit_smem_cols(plan: LeafPlan, codes_leaves: int, scales_leaves: int) -> int:
    slice_size = leaves_per_cta(plan, codes_leaves, scales_leaves)
    codes_ctas = plane_ctas(codes_leaves, slice_size)
    scales_ctas = plane_ctas(scales_leaves, slice_size)
    cols = max(slice_size, codes_ctas + scales_ctas)
    if _forest_blocks_fit(codes_ctas, scales_ctas):
        cols = max(cols, _forest_block_region_cols(codes_ctas, scales_ctas))
    return cols


@cute.jit
def _stage_block_roots(
    sLeaves,
    mRootsView: cute.Tensor,
    tidx: Int32,
    codes_roots: cutlass.Constexpr[int],
    scales_roots: cutlass.Constexpr[int],
):
    num_roots: cutlass.Constexpr = codes_roots + scales_roots
    steps: cutlass.Constexpr = _forest_block_stage_steps(codes_roots, scales_roots)
    stage_passes: cutlass.Constexpr = -(-num_roots // THREADS_PER_CTA)
    for p in cutlass.range_constexpr(stage_passes):
        col = tidx + p * THREADS_PER_CTA
        if col < num_roots:
            off = Int32(steps[0][1])
            for threshold, delta in steps[1:]:
                if col >= threshold:
                    off = Int32(delta)
            dst = col + off
            for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
                sLeaves[i, dst] = mRootsView[i, col]


@cute.jit
def _stage_published_roots(
    sLeaves, mRootsView: cute.Tensor, tidx: Int32, num_roots: cutlass.Constexpr[int]
):
    stage_passes: cutlass.Constexpr = -(-num_roots // THREADS_PER_CTA)
    for p in cutlass.range_constexpr(stage_passes):
        col = tidx + p * THREADS_PER_CTA
        if col < num_roots:
            for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
                sLeaves[i, col] = mRootsView[i, col]


@cute.jit
def _fold_forest_pair_carry(  # noqa: C901
    sLeaves,
    rKey,
    tidx: Int32,
    codes_roots: cutlass.Constexpr[int],
    scales_roots: cutlass.Constexpr[int],
):
    """Flatten levels and passes; promote odd tails only after a level's last pass."""
    slots: cutlass.Constexpr = _forest_fold_slots(codes_roots, scales_roots)
    quad = tidx // QUAD_LANES
    lane = tidx % QUAD_LANES
    row = tidx % CHAINING_VALUE_SIZE_U32
    codes_live = Int32(codes_roots)
    scales_live = Int32(scales_roots)
    p = Int32(0)
    for _slot in cutlass.range(slots, unroll=1):
        codes_pairs = codes_live >> 1
        scales_pairs = scales_live >> 1
        jobs = codes_pairs + scales_pairs
        last_pass = (p + 1) * _QUADS_PER_CTA >= jobs
        codes_root_level = codes_live == 2
        scales_root_level = scales_live == 2
        rChunk = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32 * 2, Uint32)
        job = p * _QUADS_PER_CTA + quad
        active = Boolean(False)
        src0 = Int32(0)
        dst = Int32(0)
        is_final = Boolean(False)
        if job < codes_pairs:
            active = Boolean(True)
            src0 = 2 * job
            dst = job
            is_final = codes_root_level
        elif job - codes_pairs < scales_pairs:
            pair = job - codes_pairs
            active = Boolean(True)
            src0 = codes_roots + 2 * pair
            dst = codes_roots + pair
            is_final = scales_root_level
        for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
            rChunk[i] = sLeaves[i, src0]
            rChunk[i + CHAINING_VALUE_SIZE_U32] = sLeaves[i, src0 + 1]
        cute.arch.barrier()
        flags = Uint32(FLAGS_INNER_NODE)
        if is_final:
            flags = Uint32(FLAGS_ROOT)
        if cute.arch.vote_ballot_sync(active) != 0:
            out = compress_quad_unrolled(
                [rKey[i] for i in range(CHAINING_VALUE_SIZE_U32)],
                [rChunk[i] for i in range(MSG_BLOCK_SIZE_U32)],
                Uint32(0),
                MSG_BLOCK_SIZE,
                flags,
                lane,
            )
            if active:
                sLeaves[lane, dst] = out[0]
                sLeaves[lane + QUAD_LANES, dst] = out[1]
        if tidx < 2 * CHAINING_VALUE_SIZE_U32:
            carry = Boolean(False)
            carry_dst = Int32(0)
            carry_src = Int32(0)
            if tidx < CHAINING_VALUE_SIZE_U32:
                carry_dst = codes_pairs
                carry_src = codes_live - 1
                if codes_live > 1:
                    carry = codes_live & 1 != 0
            else:
                carry_dst = codes_roots + scales_pairs
                carry_src = codes_roots + scales_live - 1
                if scales_live > 1:
                    carry = scales_live & 1 != 0
            word = sLeaves[row, carry_src]
            if last_pass:  # noqa: SIM102
                if carry:
                    sLeaves[row, carry_dst] = word
        cute.arch.barrier()
        p_next = p + 1
        codes_next = codes_live
        scales_next = scales_live
        if last_pass:
            p_next = Int32(0)
            if codes_live > 1:
                codes_next = codes_pairs + (codes_live & 1)
            if scales_live > 1:
                scales_next = scales_pairs + (scales_live & 1)
        p = p_next
        codes_live = codes_next
        scales_live = scales_next


@cute.jit
def _fold_forest_blocks(
    sLeaves,
    rKey,
    tidx: Int32,
    codes_roots: cutlass.Constexpr[int],
    scales_roots: cutlass.Constexpr[int],
):
    """Stagger perfect blocks into aligned regions, then combine each plane."""
    runs: cutlass.Constexpr = _forest_block_runs(codes_roots, scales_roots)
    depth: cutlass.Constexpr = max((exp for _, exp in runs))
    slots: cutlass.Constexpr = depth + 1
    active_packed: cutlass.Constexpr = _forest_block_active_packed(runs, depth)
    block_mask: cutlass.Constexpr = len(runs) - 1
    combine: cutlass.Constexpr = _forest_block_combine(codes_roots, scales_roots)
    quad = tidx // QUAD_LANES
    lane = tidx % QUAD_LANES
    comb_active = quad < 2
    comb_src0 = Int32(combine[0][0])
    comb_src1 = Int32(combine[0][1])
    comb_dst = Int32(combine[0][2])
    if quad == 1:
        comb_src0 = Int32(combine[1][0])
        comb_src1 = Int32(combine[1][1])
        comb_dst = Int32(combine[1][2])
    shift = Int32(depth - 1)
    job_mask = Int32((1 << depth - 1) - 1)
    started = Int32(active_packed)
    for slot in cutlass.range(slots, unroll=1):
        block = quad >> shift
        job = quad & job_mask
        region = (block & block_mask) << depth
        active = block < started & 7
        src0 = region + 2 * job
        src1 = src0 + 1
        dst = region + job
        is_final = Boolean(False)
        if slot == slots - 1:
            active = comb_active
            src0 = comb_src0
            src1 = comb_src1
            dst = comb_dst
            is_final = Boolean(True)
        rChunk = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32 * 2, Uint32)
        for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
            rChunk[i] = sLeaves[i, src0]
            rChunk[i + CHAINING_VALUE_SIZE_U32] = sLeaves[i, src1]
        cute.arch.barrier()
        flags = Uint32(FLAGS_INNER_NODE)
        if is_final:
            flags = Uint32(FLAGS_ROOT)
        if cute.arch.vote_ballot_sync(active) != 0:
            out = compress_quad_unrolled(
                [rKey[i] for i in range(CHAINING_VALUE_SIZE_U32)],
                [rChunk[i] for i in range(MSG_BLOCK_SIZE_U32)],
                Uint32(0),
                MSG_BLOCK_SIZE,
                flags,
                lane,
            )
            if active:
                sLeaves[lane, dst] = out[0]
                sLeaves[lane + QUAD_LANES, dst] = out[1]
        cute.arch.barrier()
        shift_next = shift - 1
        if shift_next < 0:
            shift_next = Int32(0)
        shift = shift_next
        job_mask = job_mask >> 1
        started = started >> 3


@cute.jit
def _finalize_commitment(  # noqa: C901
    rKey,
    rRootCodes,
    rRootScales,
    rSeedB,
    rRouting,
    mAKeys: cute.Tensor,
    tidx: Int32,
    p_a: cutlass.Constexpr,
):
    """Run v4's dependent steps; the last two subkeys run in parallel.

    Dense seedA is two blocks (``HA || seedB``, ``keyA || pA``). MoE
    (``rRouting`` = ``HR || HO``) is three: ``HA || HR``, ``HO || seedB``,
    ``keyA || pA`` with the 11-byte ``pA``.
    """
    moe: cutlass.Constexpr = rRouting is not None
    close_step: cutlass.Constexpr = 3 if moe else 2
    if cutlass.const_expr(moe):
        block0_tail = rRouting
        p_a_bytes: cutlass.Constexpr = P_A_MOE_BYTES
    else:
        block0_tail = rSeedB
        p_a_bytes: cutlass.Constexpr = P_A_BYTES
    quad = tidx // QUAD_LANES
    lane = tidx % QUAD_LANES
    is_noise = quad == 0
    label = [
        Uint32(_NOISE_LINE_LABEL[i]) if is_noise else Uint32(_JACKPOT_LABEL[i])
        for i in range(MSG_BLOCK_SIZE_U32)
    ]
    label_len = Uint32(len(LABEL_NOISE_LINE)) if is_noise else Uint32(len(LABEL_JACKPOT))
    sel = (_quad_lane_mask(lane, 1), _quad_lane_mask(lane, 3), _quad_lane_mask(lane, 7))
    cv0 = _quad_pick(rKey[0], rKey[1], rKey[2], rKey[3], sel)
    cv1 = _quad_pick(rKey[4], rKey[5], rKey[6], rKey[7], sel)
    m0 = rRootCodes[0]
    m1 = rRootCodes[1]
    m2 = rRootCodes[2]
    m3 = rRootCodes[3]
    m4 = rRootCodes[4]
    m5 = rRootCodes[5]
    m6 = rRootCodes[6]
    m7 = rRootCodes[7]
    m8 = rRootScales[0]
    m9 = rRootScales[1]
    m10 = rRootScales[2]
    m11 = rRootScales[3]
    m12 = rRootScales[4]
    m13 = rRootScales[5]
    m14 = rRootScales[6]
    m15 = rRootScales[7]
    blen = Uint32(MSG_BLOCK_SIZE)
    flags = Uint32(SINGLE_BLOCK_KEYED_FLAGS)
    # Named locals keep carried words in registers; every warp reaches the shuffles.
    for step in cutlass.range(close_step + 2, unroll=1):
        out = compress_quad_unrolled(
            [cv0, cv1],
            [m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15],
            Uint32(0),
            blen,
            flags,
            lane,
        )
        if step == close_step:  # noqa: SIM102
            if quad == 0:
                mAKeys[lane] = out[0]
                mAKeys[lane + QUAD_LANES] = out[1]
        if step == close_step + 1:  # noqa: SIM102
            if quad < 2:
                dst = CHAINING_VALUE_SIZE_U32 * (quad + 1) + lane
                mAKeys[dst] = out[0]
                mAKeys[dst + QUAD_LANES] = out[1]
        if step == 0:
            value = [
                cute.arch.shuffle_sync(
                    out[i // QUAD_LANES], Int32(i % QUAD_LANES), mask_and_clamp=QUAD_CLAMP
                )
                for i in range(CHAINING_VALUE_SIZE_U32)
            ]
            cv0 = _quad_pick(*[Uint32(_SEED_A_KEY[i]) for i in range(4)], sel)
            cv1 = _quad_pick(*[Uint32(_SEED_A_KEY[i]) for i in range(4, 8)], sel)
            m0 = value[0]
            m1 = value[1]
            m2 = value[2]
            m3 = value[3]
            m4 = value[4]
            m5 = value[5]
            m6 = value[6]
            m7 = value[7]
            m8 = block0_tail[0]
            m9 = block0_tail[1]
            m10 = block0_tail[2]
            m11 = block0_tail[3]
            m12 = block0_tail[4]
            m13 = block0_tail[5]
            m14 = block0_tail[6]
            m15 = block0_tail[7]
            blen = Uint32(MSG_BLOCK_SIZE)
            flags = Uint32(CHUNK_START | KEYED_HASH)
        elif step == close_step - 1:
            cv0 = out[0]
            cv1 = out[1]
            m0 = rKey[0]
            m1 = rKey[1]
            m2 = rKey[2]
            m3 = rKey[3]
            m4 = rKey[4]
            m5 = rKey[5]
            m6 = rKey[6]
            m7 = rKey[7]
            m8 = Uint32(p_a[0])
            m9 = Uint32(p_a[1])
            m10 = Uint32(p_a[2])
            m11 = Uint32(p_a[3])
            m12 = Uint32(0)
            m13 = Uint32(0)
            m14 = Uint32(0)
            m15 = Uint32(0)
            blen = Uint32(_last_block_bytes(p_a_bytes))
            flags = Uint32(CHUNK_END | ROOT | KEYED_HASH)
        else:
            cv0 = out[0]
            cv1 = out[1]
            m0 = label[0]
            m1 = label[1]
            m2 = label[2]
            m3 = label[3]
            m4 = label[4]
            m5 = label[5]
            m6 = label[6]
            m7 = label[7]
            m8 = label[8]
            m9 = label[9]
            m10 = label[10]
            m11 = label[11]
            m12 = label[12]
            m13 = label[13]
            m14 = label[14]
            m15 = label[15]
            blen = label_len
            flags = Uint32(SINGLE_BLOCK_KEYED_FLAGS)
            if cutlass.const_expr(moe):  # noqa: SIM102
                if step == 1:
                    m0 = rRouting[8]
                    m1 = rRouting[9]
                    m2 = rRouting[10]
                    m3 = rRouting[11]
                    m4 = rRouting[12]
                    m5 = rRouting[13]
                    m6 = rRouting[14]
                    m7 = rRouting[15]
                    m8 = rSeedB[0]
                    m9 = rSeedB[1]
                    m10 = rSeedB[2]
                    m11 = rSeedB[3]
                    m12 = rSeedB[4]
                    m13 = rSeedB[5]
                    m14 = rSeedB[6]
                    m15 = rSeedB[7]
                    blen = Uint32(MSG_BLOCK_SIZE)
                    flags = Uint32(KEYED_HASH)


@cute.jit
def _commit_cta(  # noqa: C901
    plan: cutlass.Constexpr,
    mCodes: cute.Tensor,
    mScales: cute.Tensor,
    mKey: cute.Tensor,
    mRoots: cute.Tensor,
    sLeaves,
    sStage,
    tidx: Int32,
    bidx: Int32,
    codes_leaves: cutlass.Constexpr[int],
    scales_leaves: cutlass.Constexpr[int],
):
    """Hash and publish one activation-plane subtree."""
    slice_size: cutlass.Constexpr = leaves_per_cta(plan, codes_leaves, scales_leaves)
    codes_ctas: cutlass.Constexpr = plane_ctas(codes_leaves, slice_size)
    scales_ctas: cutlass.Constexpr = plane_ctas(scales_leaves, slice_size)
    hash_ctas: cutlass.Constexpr = codes_ctas + scales_ctas
    is_codes = bidx < codes_ctas
    local_bid = bidx
    if not is_codes:
        local_bid = bidx - codes_ctas
    num_leaves = Int32(codes_leaves)
    slot_base = Int32(0)
    if not is_codes:
        num_leaves = Int32(scales_leaves)
        slot_base = Int32(codes_ctas)
    leaf_local = tidx // QUAD_LANES
    leaf_base = local_bid * slice_size
    leaf = leaf_base + leaf_local
    live_leaves = Int32(slice_size)
    if num_leaves - leaf_base < live_leaves:
        live_leaves = num_leaves - leaf_base
    _stage_leaves(
        plan,
        mCodes,
        mScales,
        sStage,
        leaf_base * plan.chunks,
        tidx,
        live_leaves * plan.chunks,
        is_codes,
        max(codes_leaves, scales_leaves),
        stage_passes(plan, slice_size),
    )
    rKey = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32, Uint32)
    mKeyWords = cute.make_tensor(
        cute.recast_ptr(mKey.iterator, dtype=Uint32), cute.make_layout(CHAINING_VALUE_SIZE_U32)
    )
    for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
        rKey[i] = mKeyWords[i]
    _await_leaves()
    _hash_cta(
        plan,
        mRoots,
        sLeaves,
        sStage,
        rKey,
        tidx,
        leaf,
        leaf_local,
        local_bid,
        num_leaves,
        slot_base,
        hash_ctas,
        slice_size,
    )


@cute.jit
def _arrive_and_finalize(  # noqa: C901
    mKey,
    mSeedB,
    mRoots,
    mRootCodes,
    mRootScales,
    mAKeys,
    mCounter,
    mRouting,
    mRouteWs,
    sLeaves,
    sClose,
    tidx,
    codes_ctas: cutlass.Constexpr[int],
    scales_ctas: cutlass.Constexpr[int],
    publishers: cutlass.Constexpr[int],
    p_a: cutlass.Constexpr,
):
    """The last plane or routing-root publisher finalizes; no CTA waits."""
    hash_ctas: cutlass.Constexpr = codes_ctas + scales_ctas
    # The same thread publishes the root and releases it through this atomic.
    if tidx == 0:
        old = cute.arch.atomic_add(mCounter.iterator, Int32(1), sem="acq_rel", scope="gpu")
        is_closer = old == publishers - 1
        sClose[0] = is_closer.to(Int32)
        if is_closer:
            # The counter is caller-initialized to zero and reused only on this stream.
            cute.arch.store(mCounter.iterator, Int32(0), sem="relaxed", scope="gpu")
    cute.arch.barrier()
    if sClose[0] != 0:
        rKey = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32, Uint32)
        mKeyWords = cute.make_tensor(
            cute.recast_ptr(mKey.iterator, dtype=Uint32), cute.make_layout(CHAINING_VALUE_SIZE_U32)
        )
        for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
            rKey[i] = mKeyWords[i]
        rSeedB = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32, Uint32)
        for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
            rSeedB[i] = mSeedB[i]
        rRouting = None
        if cutlass.const_expr(mRouteWs is not None):
            acquire_roots()
        if cutlass.const_expr(mRouting is not None):
            rRouting = cute.make_rmem_tensor(2 * CHAINING_VALUE_SIZE_U32, Uint32)
            for i in cutlass.range_constexpr(2 * CHAINING_VALUE_SIZE_U32):
                rRouting[i] = mRouting[i]
        mRootsView = cute.make_tensor(
            cute.recast_ptr(mRoots.iterator, dtype=Uint32),
            cute.make_layout(
                (CHAINING_VALUE_SIZE_U32, hash_ctas), stride=(1, CHAINING_VALUE_SIZE_U32)
            ),
        )
        both_perfect: cutlass.Constexpr = (
            codes_ctas & codes_ctas - 1 == 0 and scales_ctas & scales_ctas - 1 == 0
        )
        forest_fits: cutlass.Constexpr = (
            both_perfect
            and codes_ctas // 2 + scales_ctas // 2 <= _QUADS_PER_CTA
            and (codes_ctas >= 2)
            and (scales_ctas >= 2)
        )
        if cutlass.const_expr(forest_fits):
            mRootsFlat = cute.make_tensor(
                cute.recast_ptr(mRoots.iterator, dtype=Uint32),
                cute.make_layout(hash_ctas * CHAINING_VALUE_SIZE_U32),
            )
            _forest_first_level(sLeaves, mRootsFlat, rKey, tidx, codes_ctas, scales_ctas)
            cute.arch.barrier()
            _reduce_root_forest(sLeaves, rKey, tidx, codes_ctas // 2, scales_ctas // 2)
            rRootCodes = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32, Uint32)
            rRootScales = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32, Uint32)
            for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
                rRootCodes[i] = sLeaves[i, 0]
                rRootScales[i] = sLeaves[i, codes_ctas // 2]
            if tidx < CHAINING_VALUE_SIZE_U32:
                mRootCodes[tidx] = sLeaves[tidx, 0]
                mRootScales[tidx] = sLeaves[tidx, codes_ctas // 2]
        else:
            root_cols: cutlass.Constexpr = _ragged_root_cols(codes_ctas, scales_ctas)
            if cutlass.const_expr(_forest_blocks_fit(codes_ctas, scales_ctas)):
                _stage_block_roots(sLeaves, mRootsView, tidx, codes_ctas, scales_ctas)
                cute.arch.barrier()
                _fold_forest_blocks(sLeaves, rKey, tidx, codes_ctas, scales_ctas)
            else:
                _stage_published_roots(sLeaves, mRootsView, tidx, hash_ctas)
                cute.arch.barrier()
                _fold_forest_pair_carry(sLeaves, rKey, tidx, codes_ctas, scales_ctas)
            rRootCodes = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32, Uint32)
            rRootScales = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32, Uint32)
            for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
                rRootCodes[i] = sLeaves[i, root_cols[0]]
                rRootScales[i] = sLeaves[i, root_cols[1]]
            if tidx < CHAINING_VALUE_SIZE_U32:
                mRootCodes[tidx] = sLeaves[tidx, root_cols[0]]
                mRootScales[tidx] = sLeaves[tidx, root_cols[1]]
        _finalize_commitment(rKey, rRootCodes, rRootScales, rSeedB, rRouting, mAKeys, tidx, p_a)


@cute.kernel
def decode_commit_kernel(
    mCodes: cute.Tensor,
    mScales: cute.Tensor,
    mKey: cute.Tensor,
    mSeedB: cute.Tensor,
    mRoots: cute.Tensor,
    mRootCodes: cute.Tensor,
    mRootScales: cute.Tensor,
    mAKeys: cute.Tensor,
    mStats: cute.Tensor,
    mCounter: cute.Tensor,
    mRouting: cute.Tensor | None,
    mRouteBlobs: cute.Tensor | None,
    mRouteWords: cute.Tensor | None,
    mRouteWs: cute.Tensor | None,
    codes_leaves: cutlass.Constexpr[int],
    scales_leaves: cutlass.Constexpr[int],
    p_a: cutlass.Constexpr,
    plan: cutlass.Constexpr,
    route_capacity: cutlass.Constexpr[int],
):
    """Dispatch hash and statistics roles in one grid on the caller's stream.

    ``mRouting`` is MoE's ``HR || HO`` (16 words), ``None`` for dense.
    ``plan`` (:class:`LeafPlan`) sets the leaf size and lanes per leaf.
    ``route_capacity`` > 0 (MoE) adds the routing role at the front of the
    grid (:mod:`._decode_route`): it hashes ``mRouteBlobs``' two
    ``route_capacity``-word rows (lengths ``mRouteWords``) into ``mRouting``,
    with ``mRouteWs`` its workspace, and the closer finalizes after it.
    """
    slice_size: cutlass.Constexpr = leaves_per_cta(plan, codes_leaves, scales_leaves)
    codes_ctas: cutlass.Constexpr = plane_ctas(codes_leaves, slice_size)
    scales_ctas: cutlass.Constexpr = plane_ctas(scales_leaves, slice_size)
    smem_cols: cutlass.Constexpr = commit_smem_cols(plan, codes_leaves, scales_leaves)
    smem = cutlass.utils.SmemAllocator()
    sBuf = smem.allocate_tensor(
        Uint32, cute.make_layout(smem_cols * CHAINING_VALUE_SIZE_U32), byte_alignment=16
    )
    sLeaves = cute.make_tensor(
        sBuf.iterator,
        cute.make_layout((CHAINING_VALUE_SIZE_U32, smem_cols), stride=(1, CHAINING_VALUE_SIZE_U32)),
    )
    sClose = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=4)
    sStage = smem.allocate_tensor(
        Uint32, cute.make_layout(stage_words(plan, slice_size)), byte_alignment=16
    )
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    hash_ctas: cutlass.Constexpr = codes_ctas + scales_ctas
    route_n: cutlass.Constexpr = route_ctas(route_capacity, plan.leaf_bytes)
    publishes = Int32(0)
    if cutlass.const_expr(route_n > 0):
        if bidx < route_n:
            route_cta(
                mRouteBlobs,
                mRouteWords,
                mKey,
                mRouteWs,
                mRouting,
                sClose,
                sStage,
                tidx,
                bidx,
                route_capacity,
                plan.leaf_bytes,
                stage_words(plan, slice_size),
            )
            publishes = sClose[0]
            cute.arch.barrier()  # Read the role flag before finalize reuses sClose.
        bidx = bidx - route_n
    if bidx < 0:
        pass
    elif bidx >= hash_ctas:
        _stats_cta(plan, mCodes, mScales, mStats, tidx, bidx - hash_ctas, codes_leaves)
    else:
        _commit_cta(
            plan,
            mCodes,
            mScales,
            mKey,
            mRoots,
            sLeaves,
            sStage,
            tidx,
            bidx,
            codes_leaves,
            scales_leaves,
        )
        publishes = Int32(1)
    if publishes != 0:
        _arrive_and_finalize(
            mKey,
            mSeedB,
            mRoots,
            mRootCodes,
            mRootScales,
            mAKeys,
            mCounter,
            mRouting,
            mRouteWs if route_n > 0 else None,
            sLeaves,
            sClose,
            tidx,
            codes_ctas,
            scales_ctas,
            hash_ctas + (ROUTE_BLOBS if route_n > 0 else 0),
            p_a,
        )
