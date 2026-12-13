"""The decode commitment's routing role: MoE ``HR || HO`` in the same grid.

The routing blobs (``Rflat`` and the offsets ``O``, rows of one ``(2,
capacity)`` int32 buffer, lengths read on the device) hash exactly as
``tensor_hash_prefix`` hashes them -- keyed chunk trees at the launch's leaf
size over each prefix zero-padded to whole leaves -- but on CTAs at the front
of the decode grid, so their serial tree overlaps the plane hash instead of
running as its own launches before it.

Each routing CTA hashes ``THREADS_PER_CTA`` leaves of one blob (a thread per
leaf). A blob that fits one CTA folds right there in shared memory; a larger
one goes through the workspace and its last CTA to arrive folds it: in shared
memory up to two leaves per thread, else level by level in the workspace
(threads strided over the pairs, levels ping-ponging between two buffers),
each perfect subtree's root kept as it completes, then the subtree roots
folded right to left -- BLAKE3's left-balanced tree.

Each blob's closing CTA joins the activation-plane arrival counter after
publishing its root. The last publisher finalizes ``HR || HO`` and the A
commitment without waiting for any unscheduled CTA.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32

from ._blake3 import CHAINING_VALUE_SIZE_U32, FLAGS_INNER_NODE, FLAGS_ROOT, compress_msg_block
from ._merkle_tree_utils import compute_blake_mt, compute_perfect_mt
from ._prefix_hash import _blob_prefix_leaves, _chunk_value, _load_key, _u32_view

ROUTE_BLOBS = 2  # Rflat, then the offsets O
_THREADS = 128  # the decode grid's CTA size: one leaf per thread
# A blob's leaves fit 2**_MAX_LEVELS: one subtree root slot per level.
_MAX_LEVELS = 16
# Two arrival counters plus padding keep the tree buffers 16-byte aligned.
_COUNTER_WORDS = 2 * ROUTE_BLOBS


def route_leaves(capacity_words: int, leaf_bytes: int) -> int:
    """Leaf capacity of one routing blob."""
    return -(-capacity_words * 4 // leaf_bytes)


def route_ctas(capacity_words: int, leaf_bytes: int) -> int:
    """Routing CTAs at the front of the decode grid (0 without routing)."""
    if not capacity_words:
        return 0
    return ROUTE_BLOBS * -(-route_leaves(capacity_words, leaf_bytes) // _THREADS)


def _blob_words(capacity_words: int, leaf_bytes: int) -> int:
    """Per-blob workspace: two level buffers, then one root slot per level."""
    return (2 * route_leaves(capacity_words, leaf_bytes) + _MAX_LEVELS) * CHAINING_VALUE_SIZE_U32


def route_workspace_words(capacity_words: int, leaf_bytes: int) -> int:
    """u32 words: zero-initialized arrival counters, alignment padding, then
    both blobs' trees. Each blob's closing CTA resets its counter."""
    return _COUNTER_WORDS + ROUTE_BLOBS * _blob_words(capacity_words, leaf_bytes)


@cute.jit
def _copy_cv(dst, dst_slot, src, src_slot, tidx: Int32):
    if tidx < CHAINING_VALUE_SIZE_U32:
        dst[dst_slot * CHAINING_VALUE_SIZE_U32 + tidx] = src[
            src_slot * CHAINING_VALUE_SIZE_U32 + tidx
        ]


@cute.jit
def _parent(rKey, left, left_slot, right, right_slot, flags):
    """Keyed BLAKE3 parent of the chaining values in slots ``left_slot`` of
    ``left`` and ``right_slot`` of ``right`` (global memory or registers)."""
    rChunk = cute.make_rmem_tensor(2 * CHAINING_VALUE_SIZE_U32, Uint32)
    rCV = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32, Uint32)
    for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
        rChunk[i] = left[left_slot * CHAINING_VALUE_SIZE_U32 + i]
        rChunk[i + CHAINING_VALUE_SIZE_U32] = right[right_slot * CHAINING_VALUE_SIZE_U32 + i]
        rCV[i] = rKey[i]
    compress_msg_block(rChunk, rCV, Uint32(0), flags)
    return rCV


@cute.jit
def _blob_root(ws, base, leaves: Int32, max_leaves: cutlass.Constexpr[int], rKey, mOut, blob, tidx):  # noqa: C901
    """Blob ``blob``'s root from its ``leaves`` chaining values at slot 0 of
    its first level buffer (a lone leaf is already ROOT-hashed), into
    ``mOut[blob]``. Slots count chaining values from ``base``: the two level
    buffers, then one subtree-root slot per level."""
    view = _u32_view(ws, base + (2 * max_leaves + _MAX_LEVELS) * CHAINING_VALUE_SIZE_U32)
    tree = cute.make_tensor(
        view.iterator + base,
        cute.make_layout((2 * max_leaves + _MAX_LEVELS) * CHAINING_VALUE_SIZE_U32),
    )
    sub0: cutlass.Constexpr = 2 * max_leaves
    if leaves == 1:
        _copy_cv(mOut, blob, tree, 0, tidx)
    else:
        top = Int32(0)
        for b in cutlass.range_constexpr(_MAX_LEVELS):
            if (leaves >> b) != 0:
                top = Int32(b)
        perfect = (leaves & (leaves - 1)) == 0
        # Level by level: the nodes of every unfinished perfect subtree stay
        # contiguous (their offsets are multiples of the level's width), and a
        # level's odd last node is the root of the subtree that just finished.
        # Levels alternate between the two buffers (slot 0 / ``max_leaves``).
        src = Int32(0)
        level = Int32(1)
        while level <= top:
            dst = Int32(max_leaves) - src
            below = leaves >> (level - 1)
            if below & 1:
                _copy_cv(tree, sub0 + level - 1, tree, src + below - 1, tidx)
            pairs = below >> 1
            for q in cutlass.range(tidx, pairs, _THREADS, unroll=1):
                flags = Uint32(FLAGS_INNER_NODE)
                if pairs == 1 and perfect:
                    flags = Uint32(FLAGS_ROOT)
                rCV = _parent(rKey, tree, src + 2 * q, tree, src + 2 * q + 1, flags)
                for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
                    tree[(dst + q) * CHAINING_VALUE_SIZE_U32 + i] = rCV[i]
            cute.arch.barrier()
            src = dst
            level = level + 1
        if perfect:
            _copy_cv(mOut, blob, tree, src, tidx)
        else:
            _copy_cv(tree, sub0 + top, tree, src, tidx)
            cute.arch.barrier()
            # Right to left over the set bits: the smallest subtree first.
            if tidx == 0:
                low = Int32(0)
                for b in cutlass.range_constexpr(_MAX_LEVELS - 1, -1, -1):
                    if (leaves >> b) & 1:
                        low = Int32(b)
                running = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32, Uint32)
                for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
                    running[i] = tree[(sub0 + low) * CHAINING_VALUE_SIZE_U32 + i]
                for b in cutlass.range_constexpr(1, _MAX_LEVELS):
                    if b > low and (leaves >> b) & 1:
                        flags = Uint32(FLAGS_INNER_NODE)
                        if b == top:
                            flags = Uint32(FLAGS_ROOT)
                        rCV = _parent(rKey, tree, sub0 + b, running, 0, flags)
                        for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
                            running[i] = rCV[i]
                for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
                    mOut[blob * CHAINING_VALUE_SIZE_U32 + i] = running[i]
    cute.arch.barrier()


@cute.jit
def _fold_staged(sFold, leaves: Int32, rKey, mOut, blob, tidx: Int32):
    """Blob ``blob``'s root from its ``leaves`` chaining values staged in the
    columns of ``sFold`` (a lone leaf is already ROOT-hashed)."""
    if leaves > 1:
        if (leaves & (leaves - 1)) == 0:
            compute_perfect_mt(sFold, leaves, rKey, tidx, True)
        else:
            compute_blake_mt(sFold, leaves, rKey, tidx, True)
    cute.arch.barrier()
    if tidx < CHAINING_VALUE_SIZE_U32:
        mOut[blob * CHAINING_VALUE_SIZE_U32 + tidx] = sFold[tidx, 0]


@cute.jit
def _release_root():
    """Publish this CTA's root before joining the common arrival counter."""
    cute.arch.fence_acq_rel_gpu()
    cute.arch.barrier()


@cute.jit
def acquire_roots():
    """Acquire published routing roots after the common arrival counter closes."""
    cute.arch.barrier()
    cute.arch.fence_acq_rel_gpu()


@cute.jit
def route_cta(  # noqa: C901
    mBlobs: cute.Tensor,
    mWords: cute.Tensor,
    mKey: cute.Tensor,
    mWs: cute.Tensor,
    mOut: cute.Tensor,
    sClose,
    sStage,
    tidx: Int32,
    rbid: Int32,
    capacity_words: cutlass.Constexpr[int],
    leaf_bytes: cutlass.Constexpr[int],
    stage_words: cutlass.Constexpr[int],
):
    """Routing CTA ``rbid``: its blob's leaves; the blob's last CTA folds the
    blob's tree into ``mOut[blob]`` (``HR || HO``, 16 words). A blob that fits
    one CTA folds where it hashed: no workspace round trip, fence or counter.
    Folds of up to ``2 * _THREADS`` leaves run in shared memory, staged in the
    plane CTAs' ``sStage`` buffer (unused by routing CTAs)."""
    max_leaves: cutlass.Constexpr = route_leaves(capacity_words, leaf_bytes)
    per_blob: cutlass.Constexpr = -(-max_leaves // _THREADS)
    blob_words: cutlass.Constexpr = _blob_words(capacity_words, leaf_bytes)
    words_per_leaf: cutlass.Constexpr = leaf_bytes // 4
    # compute_blake_mt folds at most two leaves per thread.
    fold_cols: cutlass.Constexpr = min(2 * _THREADS, stage_words // CHAINING_VALUE_SIZE_U32)
    blob = rbid // per_blob
    chunk = (rbid - blob * per_blob) * _THREADS + tidx
    capacity = Int32(capacity_words)
    leaves, words = _blob_prefix_leaves(mWords, blob, capacity, words_per_leaf)
    rKey = _load_key(mKey)
    sFold = cute.make_tensor(
        sStage.iterator,
        cute.make_layout((CHAINING_VALUE_SIZE_U32, fold_cols), stride=(1, CHAINING_VALUE_SIZE_U32)),
    )
    if cutlass.const_expr(per_blob == 1):
        if chunk < leaves:
            rCV = _chunk_value(mBlobs, mKey, blob, capacity, chunk, leaves, words, leaf_bytes)
            for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
                sFold[i, chunk] = rCV[i]
        cute.arch.barrier()
        _fold_staged(sFold, leaves, rKey, mOut, blob, tidx)
        if tidx == 0:
            sClose[0] = Int32(1)
        _release_root()
    else:
        base = _COUNTER_WORDS + blob * blob_words
        ws = _u32_view(mWs, _COUNTER_WORDS + ROUTE_BLOBS * blob_words)
        if chunk < leaves:
            rCV = _chunk_value(mBlobs, mKey, blob, capacity, chunk, leaves, words, leaf_bytes)
            for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
                ws[base + chunk * CHAINING_VALUE_SIZE_U32 + i] = rCV[i]
        # Every thread's leaf is visible GPU-wide before the CTA arrives.
        cute.arch.fence_acq_rel_gpu()
        cute.arch.barrier()
        if tidx == 0:
            arrivals = mWs.iterator + blob
            old = cute.arch.atomic_add(arrivals, Int32(1), sem="acq_rel", scope="gpu")
            is_closer = old == per_blob - 1
            sClose[0] = is_closer.to(Int32)
            if is_closer:
                cute.arch.store(arrivals, Int32(0), sem="relaxed", scope="gpu")
        cute.arch.barrier()
        if sClose[0] != 0:
            cute.arch.fence_acq_rel_gpu()
            if leaves <= fold_cols:
                for c in cutlass.range(tidx, leaves, _THREADS, unroll=1):
                    for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
                        sFold[i, c] = ws[base + c * CHAINING_VALUE_SIZE_U32 + i]
                cute.arch.barrier()
                _fold_staged(sFold, leaves, rKey, mOut, blob, tidx)
            else:
                _blob_root(mWs, base, leaves, max_leaves, rKey, mOut, blob, tidx)
            _release_root()
