"""Keyed chunk-tree root of a device-length prefix of a u32 buffer (CuTe DSL).

``tensor_hash`` shapes its tree from a host-known byte length. The MoE routing
table's length is known only on the device (tile-fill picks pad routes there,
and the marker slots sort past the routed prefix), so this path reads the word
count from device memory and sizes its launches by the buffer's capacity
alone, which keeps it replayable under CUDA graphs. Digest, launches and
buffer contract: ``tensor_hash_prefix`` below.
"""

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Uint32

from .._utils._arch import Arch, require_arch
from .._utils._compile import make_fake_stream, make_fake_tensor, single_flight_compile
from .._utils._stream import get_stream
from .._utils._validation import require_disjoint_writes, require_tensor
from ._blake3 import (
    CHAINING_VALUE_SIZE,
    CHAINING_VALUE_SIZE_U32,
    CHUNK_END,
    CHUNK_START,
    KEYED_HASH,
    MSG_BLOCK_SIZE,
    MSG_BLOCK_SIZE_U32,
    ROOT,
    compress_msg_block,
)
from ._compute_blake_mt_kernel import _mt_group_leaves
from ._merkle_host import MAX_CHUNK_SIZE, MIN_CHUNK_SIZE, supported_chunk_sizes
from ._merkle_tree_utils import compute_blake_mt, compute_perfect_mt

_LEAF_THREADS = 128
_GROUP_LEAVES = 1024
_SUPPORTED_ARCHS = (Arch.SM90, Arch.SM100, Arch.SM120)


def _max_leaves(capacity_words: int, chunk_size: int) -> int:
    return -(-capacity_words * 4 // chunk_size)


def tensor_hash_prefix_scratchpad_bytes(capacity_words: int, chunk_size: int) -> int:
    """Scratchpad bytes for a ``capacity_words`` buffer: one 32-byte slot per
    leaf, then one per group of ``_GROUP_LEAVES`` leaves."""
    leaves = _max_leaves(capacity_words, chunk_size)
    return (leaves + -(-leaves // _GROUP_LEAVES)) * CHAINING_VALUE_SIZE


@cute.jit
def _u32_view(tensor, size):
    return cute.make_tensor(cute.recast_ptr(tensor.iterator, dtype=Uint32), cute.make_layout(size))


@cute.jit
def _reduce(mSrc, first, count, mDst, slot, rKey, sLeaves, tid, consider_root: cutlass.Constexpr):
    """BLAKE3 subtree root of ``count`` (``<= _GROUP_LEAVES``) chaining values
    starting at slot ``first`` of ``mSrc``, written to slot ``slot`` of ``mDst``."""
    src = _u32_view(mSrc, (first + count) * CHAINING_VALUE_SIZE_U32)
    if tid < count:
        for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
            sLeaves[i, tid] = src[(first + tid) * CHAINING_VALUE_SIZE_U32 + i]
    cute.arch.barrier()
    if (count & (count - 1)) == 0:
        compute_perfect_mt(sLeaves, count, rKey, tid, consider_root)
    else:
        compute_blake_mt(sLeaves, count, rKey, tid, consider_root)
    cute.arch.barrier()
    if tid < CHAINING_VALUE_SIZE_U32:
        dst = _u32_view(mDst, (slot + 1) * CHAINING_VALUE_SIZE_U32)
        dst[slot * CHAINING_VALUE_SIZE_U32 + tid] = sLeaves[tid, 0]


@cute.jit
def _load_key(mKey):
    key = _u32_view(mKey, CHAINING_VALUE_SIZE_U32)
    rKey = cute.make_rmem_tensor(CHAINING_VALUE_SIZE_U32, Uint32)
    for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
        rKey[i] = key[i]
    return rKey


@cute.jit
def _blob_prefix_leaves(mCount, blob, capacity, words_per_chunk: cutlass.Constexpr[int]):
    """``(leaves, words)`` of row ``blob``'s prefix in a ``(blobs, capacity)``
    buffer: its word count ``mCount[blob]`` clamped into ``[0, capacity]``, and
    at least one leaf."""
    words = cutlass.min(cutlass.max(mCount[blob], Int32(0)), capacity)
    return cutlass.max(cute.ceil_div(words, words_per_chunk), Int32(1)), words


@cute.jit
def _load_block(data, first, base, words, rDst):
    """One message block of words ``[base, base + 16)``, zero past ``words``."""
    for i in cutlass.range_constexpr(MSG_BLOCK_SIZE_U32):
        rDst[i] = Uint32(0)
        if base + i < words:
            rDst[i] = data[first + base + i]


@cute.jit
def _chunk_value(
    mData, mKey, blob, capacity, chunk, leaves, words, chunk_size: cutlass.Constexpr[int]
):
    """Chaining value of row ``blob``'s chunk ``chunk``; ROOT on its last
    block when the prefix is a single chunk."""
    words_per_chunk = chunk_size // 4
    blocks = chunk_size // MSG_BLOCK_SIZE
    first = blob * capacity
    data = _u32_view(mData, first + capacity)
    rCV = _load_key(mKey)
    rBlock = cute.make_rmem_tensor(MSG_BLOCK_SIZE_U32, Uint32)
    rNext = cute.make_rmem_tensor(MSG_BLOCK_SIZE_U32, Uint32)
    root_flag = (leaves == 1).to(Uint32) * ROOT
    _load_block(data, first, chunk * words_per_chunk, words, rNext)
    for block in cutlass.range(blocks, unroll=1):
        for i in cutlass.range_constexpr(MSG_BLOCK_SIZE_U32):
            rBlock[i] = rNext[i]
        # The next block's loads are in flight while this one compresses.
        if block + 1 < blocks:
            base = chunk * words_per_chunk + (block + 1) * MSG_BLOCK_SIZE_U32
            _load_block(data, first, base, words, rNext)
        is_last = (block == blocks - 1).to(Uint32)
        flags = (
            Uint32(KEYED_HASH)
            | ((block == 0).to(Uint32) * CHUNK_START)
            | (is_last * CHUNK_END)
            | (is_last * root_flag)
        )
        compress_msg_block(rBlock, rCV, Uint32(chunk), flags)
    return rCV


@cute.kernel
def _leaf_kernel(mData, mCount, mKey, mLeaves, capacity, chunk_size: cutlass.Constexpr[int]):
    """Chaining value of leaf ``blockIdx * _LEAF_THREADS + threadIdx``; a
    single-leaf prefix sets ROOT on that leaf's last 64-byte message block."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    leaves, words = _blob_prefix_leaves(mCount, Int32(0), capacity, chunk_size // 4)
    chunk = bid * _LEAF_THREADS + tid
    if chunk < leaves:
        rCV = _chunk_value(mData, mKey, Int32(0), capacity, chunk, leaves, words, chunk_size)
        out = _u32_view(mLeaves, leaves * CHAINING_VALUE_SIZE_U32)
        for i in cutlass.range_constexpr(CHAINING_VALUE_SIZE_U32):
            out[chunk * CHAINING_VALUE_SIZE_U32 + i] = rCV[i]


@cute.kernel
def _group_kernel(
    mLeaves, mCount, mKey, mGroups, mRoot, capacity, chunk_size: cutlass.Constexpr[int]
):
    """Root of leaf group ``blockIdx``. A one-group tree is the digest and is
    written to ``mRoot``; a wider tree writes the group chaining value."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    leaves, _ = _blob_prefix_leaves(mCount, Int32(0), capacity, chunk_size // 4)
    groups = cute.ceil_div(leaves, _GROUP_LEAVES)
    sLeaves = _mt_group_leaves(_GROUP_LEAVES)
    if bid < groups:
        rKey = _load_key(mKey)
        first = bid * _GROUP_LEAVES
        count = cutlass.min(leaves - first, Int32(_GROUP_LEAVES))
        if groups == 1:
            _reduce(mLeaves, first, count, mRoot, Int32(0), rKey, sLeaves, tid, True)
        else:
            _reduce(mLeaves, first, count, mGroups, bid, rKey, sLeaves, tid, False)


@cute.kernel
def _final_kernel(mCount, mKey, mGroups, mRoot, capacity, chunk_size: cutlass.Constexpr[int]):
    """Fold the group roots into ``mRoot`` when more than one group is live."""
    tid, _, _ = cute.arch.thread_idx()
    leaves, _ = _blob_prefix_leaves(mCount, Int32(0), capacity, chunk_size // 4)
    groups = cute.ceil_div(leaves, _GROUP_LEAVES)
    sLeaves = _mt_group_leaves(_GROUP_LEAVES)
    if groups > 1:
        _reduce(mGroups, Int32(0), groups, mRoot, Int32(0), _load_key(mKey), sLeaves, tid, True)


@cute.jit
def _prefix_hash_jit(
    mData: cute.Tensor,
    mCount: cute.Tensor,
    mKey: cute.Tensor,
    mLeaves: cute.Tensor,
    mGroups: cute.Tensor,
    mRoot: cute.Tensor,
    capacity: Int32,
    stream: cuda_drv.CUstream,
    chunk_size: cutlass.Constexpr[int],
    multi_group: cutlass.Constexpr[bool],
):
    max_leaves = cute.ceil_div(capacity, chunk_size // 4)
    _leaf_kernel(mData, mCount, mKey, mLeaves, capacity, chunk_size).launch(
        grid=[cute.ceil_div(max_leaves, _LEAF_THREADS), 1, 1],
        block=[_LEAF_THREADS, 1, 1],
        stream=stream,
    )
    _group_kernel(mLeaves, mCount, mKey, mGroups, mRoot, capacity, chunk_size).launch(
        grid=[cute.ceil_div(max_leaves, _GROUP_LEAVES), 1, 1],
        block=[_GROUP_LEAVES, 1, 1],
        stream=stream,
    )
    # The count is device-side, so a buffer that can span groups must keep this
    # launch in a captured graph. It writes ``mRoot`` only when more than one
    # group is live. A buffer that cannot exceed one group never launches it:
    # the group kernel already wrote the digest.
    if cutlass.const_expr(multi_group):
        _final_kernel(mCount, mKey, mGroups, mRoot, capacity, chunk_size).launch(
            grid=[1, 1, 1], block=[_GROUP_LEAVES, 1, 1], stream=stream
        )


@single_flight_compile
def _compile(capability: tuple, chunk_size: int, multi_group: bool):
    del capability  # keys the cache per device architecture
    words = make_fake_tensor(cutlass.Int32, (cute.sym_int64(),), leading_dim=0)
    return cute.compile(
        _prefix_hash_jit,
        words,
        make_fake_tensor(cutlass.Int32, (1,), leading_dim=0),
        make_fake_tensor(cutlass.Int32, (CHAINING_VALUE_SIZE_U32,), leading_dim=0),
        make_fake_tensor(cutlass.Int32, (cute.sym_int64(),), leading_dim=0),
        make_fake_tensor(cutlass.Int32, (cute.sym_int64(),), leading_dim=0),
        make_fake_tensor(cutlass.Int32, (CHAINING_VALUE_SIZE_U32,), leading_dim=0),
        Int32(1),
        make_fake_stream(),
        chunk_size=chunk_size,
        multi_group=multi_group,
        options="--enable-tvm-ffi",
    )


def tensor_hash_prefix(
    data: torch.Tensor,
    num_words: torch.Tensor,
    key: torch.Tensor,
    root: torch.Tensor,
    roots: torch.Tensor,
    *,
    chunk_size: int,
) -> None:
    """Hash the first ``num_words[0]`` u32 words of ``data`` zero-padded to
    whole ``chunk_size``-byte leaves, as ``tensor_hash`` hashes that prefix,
    and write the 32-byte digest to ``root``.

    ``data`` is a flat int32 buffer, ``num_words`` a ``(1,)`` int32 device
    count clamped into ``[0, data.numel()]`` (never read on the host), ``key``
    the 32-byte uint8 key, ``roots`` a ``tensor_hash_prefix_scratchpad_bytes``
    workspace. The group or final kernel writes ``root`` directly. A buffer
    of at most one leaf group does not launch the final fold. The launch
    shapes depend on ``data.numel()`` only.
    """
    require_arch("tensor_hash_prefix", data.device, *_SUPPORTED_ARCHS)
    if type(chunk_size) is not int or chunk_size not in supported_chunk_sizes():
        raise ValueError(
            f"chunk_size must be a multiple of {MSG_BLOCK_SIZE} in "
            f"[{MIN_CHUNK_SIZE}, {MAX_CHUNK_SIZE}]"
        )
    capacity = data.numel()
    if capacity == 0:
        raise ValueError("data must hold at least one word")
    if _max_leaves(capacity, chunk_size) > _GROUP_LEAVES**2:
        raise ValueError(
            f"data spans more than {_GROUP_LEAVES**2} leaves of {chunk_size} bytes; "
            "the final fold is one CTA with a thread per group root"
        )
    device = data.device
    require_tensor("data", data, dtype=torch.int32, shape=(capacity,), device=device, alignment=4)
    require_tensor(
        "num_words", num_words, dtype=torch.int32, shape=(1,), device=device, alignment=4
    )
    require_tensor(
        "key", key, dtype=torch.uint8, shape=(CHAINING_VALUE_SIZE,), device=device, alignment=4
    )
    require_tensor(
        "root",
        root,
        dtype=torch.uint8,
        shape=(CHAINING_VALUE_SIZE,),
        device=device,
        alignment=4,
    )
    leaves = _max_leaves(capacity, chunk_size)
    need = tensor_hash_prefix_scratchpad_bytes(capacity, chunk_size)
    require_tensor("roots", roots, dtype=torch.uint8, device=device, alignment=4)
    if roots.numel() < need:
        raise ValueError(f"roots must hold at least {need} bytes, got {roots.numel()}")
    require_disjoint_writes(
        [("roots", roots[:need]), ("root", root)],
        [("data", data), ("num_words", num_words), ("key", key)],
    )
    words = roots[:need].view(torch.int32)
    split = leaves * CHAINING_VALUE_SIZE_U32
    _compile(torch.cuda.get_device_capability(device), chunk_size, leaves > _GROUP_LEAVES)(
        data,
        num_words,
        key.view(torch.int32),
        words[:split],
        words[split:],
        root.view(torch.int32),
        Int32(capacity),
        get_stream(device.index),
    )
