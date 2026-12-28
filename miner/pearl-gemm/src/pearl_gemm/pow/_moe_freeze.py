"""Captured MoE launch epilogue: exact whole-tile accounting and copy-on-hit
freezing of the launch's proof inputs (protocol: the HitSignal FROZEN
words in ``pow/_hit_signal.py``)."""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint32

from .._utils._arch import Arch, require_arch
from .._utils._compile import make_fake_stream, make_fake_tensor, single_flight_compile
from .._utils._stream import get_stream
from .._utils._validation import require_disjoint_writes, require_tensor
from ..protocol_constants import BLOCK_SCALE_GROUP
from ._hit_signal import (
    HIT_PAYLOAD_K_ALIGN,
    LOCK_CLAIMED,
    LOCK_FREEZING,
    LOCK_INSPECTED,
    HitRecordLayout,
    HitSignal,
)

# Plain sys/gpu-scope atomics and fences: one source for every family.
_SUPPORTED_ARCHS = (Arch.SM90, Arch.SM100, Arch.SM120)

# One CTA: the accounting is one warp's reduction, and a freeze copies one
# decode-sized launch at most once per hit.
_THREADS = 256
_COPY_UNROLL = 4
_U32_PER_VEC = 4  # 16-byte vectors
_COMMITMENT_BYTES = 64  # HR || HO
_POW_KEY_WORDS = 8

# What one warp leader saw in the signal.
_UNPUBLISHED = 0  # idle, inspected, or a claim still publishing
_OWNED = 1  # published by this launch (its pow_key)
_FOREIGN = 2  # published by another launch


@dataclass(frozen=True)
class FrozenMoeLaunch:
    """Host copy of one frozen MoE launch."""

    tokens: torch.Tensor  # (cum_m,) int32 routing table
    m_indptr: torch.Tensor  # (experts + 1,) int32 exclusive per-expert prefix
    commitments: bytes  # HR || HO
    codes: torch.Tensor  # (rows, k) int8, unpermuted
    scales: torch.Tensor  # (rows, k // BLOCK_SCALE_GROUP) bf16, unpermuted


def _slot_specs(
    max_rows: int, max_k: int, max_cum_m: int, max_experts: int
) -> dict[str, tuple[int, torch.dtype]]:
    return {
        "codes": (max_rows * max_k, torch.int8),
        "scales": (max_rows * (max_k // BLOCK_SCALE_GROUP), torch.bfloat16),
        "tokens": (max_cum_m, torch.int32),
        "m_indptr": (max_experts + 1, torch.int32),
        "commitments": (_COMMITMENT_BYTES, torch.uint8),
    }


class MoeFreezeSlot:
    """Caller-owned device buffers one frozen MoE launch is copied into, with
    preallocated pinned staging for the consumer's read.

    One slot serves every captured MoE launch on a device: the signal holds
    one record at a time, and only the launch that published it freezes.
    """

    def __init__(
        self,
        max_rows: int,
        max_k: int,
        max_cum_m: int,
        max_experts: int,
        device: torch.device | str | int,
    ) -> None:
        for name, value in (
            ("max_rows", max_rows),
            ("max_k", max_k),
            ("max_cum_m", max_cum_m),
            ("max_experts", max_experts),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        if max_k % HIT_PAYLOAD_K_ALIGN:
            raise ValueError(f"max_k must be divisible by {HIT_PAYLOAD_K_ALIGN}, got {max_k}")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(f"MoeFreezeSlot requires a CUDA device, got {device}")
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.device = device
        self.max_rows, self.max_k = max_rows, max_k
        self.max_cum_m, self.max_experts = max_cum_m, max_experts
        specs = _slot_specs(max_rows, max_k, max_cum_m, max_experts)
        buffers = {
            name: torch.empty(numel, dtype=dtype, device=self.device)
            for name, (numel, dtype) in specs.items()
        }
        self.codes = buffers["codes"]
        self.scales = buffers["scales"]
        self.tokens = buffers["tokens"]
        self.m_indptr = buffers["m_indptr"]
        self.commitments = buffers["commitments"]
        self._buffers = buffers
        self._staging = {
            name: torch.empty(numel, dtype=dtype, pin_memory=True)
            for name, (numel, dtype) in specs.items()
        }
        self._stream = torch.cuda.Stream(device=self.device)

    @staticmethod
    def device_bytes(max_rows: int, max_k: int, max_cum_m: int, max_experts: int) -> int:
        """Device footprint of a slot with these capacities."""
        return sum(
            numel * dtype.itemsize
            for numel, dtype in _slot_specs(max_rows, max_k, max_cum_m, max_experts).values()
        )

    def fits(self, rows: int, k: int, cum_m: int, experts: int) -> bool:
        return (
            rows > 0
            and 0 < k <= self.max_k
            and k % HIT_PAYLOAD_K_ALIGN == 0
            and rows * k <= self.max_rows * self.max_k
            and 0 <= cum_m <= self.max_cum_m
            and 0 < experts <= self.max_experts
        )

    def read(self, rows: int, cum_m: int, experts: int, k: int) -> FrozenMoeLaunch | None:
        """Owned host copy of the frozen launch (None for an impossible shape).

        Only valid while the signal still holds the record that froze it:
        callers go through ``HitSignal.take_owned_hit(moe_slot=...)``.
        """
        if not self.fits(rows, k, cum_m, experts):
            return None
        sizes = {
            "codes": rows * k,
            "scales": rows * (k // BLOCK_SCALE_GROUP),
            "tokens": cum_m,
            "m_indptr": experts + 1,
            "commitments": _COMMITMENT_BYTES,
        }
        host = {}
        with torch.cuda.stream(self._stream):
            for name, buffer in self._buffers.items():
                staging = self._staging[name].narrow(0, 0, sizes[name])
                staging.copy_(buffer.narrow(0, 0, sizes[name]), non_blocking=True)
                host[name] = staging
        self._stream.synchronize()
        return FrozenMoeLaunch(
            tokens=host["tokens"].clone(),
            m_indptr=host["m_indptr"].clone(),
            commitments=host["commitments"].numpy().tobytes(),
            codes=host["codes"].clone().view(rows, k),
            scales=host["scales"].clone().view(rows, k // BLOCK_SCALE_GROUP),
        )


@cute.jit
def _record_owner(record: cute.Tensor, pow_key: cute.Tensor) -> Int32:
    """Whose published record the host-mapped record holds."""
    owner = Int32(_UNPUBLISHED)
    status = cute.arch.load(record.iterator.llvm_ptr, Uint32, sem="acquire", scope="sys")
    if status != Uint32(0):
        match = record[HitRecordLayout.HASH_A] == pow_key[0]
        for i in cutlass.range_constexpr(1, _POW_KEY_WORDS):
            match = match & (record[HitRecordLayout.HASH_A + i] == pow_key[i])
        owner = Int32(_FOREIGN)
        if match:
            owner = Int32(_OWNED)
    return owner


@cute.jit
def _signal_owner(record: cute.Tensor, lock: cute.Tensor, pow_key: cute.Tensor) -> Int32:
    """Whose published record the signal holds; reads the host-mapped record
    only while the latch is claimed and not yet inspected."""
    owner = Int32(_UNPUBLISHED)
    held = cute.arch.load(lock.iterator.llvm_ptr, Int32, sem="relaxed", scope="gpu")
    if held == Int32(LOCK_CLAIMED):
        owner = _record_owner(record, pow_key)
    return owner


@cute.jit
def _lock_cas(lock: cute.Tensor, cmp: int, val: int) -> Int32:
    return cute.arch.atomic_cas(
        ptr=lock.iterator.llvm_ptr,
        cmp=Int32(cmp),
        val=Int32(val),
        sem="acq_rel",
        scope="gpu",
    )


@cute.jit
def _freeze(
    record: cute.Tensor,
    lock: cute.Tensor,
    pow_key: cute.Tensor,
    rows: Uint32,
    cum_m: Uint32,
    experts: Uint32,
):
    """Publish this launch's FROZEN words into the record it owns.

    The CAS to FREEZING is the freeze's claim: the consumer leaves an
    unfrozen record alone while its latch is CLAIMED or FREEZING, and only
    this thread leaves FREEZING. A consumer that took a record before this
    claim has re-armed the latch, so the CAS fails and nothing is written.
    """
    if _lock_cas(lock, LOCK_CLAIMED, LOCK_FREEZING) == Int32(LOCK_CLAIMED):
        # Re-checked under the claim: the latch may have been re-armed and
        # claimed again since this launch's first look.
        if _record_owner(record, pow_key) == Int32(_OWNED):
            record[HitRecordLayout.FROZEN_ROWS] = rows
            record[HitRecordLayout.FROZEN_CUM_M] = cum_m
            record[HitRecordLayout.FROZEN_EXPERTS] = experts
            cute.arch.fence_acq_rel_sys()
            cute.arch.store(
                record.iterator + HitRecordLayout.FROZEN,
                Uint32(1),
                sem="release",
                scope="sys",
            )
            # FROZEN is visible before INSPECTED: the consumer re-reads it
            # after seeing the latch inspected.
            cute.arch.fence_acq_rel_sys()
            if _lock_cas(lock, LOCK_FREEZING, LOCK_INSPECTED) != Int32(LOCK_FREEZING):
                # A reset consumed the record mid-freeze: clear the stale word.
                cute.arch.store(
                    record.iterator + HitRecordLayout.FROZEN,
                    Uint32(0),
                    sem="release",
                    scope="sys",
                )
        else:
            _lock_cas(lock, LOCK_FREEZING, LOCK_CLAIMED)


@cute.jit
def _copy(dst: cute.Tensor, src: cute.Tensor, tidx: Int32):
    for i in cutlass.range(tidx, cute.size(src), _THREADS, unroll=_COPY_UNROLL):
        dst[i] = src[i]


@cute.kernel
def _epilogue_kernel(
    record: cute.Tensor,
    lock: cute.Tensor,
    pow_key: cute.Tensor,
    m_valid: cute.Tensor,
    tile_rows_total: cute.Tensor,
    src_codes: cute.Tensor,
    src_scales: cute.Tensor,
    src_tokens: cute.Tensor,
    src_indptr: cute.Tensor,
    src_commitments: cute.Tensor,
    dst_codes: cute.Tensor,
    dst_scales: cute.Tensor,
    dst_tokens: cute.Tensor,
    dst_indptr: cute.Tensor,
    dst_commitments: cute.Tensor,
    tile_rows: Int32,
    rows: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()

    if warp == 0:
        whole_tiles = Int32(0)
        for e in cutlass.range(lane, cute.size(m_valid), cute.arch.WARP_SIZE):
            whole_tiles = whole_tiles + m_valid[e] // tile_rows
        whole_tiles = cute.arch.warp_reduction_sum(whole_tiles)
        if lane == 0:
            tile_rows_total[0] = tile_rows_total[0] + Int64(whole_tiles) * Int64(tile_rows)

    owner = Int32(_UNPUBLISHED)
    if lane == 0:
        owner = _signal_owner(record, lock, pow_key)
    owner = cute.arch.shuffle_sync(owner, 0)
    if owner == Int32(_OWNED):
        _copy(
            cute.recast_tensor(dst_codes, cutlass.Uint128),
            cute.recast_tensor(src_codes, cutlass.Uint128),
            tidx,
        )
        _copy(
            cute.recast_tensor(dst_scales, cutlass.Uint128),
            cute.recast_tensor(src_scales, cutlass.Uint128),
            tidx,
        )
        _copy(dst_tokens, src_tokens, tidx)
        _copy(dst_indptr, src_indptr, tidx)
        _copy(dst_commitments, src_commitments, tidx)
        # Every thread fences its own slot stores before the barrier, so the
        # leader's FROZEN publication below cannot pass them.
        cute.arch.fence_acq_rel_sys()
    cute.arch.sync_threads()

    if tidx == 0:
        if owner == Int32(_OWNED):
            _freeze(
                record,
                lock,
                pow_key,
                rows.to(Uint32),
                cute.size(src_tokens).to(Uint32),
                cute.size(m_valid).to(Uint32),
            )
        if owner == Int32(_FOREIGN):
            _lock_cas(lock, LOCK_CLAIMED, LOCK_INSPECTED)


@cute.jit
def _epilogue_launch(
    record: cute.Tensor,
    lock: cute.Tensor,
    pow_key: cute.Tensor,
    m_valid: cute.Tensor,
    tile_rows_total: cute.Tensor,
    src_codes: cute.Tensor,
    src_scales: cute.Tensor,
    src_tokens: cute.Tensor,
    src_indptr: cute.Tensor,
    src_commitments: cute.Tensor,
    dst_codes: cute.Tensor,
    dst_scales: cute.Tensor,
    dst_tokens: cute.Tensor,
    dst_indptr: cute.Tensor,
    dst_commitments: cute.Tensor,
    tile_rows: Int32,
    rows: Int32,
    stream,
):
    _epilogue_kernel(
        record,
        lock,
        pow_key,
        m_valid,
        tile_rows_total,
        src_codes,
        src_scales,
        src_tokens,
        src_indptr,
        src_commitments,
        dst_codes,
        dst_scales,
        dst_tokens,
        dst_indptr,
        dst_commitments,
        tile_rows,
        rows,
    ).launch(grid=(1, 1, 1), block=(_THREADS, 1, 1), stream=stream, use_pdl=True)


def _vec_u32_fake():
    return make_fake_tensor(
        cutlass.Uint32, (cute.sym_int64(divisibility=_U32_PER_VEC),), divisibility=_U32_PER_VEC
    )


def _fake(dtype, size=None):
    return make_fake_tensor(dtype, (cute.sym_int64() if size is None else size,))


@single_flight_compile
def _compile(capability: tuple):
    del capability  # device-keyed cache: future capabilities may differ
    return cute.compile(
        _epilogue_launch,
        _fake(cutlass.Uint32, HitRecordLayout.RECORD_WORDS),
        _fake(cutlass.Int32, 1),
        _fake(cutlass.Uint32, _POW_KEY_WORDS),
        _fake(cutlass.Int32),
        _fake(cutlass.Int64, 1),
        _vec_u32_fake(),
        _vec_u32_fake(),
        _fake(cutlass.Int32),
        _fake(cutlass.Int32),
        _fake(cutlass.Uint32, _COMMITMENT_BYTES // 4),
        _vec_u32_fake(),
        _vec_u32_fake(),
        _fake(cutlass.Int32),
        _fake(cutlass.Int32),
        _fake(cutlass.Uint32, _COMMITMENT_BYTES // 4),
        Int32(0),
        Int32(0),
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def moe_launch_epilogue(
    signal: HitSignal,
    pow_key: torch.Tensor,
    *,
    codes: torch.Tensor,
    scales: torch.Tensor,
    tokens: torch.Tensor,
    m_indptr: torch.Tensor,
    m_valid: torch.Tensor,
    commitments: torch.Tensor,
    tile_rows: int,
    tile_rows_total: torch.Tensor,
    slot: MoeFreezeSlot,
) -> None:
    """Enqueue one grouped launch's epilogue, right after the launch.

    Adds the launch's whole lottery tiles (``sum(m_valid // tile_rows) *
    tile_rows`` rows) to ``tile_rows_total``. Then, if the signal holds a
    published record whose ``HASH_A`` is this launch's ``pow_key``, copies the launch's unpermuted planes
    (``codes``, ``scales``) and routing (``tokens``, ``m_indptr``,
    ``commitments``) into ``slot`` and sets the record's ``FROZEN`` words.
    Any published record, frozen or not, moves the latch to
    ``LOCK_INSPECTED``, so later epilogues read only the device latch.

    Capture-safe: no host read, no allocation. Stream order is the contract:
    the epilogue must follow its own launch on the same stream, before any
    later launch can rewrite these tensors. It launches with PDL: it waits
    on its predecessor at entry, and a programmatic dependent successor must
    call ``griddepcontrol.wait`` before touching these tensors.
    """
    device = signal.device
    require_arch("moe_launch_epilogue", device, *_SUPPORTED_ARCHS)
    if type(tile_rows) is not int or tile_rows <= 0:
        raise ValueError(f"tile_rows must be a positive int, got {tile_rows!r}")
    if codes.dim() != 2:
        raise ValueError(f"codes must be (rows, k), got {tuple(codes.shape)}")
    rows, k = codes.shape
    experts = m_valid.numel()
    cum_m = tokens.numel()
    require_tensor("pow_key", pow_key, dtype=torch.uint8, shape=(32,), device=device, alignment=4)
    require_tensor("codes", codes, dtype=torch.int8, device=device, alignment=16)
    require_tensor(
        "scales",
        scales,
        dtype=torch.bfloat16,
        shape=(rows, k // BLOCK_SCALE_GROUP),
        device=device,
        alignment=16,
    )
    require_tensor("tokens", tokens, dtype=torch.int32, shape=(cum_m,), device=device)
    require_tensor("m_valid", m_valid, dtype=torch.int32, shape=(experts,), device=device)
    require_tensor("m_indptr", m_indptr, dtype=torch.int32, shape=(experts + 1,), device=device)
    require_tensor(
        "commitments",
        commitments,
        dtype=torch.uint8,
        shape=(_COMMITMENT_BYTES,),
        device=device,
        alignment=4,
    )
    require_tensor("tile_rows_total", tile_rows_total, dtype=torch.int64, shape=(1,), device=device)
    if slot.device != device:
        raise ValueError(f"slot on {slot.device}, signal on {device}")
    if not slot.fits(rows, k, cum_m, experts):
        raise ValueError(
            f"launch (rows={rows}, k={k}, cum_m={cum_m}, experts={experts}) exceeds the "
            f"slot (max_rows={slot.max_rows}, max_k={slot.max_k}, "
            f"max_cum_m={slot.max_cum_m}, max_experts={slot.max_experts})"
        )
    require_disjoint_writes(
        [
            ("hit_signal.record", signal.record_device_view),
            ("hit_signal.lock", signal.lock),
            ("tile_rows_total", tile_rows_total),
            ("slot.codes", slot.codes),
            ("slot.scales", slot.scales),
            ("slot.tokens", slot.tokens),
            ("slot.m_indptr", slot.m_indptr),
            ("slot.commitments", slot.commitments),
        ],
        [
            ("pow_key", pow_key),
            ("codes", codes),
            ("scales", scales),
            ("tokens", tokens),
            ("m_indptr", m_indptr),
            ("m_valid", m_valid),
            ("commitments", commitments),
        ],
    )

    def u32(t: torch.Tensor) -> torch.Tensor:
        return t.view(torch.uint32).reshape(-1)

    compiled = _compile(torch.cuda.get_device_capability(device))
    compiled(
        signal.record_device_view,
        signal.lock,
        pow_key.view(torch.uint32),
        m_valid,
        tile_rows_total,
        u32(codes),
        u32(scales),
        tokens,
        m_indptr,
        commitments.view(torch.uint32),
        u32(slot.codes),
        u32(slot.scales),
        slot.tokens,
        slot.m_indptr,
        slot.commitments.view(torch.uint32),
        Int32(tile_rows),
        Int32(rows),
        get_stream(device.index or 0),
    )
