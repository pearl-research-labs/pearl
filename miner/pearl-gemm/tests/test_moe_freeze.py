"""Unit tests: the captured MoE launch epilogue (whole-tile accounting and
copy-on-hit freezing into a ``MoeFreezeSlot``) against forged signal states."""

import pytest
import torch
from cuda.bindings import driver as cu

from pearl_gemm import (
    HitRecordLayout,
    HitSignal,
    HitSignalConfig,
    MoeFreezeSlot,
    moe_launch_epilogue,
)
from pearl_gemm.pow import (
    HIT_RECORD_MAGIC_WORDS,
    LOCK_CLAIMED,
    LOCK_FREEZING,
    LOCK_IDLE,
    LOCK_INSPECTED,
)

ROWS, K, EXPERTS, TOP_K = 64, 256, 8, 2
CUM_M = 48 * TOP_K  # fewer routed tokens than padded rows
TILE_ROWS = 4


class _Launch:
    """One grouped launch's epilogue operands, on the device."""

    def __init__(self, seed: int):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.pow_key = torch.randint(0, 256, (32,), dtype=torch.uint8, device="cuda", generator=gen)
        self.codes = torch.randint(
            -127, 128, (ROWS, K), dtype=torch.int8, device="cuda", generator=gen
        )
        self.scales = torch.rand(ROWS, K // 8, device="cuda", generator=gen).to(torch.bfloat16)
        counts = torch.full((EXPERTS,), CUM_M // EXPERTS, dtype=torch.int32)
        counts[0] += 3  # a partial tile on some experts
        counts[1] -= 3
        self.m_valid = counts.cuda()
        self.m_indptr = torch.zeros(EXPERTS + 1, dtype=torch.int32, device="cuda")
        self.m_indptr[1:] = self.m_valid.cumsum(0)
        self.tokens = torch.randint(
            0, 48, (CUM_M,), dtype=torch.int32, device="cuda", generator=gen
        )
        self.commitments = torch.randint(
            0, 256, (64,), dtype=torch.uint8, device="cuda", generator=gen
        )

    def whole_tile_rows(self) -> int:
        return sum(int(c) // TILE_ROWS for c in self.m_valid.tolist()) * TILE_ROWS

    def run(self, signal, slot, total):
        moe_launch_epilogue(
            signal,
            self.pow_key,
            codes=self.codes,
            scales=self.scales,
            tokens=self.tokens,
            m_indptr=self.m_indptr,
            m_valid=self.m_valid,
            commitments=self.commitments,
            tile_rows=TILE_ROWS,
            tile_rows_total=total,
            slot=slot,
        )


def _publish(signal: HitSignal, pow_key: torch.Tensor, status=1):
    """A grouped producer's claim and payload-less publication, forged."""
    signal.lock.fill_(LOCK_CLAIMED)
    torch.cuda.current_stream().synchronize()  # not the device: a gated stream may hold
    record = signal.record
    record[HitRecordLayout.M] = 4
    record[HitRecordLayout.N] = 128
    record[HitRecordLayout.K] = K
    record[HitRecordLayout.LTILE_ROWS] = TILE_ROWS
    record[HitRecordLayout.LTILE_COLS] = 128
    for i, word in enumerate(pow_key.cpu().view(torch.uint32).tolist()):
        record[HitRecordLayout.HASH_A + i] = word
    record[HitRecordLayout.MAGIC] = HIT_RECORD_MAGIC_WORDS[0]
    record[HitRecordLayout.MAGIC + 1] = HIT_RECORD_MAGIC_WORDS[1]
    record[HitRecordLayout.STATUS] = status


@pytest.fixture
def parts():
    signal = HitSignal(HitSignalConfig(max_m=ROWS, max_k=K))
    slot = MoeFreezeSlot(ROWS, K, ROWS * TOP_K, EXPERTS, "cuda")
    total = torch.zeros(1, dtype=torch.int64, device="cuda")
    return signal, slot, total


def test_idle_signal_only_accumulates_whole_tiles(parts):
    signal, slot, total = parts
    launch = _Launch(1)
    for _ in range(3):
        launch.run(signal, slot, total)
    torch.cuda.synchronize()
    assert int(total.item()) == 3 * launch.whole_tile_rows()
    assert int(signal.lock.item()) == LOCK_IDLE
    assert signal.record[HitRecordLayout.FROZEN] == 0


def test_owning_launch_freezes_once_and_the_consumer_reads_it(parts):
    signal, slot, total = parts
    owner, later = _Launch(1), _Launch(2)
    _publish(signal, owner.pow_key)
    owner.run(signal, slot, total)
    later.run(signal, slot, total)  # latch inspected: must not overwrite the slot
    torch.cuda.synchronize()
    assert int(signal.lock.item()) == LOCK_INSPECTED
    assert signal.record[HitRecordLayout.FROZEN] == 1

    hit = signal.take_owned_hit(moe_slot=slot)
    assert hit is not None and hit.valid
    assert hit.frozen_shape == (ROWS, CUM_M, EXPERTS)
    frozen = hit.moe_launch
    assert torch.equal(frozen.codes, owner.codes.cpu())
    assert torch.equal(frozen.scales, owner.scales.cpu())
    assert torch.equal(frozen.tokens, owner.tokens.cpu())
    assert torch.equal(frozen.m_indptr, owner.m_indptr.cpu())
    assert frozen.commitments == owner.commitments.cpu().numpy().tobytes()
    # Re-armed from the inspected state, FROZEN cleared.
    assert int(signal.lock.item()) == LOCK_IDLE
    assert signal.record[HitRecordLayout.FROZEN] == 0
    assert int(total.item()) == owner.whole_tile_rows() + later.whole_tile_rows()


def test_foreign_record_is_inspected_not_frozen(parts):
    signal, slot, total = parts
    launch = _Launch(1)
    _publish(signal, _Launch(9).pow_key)
    launch.run(signal, slot, total)
    torch.cuda.synchronize()
    assert int(signal.lock.item()) == LOCK_INSPECTED
    assert signal.record[HitRecordLayout.FROZEN] == 0
    hit = signal.take_owned_hit()
    assert hit is not None and hit.frozen_shape is None and hit.moe_launch is None
    assert int(signal.lock.item()) == LOCK_IDLE


def test_claim_still_publishing_is_left_alone(parts):
    signal, slot, total = parts
    launch = _Launch(1)
    _publish(signal, launch.pow_key, status=0)
    launch.run(signal, slot, total)
    torch.cuda.synchronize()
    assert int(signal.lock.item()) == LOCK_CLAIMED
    assert signal.record[HitRecordLayout.FROZEN] == 0


def test_epilogue_replays_from_a_captured_graph(parts):
    signal, slot, total = parts
    launch = _Launch(1)
    launch.run(signal, slot, total)  # compile and load outside the capture
    torch.cuda.synchronize()
    total.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch.run(signal, slot, total)
    graph.replay()
    _publish(signal, launch.pow_key)
    graph.replay()
    torch.cuda.synchronize()
    assert int(total.item()) == 2 * launch.whole_tile_rows()  # capture itself ran nothing
    hit = signal.take_owned_hit(moe_slot=slot)
    assert hit is not None and torch.equal(hit.moe_launch.codes, launch.codes.cpu())


def test_launch_larger_than_the_slot_is_rejected(parts):
    signal, _, total = parts
    small = MoeFreezeSlot(ROWS // 2, K, ROWS * TOP_K, EXPERTS, "cuda")
    with pytest.raises(ValueError, match="exceeds the slot"):
        _Launch(1).run(signal, small, total)


def test_slot_read_rejects_impossible_shapes(parts):
    _, slot, _ = parts
    assert slot.read(ROWS + 1, CUM_M, EXPERTS, K) is None
    assert slot.read(ROWS, CUM_M, EXPERTS + 1, K) is None
    assert slot.read(0, CUM_M, EXPERTS, K) is None


class _Gate:
    """Device work queued behind :meth:`hold` waits until the host calls
    :meth:`release` (a stream wait on a host-mapped word)."""

    def __init__(self):
        self.flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)

    def hold(self, stream: torch.cuda.Stream) -> None:
        (err,) = cu.cuStreamWaitValue32(
            cu.CUstream(stream.cuda_stream),
            cu.CUdeviceptr(self.flag.data_ptr()),
            1,
            cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ,
        )
        assert err == cu.CUresult.CUDA_SUCCESS, err

    def release(self) -> None:
        self.flag[0] = 1


def _held_epilogue(launch, signal, slot, total):
    """``launch``'s epilogue on a side stream, held behind a gate."""
    # Load every kernel the test launches before the gate: a first-call
    # module load waits for the held stream.
    _publish(signal, _Launch(99).pow_key)
    assert signal.discard_hit()
    launch.run(signal, slot, total)
    torch.cuda.synchronize()
    side, gate = torch.cuda.Stream(), _Gate()
    gate.hold(side)
    with torch.cuda.stream(side):
        launch.run(signal, slot, total)
    return side, gate


def test_consumer_ahead_of_the_owning_epilogue_keeps_the_hit(parts):
    """A consumer that sees the record before its launch's epilogue ran
    leaves it in place, then takes it frozen exactly once."""
    signal, slot, total = parts
    owner = _Launch(1)
    side, gate = _held_epilogue(owner, signal, slot, total)
    try:
        _publish(signal, owner.pow_key)
        assert signal.take_owned_hit(moe_slot=slot) is None
        assert signal.doorbell() and int(signal.lock.item()) == LOCK_CLAIMED
    finally:
        gate.release()
    side.synchronize()
    hit = signal.take_owned_hit(moe_slot=slot)
    assert hit is not None and hit.moe_launch is not None
    assert hit.frozen_shape == (ROWS, CUM_M, EXPERTS)
    assert torch.equal(hit.moe_launch.codes, owner.codes.cpu())
    assert not signal.doorbell()


@pytest.mark.parametrize("held", [LOCK_CLAIMED, LOCK_FREEZING])
def test_consumer_leaves_a_record_no_epilogue_inspected(parts, held):
    signal, slot, _ = parts
    _publish(signal, _Launch(1).pow_key)
    signal.lock.fill_(held)
    torch.cuda.current_stream().synchronize()
    assert signal.take_owned_hit(moe_slot=slot) is None
    assert signal.doorbell() and int(signal.lock.item()) == held


def test_consumer_takes_an_inspected_unfrozen_record(parts):
    signal, slot, _ = parts
    _publish(signal, _Launch(1).pow_key)
    signal.lock.fill_(LOCK_INSPECTED)
    torch.cuda.current_stream().synchronize()
    hit = signal.take_owned_hit(moe_slot=slot)
    assert hit is not None and hit.valid and hit.moe_launch is None
    assert not signal.doorbell() and int(signal.lock.item()) == LOCK_IDLE


@pytest.mark.parametrize("next_status", [0, 1])
def test_epilogue_after_a_reset_leaves_the_next_claim_alone(parts, next_status):
    """An epilogue whose record was consumed before it ran never freezes
    into, or inspects as frozen, the record claimed after the reset."""
    signal, slot, total = parts
    stale, nxt = _Launch(1), _Launch(2)
    side, gate = _held_epilogue(stale, signal, slot, total)
    try:
        _publish(signal, stale.pow_key)
        assert signal.discard_hit()
        _publish(signal, nxt.pow_key, status=next_status)
    finally:
        gate.release()
    side.synchronize()
    assert signal.record[HitRecordLayout.FROZEN] == 0
    if next_status == 0:
        assert int(signal.lock.item()) == LOCK_CLAIMED  # still publishing
        return
    assert int(signal.lock.item()) == LOCK_INSPECTED
    hit = signal.take_owned_hit(moe_slot=slot)
    assert hit is not None and hit.commitment_hash_A == bytes(nxt.pow_key.cpu().tolist())
    assert hit.frozen_shape is None and hit.moe_launch is None


def test_next_claims_epilogue_freezes_after_a_stale_one(parts):
    """The stale epilogue's inspection does not cost the next claim its
    freeze when the next launch's own epilogue runs first."""
    signal, slot, total = parts
    stale, nxt = _Launch(1), _Launch(2)
    side, gate = _held_epilogue(stale, signal, slot, total)
    try:
        _publish(signal, stale.pow_key)
        assert signal.discard_hit()
        _publish(signal, nxt.pow_key)
        nxt.run(signal, slot, total)
        torch.cuda.current_stream().synchronize()
    finally:
        gate.release()
    side.synchronize()
    hit = signal.take_owned_hit(moe_slot=slot)
    assert hit is not None and hit.moe_launch is not None
    assert torch.equal(hit.moe_launch.codes, nxt.codes.cpu())
