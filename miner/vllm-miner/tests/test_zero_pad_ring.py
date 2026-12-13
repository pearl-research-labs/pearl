"""The zero-pad record stager's ring (``zero_pad.ZeroPadStager``), on the host only: an empty
ring makes the serving thread commit that step itself without discarding the worker's next
steps, the staged records are the ones a direct commit gives (bit for bit), and a job change
still recommits and drops the ring. CUDA events and copies are stood in for."""

import collections
import secrets
import threading

import numpy as np
import pytest
import torch
from vllm_miner import zero_pad

pytestmark = pytest.mark.moe

_MASK = (1 << 48) - 1


class _Luts:
    """Byte tables of NonceLuts' sizes: the record bytes depend on them only through the
    commit, which both paths share."""

    code_bytes, scale_bytes, zero_scale = bytes(range(256)), bytes(range(256)) * 2, b"\x01\x02"

    def stats_batch(self, nonces):
        """Per nonce, as NonceLuts' (a function of each nonce alone)."""
        return nonces.sum(axis=1).astype(np.float32), nonces.max(axis=1).astype(np.float32)


class _Event:
    def record(self, *args, **kwargs):
        pass

    def query(self):
        return True

    def synchronize(self):
        pass


class _Ctx:
    key_a = seed_b = b""


class _State:
    def __init__(self, layer_id):
        self.layer_id = layer_id
        self.job_ctx = _Ctx()


def _stager(monkeypatch, slots=6, t=256, k=2048):
    monkeypatch.setattr(zero_pad.torch.cuda, "Event", _Event)
    s = zero_pad.ZeroPadStager.__new__(zero_pad.ZeroPadStager)
    s.device, s.t, s.k = torch.device("cpu"), t, k
    s.staging = torch.zeros(zero_pad.MAX_SLOTS, zero_pad._REC, dtype=torch.uint8)
    s._host = [torch.zeros(zero_pad.MAX_SLOTS, zero_pad._REC, dtype=torch.uint8) for _ in range(2)]
    s._host_np = [h.numpy() for h in s._host]
    s._events, s._turn = [None, None], 0
    s._slots, s._states = {}, []
    s._hasher, s._consts = zero_pad.PlaneHasher(t, k, _Luts()), {}
    s._worker_hasher, s._worker_consts = zero_pad.PlaneHasher(t, k, _Luts()), {}
    s._rank, s._staged_step = 3, _MASK - 2  # crosses the 48-bit wrap
    s._ring, s._generation = collections.deque(), 0
    s._lock, s._worker, s._closed = threading.Condition(), None, False
    s.prefetch = lambda: None  # the tests drive the worker's steps themselves
    key_a, seed_b = secrets.token_bytes(32), secrets.token_bytes(32)
    p_a, hrho = secrets.token_bytes(32), secrets.token_bytes(64)
    for i in range(slots):
        state = _State(i)
        state.job_ctx.key_a, state.job_ctx.seed_b = key_a, seed_b
        s._slots[i] = i
        s._states.append(state)
        s._consts[i] = s._worker_consts[i] = (state.job_ctx, p_a, hrho)
    return s


def _worker_step(s, step):
    """What the worker appends for ``step``."""
    ctxs = [state.job_ctx for state in s._states]
    s._ring.append((step & _MASK, ctxs, s._records(ctxs, step & _MASK)))


def _direct(s, step):
    """The records of ``step`` as the serving thread commits them, slot by slot."""
    ctxs = [state.job_ctx for state in s._states]
    pairs = s._stats(range(len(ctxs)), step)
    return np.stack(
        [
            np.frombuffer(
                s._record(s._hasher, s._consts, i, ctxs[i], step, pairs[i].tobytes()),
                dtype=np.uint8,
            )
            for i in range(len(ctxs))
        ]
    )


def _staged(s):
    return s.staging[: len(s._states)].numpy().copy()


def test_an_empty_ring_commits_on_the_serving_thread_and_keeps_the_worker_ahead(monkeypatch):
    s = _stager(monkeypatch)
    drops = []
    monkeypatch.setattr(s, "_drop_ring", lambda: drops.append(1))
    first = (s._staged_step + 1) & _MASK
    s.stage()  # the worker is behind: this thread commits ``first``
    assert s._staged_step == first and drops == []
    assert np.array_equal(_staged(s), _direct(s, first))
    # The worker's step in flight (``first``, now stale) and the next one arrive.
    _worker_step(s, first)
    _worker_step(s, first + 1)
    committed = []
    original = s._record
    monkeypatch.setattr(s, "_record", lambda *a: committed.append(a) or original(*a))
    s.stage()
    assert committed == [], "the worker's records were recommitted on the serving thread"
    assert s._staged_step == (first + 1) & _MASK and drops == [] and not s._ring
    assert np.array_equal(_staged(s), _direct(s, (first + 1) & _MASK))


def test_staged_records_are_the_direct_commits_bit_for_bit(monkeypatch):
    """Ring or serving thread, step after step across the 48-bit wrap: the same bytes."""
    s = _stager(monkeypatch)
    for n in range(6):
        step = (s._staged_step + 1) & _MASK
        if n % 3:
            _worker_step(s, step)
        s.stage()
        assert s._staged_step == step
        assert np.array_equal(_staged(s), _direct(s, step)), n


def test_a_job_change_recommits_its_slots_and_drops_the_ring(monkeypatch):
    s = _stager(monkeypatch)
    step = (s._staged_step + 1) & _MASK
    _worker_step(s, step)
    _worker_step(s, step + 1)
    s._states[2].job_ctx = new = _Ctx()
    new.key_a, new.seed_b = s._states[0].job_ctx.key_a, secrets.token_bytes(32)
    s._consts[2] = (new, *s._consts[2][1:])
    s.stage()
    assert not s._ring, "the ring committed for the old job was kept"
    assert np.array_equal(_staged(s), _direct(s, step))


def test_only_replays_of_lps_layers_stage_target_and_mtp_drafter(monkeypatch):
    """Only replays whose graph includes an LPS layer stage new pad records;
    drafter and prefill replays leave staged records unspent."""
    s = _stager(monkeypatch, slots=3)
    monkeypatch.setattr(zero_pad, "_current_stagers", lambda _device: [s])
    stages = []
    monkeypatch.setattr(s, "stage", lambda: stages.append(1))
    target, drafter, prefill = {0, 1, 2}, {99, 100}, {7, 8}

    for step in range(1, 3):  # decode steps: the target replay, then 5 draft passes
        assert zero_pad.stage_replay(layers=target)
        for _ in range(5):
            assert not zero_pad.stage_replay(layers=drafter)
        assert len(stages) == step
    assert not zero_pad.stage_replay(layers=prefill)
    assert not zero_pad.stage_replay(layers=drafter)
    assert len(stages) == 2
    assert zero_pad.stage_replay(layers=target | drafter)
    assert len(stages) == 3
