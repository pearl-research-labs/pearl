"""Zero-plus-nonce decode pad planes: the host commitment against the device's, and the record
stager's ring (``pad_plane.PadRecordStager``) on the host only: an empty ring makes the serving
thread commit that step itself without discarding the worker's next steps, the staged records
are the ones a direct commit gives (bit for bit), a job change still recommits and drops the
ring, and the record worker restarts after a failure. CUDA events and copies are stood in for."""

import collections
import secrets
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm_miner.moe import pad_plane


def needs_cuda(test):
    """The device tests' marks: ``gpu``, skipped without CUDA."""
    test = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")(test)
    return pytest.mark.gpu(test)


_K = 6144
_EXPERTS = 32
_N_E = 4096


def _nonce_matrix(t: int, nonce: bytes) -> torch.Tensor:
    """The nonce-tail activation plane: zeros, nonce byte ``b`` at the head of each
    of the last row's final 8 groups."""

    a = torch.zeros(t, _K, dtype=torch.bfloat16)
    tail = a[-1, -pad_plane.NONCE_TAIL_ELEMS :].view(len(nonce), 8)
    for block, byte in enumerate(nonce):
        tail[block, 0] = byte
    return a.cuda()


def _nonces(count: int) -> list[bytes]:
    rng = np.random.default_rng(7)
    fixed = [bytes(8), bytes([255] * 8), bytes(range(1, 9)), bytes([0, 255] * 4)]
    return fixed + [bytes(rng.integers(0, 256, 8, dtype=np.uint8)) for _ in range(count)]


def _device_commit_u32(values: torch.Tensor, key: torch.Tensor, root: torch.Tensor) -> None:
    """The device keyed root of little-endian u32 ``values`` zero-padded to whole leaves."""
    from pearl_gemm import TensorHashConfig, tensor_hash, tensor_hash_scratchpad_bytes

    config = TensorHashConfig(chunk_size=pad_plane.PAD_LEAF)
    raw = values.numel() * 4
    padded = -(-raw // config.chunk_size) * config.chunk_size
    payload = torch.nn.functional.pad(values.contiguous().view(torch.uint8), (0, padded - raw))
    roots = torch.empty(
        tensor_hash_scratchpad_bytes(padded, config), dtype=torch.uint8, device=values.device
    )
    tensor_hash(payload, key, root, roots, config=config)


@needs_cuda
@pytest.mark.parametrize("t", [128, 256, 288, 512])
def test_host_keys_and_stats_match_the_device_commit(t):
    """For every nonce, the host record (keys, ``HR || HO``, plane tails and
    the stats pair) equals what the device produces at the 1024-byte leaf:
    the planes ``pre_quant`` writes for the nonce-tail activation plane, the routing commit
    of the constant pad routing, ``tensor_hash_plus_stats`` binding both
    (keys and the full stats vector), and the CPU protocol commitment."""
    from miner_base.commitment import commit_planes
    from miner_base.protocol import HashId, a_keys, local_device
    from pearl_gemm import (
        TensorHashConfig,
        pre_quant,
        pre_quant_output_shapes,
        tensor_hash_plus_stats,
        tensor_hash_workspace_bytes,
    )
    from vllm_miner.mining.lottery import mining_configuration

    device = torch.device("cuda", torch.cuda.current_device())
    rng = np.random.default_rng(t)
    key_a = bytes(rng.integers(0, 256, 32, dtype=np.uint8))
    seed_b = bytes(rng.integers(0, 256, 32, dtype=np.uint8))
    config = mining_configuration(_K, _EXPERTS * _N_E, _EXPERTS, device=local_device(device))
    p_a = replace(config, a_chunk_size=pad_plane.PAD_LEAF).p_a(t)
    luts = pad_plane.NonceLuts(device)
    hasher = pad_plane.PlaneHasher(t, _K, luts)
    hasher.rekey(key_a)

    key_dev = torch.tensor(list(key_a), dtype=torch.uint8, device=device)
    seed_dev = torch.tensor(list(seed_b), dtype=torch.uint8, device=device)
    routing = pad_plane._pad_routing(_EXPERTS, t, device)
    hrho_dev = torch.zeros(64, dtype=torch.uint8, device=device)
    _device_commit_u32(routing.tokens, key_dev, hrho_dev[:32])
    _device_commit_u32(routing.m_indptr[1:], key_dev, hrho_dev[32:])
    hrho = pad_plane.pad_routing_commitments(t, _EXPERTS, key_a)
    assert bytes(hrho_dev.cpu().tolist()) == hrho

    codes_shape, scales_shape = pre_quant_output_shapes(t, _K)
    base_codes = torch.empty(codes_shape, dtype=torch.int8, device=device)
    base_scales = torch.empty(scales_shape, dtype=torch.bfloat16, device=device)
    pre_quant(torch.zeros(t, _K, dtype=torch.bfloat16, device=device), base_codes, base_scales)
    hash_config = TensorHashConfig(chunk_size=pad_plane.PAD_LEAF)
    roots = torch.zeros(
        tensor_hash_workspace_bytes(t, _K, hash_config), dtype=torch.uint8, device=device
    )
    for nonce in _nonces(12):
        codes = torch.empty_like(base_codes)
        scales = torch.empty_like(base_scales)
        pre_quant(_nonce_matrix(t, nonce), codes, scales)
        keys_dev = torch.zeros(96, dtype=torch.uint8, device=device)
        stats_dev = torch.zeros(2 * (t * _K // 512), dtype=torch.float32, device=device)
        root_c = torch.zeros(32, dtype=torch.uint8, device=device)
        root_s = torch.zeros(32, dtype=torch.uint8, device=device)
        tensor_hash_plus_stats(
            codes,
            scales,
            key_dev,
            seed_dev,
            root_c,
            root_s,
            roots,
            keys_dev,
            stats_dev,
            p_a=p_a,
            config=hash_config,
            routing_commitments=hrho_dev,
        )
        sumsq, absmax = luts.stats_batch(np.frombuffer(nonce, dtype=np.uint8)[None])
        pair = np.array([sumsq[0], absmax[0]], dtype=np.float32).tobytes()
        record = pad_plane.commit_record(hasher, nonce, seed_b, p_a, hrho, pair)
        assert record[0:96] == bytes(keys_dev.cpu().tolist()), nonce.hex()
        assert record[96:160] == hrho
        stats = torch.zeros_like(stats_dev)
        stats[-2:] = torch.from_numpy(np.frombuffer(record[240:248], dtype=np.float32).copy())
        assert torch.equal(stats.view(torch.int32), stats_dev.view(torch.int32)), nonce.hex()

        # The record's tails rebuild the planes from pre_quant of zeros.
        rebuilt_codes, rebuilt_scales = base_codes.clone(), base_scales.clone()
        rebuilt_codes[-1, -64:] = torch.frombuffer(bytearray(record[160:224]), dtype=torch.int8)
        rebuilt_scales[-1, -8:] = torch.frombuffer(bytearray(record[224:240]), dtype=torch.bfloat16)
        assert torch.equal(rebuilt_codes, codes)
        assert torch.equal(rebuilt_scales.view(torch.int16), scales.view(torch.int16))

    # The CPU protocol commitment of the last nonce's planes agrees too.
    comm = commit_planes([codes.cpu(), scales.cpu()], key_a, HashId.BLAKE3_CHUNK_1024)
    assert a_keys(comm.digest, seed_b, key_a, p_a, hrho).to_bytes() == record[0:96]


@needs_cuda
@pytest.mark.parametrize("t", [128, 256, 288])
def test_constant_planes_are_the_bytes_pre_quant_writes(t):
    """The constant zero planes and every byte value's group encoding equal
    ``pre_quant``'s output bit for bit."""
    from pearl_gemm import pre_quant, pre_quant_output_shapes

    device = torch.device("cuda", torch.cuda.current_device())
    codes_shape, scales_shape = pre_quant_output_shapes(t, _K)
    assert tuple(codes_shape) == (t, _K) and tuple(scales_shape) == (t, _K // 8)
    want_codes = torch.full(codes_shape, 5, dtype=torch.int8, device=device)
    want_scales = torch.ones(scales_shape, dtype=torch.bfloat16, device=device)
    pre_quant(torch.zeros(t, _K, dtype=torch.bfloat16, device=device), want_codes, want_scales)
    codes = torch.full_like(want_codes, 5)
    scales = torch.ones_like(want_scales)
    pad_plane._fill_zero_planes(codes, scales)
    assert torch.equal(codes, want_codes)
    assert torch.equal(scales.view(torch.int16), want_scales.view(torch.int16))

    probe = torch.zeros(256, 512, dtype=torch.bfloat16, device=device)
    probe[:, 0] = torch.arange(256, device=device)
    probe_codes = torch.empty(256, 512, dtype=torch.int8, device=device)
    probe_scales = torch.empty(256, 64, dtype=torch.bfloat16, device=device)
    pre_quant(probe, probe_codes, probe_scales)
    luts = pad_plane.NonceLuts(device)
    code_bytes, scale_bytes = luts.code_bytes, luts.scale_bytes
    assert code_bytes == probe_codes[:, 0].cpu().view(torch.uint8).numpy().tobytes()
    assert scale_bytes == probe_scales[:, 0].cpu().contiguous().view(torch.uint8).numpy().tobytes()
    assert not probe_codes[:, 1:].any()
    assert bool((probe_scales[:, 1:].view(torch.int16) == pad_plane.ZERO_SCALE_BITS).all())


@needs_cuda
@pytest.mark.parametrize("row_words", [None, (_K + 128) // 4])
def test_workspace_nbytes_is_what_it_allocates(row_words):
    """``PadWorkspace.nbytes`` (the decode pad memory reserve's term) counts
    exactly the device bytes ``allocate`` holds."""
    device = torch.device("cuda", torch.cuda.current_device())
    rows, t = 512, 256
    ws = pad_plane.PadWorkspace.allocate(device, _K, _EXPERTS, rows, t, row_words)
    tensors = pad_plane._tensors(ws)
    held = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in tensors}
    nbytes = pad_plane.PadWorkspace.nbytes(rows, t, _K, _EXPERTS, device, row_words)
    assert sum(held.values()) == nbytes


@needs_cuda
def test_nonces_are_distinct_per_step_slot_and_rank():
    stager = pad_plane.PadRecordStager.__new__(pad_plane.PadRecordStager)
    stager._rank = 3
    first = {stager._nonce(i, 41) for i in range(pad_plane.MAX_SLOTS)}
    second = {stager._nonce(i, 42) for i in range(pad_plane.MAX_SLOTS)}
    stager._rank = 4
    third = {stager._nonce(i, 42) for i in range(pad_plane.MAX_SLOTS)}
    assert len(first | second | third) == 3 * pad_plane.MAX_SLOTS


@needs_cuda
def test_batched_nonce_stats_match_the_fma_chain():
    """The pair-unit table reproduces the per-byte fp64-exact FMA chain and
    the pairwise fp32 sum for every byte pair and for random nonces."""

    luts = pad_plane.NonceLuts(torch.device("cuda", torch.cuda.current_device()))

    def chain(nonce: bytes) -> tuple[np.float32, np.float32]:
        units = []
        for block in range(0, len(nonce), 2):
            acc = np.float64(0.0)
            for byte in nonce[block : block + 2]:
                term = np.float64(luts.scale_sq[byte]) * np.float64(luts.code_sq[byte])
                acc = np.float64(np.float32(term + acc))
            units.append(np.float32(acc))
        sumsq = np.float32(np.float32(units[0] + units[1]) + np.float32(units[2] + units[3]))
        return sumsq, np.float32(np.max(luts.absmax[list(nonce)]))

    rng = np.random.default_rng(11)
    pairs = np.array([(a, b) for a in range(256) for b in range(256)], dtype=np.uint8)
    nonces = np.concatenate(
        [np.tile(pairs, 4), rng.integers(0, 256, (4096, 8), dtype=np.uint8)], axis=0
    )
    sumsq, absmax = luts.stats_batch(nonces)
    for i in range(0, nonces.shape[0], 7):
        want = chain(bytes(nonces[i]))
        assert (sumsq[i].view(np.int32), absmax[i].view(np.int32)) == (
            want[0].view(np.int32),
            want[1].view(np.int32),
        ), nonces[i]


# --------------------------------------------------------------------------- #
# The record stager's ring (host only)
# --------------------------------------------------------------------------- #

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
    monkeypatch.setattr(pad_plane.torch.cuda, "Event", _Event)
    s = pad_plane.PadRecordStager.__new__(pad_plane.PadRecordStager)
    s.device, s.t, s.k = torch.device("cpu"), t, k
    s.staging = torch.zeros(pad_plane.MAX_SLOTS, pad_plane.RECORD_BYTES, dtype=torch.uint8)
    s._host = [
        torch.zeros(pad_plane.MAX_SLOTS, pad_plane.RECORD_BYTES, dtype=torch.uint8)
        for _ in range(2)
    ]
    s._host_np = [h.numpy() for h in s._host]
    s._events, s._turn = [None, None], 0
    s._slots, s._states = {}, []
    s._hasher, s._consts = pad_plane.PlaneHasher(t, k, _Luts()), {}
    s._worker_hasher, s._worker_consts = pad_plane.PlaneHasher(t, k, _Luts()), {}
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


@pytest.mark.moe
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


@pytest.mark.moe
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


@pytest.mark.moe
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


@pytest.mark.moe
def test_only_replays_of_lps_layers_stage_target_and_mtp_drafter(monkeypatch):
    """Only replays whose graph includes an decode pad layer stage new pad records;
    drafter and prefill replays leave staged records unspent."""
    s = _stager(monkeypatch, slots=3)
    monkeypatch.setattr(pad_plane, "_current_stagers", lambda _device: [s])
    stages = []
    monkeypatch.setattr(s, "stage", lambda: stages.append(1))
    target, drafter, prefill = {0, 1, 2}, {99, 100}, {7, 8}

    for step in range(1, 3):  # decode steps: the target replay, then 5 draft passes
        assert pad_plane.stage_replay(layers=target)
        for _ in range(5):
            assert not pad_plane.stage_replay(layers=drafter)
        assert len(stages) == step
    assert not pad_plane.stage_replay(layers=prefill)
    assert not pad_plane.stage_replay(layers=drafter)
    assert len(stages) == 2
    assert pad_plane.stage_replay(layers=target | drafter)
    assert len(stages) == 3


def _failing_stager(records):
    stager = pad_plane.PadRecordStager.__new__(pad_plane.PadRecordStager)
    stager.device, stager.t, stager.k = "cpu", 256, 512
    stager._lock = threading.Condition()
    stager._worker = None
    stager._closed = False
    stager._ring = collections.deque()
    stager._states = [SimpleNamespace(job_ctx=None)]
    stager._staged_step = 0
    stager._generation = 0
    stager._records = records
    return stager


@pytest.mark.no_runtime
def test_zero_pad_worker_restarts_after_a_failure():
    calls = []

    def records(ctxs, step):
        calls.append(step)
        if len(calls) == 1:
            raise RuntimeError("record commit failed")
        return [bytes(pad_plane.RECORD_BYTES)] * len(ctxs)

    stager = _failing_stager(records)
    stager.prefetch()
    first = stager._worker
    first.join(10.0)
    assert not first.is_alive() and stager._worker is None
    stager.prefetch()
    with stager._lock:
        assert stager._lock.wait_for(lambda: len(stager._ring) >= pad_plane.RING, 10.0)
    stager.close()
    assert len(calls) > 1
