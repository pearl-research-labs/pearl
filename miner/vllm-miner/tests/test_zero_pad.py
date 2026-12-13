"""Zero-plus-nonce LPS pad planes: the host commitment against the device's,
and the record stager's ring."""

from dataclasses import replace

import numpy as np
import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

_K = 6144
_EXPERTS = 32
_N_E = 4096


def _nonce_matrix(t: int, nonce: bytes) -> torch.Tensor:
    """The nonce-tail activation plane: zeros, nonce byte ``b`` at the head of each
    of the last row's final 8 groups."""
    from vllm_miner import zero_pad

    a = torch.zeros(t, _K, dtype=torch.bfloat16)
    tail = a[-1, -zero_pad.NONCE_TAIL_ELEMS :].view(len(nonce), 8)
    for block, byte in enumerate(nonce):
        tail[block, 0] = byte
    return a.cuda()


def _nonces(count: int) -> list[bytes]:
    rng = np.random.default_rng(7)
    fixed = [bytes(8), bytes([255] * 8), bytes(range(1, 9)), bytes([0, 255] * 4)]
    return fixed + [bytes(rng.integers(0, 256, 8, dtype=np.uint8)) for _ in range(count)]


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
    from vllm_miner import moe, zero_pad
    from vllm_miner.mining_config import mining_configuration

    device = torch.device("cuda", torch.cuda.current_device())
    rng = np.random.default_rng(t)
    key_a = bytes(rng.integers(0, 256, 32, dtype=np.uint8))
    seed_b = bytes(rng.integers(0, 256, 32, dtype=np.uint8))
    config = mining_configuration(_K, _EXPERTS * _N_E, _EXPERTS, device=local_device(device))
    p_a = replace(config, a_chunk_size=zero_pad.ZERO_PAD_LEAF).p_a(t)
    luts = zero_pad.NonceLuts(device)
    hasher = zero_pad.PlaneHasher(t, _K, luts)
    hasher.rekey(key_a)

    key_dev = torch.tensor(list(key_a), dtype=torch.uint8, device=device)
    seed_dev = torch.tensor(list(seed_b), dtype=torch.uint8, device=device)
    routing = zero_pad._pad_routing(_EXPERTS, t, device)
    hrho_dev = torch.zeros(64, dtype=torch.uint8, device=device)
    moe._commit_u32(routing.tokens, key_dev, hrho_dev[:32])
    moe._commit_u32(routing.m_indptr[1:], key_dev, hrho_dev[32:])
    hrho = zero_pad.pad_routing_commitments(t, _EXPERTS, key_a)
    assert bytes(hrho_dev.cpu().tolist()) == hrho

    codes_shape, scales_shape = pre_quant_output_shapes(t, _K)
    base_codes = torch.empty(codes_shape, dtype=torch.int8, device=device)
    base_scales = torch.empty(scales_shape, dtype=torch.bfloat16, device=device)
    pre_quant(torch.zeros(t, _K, dtype=torch.bfloat16, device=device), base_codes, base_scales)
    hash_config = TensorHashConfig(chunk_size=zero_pad.ZERO_PAD_LEAF)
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
        record = zero_pad.commit_record(hasher, nonce, seed_b, p_a, hrho, pair)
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


@pytest.mark.parametrize("t", [128, 256, 288])
def test_constant_planes_are_the_bytes_pre_quant_writes(t):
    """The constant zero planes and every byte value's group encoding equal
    ``pre_quant``'s output bit for bit."""
    from pearl_gemm import pre_quant, pre_quant_output_shapes
    from vllm_miner import zero_pad

    device = torch.device("cuda", torch.cuda.current_device())
    codes_shape, scales_shape = pre_quant_output_shapes(t, _K)
    assert tuple(codes_shape) == (t, _K) and tuple(scales_shape) == (t, _K // 8)
    want_codes = torch.full(codes_shape, 5, dtype=torch.int8, device=device)
    want_scales = torch.ones(scales_shape, dtype=torch.bfloat16, device=device)
    pre_quant(torch.zeros(t, _K, dtype=torch.bfloat16, device=device), want_codes, want_scales)
    codes = torch.full_like(want_codes, 5)
    scales = torch.ones_like(want_scales)
    zero_pad._fill_zero_planes(codes, scales)
    assert torch.equal(codes, want_codes)
    assert torch.equal(scales.view(torch.int16), want_scales.view(torch.int16))

    probe = torch.zeros(256, 512, dtype=torch.bfloat16, device=device)
    probe[:, 0] = torch.arange(256, device=device)
    probe_codes = torch.empty(256, 512, dtype=torch.int8, device=device)
    probe_scales = torch.empty(256, 64, dtype=torch.bfloat16, device=device)
    pre_quant(probe, probe_codes, probe_scales)
    code_bytes, scale_bytes = zero_pad._byte_encoding()
    assert code_bytes == probe_codes[:, 0].cpu().view(torch.uint8).numpy().tobytes()
    assert scale_bytes == probe_scales[:, 0].cpu().contiguous().view(torch.uint8).numpy().tobytes()
    assert not probe_codes[:, 1:].any()
    assert bool((probe_scales[:, 1:].view(torch.int16) == zero_pad._ZERO_SCALE_BITS).all())


@pytest.mark.parametrize("row_words", [None, (_K + 128) // 4])
def test_workspace_nbytes_is_what_it_allocates(row_words):
    """``ZeroPadWorkspace.nbytes`` (the LPS memory reserve's term) counts
    exactly the device bytes ``allocate`` holds."""
    import dataclasses
    from types import SimpleNamespace

    from vllm_miner import zero_pad

    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif dataclasses.is_dataclass(value):
            for field in dataclasses.fields(value):
                yield from tensors(getattr(value, field.name))
        elif isinstance(value, tuple):
            for item in value:
                yield from tensors(item)

    device = torch.device("cuda", torch.cuda.current_device())
    state = SimpleNamespace(weight=torch.empty(0, device=device), k=_K, experts=_EXPERTS)
    rows, t = 512, 256
    ws = zero_pad.ZeroPadWorkspace.allocate(state, rows, t, row_words)
    held = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in tensors(ws)}
    nbytes = zero_pad.ZeroPadWorkspace.nbytes(rows, t, _K, _EXPERTS, device, row_words)
    assert sum(held.values()) == nbytes


def test_nonces_are_distinct_per_step_slot_and_rank():
    from vllm_miner import zero_pad

    stager = zero_pad.ZeroPadStager.__new__(zero_pad.ZeroPadStager)
    stager._rank = 3
    first = {stager._nonce(i, 41) for i in range(zero_pad.MAX_SLOTS)}
    second = {stager._nonce(i, 42) for i in range(zero_pad.MAX_SLOTS)}
    stager._rank = 4
    third = {stager._nonce(i, 42) for i in range(zero_pad.MAX_SLOTS)}
    assert len(first | second | third) == 3 * zero_pad.MAX_SLOTS


def test_batched_nonce_stats_match_the_fma_chain():
    """The pair-unit table reproduces the per-byte fp64-exact FMA chain and
    the pairwise fp32 sum for every byte pair and for random nonces."""
    from vllm_miner import zero_pad

    luts = zero_pad.NonceLuts(torch.device("cuda", torch.cuda.current_device()))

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
