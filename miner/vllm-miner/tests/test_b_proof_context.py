"""The B proof context's leaf-aware CPU commitment rebuild."""

import pytest
import torch
from miner_base.commitment import commit_planes, retain_planes
from miner_base.protocol import COMMITMENT_CHUNK_SIZE, hash_id_for_leaf, noise_seed_b
from vllm_miner.state import BProofContext

_KEY_B = bytes(range(32))
_ANCESTOR = bytes(range(108))
_P_B = bytes(range(64, 96))


@pytest.fixture(autouse=True)
def async_manager():
    """CPU commitment tests do not need the serving runtime."""
    yield


def _planes() -> list[torch.Tensor]:
    return [
        torch.zeros(4, 2048, dtype=torch.int8),
        torch.zeros(4, 256, dtype=torch.bfloat16),
    ]


def test_prebuilt_commitment_rebuilds_at_the_protocol_leaf():
    codes, scales = _planes()
    digest = commit_planes([codes, scales], _KEY_B, hash_id_for_leaf(COMMITMENT_CHUNK_SIZE)).digest
    seed_b = noise_seed_b(digest, _KEY_B, _P_B)
    ctx = BProofContext(
        key_b=_KEY_B, ancestor_header=_ANCESTOR, seed_b=seed_b, p_b=_P_B, codes=codes, scales=scales
    )
    prebuilt = ctx.prebuilt_commitment()
    assert prebuilt.key == _KEY_B
    assert prebuilt.commitment.digest == digest


def test_prebuilt_commitment_rejects_a_seed_the_cpu_tree_does_not_reproduce():
    """A GPU-derived ``seedB`` the CPU rebuild cannot reach means the two
    commitments disagree; the proof must not be built on it."""
    codes, scales = _planes()
    ctx = BProofContext(
        key_b=_KEY_B,
        ancestor_header=_ANCESTOR,
        seed_b=bytes(32),
        p_b=_P_B,
        codes=codes,
        scales=scales,
    )
    with pytest.raises(RuntimeError, match="disagrees"):
        ctx.prebuilt_commitment()


def test_a_b_without_host_planes_opens_from_its_retained_subtrees():
    """With no host planes, an opening uses the subtree values retained when the B was
    published and regenerates nothing itself (the proof regenerates only the rows it opens);
    with none retained, or retained values that disagree with the seed, it fails."""
    gen = torch.Generator().manual_seed(1)
    codes = torch.randint(-127, 128, (64, 2048), generator=gen, dtype=torch.int8)
    scales = torch.rand(64, 256, generator=gen).to(torch.bfloat16)
    retained = retain_planes([codes, scales], _KEY_B, COMMITMENT_CHUNK_SIZE, threads=2)
    whole = commit_planes([codes, scales], _KEY_B, hash_id_for_leaf(COMMITMENT_CHUNK_SIZE))
    reads: list[slice] = []

    def regenerate(rows: slice) -> tuple[torch.Tensor, torch.Tensor]:
        reads.append(rows)
        return codes[rows], scales[rows]

    ctx = BProofContext(
        key_b=_KEY_B,
        ancestor_header=_ANCESTOR,
        seed_b=noise_seed_b(whole.digest, _KEY_B, _P_B),
        p_b=_P_B,
        codes=None,
        scales=None,
        retained=retained,
        regenerate=regenerate,
    )
    b = ctx.opening()
    assert b.codes is None and b.commitment is None and reads == []
    assert b.regenerated.commitment is retained and retained.digest == whole.digest
    assert b.regenerated.read_rows is regenerate

    ctx.seed_b = bytes(32)
    with pytest.raises(RuntimeError, match="disagrees"):
        ctx.opening()
    ctx.retained = None
    with pytest.raises(RuntimeError, match="neither host planes nor retained subtrees"):
        ctx.opening()
