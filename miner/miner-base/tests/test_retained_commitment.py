"""Openings from retained subtree chaining values equal whole-tree ``MerkleTree`` openings."""

import random

import pytest
import torch
from miner_base import commitment as cm
from miner_base.commitment import commit_planes, retain_plane, retain_planes
from miner_base.protocol import HashId

_KEY = bytes(range(32))


def _planes(rows: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    codes = torch.randint(-127, 128, (rows, k), generator=gen, dtype=torch.int8)
    scales = torch.rand(rows, k // 8, generator=gen).to(torch.bfloat16)
    return codes, scales


def _same_proof(got, want) -> None:
    assert got.row_indices == want.row_indices
    a, b = got.proof, want.proof
    assert bytes(a.root) == bytes(b.root)
    assert list(a.leaf_indices) == list(b.leaf_indices)
    assert [bytes(x) for x in a.leaf_data] == [bytes(x) for x in b.leaf_data]
    assert [bytes(x) for x in a.siblings] == [bytes(x) for x in b.siblings]
    assert a.total_leaves == b.total_leaves


@pytest.fixture
def small_subtrees(monkeypatch):
    # Small planes still span several retained subtrees (and partial last ones).
    monkeypatch.setattr(cm, "SUBTREE_BYTES", 4096)


@pytest.mark.parametrize("hash_id", list(HashId))
@pytest.mark.parametrize(("rows", "k"), [(1, 8), (3, 64), (37, 512), (256, 768), (130, 2048)])
def test_retained_digest_and_openings_match_whole_trees(small_subtrees, hash_id, rows, k):
    codes, scales = _planes(rows, k, seed=rows * k)
    whole = commit_planes([codes, scales], _KEY, hash_id)
    retained = retain_planes([codes, scales], _KEY, hash_id, threads=4)
    assert retained.digest == whole.digest
    assert [p.root for p in retained.parts] == [p.digest for p in whole.parts]

    reads = []

    def read_rows(span: slice) -> tuple[torch.Tensor, torch.Tensor]:
        reads.append(span)
        return codes[span], scales[span]

    rng = random.Random(rows * 7 + k)
    tile = min(rows, 16)
    openings = [[rng.randrange(rows)] for _ in range(4)]
    openings.append(list(range(rows - tile, rows)))  # the last (partial) leaves
    openings.append(sorted(rng.sample(range(rows), min(rows, 5))))  # scattered rows
    for row_indices in openings:
        got = retained.open(row_indices, read_rows)
        want = whole.open(row_indices)
        for g, w in zip(got, want, strict=True):
            _same_proof(g, w)
    assert reads and all(0 <= s.start < s.stop <= rows for s in reads)


def test_default_subtree_size_on_a_multi_mib_plane():
    codes, scales = _planes(1100, 4096, seed=3)  # 4.3 MiB codes: 5 retained subtrees
    whole = commit_planes([codes, scales], _KEY, HashId.BLAKE3_CHUNK_1024)
    retained = retain_planes([codes, scales], _KEY, HashId.BLAKE3_CHUNK_1024, threads=8)
    assert retained.digest == whole.digest
    assert retained.parts[0].subtree_leaves == cm.SUBTREE_BYTES // 1024
    rows = list(range(512, 768))
    got = retained.open(rows, lambda span: (codes[span], scales[span]))
    for g, w in zip(got, whole.open(rows), strict=True):
        _same_proof(g, w)


def test_regenerated_rows_must_reproduce_the_retained_values(small_subtrees):
    codes, scales = _planes(64, 512, seed=5)
    retained = retain_planes([codes, scales], _KEY, HashId.BLAKE3_CHUNK_1024, threads=2)
    wrong = codes.clone()
    wrong[10, 0] ^= 1
    with pytest.raises(ValueError, match="retained value"):
        retained.open([10], lambda span: (wrong[span], scales[span]))


def test_retain_plane_refuses_an_empty_plane():
    with pytest.raises(ValueError, match="empty"):
        retain_plane(
            torch.empty(0, 16, dtype=torch.uint8), bytes(32), HashId.BLAKE3_CHUNK_1024, threads=1
        )
