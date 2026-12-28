"""The Python compressions rebuild MerkleTree's nodes and root.

Run after ``maturin develop`` in this directory: ``pytest tests``."""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
from pearl_blake3 import ALLOWED_CHUNK_LENS, MerkleTree, chunk_cvs, parent_cvs, root_cv

_PROC_TASK = Path("/proc/self/task")

KEY = bytes(range(32))


def _data(size: int) -> bytes:
    return bytes((i * 2654435761 + 7) & 0xFF for i in range(size))


def _digests(blob: bytes) -> list[bytes]:
    return [blob[i : i + 32] for i in range(0, len(blob), 32)]


def _root(leaves: list[bytes]) -> bytes:
    """MerkleTree's fold: pairs combine, an odd last node is promoted, and
    the top two combine with the ROOT flag."""
    layer = leaves
    while len(layer) > 2:
        pairs = len(layer) // 2
        parents = _digests(
            parent_cvs(b"".join(layer[0 : 2 * pairs : 2]), b"".join(layer[1 : 2 * pairs : 2]), KEY)
        )
        layer = parents + layer[2 * pairs :]
    return root_cv(layer[0], layer[1], KEY)


@pytest.mark.parametrize("chunk_len", ALLOWED_CHUNK_LENS)
@pytest.mark.parametrize("leaves", [2, 3, 5, 8, 37])
def test_the_compressions_rebuild_the_tree(chunk_len, leaves):
    data = _data(leaves * chunk_len)
    tree = MerkleTree(data, KEY, chunk_len)
    cvs = _digests(chunk_cvs(data, KEY, 0, chunk_len))
    assert cvs == list(tree.leaf_hashes)
    assert _root(cvs) == tree.root


def test_leaves_hash_at_their_own_position():
    data = _data(16 * 256)
    whole = chunk_cvs(data, KEY, 0, 256)
    assert chunk_cvs(data[5 * 256 :], KEY, 5, 256) == whole[5 * 32 :]
    assert chunk_cvs(data[5 * 256 :], KEY, 0, 256) != whole[5 * 32 :]


@pytest.mark.parametrize(
    "buffer", [bytearray, memoryview, lambda data: memoryview(bytearray(data))]
)
def test_a_tree_owns_a_copy_of_any_contiguous_buffer(buffer):
    data = _data(5 * 256)
    want = MerkleTree(data, KEY, 256)
    source = buffer(data)
    tree = MerkleTree(source, KEY, 256)
    if not memoryview(source).readonly:
        source[:] = bytes(len(source))
    assert tree.root == want.root
    leaves = [0, 3, 4]
    got, expected = tree.get_multileaf_proof(leaves), want.get_multileaf_proof(leaves)
    assert (got.leaf_data, got.root) == (expected.leaf_data, expected.root)
    assert got.verify(KEY)


@pytest.mark.parametrize("chunk_len", ALLOWED_CHUNK_LENS)
# One-leaf, multi-leaf, and multi-piece copy sizes.
@pytest.mark.parametrize("size", [1, 1024, 1025, 4096, (3 << 20) - 1024, (3 << 20) + 5])
def test_a_tree_holds_every_byte_in_place(size, chunk_len):
    data = random.Random(size).randbytes(size)
    tree = MerkleTree(data, KEY, chunk_len)
    proof = tree.get_multileaf_proof(list(range(len(tree.leaf_hashes))))
    assert b"".join(proof.leaf_data) == data + bytes(-size % chunk_len)
    if size % chunk_len == 0:  # a proof of a partial leaf carries it zero-padded
        assert proof.verify(KEY)
    if size > chunk_len:
        whole = size - size % chunk_len
        cvs = chunk_cvs(data[:whole], KEY, 0, chunk_len)
        assert b"".join(tree.leaf_hashes[: whole // chunk_len]) == cvs


def test_an_empty_tree_has_no_leaves():
    assert MerkleTree(b"", KEY).leaf_hashes == []


def test_a_tree_refuses_a_strided_buffer():
    with pytest.raises(ValueError, match="C-contiguous"):
        MerkleTree(memoryview(_data(1024))[::2], KEY, 256)


def test_bad_arguments_raise():
    data = _data(4 * 256)
    with pytest.raises(ValueError, match="not in"):
        MerkleTree(data[:64], KEY, 100)
    with pytest.raises(ValueError, match="not in"):
        MerkleTree(data, KEY, 100)
    with pytest.raises(ValueError, match="key must be exactly 32 bytes"):
        chunk_cvs(data, KEY[:31], 0, 256)
    with pytest.raises(ValueError, match="not in"):
        chunk_cvs(data, KEY, 0, 100)
    with pytest.raises(ValueError, match="whole 256-byte leaves"):
        chunk_cvs(data[:300], KEY, 0, 256)
    with pytest.raises(ValueError, match="addressable"):
        chunk_cvs(data, KEY, 2**64 - 3, 256)
    with pytest.raises(ValueError, match="whole 32-byte digests"):
        parent_cvs(bytes(33), bytes(33), KEY)
    with pytest.raises(ValueError, match="left holds 2 digests, right 1"):
        parent_cvs(bytes(64), bytes(32), KEY)
    with pytest.raises(ValueError, match="exactly 32 bytes"):
        root_cv(bytes(31), bytes(32), KEY)


_POOL_PROBE = """\
import json, sys
from pathlib import Path
from pearl_blake3 import MerkleTree

size, chunk_len = int(sys.argv[1]), int(sys.argv[2])
proc = Path("/proc/self/task")
tasks = lambda: (
    {t.name: (t / "comm").read_text().strip() for t in proc.iterdir()}
    if proc.exists()
    else {}
)
data = bytes((i * 2654435761 + 7) & 0xFF for i in range(min(size, 4096)))
if size > len(data):
    data = (data * (size // len(data) + 1))[:size]
before = tasks()
try:
    tree = MerkleTree(data, bytes(range(32)), chunk_len)
except ValueError as e:
    print(json.dumps({"error": str(e)}))
else:
    added = [name for tid, name in tasks().items() if tid not in before]
    print(json.dumps({"added": added, "root": tree.root.hex()}))
"""


def _probe_build(size: int, chunk_len: int = 1024, **env_vars: str) -> dict:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PEARL_MERKLE_BUILD_THREADS", "RAYON_NUM_THREADS")
    }
    env.update(env_vars)
    res = subprocess.run(
        [sys.executable, "-c", _POOL_PROBE, str(size), str(chunk_len)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


@pytest.mark.skipif(not _PROC_TASK.exists(), reason="reads /proc")
@pytest.mark.parametrize(
    ("size", "chunk_len", "env_vars", "expected_threads"),
    [
        (4 << 20, 1024, {}, 8),
        (4 << 20, 1024, {"PEARL_MERKLE_BUILD_THREADS": "2"}, 2),
        (4 << 20, 1024, {"PEARL_MERKLE_BUILD_THREADS": "2", "RAYON_NUM_THREADS": "1"}, 2),
        (4 << 20, 1024, {"PEARL_MERKLE_BUILD_THREADS": "2", "RAYON_NUM_THREADS": "16"}, 2),
        (1024, 1024, {}, 0),
        (512, 256, {}, 8),
    ],
)
def test_build_pool_threads(size, chunk_len, env_vars, expected_threads):
    out = _probe_build(size, chunk_len, **env_vars)
    added = out["added"]
    assert len(added) == expected_threads, added
    assert all(name.startswith("merkle-") for name in added), added


@pytest.mark.parametrize("bad", ["0", "", "-1", "abc"])
def test_invalid_build_threads_raises_value_error(bad):
    out = _probe_build(4096, PEARL_MERKLE_BUILD_THREADS=bad)
    assert "error" in out
    assert "PEARL_MERKLE_BUILD_THREADS" in out["error"]
    assert bad in out["error"]


def test_root_matches_across_thread_counts():
    r1 = _probe_build(4 << 20, PEARL_MERKLE_BUILD_THREADS="1")["root"]
    r8 = _probe_build(4 << 20, PEARL_MERKLE_BUILD_THREADS="8")["root"]
    assert r1 == r8
