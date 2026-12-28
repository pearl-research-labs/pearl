"""Keyed BLAKE3 Merkle commitments and openings for FP8/v4 operands and MoE routing."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pearl_mining
import torch
from blake3 import blake3
from pearl_blake3 import MerkleProof, MerkleTree, chunk_cvs, parent_cvs, root_cv

from .protocol import HashId, encode_u32_le, hash_id_for_leaf


def tensor_bytes(t: torch.Tensor) -> bytes:
    return t.detach().contiguous().flatten().view(torch.uint8).numpy().tobytes()


@dataclass(frozen=True)
class MatrixMerkleProof:
    proof: MerkleProof
    row_indices: list[int]

    @property
    def root(self) -> bytes:
        return bytes(self.proof.root)


@dataclass
class MatrixCommitment:
    tree: MerkleTree
    digest: bytes
    rows: int
    row_nbytes: int
    hash_id: HashId

    def open(self, row_indices: list[int]) -> MatrixMerkleProof:
        leaf_idx = MerkleTree.compute_leaf_indices_from_rows(
            list(row_indices),
            (self.rows, self.row_nbytes),
            self.hash_id.chunk_len,
        )
        return MatrixMerkleProof(self.tree.get_multileaf_proof(leaf_idx), list(row_indices))


def commit_matrix(t: torch.Tensor, key: bytes, hash_id: HashId) -> MatrixCommitment:
    """Commit one 2D host plane under ``key``.

    The tree reads a whole-leaf plane's memory without the GIL. During the call, nothing may
    write to, resize, move or free that memory: no other thread, no other process that shares
    it, and no unfinished GPU copy into it.
    """
    assert t.dim() == 2
    row_nbytes = t.shape[1] * t.element_size()
    # The tree reads the plane's own memory: copying it into ``bytes`` would hold the GIL.
    # Planes are whole leaves at the mining shapes; only one ending in a partial leaf is padded.
    data = _host_bytes(t)
    if data.size % hash_id.chunk_len:
        data = hash_id.pad(data.tobytes())
    tree = MerkleTree(data=data, key=key, chunk_len=hash_id.chunk_len)
    return MatrixCommitment(tree, bytes(tree.root), t.shape[0], row_nbytes, hash_id)


@dataclass
class PlanarCommitment:
    parts: list[MatrixCommitment]
    digest: bytes

    def open(self, row_indices: list[int]) -> list[MatrixMerkleProof]:
        return [part.open(row_indices) for part in self.parts]


def commit_planes(
    planes: Sequence[torch.Tensor],
    key: bytes,
    hash_id: HashId | int,
) -> PlanarCommitment:
    """Commit each 2D plane under ``key`` and combine their roots into ``HA``/``HB``.

    Nothing may write to, resize, move or free any plane's memory during the call (see
    ``commit_matrix``).
    """
    resolved = hash_id if isinstance(hash_id, HashId) else hash_id_for_leaf(hash_id)
    assert len(planes) >= 1
    rows = planes[0].shape[0]
    assert all(p.shape[0] == rows for p in planes), "planes must share the row count"
    parts = [commit_matrix(p, key, resolved) for p in planes]
    digest = blake3(b"".join(part.digest for part in parts), key=key).digest()
    return PlanarCommitment(parts, digest)


def commit_routing(routing_tokens: list[int], key_a: bytes, hash_id: HashId) -> MerkleTree:
    raw = b"".join(encode_u32_le(token) for token in routing_tokens)
    return MerkleTree(data=hash_id.pad(raw), key=key_a, chunk_len=hash_id.chunk_len)


def hash_offsets(end_offsets: list[int], key_a: bytes, hash_id: HashId) -> bytes:
    raw = b"".join(encode_u32_le(offset) for offset in end_offsets)
    tree = MerkleTree(data=hash_id.pad(raw), key=key_a, chunk_len=hash_id.chunk_len)
    return bytes(tree.root)


def routing_leaf_indices(start: int, end: int, hash_id: HashId) -> list[int]:
    if not 0 <= start < end:
        raise ValueError(f"routing slice [{start}, {end}) must be non-empty")
    chunk = hash_id.chunk_len
    return list(range(4 * start // chunk, -(-4 * end // chunk)))


# ---------------------------------------------------------------------------
# Retained subtree chaining values: commit a plane once, open it later from
# regenerated rows without keeping the plane.
# ---------------------------------------------------------------------------

# Plane bytes under one retained chaining value: a proof regenerates whole subtrees.
SUBTREE_BYTES = 1 << 20
_CV = 32


def _subtree_leaves(total_leaves: int, chunk_len: int) -> int:
    """Leaves per retained subtree: ``SUBTREE_BYTES`` worth, but fewer than the whole tree,
    so the root is always the ROOT-flagged merge of two nodes at or above the retained level."""
    leaves = max(1, SUBTREE_BYTES // chunk_len)
    while leaves > 1 and leaves >= total_leaves:
        leaves //= 2
    return leaves


def _parent_layer(layer: bytes, key: bytes) -> bytes:
    """One Merkle layer up (an odd last node is carried, as ``MerkleTree`` does)."""
    nodes = np.frombuffer(layer, dtype=np.uint8).reshape(-1, _CV)
    paired = nodes[: len(nodes) // 2 * 2].reshape(-1, 2 * _CV)
    parents = bytes(parent_cvs(paired[:, :_CV].tobytes(), paired[:, _CV:].tobytes(), key))
    return parents + (nodes[-1].tobytes() if len(nodes) % 2 else b"")


def _layers_to_one(layer: bytes, key: bytes) -> list[bytes]:
    layers = [layer]
    while len(layers[-1]) > _CV:
        layers.append(_parent_layer(layers[-1], key))
    return layers


def _host_bytes(plane: torch.Tensor) -> np.ndarray:
    if plane.device.type != "cpu":
        raise ValueError("commitments hash host planes")
    return plane.contiguous().view(torch.uint8).flatten().numpy()


@dataclass(frozen=True)
class RetainedPlane:
    """One committed ``rows x row_nbytes`` plane kept as the chaining values of its
    ``subtree_leaves``-leaf subtrees (``MerkleTree`` nodes) instead of its bytes."""

    key: bytes
    hash_id: HashId
    rows: int
    row_nbytes: int
    subtree_leaves: int
    cvs: bytes
    root: bytes

    @property
    def nbytes(self) -> int:
        return self.rows * self.row_nbytes

    @property
    def total_leaves(self) -> int:
        return -(-self.nbytes // self.hash_id.chunk_len)

    @cached_property
    def _upper_layers(self) -> list[bytes]:
        # From the retained level up to the two nodes under the root.
        return _layers_to_one(self.cvs, self.key)[:-1]

    def block_bytes(self, block: int) -> tuple[int, int]:
        """The plane bytes ``[start, stop)`` under retained value ``block``."""
        if self.total_leaves == 1:
            return 0, self.nbytes
        span = self.subtree_leaves * self.hash_id.chunk_len
        return block * span, min((block + 1) * span, self.nbytes)

    def leaf_blocks(self, row_indices: Sequence[int]) -> tuple[list[int], list[int]]:
        """The leaves opening ``row_indices`` and the retained blocks holding them."""
        leaves = MerkleTree.compute_leaf_indices_from_rows(
            list(row_indices), (self.rows, self.row_nbytes), self.hash_id.chunk_len
        )
        depth = self.subtree_leaves.bit_length() - 1
        return leaves, sorted({leaf >> depth for leaf in leaves})

    def _regenerated_blocks(
        self, needed: Sequence[int], data: Callable[[int, int], bytes]
    ) -> tuple[dict[int, list[bytes]], dict[int, bytes]]:
        """Each needed block's Merkle layers and zero-padded bytes, checked against its CV."""
        chunk = self.hash_id.chunk_len
        blocks: dict[int, list[bytes]] = {}
        payloads: dict[int, bytes] = {}
        for block in needed:
            start, stop = self.block_bytes(block)
            raw = data(start, stop)
            if len(raw) != stop - start:
                raise ValueError(f"plane bytes [{start}, {stop}) regenerated {len(raw)} bytes")
            payload = raw + bytes(-len(raw) % chunk)
            leaves = bytes(chunk_cvs(payload, self.key, start // chunk, chunk))
            layers = _layers_to_one(leaves, self.key)
            if layers[-1] != self.cvs[block * _CV : (block + 1) * _CV]:
                raise ValueError(f"regenerated subtree {block} does not match its retained value")
            blocks[block] = layers
            payloads[block] = payload
        return blocks, payloads

    def open(
        self, row_indices: Sequence[int], data: Callable[[int, int], bytes]
    ) -> MatrixMerkleProof:
        """Open ``row_indices`` from ``data(start, stop)``, the plane's bytes ``[start, stop)``
        regenerated on demand. Each regenerated subtree must hash to its retained value."""
        chunk = self.hash_id.chunk_len
        leaf_idx, needed = self.leaf_blocks(row_indices)
        if self.total_leaves == 1:
            payload = self.hash_id.pad(data(0, self.nbytes))
            if blake3(payload, key=self.key).digest() != self.root:
                raise ValueError("regenerated rows do not reproduce the committed plane")
            proof = MerkleProof([payload], [0], self.root, [], 1)
            return MatrixMerkleProof(proof, list(row_indices))

        depth = self.subtree_leaves.bit_length() - 1
        blocks, payloads = self._regenerated_blocks(needed, data)

        def node(level: int, index: int) -> bytes:
            if level >= depth:
                return self._upper_layers[level - depth][index * _CV : (index + 1) * _CV]
            block = index >> (depth - level)
            local = index - (block << (depth - level))
            return blocks[block][level][local * _CV : (local + 1) * _CV]

        siblings = _multileaf_siblings(leaf_idx, self.total_leaves, node)
        leaf_data = []
        for leaf in leaf_idx:
            block = leaf >> depth
            offset = (leaf - (block << depth)) * chunk
            leaf_data.append(payloads[block][offset : offset + chunk])
        proof = MerkleProof(leaf_data, list(leaf_idx), self.root, siblings, self.total_leaves)
        return MatrixMerkleProof(proof, list(row_indices))


def _multileaf_siblings(
    leaf_idx: Sequence[int], total_leaves: int, node: Callable[[int, int], bytes]
) -> list[bytes]:
    """The sibling walk of ``MerkleTree.get_multileaf_proof`` over ``node(level, index)``."""
    siblings: list[bytes] = []
    current = sorted(set(leaf_idx))
    level_len, level = total_leaves, 0
    while level_len > 1 and current:
        members = set(current)
        for i in current:
            if i % 2:
                if i - 1 not in members:
                    siblings.append(node(level, i - 1))
            elif i + 1 not in members and i + 1 < level_len:
                siblings.append(node(level, i + 1))
        current = sorted({i // 2 for i in current})
        level_len = -(-level_len // 2)
        level += 1
    return siblings


def retain_plane(
    plane: torch.Tensor, key: bytes, hash_id: HashId, *, threads: int
) -> RetainedPlane:
    """Hash a host plane into its retained subtree values (``pearl_mining.cpu_b_subtree_roots``)
    and fold them into the plane's Merkle root (``parent_cvs`` / ``root_cv``)."""
    assert plane.dim() == 2
    rows, row_nbytes = plane.shape[0], plane.shape[1] * plane.element_size()
    data = _host_bytes(plane)
    if data.size == 0:
        raise ValueError("cannot retain an empty plane")
    chunk = hash_id.chunk_len
    total_leaves = -(-data.size // chunk)
    if total_leaves == 1:
        root = blake3(hash_id.pad(data.tobytes()), key=key).digest()
        return RetainedPlane(key, hash_id, rows, row_nbytes, 1, root, root)
    leaves = _subtree_leaves(total_leaves, chunk)
    span = leaves * chunk
    bulk = data.size // span * span
    parts = []
    for first, part in ((0, data[:bulk]), (bulk // chunk, data[bulk:])):
        if not part.size:
            continue
        if part.size % chunk:
            part = np.concatenate([part, np.zeros(-part.size % chunk, dtype=np.uint8)])
        roots = np.empty(-(-part.size // span) * _CV, dtype=np.uint8)
        pearl_mining.cpu_b_subtree_roots(key, part, first, chunk, leaves, roots, threads)
        parts.append(roots.tobytes())
    cvs = b"".join(parts)
    top = _layers_to_one(cvs, key)[-2]
    root = bytes(root_cv(top[:_CV], top[_CV:], key))
    return RetainedPlane(key, hash_id, rows, row_nbytes, leaves, cvs, root)


# Regenerates the committed ``(codes, scales)`` host rows of a row slice.
type RowsReader = Callable[[slice], tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class RetainedPlanarCommitment:
    """``HA``/``HB`` of a planar operand whose planes are kept only as retained subtree values."""

    parts: tuple[RetainedPlane, ...]
    digest: bytes

    @property
    def key(self) -> bytes:
        return self.parts[0].key

    def open(self, row_indices: Sequence[int], read_rows: RowsReader) -> list[MatrixMerkleProof]:
        """Open ``row_indices`` of every plane from ``read_rows(rows)``, which regenerates every
        plane's rows ``rows`` (host tensors, plane order). One contiguous read covers every
        subtree the opening touches."""
        spans = []
        for part in self.parts:
            for block in part.leaf_blocks(row_indices)[1]:
                start, stop = part.block_bytes(block)
                spans.append((start // part.row_nbytes, -(-stop // part.row_nbytes)))
        first, last = min(s for s, _ in spans), max(e for _, e in spans)
        planes = [_host_bytes(p) for p in read_rows(slice(first, last))]
        if len(planes) != len(self.parts):
            raise ValueError(f"regenerated {len(planes)} planes, committed {len(self.parts)}")

        def reader(index: int) -> Callable[[int, int], bytes]:
            base = first * self.parts[index].row_nbytes
            plane = planes[index]
            return lambda start, stop: plane[start - base : stop - base].tobytes()

        return [part.open(row_indices, reader(i)) for i, part in enumerate(self.parts)]


def retain_planes(
    planes: Sequence[torch.Tensor],
    key: bytes,
    leaf: int,
    *,
    threads: int,
) -> RetainedPlanarCommitment:
    """``commit_planes``' digest from retained subtree values instead of whole trees."""
    assert len(planes) >= 1
    resolved = hash_id_for_leaf(leaf)
    rows = planes[0].shape[0]
    assert all(p.shape[0] == rows for p in planes), "planes must share the row count"
    parts = tuple(retain_plane(p, key, resolved, threads=threads) for p in planes)
    digest = blake3(b"".join(part.root for part in parts), key=key).digest()
    return RetainedPlanarCommitment(parts, digest)
