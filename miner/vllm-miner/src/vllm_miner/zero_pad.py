"""Zero-plus-nonce pad planes for decode MoE LPS launches (:mod:`.lps`).

A pad plane is ``T`` zero rows with an 8-byte nonce in the last row's last 64
elements, one byte per 8-element group (code 127, scale ``bf16(b / 127)``).
Nothing in it depends on serving data, so its A commitment is computed on the
host: the planes are constants plus the nonce tail, their roots at the
1024-byte leaf are keyed BLAKE3 over a prefix hashed once per ``keyA``,
``HR || HO`` of the constant pad routing are per-header constants, and the
commit stats are zero but for the nonce block's. A worker thread commits each
layer's 256-byte record :data:`RING` steps ahead; the replay seam copies the
next step's records to the device (:func:`stage_replay`), where
``noisy_quant``'s pad-plane launch scatters a record into place and prepares
the launch.
"""

from __future__ import annotations

import collections
import functools
import secrets
import threading
import time
from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from blake3 import blake3
from miner_utils import get_logger

from .capture import cuda_device_index
from .moe import MoeRouting
from .state import LayerBuffers, LayerState

if TYPE_CHECKING:
    from pearl_gemm import NoisyQuantConfig

ZERO_PAD_LEAF = 1024
_NONCE_SIZE = 8
# One nonce byte per 8-element prequant group: the nonce tail spans the last
# row's trailing 64 elements.
_GROUP = 8
NONCE_TAIL_ELEMS = _NONCE_SIZE * _GROUP
_STATS_BLOCK_ELEMS = 512
# ``pre_quant``'s encoding of a group whose only nonzero element is a byte
# value ``b`` at its column 0: code 127 there with scale ``bf16(b / 127)``;
# an all-zero group is all-zero codes with the floor scale below.
_NONCE_CODE = 127
_ZERO_SCALE_BITS = 0x0A01
# Record bytes per staged layer: a_keys | HR || HO | codes tail | scales tail
# | stats pair | pad.
_REC = 256
# Staged layers per device; every captured graph's records live at fixed
# addresses, so the staging is allocated once at this capacity.
MAX_SLOTS = 256
# Number of future steps the background worker pre-commits ahead of replay.
RING = 16
# Below this ring depth, stage() wakes the worker immediately even before
# prefetch_replay() runs at the end of sample_tokens.
_RING_LOW_WATER = 4
# Pinned host staging buffers in the H2D ring so the oldest copy completes
# before reuse.
_HOST_RING = 16
# Records committed per batch before yielding the GIL to the serving thread.
_YIELD_RECORDS = 8

_LOGGER = get_logger(__name__)

_lock = threading.Lock()
_WORKSPACES: dict[tuple, ZeroPadWorkspace] = {}
# (device, T, k) -> that plane shape's stager
_STAGERS: dict[tuple[int, int, int], ZeroPadStager] = {}


def _byte_encoding() -> tuple[bytes, bytes]:
    """``pre_quant``'s 256 code bytes and bf16 scales of a group holding byte ``b``."""
    values = torch.arange(256, dtype=torch.float32)
    codes = torch.where(values > 0, _NONCE_CODE, 0).to(torch.int8)
    scales = (values / 127).to(torch.bfloat16).view(torch.int16)
    scales[0] = _ZERO_SCALE_BITS
    return codes.view(torch.uint8).numpy().tobytes(), scales.numpy().tobytes()


def _fill_zero_planes(codes: torch.Tensor, scales: torch.Tensor) -> None:
    """``pre_quant``'s planes of the zero matrix."""
    codes.zero_()
    scales.view(torch.int16).fill_(_ZERO_SCALE_BITS)


class NonceLuts:
    """Every nonce byte's encoding and its commit-stats terms, probed with one
    ``tensor_hash_plus_stats_b`` over ``(256, 512)`` planes (row ``b`` holds byte ``b``)."""

    _VALUES = 256
    _K = 512

    def __init__(self, device: torch.device) -> None:
        from pearl_gemm import (
            TensorHashConfig,
            tensor_hash_plus_stats_b,
            tensor_hash_workspace_bytes,
        )

        self.code_bytes, self.scale_bytes = _byte_encoding()
        self.zero_scale = self.scale_bytes[0:2]
        codes = torch.zeros(self._VALUES, self._K, dtype=torch.int8, device=device)
        scales = torch.empty(self._VALUES, self._K // _GROUP, dtype=torch.bfloat16, device=device)
        _fill_zero_planes(codes, scales)
        codes[:, 0] = torch.frombuffer(bytearray(self.code_bytes), dtype=torch.int8).to(device)
        scales[:, 0] = torch.frombuffer(bytearray(self.scale_bytes), dtype=torch.bfloat16).to(
            device
        )
        config = TensorHashConfig()
        stats = torch.zeros(2 * self._VALUES, dtype=torch.float32, device=device)
        roots = torch.zeros(2, 32, dtype=torch.uint8, device=device)
        tensor_hash_plus_stats_b(
            codes,
            scales,
            torch.zeros(32, dtype=torch.uint8, device=device),
            roots[0],
            roots[1],
            torch.zeros(
                tensor_hash_workspace_bytes(self._VALUES, self._K, config),
                dtype=torch.uint8,
                device=device,
            ),
            stats,
            config=config,
        )
        codes, scales = codes.cpu(), scales.cpu()
        pairs = stats.cpu().reshape(self._VALUES, 2).numpy()
        self.absmax = pairs[:, 1].copy()
        # The kernel accumulates a group's term with one fp32 FMA, so the
        # exact fp32 operands are kept (scale^2 and code^2 are both exact).
        scale_f32 = scales[:, 0].float().numpy()
        self.scale_sq = (scale_f32 * scale_f32).astype(np.float32)
        code_f32 = codes[:, 0].numpy().astype(np.float32)
        self.code_sq = (code_f32 * code_f32).astype(np.float32)
        # The kernel folds the 8 nonce groups as byte pairs FMA-chained (exact
        # in fp64 before one fp32 rounding), pairs summed pairwise in fp32.
        terms = self.scale_sq.astype(np.float64) * self.code_sq.astype(np.float64)
        first = terms.astype(np.float32).astype(np.float64)
        self._units = (first[:, None] + terms[None, :]).astype(np.float32).reshape(-1)

    def stats_batch(self, nonces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(sumsq, absmax)`` (fp32) of the nonce blocks of ``(n, 8)`` uint8 nonces."""
        units = self._units[nonces[:, 0::2].astype(np.int64) * 256 + nonces[:, 1::2]]
        sumsq = (units[:, 0] + units[:, 1]) + (units[:, 2] + units[:, 3])
        return sumsq, self.absmax[nonces].max(axis=1)


@functools.cache
def _nonce_luts(index: int) -> NonceLuts:
    return NonceLuts(torch.device("cuda", index))


def _split_last_leaf(nbytes: int) -> tuple[int, int]:
    """``(prefix bytes, real bytes in the last leaf)`` of a plane."""
    prefix = (nbytes - 1) // ZERO_PAD_LEAF * ZERO_PAD_LEAF
    return prefix, nbytes - prefix


class PlaneHasher:
    """The host A roots of a ``(t, k)`` pad plane pair: :meth:`rekey` hashes the
    nonce-independent prefixes once per ``keyA``, :meth:`roots` finalizes copies
    over the last leaves (at the 1024-byte leaf the keyed Merkle root is the
    flat keyed BLAKE3)."""

    def __init__(self, t: int, k: int, luts: NonceLuts) -> None:
        self.t, self.k, self.luts = t, k, luts
        self._codes_prefix, codes_last = _split_last_leaf(t * k)
        self._scales_prefix, scales_last = _split_last_leaf(t * (k // _GROUP) * 2)
        self._codes_off = codes_last - NONCE_TAIL_ELEMS
        self._scales_off = scales_last - 2 * _NONCE_SIZE
        scales_tail = bytearray(ZERO_PAD_LEAF)
        scales_tail[:scales_last] = luts.zero_scale * (scales_last // 2)
        self._codes_leaf = bytearray(ZERO_PAD_LEAF)
        self._scales_leaf = scales_tail
        self.key_a: bytes | None = None
        self._h_codes: blake3 | None = None
        self._h_scales: blake3 | None = None

    def rekey(self, key_a: bytes) -> None:
        if key_a == self.key_a:
            return
        self._h_codes = blake3(bytes(self._codes_prefix), key=key_a, max_threads=blake3.AUTO)
        self._h_scales = blake3(
            self.luts.zero_scale * (self._scales_prefix // 2), key=key_a, max_threads=blake3.AUTO
        )
        self.key_a = key_a

    def tails(self, nonce: bytes) -> tuple[bytes, bytes]:
        """The last row's 64 tail codes and 8 tail scales (plane bytes)."""
        codes = bytearray(NONCE_TAIL_ELEMS)
        scales = bytearray(2 * _NONCE_SIZE)
        lut_c, lut_s = self.luts.code_bytes, self.luts.scale_bytes
        for block, byte in enumerate(nonce):
            codes[block * _GROUP] = lut_c[byte]
            scales[2 * block : 2 * block + 2] = lut_s[2 * byte : 2 * byte + 2]
        return bytes(codes), bytes(scales)

    def roots(self, codes_tail: bytes, scales_tail: bytes) -> tuple[bytes, bytes]:
        assert self._h_codes is not None and self._h_scales is not None
        codes_leaf = self._codes_leaf
        codes_leaf[self._codes_off : self._codes_off + NONCE_TAIL_ELEMS] = codes_tail
        hasher = self._h_codes.copy()
        hasher.update(codes_leaf)
        root_codes = hasher.digest()
        scales_leaf = self._scales_leaf
        scales_leaf[self._scales_off : self._scales_off + 2 * _NONCE_SIZE] = scales_tail
        hasher = self._h_scales.copy()
        hasher.update(scales_leaf)
        return root_codes, hasher.digest()


@functools.lru_cache(maxsize=8)
def pad_routing_commitments(t: int, experts: int, key_a: bytes) -> bytes:
    """``HR || HO`` of the constant pad routing at the 1024-byte leaf."""
    from miner_base.commitment import commit_routing, hash_offsets
    from miner_base.protocol import HashId

    hash_id = HashId.BLAKE3_CHUNK_1024
    tokens = list(range(t)) * experts
    hr = bytes(commit_routing(tokens, key_a, hash_id).root)
    ho = hash_offsets([t * (e + 1) for e in range(experts)], key_a, hash_id)
    return hr + ho


def pad_config(ctx):
    """The layer's mining configuration at the pad plane's 1024-byte A leaf."""
    return replace(ctx.config, a_chunk_size=ZERO_PAD_LEAF)


def commit_record(
    hasher: PlaneHasher,
    nonce: bytes,
    seed_b: bytes,
    p_a: bytes,
    hrho: bytes,
    stats: bytes,
) -> bytes:
    """One launch's 256-byte record (``hasher`` keyed to the job): ``a_keys``,
    ``HR || HO``, the plane tails and the nonce block's 8-byte stats pair."""
    from miner_base.protocol import a_keys, operand_digest

    codes_tail, scales_tail = hasher.tails(nonce)
    hash_a = operand_digest(list(hasher.roots(codes_tail, scales_tail)), hasher.key_a)
    keys = a_keys(hash_a, seed_b, hasher.key_a, p_a, hrho)
    record = keys.to_bytes() + hrho + codes_tail + scales_tail + stats
    return record + bytes(_REC - len(record))


# CTAs a pad launch's ``noisy_quant`` spreads over: it runs beside the
# dispatch all-gather, which needs SMs too.
_PAD_NOISY_CTAS = 64


def _noisy_quant_config(device: torch.device, t: int, k: int) -> NoisyQuantConfig:
    """The pad launch's ``noisy_quant`` config at the ``(t, k)`` pad plane: the device's
    tuned config re-split to at most ``_PAD_NOISY_CTAS`` CTAs where a k split allows it."""
    from pearl_gemm import default_noisy_quant_config, validate_noisy_quant_config

    from .state import device_config_name, tuned

    config = replace(
        default_noisy_quant_config(), **tuned(device_config_name(device), "noisy_quant", m=t, k=k)
    )
    ctas = _PAD_NOISY_CTAS
    if t * config.noise_ksplit // config.noise_rows > ctas:
        split = next(
            (ks for ks in (4, 8, 2) if t * ks % ctas == 0 and t * ks // ctas in (16, 32)), None
        )
        if split is not None:
            config = replace(config, noise_ksplit=split, noise_rows=t * split // ctas)
    validate_noisy_quant_config(t, k, config)
    return config


@dataclass(frozen=True)
class PadLaunch:
    """One step's committed and noised pad plane, retained for a hit's proof."""

    routing: MoeRouting
    codes: torch.Tensor  # (T, k) int8 committed plane
    scales: torch.Tensor  # (T, k / 8) bf16 committed plane
    a_keys: torch.Tensor  # (96,) uint8: seedA || noise keyA || jackpot key
    a_prime: torch.Tensor  # (T, k) e4m3
    a_peel: torch.Tensor  # (T, 2R) bf16
    alpha: torch.Tensor  # (T,) bf16

    @property
    def rows(self) -> int:
        return self.codes.shape[0]

    @property
    def jackpot_key(self) -> torch.Tensor:
        return self.a_keys[64:96]


@dataclass(frozen=True)
class LpsSource:
    """``[A'_real ; A'_pad]``: ``real_rows`` unmined rows, then the pad plane's.
    With ``packed`` the rows are packed dispatch rows (``a_prime`` their code
    bytes): the dispatch gathers straight into the real rows."""

    a_prime: torch.Tensor  # (real_rows + T, k) e4m3, rows possibly strided
    a_peel: torch.Tensor  # (real_rows + T, 2R) bf16
    alpha: torch.Tensor  # (real_rows + T,) bf16
    real_rows: int
    packed: torch.Tensor | None = None  # (real_rows + T, row words) int32 under a_prime

    @staticmethod
    def allocate(
        real_rows: int, t: int, k: int, device: torch.device, row_words: int | None = None
    ) -> LpsSource:
        from pearl_gemm import R

        rows = real_rows + t
        packed = None
        if row_words is None:
            a_prime = torch.empty(rows, k, dtype=torch.float8_e4m3fn, device=device)
        else:
            packed = torch.empty(rows, row_words, dtype=torch.int32, device=device)
            a_prime = packed.view(torch.float8_e4m3fn)[:, :k]
        return LpsSource(
            a_prime,
            torch.empty(rows, 2 * R, dtype=torch.bfloat16, device=device),
            torch.empty(rows, dtype=torch.bfloat16, device=device),
            real_rows,
            packed,
        )

    def pad(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = self.real_rows
        return self.a_prime[r:], self.a_peel[r:], self.alpha[r:]


def _pad_routing(experts: int, t: int, device: torch.device) -> MoeRouting:
    """The constant pad routing: every expert routes plane rows ``[0, t)``."""
    row = torch.arange(t, dtype=torch.int32, device=device)
    exp = torch.arange(experts, dtype=torch.int32, device=device)
    return MoeRouting(
        experts,
        experts,
        row.repeat(experts),
        torch.arange(0, (experts + 1) * t, t, dtype=torch.int32, device=device),
        torch.full((experts,), t, dtype=torch.int32, device=device),
        (exp.unsqueeze(1) + row.unsqueeze(0) * experts).reshape(-1),
        torch.zeros(64, dtype=torch.uint8, device=device),
    )


@dataclass(frozen=True)
class ZeroPadWorkspace:
    """One device's pad operands, shared by the layers of a decode graph (they
    run in order): the ``[A'_real ; A'_pad]`` source, the constant planes,
    ``noisy_quant``'s scratch and the constant pad routing."""

    source: LpsSource
    codes: torch.Tensor
    scales: torch.Tensor
    stats: torch.Tensor
    a_keys: torch.Tensor
    beta: torch.Tensor
    e1: torch.Tensor
    # ``noisy_quant``'s k-slice workspaces (a pad launch leaves them untouched).
    partials: torch.Tensor
    counters: torch.Tensor
    routing: MoeRouting
    noisy_quant_config: NoisyQuantConfig
    # The LPS launch's in-GEMM peel / routing flags (zero between launches).
    launch_flags: torch.Tensor
    # Direct-combine fp32 per-row folded scale (scale * w_r) for w2 real rows.
    row_scale: torch.Tensor

    @property
    def rows(self) -> int:
        return self.source.real_rows

    @staticmethod
    def nbytes(
        rows: int,
        t: int,
        k: int,
        experts: int,
        device: torch.device,
        row_words: int | None = None,
    ) -> int:
        """Device bytes held by ``allocate`` for this shape and packed row layout."""
        from math import prod

        from pearl_gemm import R, noisy_quant_workspace_shapes
        from pearl_gemm.grouped_mixed_gemm import ROUTE_FLAG_WORDS, peel_flag_words

        # A' codes or packed dispatch rows, the 2R bf16 peel, alpha and the fp32 row scale.
        source_row_bytes = k if row_words is None else 4 * row_words
        a = (rows + t) * (source_row_bytes + 4 * R + 2 + 4)
        planes = t * k + t * (k // _GROUP) * 2 + 4 * (2 * t * k // _STATS_BLOCK_ELEMS)
        # Beta, E1, a_keys, the launch flags and the two k-slice workspaces.
        partials, counters = noisy_quant_workspace_shapes(t, k, _noisy_quant_config(device, t, k))
        scratch = t * (2 + R) + 96 + 4 * max(ROUTE_FLAG_WORDS, peel_flag_words(experts))
        scratch += 4 * (prod(partials) + prod(counters))
        # The pad routing: two (t * experts,) int32 tables, its prefix, counts
        # and commitments.
        routing = 4 * t * experts * 2 + 4 * (experts + 1) + 4 * experts + 64
        return a + planes + scratch + routing

    @staticmethod
    def allocate(
        state: LayerState, rows: int, t: int, row_words: int | None = None
    ) -> ZeroPadWorkspace:
        from pearl_gemm import R, noisy_quant_workspace_shapes, pre_quant_output_shapes
        from pearl_gemm.grouped_mixed_gemm import ROUTE_FLAG_WORDS, peel_flag_words

        device, k, experts = state.weight.device, state.k, state.experts
        codes_shape, scales_shape = pre_quant_output_shapes(t, k)
        noisy_config = _noisy_quant_config(device, t, k)
        partial_shape, counter_shape = noisy_quant_workspace_shapes(t, k, noisy_config)
        codes = torch.empty(codes_shape, dtype=torch.int8, device=device)
        scales = torch.empty(scales_shape, dtype=torch.bfloat16, device=device)
        _fill_zero_planes(codes, scales)
        return ZeroPadWorkspace(
            source=LpsSource.allocate(rows, t, k, device, row_words),
            codes=codes,
            scales=scales,
            stats=torch.zeros(
                2 * (t * k // _STATS_BLOCK_ELEMS), dtype=torch.float32, device=device
            ),
            a_keys=torch.zeros(96, dtype=torch.uint8, device=device),
            beta=torch.empty(t, dtype=torch.bfloat16, device=device),
            e1=torch.empty(t, R, dtype=torch.float8_e4m3fn, device=device),
            partials=torch.empty(partial_shape, dtype=torch.float32, device=device),
            counters=torch.zeros(counter_shape, dtype=torch.int32, device=device),
            routing=_pad_routing(experts, t, device),
            noisy_quant_config=noisy_config,
            launch_flags=torch.zeros(
                max(ROUTE_FLAG_WORDS, peel_flag_words(experts)),
                dtype=torch.int32,
                device=device,
            ),
            row_scale=torch.empty(rows + t, dtype=torch.float32, device=device),
        )

    def prepare(self, buffers: LayerBuffers, staged: torch.Tensor) -> PadLaunch:
        """The pad launch from the 256-byte record ``staged``: ``noisy_quant``'s
        pad-plane launch scatters the record into place and noises the plane
        into the source's pad rows."""
        from pearl_gemm import PadScatter, noisy_quant

        a_prime, a_peel, alpha = self.source.pad()
        u32 = torch.uint32
        noisy_quant(
            self.codes,
            self.scales,
            # The launch reads its noise key from the record: it writes a_keys itself.
            staged[32:64],
            self.stats,
            buffers.f1_hl,
            buffers.f2,
            alpha,
            self.beta,
            self.e1,
            a_prime,
            a_peel,
            self.partials,
            self.counters,
            config=self.noisy_quant_config,
            pad_only=True,
            scatter=PadScatter(
                staged.view(u32), self.a_keys.view(u32), self.routing.commitments.view(u32)
            ),
        )
        return PadLaunch(self.routing, self.codes, self.scales, self.a_keys, a_prime, a_peel, alpha)


def workspace(
    state: LayerState, rows: int, t: int, row_words: int | None = None
) -> ZeroPadWorkspace:
    """The device's shared workspace for ``state``'s shape; with ``row_words``
    the source rows are packed dispatch rows of that many int32 words, which
    the dispatch gathers into."""
    device = state.weight.device
    key = (cuda_device_index(device), rows, t, state.k, state.experts, row_words)
    with _lock:
        ws = _WORKSPACES.get(key)
        if ws is None:
            with torch.inference_mode(False):
                ws = _WORKSPACES[key] = ZeroPadWorkspace.allocate(state, rows, t, row_words)
        return ws


def _rank(device: torch.device) -> int:
    """The process's distributed rank; without a process group, the device's
    index (the only distinction between one process's stagers)."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return cuda_device_index(device)


class ZeroPadStager:
    """One device's records: a slot per layer in a device staging the captured
    scatters read at fixed addresses, a ring of pinned host images (each guarded
    by a reusable CUDA event) and a worker committing the next :data:`RING`
    steps."""

    def __init__(self, device: torch.device, t: int, k: int) -> None:
        self.device, self.t, self.k = device, t, k
        with torch.inference_mode(False):
            self.staging = torch.zeros(MAX_SLOTS, _REC, dtype=torch.uint8, device=device)
        self._host = [
            torch.zeros(MAX_SLOTS, _REC, dtype=torch.uint8, pin_memory=True)
            for _ in range(_HOST_RING)
        ]
        self._host_np = [buf.numpy() for buf in self._host]
        self._events: list[torch.cuda.Event | None] = [None] * _HOST_RING
        self._turn = 0
        self._slots: dict[int, int] = {}
        self._states: list[LayerState] = []
        luts = _nonce_luts(cuda_device_index(device))
        # The serving thread's and the worker's hashers and per-job constants.
        self._hasher, self._consts = PlaneHasher(t, k, luts), {}
        self._worker_hasher, self._worker_consts = PlaneHasher(t, k, luts), {}
        self._rank = _rank(device) & 0xFF
        self._staged_step = secrets.randbits(48)
        # (step, the job contexts committed, records) of the steps after the staged one
        self._ring: collections.deque = collections.deque()
        self._generation = 0
        self._lock = threading.Condition()
        self._worker: threading.Thread | None = None
        self._closed = False

    def slot(self, state: LayerState) -> torch.Tensor:
        """The staged record row of ``state``."""
        ident = state.layer_id
        with self._lock:
            index = self._slots.get(ident)
            if index is None:
                if len(self._states) >= MAX_SLOTS:
                    raise ValueError(f"more than {MAX_SLOTS} zero-pad records on {self.device}")
                index = self._slots[ident] = len(self._states)
                self._states.append(state)
                self._drop_ring()
        return self.staging[index]

    def holds(self, layer_ids: Collection[int]) -> bool:
        """Whether any of ``layer_ids`` has a staged record slot here."""
        with self._lock:
            return not self._slots.keys().isdisjoint(layer_ids)

    def _nonce(self, index: int, step: int) -> bytes:
        return bytes((self._rank, index & 0xFF)) + step.to_bytes(6, "little")

    def _record(self, hasher: PlaneHasher, consts: dict, index: int, ctx, step: int, stats):
        if ctx is None:
            return bytes(_REC)
        hasher.rekey(ctx.key_a)
        cached = consts.get(index)
        if cached is None or cached[0] is not ctx:
            state = self._states[index]
            cached = consts[index] = (
                ctx,
                pad_config(ctx).p_a(self.t),
                pad_routing_commitments(self.t, state.experts, ctx.key_a),
            )
        return commit_record(
            hasher, self._nonce(index, step), ctx.seed_b, cached[1], cached[2], stats
        )

    def _stats(self, indices, step: int) -> np.ndarray:
        nonces = np.frombuffer(
            b"".join(self._nonce(index, step) for index in indices), dtype=np.uint8
        ).reshape(-1, _NONCE_SIZE)
        sumsq, absmax = self._hasher.luts.stats_batch(nonces)
        return np.stack((sumsq, absmax), axis=1).astype(np.float32)

    def _records(self, ctxs: list, step: int) -> np.ndarray:
        """Every slot's record of ``step`` on the worker (yielding the GIL)."""
        pairs = self._stats(range(len(ctxs)), step)
        out = np.zeros((len(ctxs), _REC), dtype=np.uint8)
        for index, ctx in enumerate(ctxs):
            record = self._record(
                self._worker_hasher, self._worker_consts, index, ctx, step, pairs[index].tobytes()
            )
            out[index] = np.frombuffer(record, dtype=np.uint8)
            if index % _YIELD_RECORDS == _YIELD_RECORDS - 1:
                time.sleep(0)
        return out

    def _drop_ring(self) -> None:
        self._ring.clear()
        self._generation += 1
        self._lock.notify_all()

    def _work(self) -> None:
        # A failure clears ``_worker`` so the next prefetch() starts a new worker;
        # stage() commits on the serving thread meanwhile.
        try:
            while True:
                with self._lock:
                    while not self._closed and (len(self._ring) >= RING or not self._states):
                        self._lock.wait()
                    if self._closed:
                        return
                    generation = self._generation
                    step = self._ring[-1][0] if self._ring else self._staged_step
                    step = (step + 1) & ((1 << 48) - 1)
                    ctxs = [state.job_ctx for state in self._states]
                records = self._records(ctxs, step)
                with self._lock:
                    if generation == self._generation:
                        self._ring.append((step, ctxs, records))
                        self._lock.notify_all()
        except BaseException:
            _LOGGER.opt(exception=True).warning(
                f"zero-pad record worker on {self.device} failed; restarting at the next step"
            )
            with self._lock:
                if self._worker is threading.current_thread():
                    self._worker = None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._lock.notify_all()
            worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join()

    def prefetch(self) -> None:
        with self._lock:
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._work, name=f"zero-pad-{self.device}-{self.t}x{self.k}", daemon=True
                )
                self._worker.start()
            self._lock.notify_all()

    def _enqueue_records(self, records: np.ndarray, count: int) -> None:
        turn = self._turn
        event = self._events[turn]
        if event is not None and not event.query():
            event.synchronize()
        host = self._host[turn]
        self._host_np[turn][:count] = records
        self.staging[:count].copy_(host[:count], non_blocking=True)
        if event is None:
            event = self._events[turn] = torch.cuda.Event()
        event.record()
        self._turn = (turn + 1) % len(self._host)

    def stage(self) -> None:
        """Copy the next step's records to the device staging on the current
        stream: the worker's, any slot whose job changed recommitted here."""
        if self._worker is None:
            self.prefetch()
        with self._lock:
            count = len(self._states)
            if not count:
                return
            ctxs = [state.job_ctx for state in self._states]
            step = (self._staged_step + 1) & ((1 << 48) - 1)
            # An entry for an earlier step is the worker's step in flight when this
            # thread last committed one itself: already staged.
            while self._ring and self._ring[0][0] != step:
                self._ring.popleft()
            if self._ring:
                _, committed, records = self._ring.popleft()
                changed = [i for i, ctx in enumerate(ctxs) if ctx is not committed[i]]
                # The rest of the ring was committed for the old job too.
                stale = bool(changed)
            else:
                # The worker is behind: commit this step here, and keep what it has
                # in flight for the steps after it.
                records, changed = np.zeros((count, _REC), dtype=np.uint8), list(range(count))
                stale = False
            self._staged_step = step
            if stale:
                self._drop_ring()
            elif len(self._ring) < _RING_LOW_WATER:
                # Only wake the worker on the serving critical path when the
                # ring is running low; otherwise prefetch_replay() at step end
                # wakes it right before the host gap so it never fights for the
                # GIL during execute_model / sample_tokens.
                self._lock.notify_all()

        # Commit any changed/fallback slots and enqueue the H2D copy outside
        # self._lock so the worker thread can commit the next step concurrently.
        if changed:
            pairs = self._stats(changed, step)
            for pair, index in zip(pairs, changed, strict=True):
                record = self._record(
                    self._hasher, self._consts, index, ctxs[index], step, pair.tobytes()
                )
                records[index] = np.frombuffer(record, dtype=np.uint8)
        self._enqueue_records(records, count)


def prepare_pad(ws: ZeroPadWorkspace, state: LayerState, t: int) -> PadLaunch:
    """``state``'s pad launch on the current stream from its staged record."""
    assert state.buffers is not None
    return ws.prepare(state.buffers, stager(state.weight.device, t, state.k).slot(state))


def stager(device: torch.device, t: int, k: int) -> ZeroPadStager:
    key = (cuda_device_index(device), t, k)
    with _lock:
        found = _STAGERS.get(key)
    if found is None:
        created = ZeroPadStager(device, t, k)
        with _lock:
            found = _STAGERS.setdefault(key, created)
    return found


def _current_stagers(device: torch.device | None) -> list[ZeroPadStager]:
    # The per-step path: an explicit index skips cuda_device_index's device-type check.
    index = torch.cuda.current_device() if device is None else device.index
    if index is None:
        index = cuda_device_index(device)
    with _lock:
        return [found for key, found in _STAGERS.items() if key[0] == index]


def stages_layer(state: LayerState) -> bool:
    """Whether ``state`` records LPS launches (it holds a staging slot): its
    frozen graph launches are then zero-plus-nonce pad planes."""
    with _lock:
        stagers = list(_STAGERS.values())
    return any(found.holds((state.layer_id,)) for found in stagers)


def stage_replay(device: torch.device | None = None, layers: Collection[int] | None = None) -> bool:
    """Before a mined replay: stage the device's records for stagers holding any of
    ``layers`` (all when None); whether any stager staged."""
    staged = False
    for found in _current_stagers(device):
        if layers is None or found.holds(layers):
            found.stage()
            staged = True
    return staged


def prefetch_replay(device: torch.device | None = None) -> None:
    """After a mined replay's enqueue: commit the next step's records."""
    for found in _current_stagers(device):
        found.prefetch()


def reset() -> None:
    with _lock:
        _WORKSPACES.clear()
        stagers = list(_STAGERS.values())
        _STAGERS.clear()
    for found in stagers:
        found.close()
