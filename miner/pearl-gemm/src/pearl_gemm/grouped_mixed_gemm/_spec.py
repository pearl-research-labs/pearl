"""The operands of one ``grouped_mixed_gemm`` launch, grouped by what they describe.

A launch is its A side, its stacked B side, its expert groups, what the epilogue
writes and its lottery; a few SM100 launches add a segment table, a
constant-block layout with stored rows and an in-launch prologue (the routing and
the F2 peel jobs). The production launches are:

- the prefill MoE launch: :class:`ASide` with ``rows`` (indexed A), a plain or
  :class:`SwiGLU` output, a :class:`Lottery`;
- the decode gate/up launch: indexed A, ``segments``, ``store_rows`` and a
  :class:`Prologue` that routes the rows (:class:`GemmRoute`) and peels them
  (:class:`PeelRows`);
- the decode down launch: indexed A, ``segments``, ``store_rows``, a
  :class:`Prologue` peeling the routed rows (:class:`PeelRoutedRows`) and a
  :class:`Combine` output;
- the unmined serve: a plain or :class:`SwiGLU` output and :class:`Unmined`.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from ..grouped_fp8_gemm._kernel import _ROUTE_ONE_BLOCK_ROWS, ROUTE_ROWS
from ..pow import HitSignal


class ASide(NamedTuple):
    """The A side: ``prime`` the ``(rows, k)`` e4m3 A', ``peel`` its ``(rows, 2R)`` bf16
    peel and ``alpha`` its ``(rows,)`` bf16 row scale.

    Without ``rows`` the rows are permuted so expert ``e`` owns rows
    ``[m_indptr[e], m_indptr[e + 1])`` in ascending token order. With ``rows``
    (indexed A, SM100 without the N pair) they are unpermuted sources at any
    16-byte-aligned row stride and permuted row ``r`` is source row
    ``rows[r]`` (a ``(cum_m,)`` int32 index); an entry outside the sources
    gathers zeros and stores zeros.

    ``zero_peel_head``: ``peel[:, :R]`` is zero, so the peel issues only the
    second half of its K (implied by an in-launch peel, which writes such rows).
    """

    prime: torch.Tensor
    peel: torch.Tensor
    alpha: torch.Tensor
    rows: torch.Tensor | None = None
    zero_peel_head: bool = False


class BSide(NamedTuple):
    """The experts stacked: ``prime`` the ``(G, n, k)`` e4m3 B', ``peel`` its
    ``(G, n, 2R)`` bf16 peel and ``inv_alpha`` its ``(G, n)`` f32 column unscale."""

    prime: torch.Tensor
    peel: torch.Tensor
    inv_alpha: torch.Tensor


class Groups(NamedTuple):
    """The expert row blocks: ``indptr`` the ``(G + 1,)`` int32 exclusive prefix
    (expert ``e`` owns rows ``[indptr[e], indptr[e + 1])``), ``valid`` the
    ``(G,)`` int32 real rows per expert -- tiles reaching past them are hashed but
    never published. The host never reads either."""

    indptr: torch.Tensor
    valid: torch.Tensor


class SwiGLU(NamedTuple):
    """The fused SwiGLU output (SM100): ``out`` is the bf16 ``(cum_m, n / 2)``
    silu(gate) * up of gate/up-interleaved B rows (:func:`interleave_gate_up`);
    with ``scales`` (``(cum_m, n / 256)`` f32, on the 256-wide tile) ``out`` is
    its e4m3 quantization in 1x128 groups."""

    out: torch.Tensor
    scales: torch.Tensor | None = None


class Combine(NamedTuple):
    """The token-combining output (SM100, indexed A with ``store_rows`` on a tile
    wider than 128, no route): row ``r``'s output is added into row
    ``tokens[r]`` of the bf16 ``(T, n)`` ``out`` (an entry outside ``out``'s rows
    adds nothing), and ``ASide.alpha`` is the f32 factor applied in place of
    ``1 / alpha``."""

    out: torch.Tensor
    tokens: torch.Tensor


class Lottery(NamedTuple):
    """A mined launch: tiles hash under the keyed BLAKE3 ``pow_key`` (``(32,)``
    u8; unused under ``segments``, which key each segment), win at or below the
    ``(32,)`` u8 little-endian ``threshold`` and publish into ``hit_signal``,
    stamped with ``commitment_hash_b`` and ``layer_id``. ``record_hits=False``
    still hashes every tile but publishes nothing."""

    pow_key: torch.Tensor
    threshold: torch.Tensor
    hit_signal: HitSignal
    commitment_hash_b: torch.Tensor
    layer_id: int = 0
    record_hits: bool = True


class Unmined(NamedTuple):
    """An unmined serve: the same output, no hit. Where the kernel has a
    lottery-free form (SM100 without the N pair, see :func:`supports_a_rows`)
    the launch skips the fold, hash and publish; elsewhere it runs the lottery
    with ``zeros`` (``(32,)`` u8 zero bytes) as key, threshold and B hash and
    records nothing into ``hit_signal``. Not segmented, stored-row or
    zero-peel-head."""

    hit_signal: HitSignal
    zeros: torch.Tensor
    layer_id: int = 0

    def as_lottery(self) -> Lottery:
        return Lottery(
            self.zeros, self.zeros, self.hit_signal, self.zeros, self.layer_id, record_hits=False
        )


class PeelRows(NamedTuple):
    """The in-launch peel of the first ``m = len(x_scale)`` source rows: the
    launch writes their ``a_peel = [0 | bf16(A' F2^T)]`` (``f2`` the ``(R, k)``
    e4m3 noise factor) and reads their ``alpha_a`` as ``bf16(1 / x_scale)``
    (``x_scale`` ``(m,)`` f32, any stride). The grid's first ``ceil(m / 64)``
    clusters run one 64-row F2 job each, so ``m`` is bounded by the grid."""

    f2: torch.Tensor
    x_scale: torch.Tensor


class PeelRoutedRows(NamedTuple):
    """The in-launch peel of routed rows: F2 job row ``s`` is source row
    ``order[s]`` (``(slots,)`` int32) for ``s < indptr[-1] <= slots``
    (``indptr`` the routed rows' ``(G + 1,)`` int32 prefix, read on the device;
    each tile waits only for its expert's rows); their ``alpha_a`` is read as
    given. Not with a route."""

    f2: torch.Tensor
    order: torch.Tensor
    indptr: torch.Tensor


class GemmRoute(NamedTuple):
    """A segmented launch routing its gathered rows itself. ``ids`` are the
    ``(T, 8)`` int32 router ids (unit-stride rows at any row stride), ``id_map``
    the ``(global experts + 1,)`` int32 global-to-local id map, the keys the pad
    and down pad planes' ``(8,)`` int32 jackpot key words and the row counts both
    pad planes' first source rows. The launch writes ``ASide.rows``,
    ``segments`` and ``store_rows``, and the tables: ``pad_valid`` ``(G,)`` (pad
    rows mined), the down launch's ``down_segments`` / ``down_a_rows`` (shaped as
    ``segments`` / ``ASide.rows``) and its router-slot ``down_positions``
    ``(T * 8,)``, ``ordered`` ``(T * 8,)`` (the routed rows' source rows, group
    order) and ``routed_indptr`` ``(G + 1,)`` (their exclusive prefix). Up to 256
    tokens every group fits its one block; past it (the 512-row variant) a group
    routing more rows than its block keeps the block's first rows, drops the
    rest's router slots and adds them to ``overflow``, a ``(1,)`` int32 word the
    launch never resets (``None`` up to 256 tokens). ``down_flags`` (at least
    ``peel_flag_words(G)`` int32 words, zero before the first launch) signals
    each expert's stored tiles and the tables to the down launch's ``down_rows``.
    """

    ids: torch.Tensor
    id_map: torch.Tensor
    pad_key: torch.Tensor
    down_key: torch.Tensor
    real_rows: int
    down_real_rows: int
    pad_valid: torch.Tensor
    down_segments: torch.Tensor
    down_a_rows: torch.Tensor
    down_positions: torch.Tensor
    ordered: torch.Tensor
    routed_indptr: torch.Tensor
    overflow: torch.Tensor | None = None
    down_flags: torch.Tensor | None = None

    @property
    def rows(self) -> int:
        """The launch's router rows: the compile variant (256 or 512) the tokens need."""
        return ROUTE_ROWS[0] if self.ids.shape[0] <= _ROUTE_ONE_BLOCK_ROWS else ROUTE_ROWS[-1]

    def tables(self) -> tuple[tuple[str, torch.Tensor | None], ...]:
        """The tables the launch writes, by name."""
        return (
            ("route.pad_valid", self.pad_valid),
            ("route.down_segments", self.down_segments),
            ("route.down_a_rows", self.down_a_rows),
            ("route.down_positions", self.down_positions),
            ("route.ordered", self.ordered),
            ("route.routed_indptr", self.routed_indptr),
            ("route.overflow", self.overflow),
            ("route.down_flags", self.down_flags),
        )


class Prologue(NamedTuple):
    """Work an SM100 stored-row launch runs in its grid before its tiles, which
    every CTA waits for: a ``route`` (one epilogue warp per group) and / or an
    in-launch ``peel`` (one F2 job per cluster). ``flags`` are their int32 sync
    words (at least ``ROUTE_FLAG_WORDS`` with a route, else ``PEEL_FLAG_WORDS``),
    zero before the first launch and left zero by every launch."""

    flags: torch.Tensor
    peel: PeelRows | PeelRoutedRows | None = None
    route: GemmRoute | None = None
