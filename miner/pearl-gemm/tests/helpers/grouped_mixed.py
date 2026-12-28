"""Configs, operands, the launch call and the host lottery reference shared by
the ``grouped_mixed_gemm`` tests."""

import numpy as np
import torch
from blake3 import blake3
from miner_base.protocol import lane_assignment

from pearl_gemm import GroupedMixedGemmConfig, HitSignal, HitSignalConfig, grouped_mixed_gemm
from pearl_gemm.grouped_mixed_gemm import ASide, BSide, Groups, Lottery, Unmined
from pearl_gemm.protocol_constants import R

# The SM100 CTA tiles: the 1-SM 128x128 tile and the 2-CTA 256-wide tile.
SM100_TILES = {
    "sm1_n128": {"mma_sm": 1, "tile_n": 128},
    "sm2_n256": {"mma_sm": 2, "tile_n": 256},
}


def a_side(rows: int, k: int, g: torch.Generator) -> dict:
    """``rows`` random A rows: e4m3 ``a``, its bf16 ``a_peel`` and ``alpha_a``."""
    return {
        "a": (torch.randn(rows, k, generator=g, device="cuda") * 0.1).to(torch.float8_e4m3fn),
        "a_peel": torch.randn(rows, 2 * R, generator=g, device="cuda").to(torch.bfloat16) * 0.1,
        "alpha_a": (torch.rand(rows, generator=g, device="cuda") + 0.5).to(torch.bfloat16),
    }


def b_side(groups: int, n: int, k: int, g: torch.Generator) -> dict:
    """``groups`` random stacked B sides: ``b_prime``, ``b_peel``, ``inv_alpha_b``."""
    return {
        "b_prime": (torch.randn(groups, n, k, generator=g, device="cuda") * 0.1).to(
            torch.float8_e4m3fn
        ),
        "b_peel": torch.randn(groups, n, 2 * R, generator=g, device="cuda").to(torch.bfloat16)
        * 0.1,
        "inv_alpha_b": torch.reciprocal(torch.rand(groups, n, generator=g, device="cuda") + 0.5),
    }


def ragged_ops(counts, n: int, k: int, seed: int = 0, *, generator=None, a_rows=None) -> dict:
    """The ``launch`` operands of groups of ``counts`` rows, drawn from
    ``generator`` (a CUDA one; a fresh one seeded ``seed`` if omitted).
    ``a_rows``: the A side's row count when it is a source read by index
    (default: the groups' rows)."""
    g = torch.Generator(device="cuda").manual_seed(seed) if generator is None else generator
    indptr = torch.tensor([0, *torch.cumsum(torch.tensor(counts), 0).tolist()], dtype=torch.int32)
    rows = int(indptr[-1]) if a_rows is None else a_rows
    return {
        **a_side(rows, k, g),
        **b_side(len(counts), n, k, g),
        "m_indptr": indptr.cuda(),
        "m_valid": (indptr[1:] - indptr[:-1]).cuda(),
        "max_m": max(1, max(counts)),
    }


def threshold_bytes(threshold: int) -> torch.Tensor:
    """The 32-byte little-endian device threshold of an integer target."""
    return torch.frombuffer(bytearray(threshold.to_bytes(32, "little")), dtype=torch.uint8).cuda()


def pinned(mma_sm: int, tile_n: int, tile_m: int = 128, cluster_n: int = 1, **knobs):
    """An SM100 config with its tile height and cluster N extent pinned."""
    return GroupedMixedGemmConfig(
        mma_sm=mma_sm, tile_n=tile_n, tile_m=tile_m, cluster_n=cluster_n, **knobs
    )


def launch(
    ops,
    out,
    config,
    *,
    pow_key=None,
    threshold: int | torch.Tensor = 0,
    signal=None,
    record_hits: bool = True,
    unmined: bool = False,
    rows=None,
    zero_peel_head: bool = False,
    **layout,
):
    """One launch over ``ops`` (``a``, ``b_prime``, ``a_peel``, ``b_peel``,
    ``alpha_a``, ``inv_alpha_b``, ``m_indptr``, ``m_valid``, ``max_m``) into
    ``out`` (a tensor, ``SwiGLU`` or ``Combine``) with every threshold byte
    ``threshold`` (0: no hit), or the 32 threshold bytes a tensor ``threshold``
    holds; ``unmined`` serves it as :class:`Unmined` instead. ``rows`` and
    ``zero_peel_head`` complete the A side; ``layout`` (``segments``,
    ``store_rows``, ``prologue``) passes through. Synchronizes."""
    if not isinstance(threshold, torch.Tensor):
        threshold = torch.full((32,), threshold, dtype=torch.uint8, device="cuda")
    zeros = torch.zeros(32, dtype=torch.uint8, device="cuda")
    if pow_key is None:
        pow_key = torch.arange(32, dtype=torch.uint8, device="cuda")
    if signal is None:
        signal = HitSignal(HitSignalConfig(max_m=ops["max_m"], max_k=ops["a"].shape[1]))
    lottery = (
        Unmined(signal, zeros)
        if unmined
        else Lottery(pow_key, threshold, signal, zeros, record_hits=record_hits)
    )
    grouped_mixed_gemm(
        ASide(ops["a"], ops["a_peel"], ops["alpha_a"], rows=rows, zero_peel_head=zero_peel_head),
        BSide(ops["b_prime"], ops["b_peel"], ops["inv_alpha_b"]),
        Groups(ops["m_indptr"], ops["m_valid"]),
        out,
        lottery,
        config=config,
        **layout,
    )
    torch.cuda.synchronize()
    return out


def segment_table(
    m_indptr: list[int],
    segments: list[list[tuple[int, int, int, bytes]]],
    *,
    tile_rows: int,
    experts: list[int] | None = None,
) -> torch.Tensor:
    """The flat ``segments`` operand from host values: per group ``g``, its
    segments as ``(first row, rows, real rows, 32-byte jackpot key)``, in row
    order, tiling ``[m_indptr[g], m_indptr[g + 1])``. Each segment starts on
    a ``tile_rows`` (the launch's lottery tile rows) boundary of its group:
    the kernel publishes a segment's tiles on the group's own tile lattice.
    ``experts[g]`` is the expert id a hit in group ``g`` names (its record's
    ``GROUP_ID``: the id of the segments' committed routing); ``g`` when
    omitted."""
    if len(segments) != len(m_indptr) - 1:
        raise ValueError("one segment list per group")
    if experts is None:
        experts = list(range(len(segments)))
    if len(experts) != len(segments) or any(e < 0 for e in experts):
        raise ValueError("one non-negative expert id per group")
    starts, words = [0], []
    for g, group in enumerate(segments):
        row = m_indptr[g]
        for row0, rows, valid, key in group:
            if row0 != row or len(key) != 32 or not 0 <= valid <= rows:
                raise ValueError(f"group {g}: segments must tile its rows with 32-byte keys")
            if (row0 - m_indptr[g]) % tile_rows:
                raise ValueError(
                    f"group {g}: segment at row {row0} is not on a {tile_rows}-row tile boundary"
                )
            row += rows
            words += [
                row0,
                rows,
                valid,
                experts[g],
                *torch.frombuffer(bytearray(key), dtype=torch.int32).tolist(),
            ]
        if row != m_indptr[g + 1]:
            raise ValueError(f"group {g}: segments cover {row - m_indptr[g]} rows")
        starts.append(starts[-1] + len(group))
    return torch.tensor(starts + words, dtype=torch.int32)


# The lottery tile's rows, and the fold's multiplier.
LTILE_ROWS = 4
_FOLD_MUL = 0x9E3779B1


def group_indptr(counts: list[int], aligned: bool = True) -> torch.Tensor:
    """The ``m_indptr`` of groups of ``counts`` rows, each rounded up to whole
    lottery tiles when ``aligned``."""
    if aligned:
        counts = [(c + LTILE_ROWS - 1) // LTILE_ROWS * LTILE_ROWS for c in counts]
    return torch.tensor([0, *torch.cumsum(torch.tensor(counts), 0).tolist()], dtype=torch.int32)


def int_fp8(*shape: int) -> torch.Tensor:
    """Integer-valued e4m3 operands: every partial sum is an exact FP32 integer."""
    return torch.randint(-2, 3, shape, device="cuda").to(torch.float8_e4m3fn)


def make_inputs(
    counts: list[int],
    n: int,
    k: int,
    seed: int = 0,
    valid: list[int] | None = None,
    *,
    aligned: bool = True,
    out_tail: int = 0,
):
    """Integer-valued launch operands of groups of ``counts`` rows (see
    :func:`group_indptr`), ``valid`` real rows each (default: all)."""
    torch.manual_seed(seed)
    indptr = group_indptr(counts, aligned)
    cum_m = int(indptr[-1])
    num_groups = len(counts)
    # Caller-owned eligible row counts: the block's rows unless ``valid`` is given.
    m_valid = (
        (indptr[1:] - indptr[:-1]).cuda()
        if valid is None
        else torch.tensor(valid, dtype=torch.int32, device="cuda")
    )
    return {
        "a_prime": int_fp8(cum_m, k),
        "b_prime": int_fp8(num_groups, n, k),
        "a_peel": torch.randn(cum_m, 2 * R, dtype=torch.bfloat16, device="cuda") * 0.1,
        "b_peel": torch.randn(num_groups, n, 2 * R, dtype=torch.bfloat16, device="cuda") * 0.1,
        "alpha_a": (torch.rand(cum_m, device="cuda") + 0.5).to(torch.bfloat16),
        "inv_alpha_b": torch.reciprocal(torch.rand(num_groups, n, device="cuda") + 0.5),
        "pow_key": torch.arange(32, dtype=torch.uint8, device="cuda"),
        "threshold": torch.zeros(32, dtype=torch.uint8, device="cuda"),
        "m_indptr": indptr.cuda(),
        "m_valid": m_valid,
        "hit_signal": HitSignal(HitSignalConfig(max_m=max(1, max(counts)), max_k=k)),
        # Grouped hits publish payload-less records.
        "commitment_hash_b": torch.zeros(32, dtype=torch.uint8, device="cuda"),
        # ``out`` is carved from a buffer with ``out_tail`` sentinel rows behind
        # the last expert: rows outside every expert must never be written.
        "out_tail": out_tail,
    }


def expert_blocks(inputs):
    """Yield ``(g, start, end)`` of every expert's row block."""
    indptr = inputs["m_indptr"].cpu().tolist()
    for g in range(len(indptr) - 1):
        yield g, indptr[g], indptr[g + 1]


def _valid_counts(inputs) -> list[int]:
    return inputs["m_valid"].cpu().tolist()


def reference_acc(inputs) -> torch.Tensor:
    """Every expert's ``A'[rows] @ B'[e].T``: exact integers, so bit-identical
    to the kernel's FP32 accumulator whatever its summation order."""
    a = inputs["a_prime"].double().cpu()
    b = inputs["b_prime"].double().cpu()
    acc = torch.zeros(a.shape[0], b.shape[1], dtype=torch.float64)
    for g, s, e in expert_blocks(inputs):
        if e > s:
            acc[s:e] = a[s:e] @ b[g].T
    return acc.float()


def output_reference(inputs, acc: torch.Tensor) -> torch.Tensor:
    """Host FP8-upcast accumulator + peel + unscale of :func:`make_inputs`'
    operands. Not bit-exact to the MMA peel."""
    out = acc.cuda().clone()
    for g, s, e in expert_blocks(inputs):
        peel = inputs["a_peel"][s:e].float() @ inputs["b_peel"][g].float().T
        out[s:e] = (out[s:e] + peel) * inputs["inv_alpha_b"][g].reshape(1, -1)
    out *= torch.reciprocal(inputs["alpha_a"].float()).reshape(-1, 1)
    return out


def _fold_messages(tiles: torch.Tensor, protocol) -> list[bytes]:
    """The committed lottery fold of ``(T, ltile_rows, ltile_cols)`` FP32
    tiles: lane ``j`` folds its subtile's words in ``lane_assignment`` order
    as ``h = rotl13(h * 0x9E3779B1 + word)``; the 16 lanes are the 64-byte
    message."""
    lanes = np.asarray(lane_assignment(protocol.tile_rows, protocol.tile_cols))
    words = tiles.reshape(tiles.shape[0], -1).contiguous().view(torch.int32).numpy()
    words = words.astype(np.uint32).astype(np.uint64)[:, lanes]
    h = np.zeros(words.shape[:2], dtype=np.uint64)
    for step in range(words.shape[2]):
        h = (h * _FOLD_MUL + words[:, :, step]) & 0xFFFFFFFF
        h = ((h << 13) | (h >> 19)) & 0xFFFFFFFF
    return [row.astype("<u4").tobytes() for row in h]


def tile_digests(tiles: torch.Tensor, pow_key: bytes, protocol) -> list[int]:
    """The keyed BLAKE3 digest of each tile's folded message, as an integer."""
    return [
        int.from_bytes(blake3(msg, key=pow_key).digest(), "little")
        for msg in _fold_messages(tiles, protocol)
    ]


def lottery_hashes(inputs, acc, protocol, *, rows=None) -> dict[tuple[int, int, int], int]:
    """Mirror the MoE lottery enumeration: every lottery tile of every expert,
    the lattice restarting at the expert's first row and spanning only its
    real (``m_valid``) rows unless ``rows(g, s, e)`` overrides the count."""
    pow_key = bytes(inputs["pow_key"].cpu().numpy())
    ltile_cols = protocol.tile_cols
    col_tiles = acc.shape[1] // ltile_cols
    coords, tiles = [], []
    for (g, s, e), valid in zip(expert_blocks(inputs), _valid_counts(inputs), strict=True):
        count = valid if rows is None else rows(g, s, e)
        for tile_row in range(count // LTILE_ROWS):
            r0 = s + tile_row * LTILE_ROWS
            for tile_col in range(col_tiles):
                coords.append((g, tile_row, tile_col))
                tiles.append(acc[r0 : r0 + LTILE_ROWS, tile_col * ltile_cols :][:, :ltile_cols])
    if not tiles:
        return {}
    return dict(zip(coords, tile_digests(torch.stack(tiles), pow_key, protocol), strict=True))


def hit_coords(hit_signal: HitSignal) -> tuple[int, int, int] | None:
    """The published hit's ``(group, tile row, tile column)``, or ``None``."""
    hit = hit_signal.read_hit()
    if hit is None or not hit.valid:
        return None
    return hit.group_id, hit.tile_row, hit.tile_column
