"""Configs, operands and the launch call shared by the ``grouped_mixed_gemm`` tests."""

import torch

from pearl_gemm import GroupedMixedGemmConfig, HitSignal, HitSignalConfig, grouped_mixed_gemm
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
    return GroupedMixedGemmConfig.pinned(
        tile_m=tile_m, cluster_n=cluster_n, mma_sm=mma_sm, tile_n=tile_n, **knobs
    )


def launch(
    ops, out, config, *, pow_key=None, threshold: int | torch.Tensor = 0, signal=None, **features
):
    """One launch over ``ops`` (``a``, ``b_prime``, ``a_peel``, ``b_peel``,
    ``alpha_a``, ``inv_alpha_b``, ``m_indptr``, ``m_valid``, ``max_m``) with
    every threshold byte ``threshold`` (0: no hit), or the 32 threshold bytes
    a tensor ``threshold`` holds; synchronizes."""
    if not isinstance(threshold, torch.Tensor):
        threshold = torch.full((32,), threshold, dtype=torch.uint8, device="cuda")
    zeros = torch.zeros(32, dtype=torch.uint8, device="cuda")
    if pow_key is None:
        pow_key = torch.arange(32, dtype=torch.uint8, device="cuda")
    if signal is None:
        signal = HitSignal(HitSignalConfig(max_m=ops["max_m"], max_k=ops["a"].shape[1]))
    grouped_mixed_gemm(
        ops["a"],
        ops["b_prime"],
        ops["a_peel"],
        ops["b_peel"],
        ops["alpha_a"],
        ops["inv_alpha_b"],
        pow_key,
        threshold,
        out,
        ops["m_indptr"],
        signal,
        None,
        None,
        zeros,
        ops["m_valid"],
        config=config,
        **features,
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
