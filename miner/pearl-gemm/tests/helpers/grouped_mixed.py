"""Configs and the launch call shared by the ``grouped_mixed_gemm`` tests."""

import torch

from pearl_gemm import GroupedMixedGemmConfig, HitSignal, HitSignalConfig, grouped_mixed_gemm


def pinned(mma_sm: int, tile_n: int, tile_m: int = 128, cluster_n: int = 1, **knobs):
    """An SM100 config with its tile height and cluster N extent pinned."""
    return GroupedMixedGemmConfig.pinned(
        tile_m=tile_m, cluster_n=cluster_n, mma_sm=mma_sm, tile_n=tile_n, **knobs
    )


def launch(ops, out, config, *, pow_key=None, threshold: int = 0, signal=None, **features):
    """One launch over ``ops`` (``a``, ``b_prime``, ``a_peel``, ``b_peel``,
    ``alpha_a``, ``inv_alpha_b``, ``m_indptr``, ``m_valid``, ``max_m``) with
    every threshold byte ``threshold`` (0: no hit); synchronizes."""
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
        torch.full((32,), threshold, dtype=torch.uint8, device="cuda"),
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
