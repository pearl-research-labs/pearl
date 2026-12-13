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
