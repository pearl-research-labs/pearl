"""Offline B-side preprocessing for the FP8 miner (cert-v4 chain).

Consumer code (not part of the ``pearl_gemm`` package); drives the pipeline
tests' B side. Everything that depends only on ``B``, the block header and
the mining configuration is computed here, once, off the timed path, through
the same GPU chain the production miner runs:

* ``keyA``/``keyB`` (from the header),
* ``pre_quant`` of ``B`` into its codes/scales planes, their commitment
  (``tensor_hash_plus_stats_b``), ``HB`` and ``noise seedB`` (from ``HB``,
  ``keyB`` and the committed ``pB``),
* the F bases keyed by ``seedB`` (``noise_lines``): ``F_A`` at the ``Side.A``
  address and ``F_B``,
* ``noisy_quant_b``: the noised quantized operand ``B'`` (n x k, FP8) with its
  per-row scales and the complete peel
  ``[ (beta_B (.) E_B@F_B - B') @ F_A^T | -(beta_B (.) E_B) ]``.

Nothing on the B side depends on A: ``E_A`` is the only factor keyed by
``noise seedA``.
"""

from dataclasses import dataclass

import torch
from miner_base.protocol import (
    Device,
    MiningConfiguration,
    bits_to_target,
    commitment_keys,
    default_mining_config,
    noise_line_key,
    noise_seed_b,
    operand_digest,
    tall_tile_mining_config,
)
from pearl_mining import IncompleteBlockHeader as BlockHeader

from pearl_gemm import (
    LABEL_F1,
    LABEL_F2,
    NoisyQuantBConfig,
    TensorHashConfig,
    noise_lines,
    noisy_quant_b,
    noisy_quant_b_workspace_shapes,
    noisy_quant_workspace_shapes,
    pack_noise_factor,
    pre_quant,
    pre_quant_output_shapes,
    tensor_hash_plus_stats_b,
    tensor_hash_workspace_bytes,
)
from pearl_gemm.protocol_constants import R

# Consecutive 4-row lottery tiles. Each row contributes four consecutive
# chunks. tile_cols is committed into pB and supports 64/128/192/256 columns.
TILE_ROWS = 4
TILE_COLS = 128
_MAX_256 = (1 << 256) - 1


def default_config(
    k: int, r: int = R, device: Device = Device.BLACKWELL, tile_cols: int = TILE_COLS
) -> MiningConfiguration:
    assert tile_cols in (64, 128, 192, 256)
    return default_mining_config(k, r, ltile_cols=tile_cols, device=device)


def tall_tile_config(k: int, r: int = R, device: Device = Device.BLACKWELL) -> MiningConfiguration:
    """16x32 merged tile (mixed_gemm's ltile_rows=16, ltile_cols=32 variant).

    Same 512-element area as 4x128 (difficulty-invariant) but rows+cols = 48,
    so the peel proof fits the verifier's Blake3 witness bound up to k = 58368
    (vs 22016 for 4x128). One consecutive 32-cell chunk per row gives
    16 message words.
    """
    return tall_tile_mining_config(k, r, device)


# The complete 108-byte parent header that keys B (kernel tests never verify a proof).
DEFAULT_PARENT_HEADER = b"\x33" * 108


def default_header(nbits: int = 0x1D3FFFFF, timestamp: int = 1_700_000_000) -> BlockHeader:
    return BlockHeader(
        version=1,
        prev_block=b"\x11" * 32,
        merkle_root=b"\x22" * 32,
        timestamp=timestamp,
        nbits=nbits,
    )


@dataclass
class MinerContext:
    """Everything the runtime path needs, preprocessed from (B, header, config)."""

    config: MiningConfiguration
    header: BlockHeader
    k: int
    n: int

    key_a: bytes  # keyA: A's opening key (header-derived)
    key_b: bytes  # keyB: B's opening key (parent-header-derived)
    seed_b: bytes  # noise seedB (both F bases / B's E lines; the B-side stamp)

    f1: torch.Tensor  # (r x k) FP8, on GPU: F_A (keyed by seedB, Side.A address)
    f2: torch.Tensor  # (r x k) FP8, on GPU: F_B
    b_prime: torch.Tensor  # (n x k) FP8, on GPU
    b_peel: torch.Tensor  # (n x 2r) BF16, on GPU: the complete job-constant peel
    alpha_b: torch.Tensor  # (n,) BF16, on GPU

    target: int  # 256-bit lottery target (from header.nbits)

    @property
    def noise_key_b(self) -> bytes:
        return noise_line_key(self.seed_b)

    def threshold_for(self) -> int:
        """Lottery threshold ``min(target * work, 2^256-1)`` for the merged tile."""
        rows = self.config.tile_rows
        cols = self.config.tile_cols
        return min(self.target * rows * cols * self.k, _MAX_256)

    def threshold_bytes(self) -> bytes:
        return self.threshold_for().to_bytes(32, "little")


def _device_bytes(data: bytes, device: torch.device) -> torch.Tensor:
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)


def _pre_quant_b(B: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``B``'s int8 codes and BF16 block-scales planes."""
    n, k = B.shape
    codes_shape, scales_shape = pre_quant_output_shapes(n, k)
    codes = torch.zeros(codes_shape, dtype=torch.int8, device=B.device)
    scales = torch.zeros(scales_shape, dtype=torch.bfloat16, device=B.device)
    pre_quant(B, codes, scales)
    return codes, scales


def _commit_b(
    codes: torch.Tensor, scales: torch.Tensor, key_b: bytes, p_b: bytes
) -> tuple[bytes, torch.Tensor]:
    """Commit ``B``'s planes; returns ``noise seedB`` and the row stats the
    commit pass accumulates for ``noisy_quant_b``."""
    n, k = codes.shape
    device = codes.device
    hash_config = TensorHashConfig()
    root_codes = torch.zeros(32, dtype=torch.uint8, device=device)
    root_scales = torch.zeros(32, dtype=torch.uint8, device=device)
    roots = torch.zeros(
        tensor_hash_workspace_bytes(n, k, hash_config), dtype=torch.uint8, device=device
    )
    commit_stats = torch.zeros(2 * (n * k // 512), dtype=torch.float32, device=device)
    tensor_hash_plus_stats_b(
        codes,
        scales,
        _device_bytes(key_b, device),
        root_codes,
        root_scales,
        roots,
        commit_stats,
        config=hash_config,
    )
    hash_b = operand_digest(
        [bytes(root_codes.cpu().numpy()), bytes(root_scales.cpu().numpy())], key_b
    )
    return noise_seed_b(hash_b, key_b, p_b), commit_stats


def _f_bases(noise_key_b: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(F_A, F_B)``, each ``(R x k)`` e4m3, drawn under seedB's noise-line key."""
    lines = torch.zeros(k, R, dtype=torch.float8_e4m3fn, device=noise_key_b.device)
    noise_lines(noise_key_b, LABEL_F1, lines)
    f_a = lines.t().contiguous()
    noise_lines(noise_key_b, LABEL_F2, lines)
    return f_a, lines.t().contiguous()


def a_workspaces(m: int, k: int, config=None, device="cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """``noisy_quant``'s k-slice workspaces (partials, zeroed counters)."""
    partials, counters = noisy_quant_workspace_shapes(m, k, config)
    return (
        torch.zeros(partials, dtype=torch.float32, device=device),
        torch.zeros(counters, dtype=torch.int32, device=device),
    )


def _b_workspaces(n: int, k: int, config, device) -> tuple[torch.Tensor, ...]:
    """``noisy_quant_b``'s (bf1_partials, counters, gram) workspaces, zeroed."""
    partials, counters, gram = noisy_quant_b_workspace_shapes(n, k, config)
    return (
        torch.zeros(partials, dtype=torch.float32, device=device),
        torch.zeros(counters, dtype=torch.int32, device=device),
        torch.zeros(gram, dtype=torch.float32, device=device),
    )


def _noisy_quant_b(
    codes: torch.Tensor,
    scales: torch.Tensor,
    noise_key_b: torch.Tensor,
    commit_stats: torch.Tensor,
    f_a: torch.Tensor,
    f_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(B', peel, alpha_B)``: the noised FP8 operand, its complete peel and
    its per-row scales."""
    n, k = codes.shape
    device = codes.device
    alpha_b = torch.zeros(n, dtype=torch.bfloat16, device=device)
    beta_b = torch.zeros_like(alpha_b)
    e_b = torch.zeros(n, R, dtype=torch.float8_e4m3fn, device=device)
    b_prime = torch.zeros(n, k, dtype=torch.float8_e4m3fn, device=device)
    b_peel = torch.zeros(n, 2 * R, dtype=torch.bfloat16, device=device)
    noisy_quant_b(
        codes,
        scales,
        noise_key_b,
        commit_stats,
        pack_noise_factor(f_b),
        f_a,
        alpha_b,
        beta_b,
        e_b,
        b_prime,
        b_peel,
        *_b_workspaces(n, k, NoisyQuantBConfig(), device),
        config=NoisyQuantBConfig(),
    )
    return b_prime, b_peel, alpha_b


def preprocess(
    B: torch.Tensor,
    header: BlockHeader | None = None,
    config: MiningConfiguration | None = None,
) -> MinerContext:
    """Preprocess the B side. ``B``: (n x k) BF16, on GPU (or CPU; moved as needed)."""
    assert B.dim() == 2 and B.dtype == torch.bfloat16
    n, k = B.shape
    if header is None:
        header = default_header()
    if config is None:
        config = default_config(k)
    assert config.common_dim == k
    assert config.rank == R, "the kernels are specialized for the protocol rank"
    device = B.device if B.is_cuda else torch.device("cuda")

    key_a, key_b = commitment_keys(bytes(header.to_bytes()), DEFAULT_PARENT_HEADER)
    codes, scales = _pre_quant_b(B.to(device))
    seed_b, commit_stats = _commit_b(codes, scales, key_b, config.p_b(n))
    noise_key_b = _device_bytes(noise_line_key(seed_b), device)
    f_a, f_b = _f_bases(noise_key_b, k)
    b_prime, b_peel, alpha_b = _noisy_quant_b(codes, scales, noise_key_b, commit_stats, f_a, f_b)
    torch.cuda.synchronize()

    return MinerContext(
        config=config,
        header=header,
        k=k,
        n=n,
        key_a=key_a,
        key_b=key_b,
        seed_b=seed_b,
        f1=f_a,
        f2=f_b,
        b_prime=b_prime,
        b_peel=b_peel,
        alpha_b=alpha_b,
        target=bits_to_target(header.nbits),
    )
