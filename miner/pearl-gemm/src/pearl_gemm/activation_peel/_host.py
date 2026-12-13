"""Host launch for ``activation_peel``."""

from dataclasses import asdict, dataclass
from functools import lru_cache

import torch

from .._utils._arch import Arch, require_arch
from .._utils._validation import require_tensor
from ._kernel import _activation_peel_kernel

# Triton, with no family-specific code; SM120 stays off until it runs on hardware.
_SUPPORTED_ARCHS = (Arch.SM90, Arch.SM100)
SUPPORTED_BLOCK_M = (16, 32, 64, 128)
SUPPORTED_BLOCK_K = (128, 256, 512)
SUPPORTED_NUM_WARPS = (4, 8)
# Programs the automatic split count aims for (enough to fill a GPU at decode).
_AUTO_SPLIT_PROGRAMS = 256
_CONFIG_CACHE_SIZE = 256
# Largest A tile (block_m * block_k fp8 bytes): Triton's 3-stage pipeline of
# a 128x512 A tile plus its F2 slice needs ~245 KB of shared memory, more than
# any supported device has. Per-device limits below this are left to the
# tuner, which skips configs that do not fit.
_MAX_A_TILE_BYTES = 128 * 256


@dataclass(frozen=True)
class ActivationPeelConfig:
    """Launch configuration; ``splits=0`` picks the split count per launch."""

    block_m: int = 64
    block_k: int = 256
    splits: int = 0
    num_warps: int = 8

    def __post_init__(self) -> None:
        if self.block_m not in SUPPORTED_BLOCK_M:
            raise ValueError(f"block_m must be one of {SUPPORTED_BLOCK_M}")
        if self.block_k not in SUPPORTED_BLOCK_K:
            raise ValueError(f"block_k must be one of {SUPPORTED_BLOCK_K}")
        if self.num_warps not in SUPPORTED_NUM_WARPS:
            raise ValueError(f"num_warps must be one of {SUPPORTED_NUM_WARPS}")
        if self.splits < 0:
            raise ValueError("splits must be >= 0")


def activation_peel_config_is_legal(cfg: dict, k: int) -> bool:
    """Whether config kwargs ``cfg`` can launch a projection over ``k``."""
    try:
        config = ActivationPeelConfig(**cfg)
    except (TypeError, ValueError):
        return False
    return (
        k > 0
        and config.block_m * config.block_k <= _MAX_A_TILE_BYTES
        and k % (max(config.splits, 1) * config.block_k) == 0
    )


def activation_peel_counters_shape(m_pad: int) -> tuple[int]:
    """The int32 arrival counters' shape: one per row tile, sized for the
    smallest supported ``block_m`` so one buffer serves every config (tuned
    per shape) up to ``m_pad`` rows."""
    return (-(-m_pad // min(SUPPORTED_BLOCK_M)),)


def get_activation_peel_config(m_pad: int, k: int, device: torch.device) -> ActivationPeelConfig:
    """The tuned config for an ``(m_pad, k)`` launch on ``device`` (nearest
    record; the defaults when the device has no legal record)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _device_config(m_pad, k, index)


@lru_cache(maxsize=_CONFIG_CACHE_SIZE)
def _device_config(m_pad: int, k: int, device_index: int) -> ActivationPeelConfig:
    # ``autotune.autotune`` clears this cache after publishing new records.
    from ..autotune import get_tuned, load_config

    return ActivationPeelConfig(
        **get_tuned(
            "activation_peel",
            load_config(device=device_index) or {},
            legal=lambda cfg: activation_peel_config_is_legal(cfg, k),
            m=m_pad,
            k=k,
        )
    )


def _splits(config: ActivationPeelConfig, m_tiles: int, k: int) -> int:
    if config.splits:
        return config.splits
    splits = max(1, min(k // config.block_k, _AUTO_SPLIT_PROGRAMS // m_tiles))
    while k % (splits * config.block_k):
        splits -= 1
    return splits


def activation_peel(
    a_prime: torch.Tensor,
    f2: torch.Tensor,
    x_scale: torch.Tensor,
    a_peel: torch.Tensor,
    alpha_a: torch.Tensor,
    counters: torch.Tensor,
    m: int,
    *,
    config: ActivationPeelConfig | None = None,
    pdl: bool = False,
) -> torch.Tensor:
    """A-side operands for ``mixed_gemm`` from an already-quantized activation.

    ``a_prime`` (m_pad, k) e4m3 (rows at any stride) holds the per-token
    quantized x in rows < m (``x = a_prime * x_scale``); ``x_scale`` is (m, 1)
    or (m,) fp32, rows at any stride. Writes
    ``a_peel = [0 | A' @ F2^T]`` (bf16) and ``alpha_a = 1 / x_scale`` (bf16)
    for every padded row (rows >= m: zero peel, alpha 1). ``counters``
    (``activation_peel_counters_shape``) must be zeroed before the first launch;
    every launch leaves them zeroed. The per-split fp32 partials are a
    per-launch ``(splits, m_pad, rank)`` allocation. Launches on the current
    stream; ``config`` defaults to the device's tuned record for ``(m_pad, k)``.
    ``pdl`` launches with programmatic dependent launch: the kernel waits on its
    predecessor's grid before its first memory access, then releases its
    dependents (which must not read its outputs before their own wait).
    Returns the partials: a caller that launches a kernel running beside this
    one keeps them alive until that kernel's allocations are made, so the
    allocator cannot hand their memory to it.
    """
    m_pad, k = a_prime.shape
    rank = f2.shape[0]
    device = a_prime.device
    require_arch("activation_peel", device, *_SUPPORTED_ARCHS)
    # tl.arange and tl.dot need a power-of-two rank of at least 16.
    if rank < 16 or rank & (rank - 1):
        raise ValueError(f"f2 rank must be a power of two >= 16, got {rank}")
    counters_shape = activation_peel_counters_shape(m_pad)
    require_tensor(
        "a_prime", a_prime, dtype=torch.float8_e4m3fn, shape=(m_pad, k), contiguous=False
    )
    if a_prime.stride(1) != 1:
        raise ValueError("a_prime rows must be unit-stride")
    require_tensor("f2", f2, dtype=torch.float8_e4m3fn, shape=(rank, k), device=device)
    require_tensor("a_peel", a_peel, dtype=torch.bfloat16, shape=(m_pad, 2 * rank), device=device)
    require_tensor("alpha_a", alpha_a, dtype=torch.bfloat16, shape=(m_pad,), device=device)
    require_tensor("counters", counters, dtype=torch.int32, device=device)
    require_tensor("x_scale", x_scale, dtype=torch.float32, device=device, contiguous=False)
    if counters.numel() < counters_shape[0]:
        raise ValueError(
            f"{counters.numel()} counters are fewer than {counters_shape[0]} for m_pad={m_pad}"
        )
    if not 0 < m <= m_pad or tuple(x_scale.shape) not in ((m,), (m, 1)):
        raise ValueError(
            f"x_scale must have shape ({m},) or ({m}, 1) for m={m}, m_pad={m_pad}, "
            f"got {tuple(x_scale.shape)}"
        )
    config = config or get_activation_peel_config(m_pad, k, device)
    if not activation_peel_config_is_legal(asdict(config), k):
        raise ValueError(f"{config} cannot launch over k={k}")
    m_tiles = -(-m_pad // config.block_m)
    # The automatic split count always divides k (it steps down to a divisor).
    splits = _splits(config, m_tiles, k)
    # Every live slot is written before it is read: no zeroing needed.
    partials = torch.empty((splits, m_pad, rank), dtype=torch.float32, device=device)
    _activation_peel_kernel[(m_tiles, splits)](
        a_prime,
        f2,
        x_scale,
        a_peel,
        alpha_a,
        partials,
        counters,
        m,
        m_pad,
        k,
        k // splits,
        a_prime.stride(0),
        x_scale.stride(0),
        R=rank,
        BLOCK_M=config.block_m,
        BLOCK_K=config.block_k,
        PDL=pdl,
        num_warps=config.num_warps,
        launch_pdl=pdl,
    )
    return partials
