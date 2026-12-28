"""Functional host launch for block-scale INT8 quantization (BF16 -> blobs)."""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int64

from .._utils._arch import Arch, require_arch
from .._utils._compile import make_fake_stream, make_fake_tensor, single_flight_compile
from .._utils._stream import get_stream
from .._utils._validation import require_tensor
from ..protocol_constants import BLOCK_SCALE_GROUP
from ._kernel import CHUNK_ELEMS, UNIT_ELEMS, _pre_quant_launch

# Warp-local (no MMA, no shared memory), so one source serves every family;
# only the code chain differs (``f32x2`` on sm_100+, scalar fp32 on sm_90).
_SUPPORTED_ARCHS = (Arch.SM90, Arch.SM100, Arch.SM120)


@dataclass(frozen=True)
class PreQuantConfig:
    """Compile-time quantization launch configuration."""

    threads_per_block: int = 256

    def __post_init__(self) -> None:
        if self.threads_per_block not in (128, 256, 512):
            raise ValueError("threads_per_block must be 128, 256, or 512")


def pre_quant_output_shapes(m: int, k: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """The ``(codes, scales)`` blob shapes: ``(m, k)`` int8 and ``(m, k/8)`` BF16."""
    if k % CHUNK_ELEMS:
        raise ValueError("k must be divisible by 512")
    return (m, k), (m, k // BLOCK_SCALE_GROUP)


# Shared default for the public entry point; the config is frozen, so one
# instance is safe to reuse as an argument default.
_DEFAULT_CONFIG = PreQuantConfig()


def _fake_words():
    """A fake flat, 16-byte-aligned u32 stream of dynamic length."""
    return make_fake_tensor(cutlass.Uint32, (cute.sym_int64(),), leading_dim=0, divisibility=4)


@single_flight_compile
def _compile_variant(capability, threads_per_block, paired_f32):
    del capability  # keys the cache per device architecture
    return cute.compile(
        _pre_quant_launch,
        _fake_words(),
        _fake_words(),
        _fake_words(),
        Int64(0),
        make_fake_stream(),
        threads_per_block=threads_per_block,
        paired_f32=paired_f32,
        options="--enable-tvm-ffi",
    )


def pre_quant(
    a: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    config: PreQuantConfig = _DEFAULT_CONFIG,
) -> None:
    """Quantize BF16 rows to block-scaled INT8 into caller-owned buffers.

    ``codes`` receives the ``(m, k)`` int8 codes and ``scales`` the
    ``(m, k/8)`` BF16 block scales -- the two blobs
    ``tensor_hash_plus_stats`` commits to, one keyed Merkle tree each. The
    ``(sumsq, absmax)`` commit-stats partials over the dequantized rows are
    produced by ``tensor_hash_plus_stats`` from those blobs, not here.

    Launches on ``a``'s device's current CUDA stream; CUDA-graph capturable
    after the first (compiling) call per configuration.
    """
    if a.ndim != 2:
        raise ValueError("a must be 2D")
    m, k = a.shape
    codes_shape, scales_shape = pre_quant_output_shapes(m, k)
    device = a.device
    require_tensor("a", a, dtype=torch.bfloat16, shape=(m, k), alignment=16)
    arch = require_arch("pre_quant", device, *_SUPPORTED_ARCHS)
    require_tensor(
        "codes",
        codes,
        dtype=torch.int8,
        shape=codes_shape,
        device=device,
        alignment=16,
    )
    require_tensor(
        "scales",
        scales,
        dtype=torch.bfloat16,
        shape=scales_shape,
        device=device,
        alignment=16,
    )

    if m == 0 or k == 0:
        return
    compiled = _compile_variant(
        torch.cuda.get_device_capability(device), config.threads_per_block, arch is not Arch.SM90
    )
    # All three are streamed as flat u32 words. Valid because a row is a
    # whole number of 512-element blocks (512 code bytes / 128 scale bytes
    # each, both multiples of 16) and require_tensor pinned the storage to
    # 16 bytes. Any layout change must preserve both invariants or these
    # views break.
    compiled(
        a.view(torch.uint32).reshape(-1),
        codes.view(torch.uint32).reshape(-1),
        scales.view(torch.uint32).reshape(-1),
        Int64(m * k // UNIT_ELEMS),
        get_stream(device.index),
    )
