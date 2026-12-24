"""Dynamic per-token FP8 activation quantization shared by the unmined serving paths."""

from functools import cache

import torch

from .mining.lottery import SCALE_BLOCK

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


@cache
def _vllm_scaled_fp8_quant():
    try:
        from vllm import _custom_ops as ops

        return ops.scaled_fp8_quant
    except Exception:
        return None


def quantize_per_token(
    x2d: torch.Tensor, out: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token FP8 of ``x2d`` and its ``(m, 1)`` fp32 scale: vLLM's fused op, else the
    reference formula (standalone use and tests). With ``out`` (an ``(m_pad, k)`` e4m3
    buffer) the codes are written into ``out[:m]``."""
    target = None if out is None else out[: x2d.shape[0]]
    quant = _vllm_scaled_fp8_quant()
    if quant is not None:
        return quant(x2d, use_per_token_if_dynamic=True, output=target)
    x_f32 = x2d.to(torch.float32)
    x_scale = x_f32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / FP8_MAX
    x_fp8 = (x_f32 / x_scale).to(torch.float8_e4m3fn)
    if target is not None:
        x_fp8 = target.copy_(x_fp8)
    return x_fp8, x_scale


def open_rows(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize FP10 rows to FP32: ``code * scale`` per 8-element block."""
    rows, k = codes.shape
    blocks = codes.to(torch.float32).reshape(rows, -1, SCALE_BLOCK)
    return (blocks * scales.to(torch.float32).unsqueeze(-1)).reshape(rows, k)
