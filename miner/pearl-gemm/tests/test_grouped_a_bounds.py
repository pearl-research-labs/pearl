"""The grouped GEMMs never read past their A operand.

A few-row A placed flush against the end of its own allocation (the caching
allocator off, so the bytes after it are unmapped): a load that touches
memory past A's last row faults. A ragged-row TMA descriptor over A did, on
B200 -- Triton's ``ragged_tma`` as well -- so the decode-sized A of an MoE
step (a handful of rows) could fault wherever it ended a mapped region.
Each case runs in its own process (the allocator setting is process-wide
and a fault poisons the context).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from pearl_gemm._utils._arch import Arch, arch_of

_ROOT = Path(__file__).resolve().parents[1]

_PRELUDE = """
import torch

_PAGE = 2 << 20


def flush_end(t):
    nbytes = t.numel() * t.element_size()
    size = -(-nbytes // _PAGE) * _PAGE
    buf = torch.empty(size, dtype=torch.uint8, device="cuda")
    out = buf[size - nbytes :].view(t.dtype).view(t.shape)
    out.copy_(t)
    flush_end.keep.append(buf)
    return out


flush_end.keep = []
"""

_FP8 = """
from pearl_gemm import GroupedFp8GemmConfig, grouped_fp8_gemm

E, H, INTER, ROWS = 32, 6144, 2048, {rows}
ip = torch.tensor([ROWS * g // E for g in range(E + 1)], dtype=torch.int32, device="cuda")
w2 = (torch.randn(E, H, INTER, device="cuda") * 0.05).to(torch.float8_e4m3fn)
w2_scale = torch.full((E, H // 128, INTER // 128), 0.02, device="cuda")
a = flush_end((torch.randn(ROWS, INTER, device="cuda") * 0.1).to(torch.float8_e4m3fn))
a_scale = torch.full((ROWS, INTER // 128), 0.02, device="cuda")
out = torch.empty(ROWS, H, dtype=torch.bfloat16, device="cuda")
# The full-K order (constant scales along K): the blockwise order's ragged A
# descriptor still reads past A here.
config = GroupedFp8GemmConfig(scale_major_mode="K", full_k_acc=True)
grouped_fp8_gemm(a, w2, a_scale, w2_scale, ip, out, config=config)
torch.cuda.synchronize()
ref = torch.cat([
    (a[ip[g]:ip[g + 1]].float() * 0.02) @ (w2[g].float() * 0.02).T for g in range(E)
]).to(torch.bfloat16)
assert torch.allclose(out.float(), ref.float(), rtol=2e-2, atol=2e-2), (out - ref).abs().max()
"""

_MIXED = """
from tests.test_grouped_mixed_gemm import _make_inputs, _run

counts = [0] * 31 + [{rows}]
inputs = _make_inputs(counts, 256, 256, seed=7, aligned=False)
inputs["a_prime"] = flush_end(inputs["a_prime"])
_run(inputs)
"""


@pytest.mark.parametrize("rows", [1, 11])
@pytest.mark.parametrize("kernel", ["grouped_fp8_gemm", "grouped_mixed_gemm"])
def test_few_row_a_at_an_unmapped_end(kernel, rows):
    if kernel == "grouped_fp8_gemm" and arch_of() is not Arch.SM100:
        pytest.skip("grouped_fp8_gemm is SM100-only")
    body = (_FP8 if kernel == "grouped_fp8_gemm" else _MIXED).format(rows=rows)
    env = {**os.environ, "PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}
    done = subprocess.run(
        [sys.executable, "-c", _PRELUDE + body],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert done.returncode == 0, done.stderr[-3000:]
