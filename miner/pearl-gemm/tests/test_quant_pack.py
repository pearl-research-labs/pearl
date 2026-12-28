"""quant_pack: one-pass per-token FP8 quant + row pack, bit-exact against
vLLM's ``dynamic_per_token_scaled_fp8_quant`` and the router fields.

The always-run oracle is vLLM's per-token formula in torch; with vLLM
installed the kernel is also compared against vLLM's own op.
"""

import pytest
import torch

from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.quant_pack import quant_pack_rows, quant_pack_supports

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or arch_of(torch.device("cuda")) is not Arch.SM100,
    reason="quant_pack is SM100-only",
)

_H, _TOP_K = 6144, 8


def _row_words(hidden: int, top_k: int, weight_dtype: torch.dtype) -> int:
    """int32 words per packed row ``[codes | scale | weights | ids32]``, 16-byte aligned."""
    weight_bytes = top_k * torch.empty(0, dtype=weight_dtype).element_size()
    return -(-(hidden + 4 + weight_bytes + 4 * top_k) // 16) * 16 // 4


def _operands(tokens, weight_dtype, ids_dtype, seed, hidden=_H):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, hidden, device="cuda", generator=g)
    # ~60 binades of row magnitude, plus zero, subnormal, clamp and huge rows.
    x = x * torch.rand(tokens, 1, device="cuda", generator=g).mul(60).exp2().mul(2**-40)
    x = x.to(torch.bfloat16)
    for row, value in enumerate((0.0, 1e-38, -448.0, 3e38)[: min(tokens, 4)]):
        x[row, ::7] = value
    weights = torch.rand(tokens, _TOP_K, device="cuda", generator=g).to(weight_dtype)
    ids = torch.randint(-1, 256, (tokens, _TOP_K), device="cuda", generator=g).to(ids_dtype)
    return x, weights, ids


_FP8_MAX = 448.0
_MIN_SCALE = 1.0 / (_FP8_MAX * 512.0)


def _torch_quant(x):
    """vLLM's per-token formula: ``scale = max(amax / 448, 1 / (448 * 512))``,
    ``codes = sat(x / scale)``, every step fp32 round-to-nearest. Both
    divisions are tensor by tensor: torch divides by a Python scalar through
    its reciprocal, which is not a correctly rounded division."""
    xf = x.float()
    amax = xf.abs().amax(dim=1)
    scale = (amax / torch.full_like(amax, _FP8_MAX)).clamp_min(_MIN_SCALE)
    codes = (xf / scale[:, None]).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return codes.view(torch.uint8), scale


def _vllm_quant(x):
    ops = pytest.importorskip("vllm._custom_ops")
    codes, scale = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    return codes.view(torch.uint8), scale.reshape(-1)


def _fields(packed, hidden, weight_dtype):
    code_words = hidden // 4
    weight_words = _TOP_K * torch.empty(0, dtype=weight_dtype).element_size() // 4
    tail = packed[:, code_words:]
    return (
        packed.view(torch.uint8)[:, :hidden],
        tail[:, 0].view(torch.float32),
        tail[:, 1 : 1 + weight_words].contiguous().view(weight_dtype),
        tail[:, 1 + weight_words : 1 + weight_words + _TOP_K],
    )


@pytest.mark.parametrize("tokens", [1, 300, 8192])
@pytest.mark.parametrize(
    ("weight_dtype", "ids_dtype"),
    [(torch.float32, torch.int64), (torch.bfloat16, torch.int32)],
)
def test_packed_rows_are_the_per_token_quant_and_router_fields(tokens, weight_dtype, ids_dtype):
    """Every packed field equals its source bit for bit: the codes and scale
    are the per-token FP8 quant, weights and ids are copied (ids as int32)."""
    x, weights, ids = _operands(tokens, weight_dtype, ids_dtype, seed=tokens)
    words = _row_words(_H, _TOP_K, weight_dtype)
    out = torch.full((tokens, words), -1, dtype=torch.int32, device="cuda")
    assert quant_pack_supports(x, weights, ids, out)
    quant_pack_rows(x, weights, ids, out)
    codes, scale, got_weights, got_ids = _fields(out, _H, weight_dtype)
    want_codes, want_scale = _torch_quant(x)
    assert torch.equal(codes, want_codes)
    assert torch.equal(scale.view(torch.int32), want_scale.view(torch.int32))
    assert torch.equal(got_weights.view(torch.uint8), weights.view(torch.uint8))
    assert torch.equal(got_ids, ids.to(torch.int32))


@pytest.mark.parametrize("tokens", [64, 8192])
def test_codes_and_scale_are_vllms_op(tokens):
    """The kernel against vLLM's own ``scaled_fp8_quant`` (needs vLLM)."""
    x, weights, ids = _operands(tokens, torch.float32, torch.int32, seed=tokens + 1)
    words = _row_words(_H, _TOP_K, torch.float32)
    out = torch.empty((tokens, words), dtype=torch.int32, device="cuda")
    quant_pack_rows(x, weights, ids, out)
    codes, scale, _, _ = _fields(out, _H, torch.float32)
    want_codes, want_scale = _vllm_quant(x)
    assert torch.equal(codes, want_codes)
    assert torch.equal(scale.view(torch.int32), want_scale.view(torch.int32))


@pytest.mark.parametrize("hidden", [2048, 4096, 8192])
def test_other_hidden_sizes_match_the_per_token_quant(hidden):
    x, weights, ids = _operands(96, torch.float32, torch.int32, seed=hidden, hidden=hidden)
    words = _row_words(hidden, _TOP_K, torch.float32)
    out = torch.empty((96, words), dtype=torch.int32, device="cuda")
    quant_pack_rows(x, weights, ids, out)
    codes, scale, _, _ = _fields(out, hidden, torch.float32)
    want_codes, want_scale = _torch_quant(x)
    assert torch.equal(codes, want_codes)
    assert torch.equal(scale, want_scale)


def test_capture_replays_new_inputs():
    x, weights, ids = _operands(256, torch.float32, torch.int32, seed=7)
    words = _row_words(_H, _TOP_K, torch.float32)
    out = torch.empty((256, words), dtype=torch.int32, device="cuda")
    quant_pack_rows(x, weights, ids, out)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        quant_pack_rows(x, weights, ids, out)
    fresh, _, _ = _operands(256, torch.float32, torch.int32, seed=8)
    x.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    codes, scale, _, _ = _fields(out, _H, torch.float32)
    want_codes, want_scale = _torch_quant(fresh)
    assert torch.equal(codes, want_codes)
    assert torch.equal(scale, want_scale)


def test_unsupported_shapes_are_reported_and_refused():
    x, weights, ids = _operands(8, torch.float32, torch.int32, seed=1, hidden=6144)
    words = _row_words(6144, _TOP_K, torch.float32)
    out = torch.empty((8, words), dtype=torch.int32, device="cuda")
    assert quant_pack_supports(x, weights, ids, out)
    assert not quant_pack_supports(x[:, :6000], weights, ids, out)  # not a multiple of 512
    assert not quant_pack_supports(x.float(), weights, ids, out)
    for short in (6144 // 4, 6144 // 4 + 16):  # no room for the tail, or too little
        narrow = torch.empty((8, short), dtype=torch.int32, device="cuda")
        assert not quant_pack_supports(x, weights, ids, narrow)
    assert not quant_pack_supports(x, weights, ids.to(torch.int16), out)
    assert not quant_pack_supports(x, weights.t().contiguous().t(), ids, out)
    misaligned = torch.empty(8 * _TOP_K + 1, device="cuda", dtype=torch.bfloat16)[1:]
    assert not quant_pack_supports(x, misaligned.view(8, _TOP_K), ids, out)
    for bad_ids in (ids[:4], ids.reshape(-1), ids[:, :4], ids.t().contiguous().t()):
        assert not quant_pack_supports(x, weights, bad_ids, out)
    assert not quant_pack_supports(x, weights[:4], ids, out)
    assert not quant_pack_supports(x, weights, ids, out[:4])
    for bad in ((x[:, :6000], weights, ids, out), (x, weights, ids[:4], out)):
        with pytest.raises(ValueError, match="unsupported"):
            quant_pack_rows(*bad)
