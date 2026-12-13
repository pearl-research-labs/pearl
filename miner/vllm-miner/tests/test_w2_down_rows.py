"""``w2_lps.quantize_down_rows``: the unmined serve's B2' operands, by row and
in prefill-sized peel blocks, from bf16 or FP8 group-scaled rows."""

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.moe,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

_R, _I = 32, 2048


def _operands(slots: int):
    return (
        torch.full((slots, _I), 7, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn),
        torch.full((slots, 2 * _R), 3.0, dtype=torch.bfloat16, device="cuda"),
        torch.full((slots,), 5.0, dtype=torch.bfloat16, device="cuda"),
    )


@pytest.mark.parametrize(("slots", "routed"), [(1024, 1024), (2048, 1500), (4096, 63)])
def test_blocked_peel_writes_the_row_peels_codes_and_scales(slots, routed):
    """Codes and ``alpha`` are the per-row kernel's bytes; the peel is the
    same exact e4m3 products summed in another fp32 order (within one bf16
    ulp); rows at or past the routed count are not written."""
    from vllm_miner.w2_lps import quantize_down_rows

    torch.manual_seed(slots + routed)
    f2 = (torch.randn(_R, _I, device="cuda") * 8).to(torch.float8_e4m3fn)
    x = (torch.randn(slots, _I, device="cuda") * 2).to(torch.bfloat16)
    end = torch.tensor([routed], dtype=torch.int32, device="cuda")
    rows, blocked = _operands(slots), _operands(slots)
    quantize_down_rows(x, end, f2, rows)
    quantize_down_rows(x, end, f2, blocked, block_peel=True)
    assert torch.equal(blocked[0].view(torch.uint8), rows[0].view(torch.uint8))
    assert torch.equal(blocked[2], rows[2])
    got, want = blocked[1][:routed].float(), rows[1][:routed].float()
    assert torch.equal(got[:, :_R], want[:, :_R])
    # Both sum the same exact products in fp32: apart from one bf16 ulp of the
    # larger magnitude, they differ by fp32 accumulation over sum |a_k f_k|.
    _, exponent = torch.frexp(torch.maximum(got[:, _R:].abs(), want[:, _R:].abs()))
    ulp = torch.ldexp(torch.ones_like(got[:, _R:]), exponent - 8)
    magnitude = rows[0][:routed].float().abs() @ f2.float().abs().T
    assert ((got[:, _R:] - want[:, _R:]).abs() <= ulp + magnitude * 2.0**-20).all()
    for out, fresh in zip(blocked, _operands(slots), strict=True):
        assert torch.equal(out[routed:].view(torch.uint8), fresh[routed:].view(torch.uint8))


@pytest.mark.parametrize("block_peel", [False, True], ids=["row-peel", "blocked-peel"])
@pytest.mark.parametrize(("slots", "routed"), [(1024, 1024), (4096, 2900)])
def test_group_scaled_fp8_rows_are_their_bf16_rows(slots, routed, block_peel):
    """FP8 SwiGLU codes with 1x128 FP32 group scales (``x_scale``) give the
    bytes their dequantized bf16 rows give: codes, peel and ``alpha``, rows
    past the routed count unwritten."""
    from vllm_miner.w2_lps import quantize_down_rows

    torch.manual_seed(slots + routed)
    f2 = (torch.randn(_R, _I, device="cuda") * 8).to(torch.float8_e4m3fn)
    codes = (torch.randn(slots, _I, device="cuda") * 100).to(torch.float8_e4m3fn)
    scales = torch.rand(slots, _I // 128, device="cuda") * 1e-2 + 1e-4
    bf16 = (codes.float() * scales.repeat_interleave(128, dim=1)).to(torch.bfloat16)
    end = torch.tensor([routed], dtype=torch.int32, device="cuda")
    want, got = _operands(slots), _operands(slots)
    quantize_down_rows(bf16, end, f2, want, block_peel=block_peel)
    quantize_down_rows(codes, end, f2, got, block_peel=block_peel, x_scale=scales)
    for g, w in zip(got, want, strict=True):
        assert torch.equal(g.view(torch.uint8), w.view(torch.uint8))
    for out, fresh in zip(got, _operands(slots), strict=True):
        assert torch.equal(out[routed:].view(torch.uint8), fresh[routed:].view(torch.uint8))


def test_misshaped_group_scales_are_refused():
    from vllm_miner.w2_lps import quantize_down_rows

    codes = torch.zeros(64, _I, device="cuda").to(torch.float8_e4m3fn)
    f2 = torch.zeros(_R, _I, device="cuda").to(torch.float8_e4m3fn)
    end = torch.tensor([64], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="group scales"):
        quantize_down_rows(codes, end, f2, _operands(64), x_scale=torch.ones(64, 3, device="cuda"))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the CuTe down rows are SM100-only",
)
def test_cute_and_triton_down_rows_share_alpha_at_every_bf16_amax():
    """The captured launch's CuTe down rows and the serve's Triton rows give
    the same codes and ``alpha`` for a row of every non-negative finite bf16
    amax (``silu(88) * u`` is ``88 u`` in fp32: the row's amax spans the bf16
    grid through ``u``)."""
    pytest.importorskip("vllm._custom_ops")
    from pearl_gemm.down_rows import down_rows
    from vllm_miner.w2_lps import quantize_down_rows

    u = torch.arange(1 << 15, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.bfloat16)
    u = u[u.isfinite()]
    u = torch.cat([u, u[: (-u.numel()) % 128]])
    rows = u.numel()
    gate_up = torch.zeros(rows, 2 * _I, dtype=torch.bfloat16, device="cuda")
    gate_up[:, 0] = 88.0
    gate_up[:, _I] = u
    hidden = torch.empty(rows, _I, dtype=torch.bfloat16, device="cuda")
    torch.ops._C.silu_and_mul(hidden, gate_up)
    end = torch.tensor([rows], dtype=torch.int32, device="cuda")
    f2 = torch.zeros(_R, _I, device="cuda").to(torch.float8_e4m3fn)
    want = _operands(rows)
    quantize_down_rows(hidden, end, f2, want)
    got = _operands(rows)
    down_rows(
        gate_up,
        end,
        torch.arange(rows, dtype=torch.int32, device="cuda"),
        None,
        (got[0], None, got[2]),
        interleave=0,
        pdl=False,
    )
    assert torch.equal(got[0].view(torch.uint8), want[0].view(torch.uint8))
    differ = (got[2].view(torch.int16) != want[2].view(torch.int16)).nonzero().flatten()
    assert not differ.numel(), (differ.numel(), hidden[differ[:4], 0].tolist())
