"""``grouped_mixed_gemm(swiglu=True)``: the mined gate/up GEMM with the SwiGLU
fused into its epilogue. The fused ``(cum_m, n/2)`` output must equal the
unfused launch's bf16 gate/up output pushed through SwiGLU in the kernel's
rounding order (the silu exp is ``ex2.approx`` and its divide ``div.full`` in the kernel, so a few
elements may round differently), on ragged experts and every SM100 tile
shape. Rows outside every expert are never written.
"""

import pytest
import torch

from pearl_gemm import (
    GroupedMixedGemmConfig,
    grouped_mixed_gemm,
)
from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.grouped_fp8_gemm._kernel import FP8_GROUP
from pearl_gemm.grouped_mixed_gemm import interleave_gate_up
from pearl_gemm.protocol_constants import R
from tests.helpers.grouped_mixed import launch

pytestmark = pytest.mark.skipif(arch_of() is not Arch.SM100, reason="swiglu is SM100-only")

_NEG_LOG2E = -1.4426950408889634  # rounds to 0xBFB8AA3B in fp32
_SENTINEL = 12345.0
_CODE_SENTINEL = 0x55  # an e4m3 code no zero-filled overhang produces
_TAIL = 8

_TILE_SHAPES = {
    "sm1_n128": {"mma_sm": 1, "tile_n": 128},
    "sm2_n256": {"mma_sm": 2, "tile_n": 256},
}
# (expert token counts, n = gate + up, k).
_CASES = {
    "ragged": ([128, 260, 4, 120, 0, 37], 256, 512),
    "unaligned-tiny": ([3] * 20 + [1, 130, 2], 512, 512),
    "wide": ([256] * 8, 4096, 6144),
}


def _inputs(counts, n, k, seed=0):
    indptr = torch.tensor([0, *torch.cumsum(torch.tensor(counts), 0).tolist()], dtype=torch.int32)
    cum_m, groups = int(indptr[-1]), len(counts)
    g = torch.Generator(device="cuda").manual_seed(seed)
    return {
        "a_prime": (torch.randn(cum_m, k, generator=g, device="cuda") * 0.1).to(
            torch.float8_e4m3fn
        ),
        "b_prime": (torch.randn(groups, n, k, generator=g, device="cuda") * 0.1).to(
            torch.float8_e4m3fn
        ),
        "a_peel": torch.randn(cum_m, 2 * R, generator=g, device="cuda").to(torch.bfloat16) * 0.1,
        "b_peel": torch.randn(groups, n, 2 * R, generator=g, device="cuda").to(torch.bfloat16)
        * 0.1,
        "alpha_a": (torch.rand(cum_m, generator=g, device="cuda") + 0.5).to(torch.bfloat16),
        "inv_alpha_b": torch.reciprocal(torch.rand(groups, n, generator=g, device="cuda") + 0.5),
        "m_indptr": indptr.cuda(),
        "m_valid": (indptr[1:] - indptr[:-1]).cuda(),
        "max_m": max(1, max(counts)),
    }


def _run(inputs, config, swiglu, fp8=False, out_offset=0):
    """The unfused bf16 gate/up launch, or (``swiglu``) the fused one over the
    interleaved B side; the output buffer has ``_TAIL`` sentinel rows past the
    last expert. ``fp8`` quantizes in the epilogue and returns (codes, scales),
    both with sentinel tails; ``out_offset`` shifts the codes by that many bytes."""
    cum_m, k = inputs["a_prime"].shape
    n = inputs["b_prime"].shape[1]
    b_side = ("b_prime", "b_peel", "inv_alpha_b")
    ops = {name: interleave_gate_up(inputs[name]) if swiglu else inputs[name] for name in b_side}
    width = n // 2 if swiglu else n
    out_big = torch.full((cum_m + _TAIL, width), _SENTINEL, dtype=torch.bfloat16, device="cuda")
    scales_big = None
    if fp8:
        flat = torch.full(
            ((cum_m + _TAIL) * width + out_offset,),
            _CODE_SENTINEL,
            dtype=torch.uint8,
            device="cuda",
        )
        out_big = flat[out_offset:].view(torch.float8_e4m3fn).view(cum_m + _TAIL, width)
        scales_big = torch.full(
            (cum_m + _TAIL, width // FP8_GROUP), _SENTINEL, dtype=torch.float32, device="cuda"
        )
    a_side = ("a_peel", "alpha_a", "m_indptr", "m_valid", "max_m")
    launch(
        {"a": inputs["a_prime"], **ops, **{name: inputs[name] for name in a_side}},
        out_big[:cum_m],
        config,
        swiglu=swiglu,
        swiglu_scales=None if scales_big is None else scales_big[:cum_m],
    )
    return (out_big, scales_big) if fp8 else out_big


def _swiglu_reference(gate_up: torch.Tensor) -> torch.Tensor:
    half = gate_up.shape[1] // 2
    x, y = gate_up[:, :half].float(), gate_up[:, half:].float()
    e = torch.exp2(x * torch.tensor(_NEG_LOG2E, dtype=torch.float32))
    silu = (x / (e + 1.0)).to(torch.bfloat16).float()
    return (silu * y).to(torch.bfloat16)


def _case(cases, case, shape):
    counts, n, k = cases[case]
    inputs = _inputs(counts, n, k)
    config = GroupedMixedGemmConfig(**_TILE_SHAPES[shape])
    cum_m = inputs["a_prime"].shape[0]
    ref = _swiglu_reference(_run(inputs, config, False)[:cum_m])
    return inputs, config, cum_m, ref


@pytest.mark.parametrize("shape", list(_TILE_SHAPES), ids=list(_TILE_SHAPES))
@pytest.mark.parametrize("case", list(_CASES), ids=list(_CASES))
def test_fused_swiglu_matches_unfused(case, shape):
    inputs, config, cum_m, ref = _case(_CASES, case, shape)
    got_big = _run(inputs, config, True)
    got = got_big[:cum_m]

    assert torch.isfinite(got.float()).all()
    mismatch = (got.view(torch.int16) != ref.view(torch.int16)).float().mean().item()
    assert mismatch < 1e-3
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-3)
    assert (got_big[cum_m:] == _SENTINEL).all(), "rows past the last expert were written"


def _e4m3_step(codes: torch.Tensor) -> torch.Tensor:
    """Signed position on the e4m3 grid (+0 and -0 both 0)."""
    u8 = codes.view(torch.uint8).int()
    return torch.where(u8 & 0x80 != 0, -(u8 & 0x7F), u8 & 0x7F)


def _group_quant_reference(y: torch.Tensor):
    """``per_token_group_quant_fp8`` (1x128, e4m3) of the bf16 SwiGLU."""
    g = y.float().unflatten(1, (-1, FP8_GROUP))
    scale = g.abs().amax(-1).clamp(min=1e-10) / 448.0
    codes = (g / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes.flatten(1), scale


@pytest.mark.parametrize("case", list(_CASES), ids=list(_CASES))
def test_fused_swiglu_fp8_matches_group_quant(case):
    """The epilogue's FP8 quant equals quantizing the fused bf16 output: the
    same scales, and codes up to one e4m3 step at the reciprocal multiply's
    rounding ties (~0.1% of codes)."""
    counts, n, k = _CASES[case]
    inputs = _inputs(counts, n, k)
    config = GroupedMixedGemmConfig(**_TILE_SHAPES["sm2_n256"])
    cum_m = inputs["a_prime"].shape[0]
    ref_codes, ref_scales = _group_quant_reference(_run(inputs, config, True)[:cum_m])
    codes_big, scales_big = _run(inputs, config, True, fp8=True)
    codes, scales = codes_big[:cum_m], scales_big[:cum_m]

    torch.testing.assert_close(scales, ref_scales, rtol=1e-6, atol=0)
    same = (codes.view(torch.uint8) == ref_codes.view(torch.uint8)).float().mean().item()
    assert same >= 0.998
    # The rest differ by one e4m3 step (the reciprocal multiply vs the divide
    # at a rounding tie).
    assert (_e4m3_step(codes) - _e4m3_step(ref_codes)).abs().max().item() <= 1
    assert (scales_big[cum_m:] == _SENTINEL).all(), "rows past the last expert were written"
    assert (codes_big[cum_m:].view(torch.uint8) == _CODE_SENTINEL).all()


@pytest.mark.parametrize(
    ("counts", "n", "shape", "out_offset", "match"),
    [
        (_CASES["ragged"][0], 256, "sm1_n128", 0, "tile_n=256"),
        # n / 2 must be whole 128-code groups (n=384 would overrun each row).
        ([64, 37, 5], 384, "sm2_n256", 0, "n % 256"),
        (_CASES["ragged"][0], 256, "sm2_n256", 16, "out must be 32-byte aligned"),
    ],
    ids=["tile", "whole-groups", "aligned-codes"],
)
def test_fused_swiglu_fp8_is_validated(counts, n, shape, out_offset, match):
    with pytest.raises(ValueError, match=match):
        _run(
            _inputs(counts, n, 512),
            GroupedMixedGemmConfig(**_TILE_SHAPES[shape]),
            True,
            fp8=True,
            out_offset=out_offset,
        )


@pytest.mark.parametrize("shape", list(_TILE_SHAPES), ids=list(_TILE_SHAPES))
def test_fused_swiglu_publishes_the_lottery_winner(shape):
    """With the committed B interleaved, the fused launch publishes exactly the
    host lottery's single winner (expert, tile row, tile column)."""
    from tests.helpers.preprocess import default_config
    from tests.test_grouped_mixed_gemm import (
        _lottery_hashes,
        _make_inputs,
        _reference_acc,
        _threshold_tensor,
        _winner,
    )

    counts, n, k = [128, 64, 200, 4], 256, 512
    inputs = _make_inputs(counts, n, k, seed=41)
    for name in ("b_prime", "b_peel", "inv_alpha_b"):
        inputs[name] = interleave_gate_up(inputs[name])
    config = GroupedMixedGemmConfig(**_TILE_SHAPES[shape])
    hashes = _lottery_hashes(inputs, _reference_acc(inputs), default_config(k))
    coord, only_winner = min(hashes.items(), key=lambda item: item[1])

    cum_m = inputs["a_prime"].shape[0]
    signal = inputs["hit_signal"]
    for threshold, want in ((only_winner, coord), (only_winner - 1, None)):
        if signal.doorbell():
            signal.reset_hit()
        grouped_mixed_gemm(
            inputs["a_prime"],
            inputs["b_prime"],
            inputs["a_peel"],
            inputs["b_peel"],
            inputs["alpha_a"],
            inputs["inv_alpha_b"],
            inputs["pow_key"],
            _threshold_tensor(threshold),
            torch.empty(cum_m, n // 2, dtype=torch.bfloat16, device="cuda"),
            inputs["m_indptr"],
            signal,
            None,
            None,
            inputs["commitment_hash_b"],
            inputs["m_valid"],
            config=config,
            swiglu=True,
        )
        torch.cuda.synchronize()
        assert _winner(signal) == want
    if signal.doorbell():
        signal.reset_hit()


def test_interleave_gate_up_blocks():
    t = torch.arange(2 * 64).reshape(2, 64)
    il = interleave_gate_up(t)
    assert il[0, :16].tolist() == list(range(16))
    assert il[0, 16:32].tolist() == list(range(32, 48))
    assert il[1, 32:48].tolist() == list(range(64 + 16, 64 + 32))
