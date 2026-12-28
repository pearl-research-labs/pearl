"""``activation_peel`` vs a torch reference: the A peel ``[0 | A' @ F2^T]`` and
``alpha_a = 1 / x_scale`` over every padded row, for every block shape the
tuner may pick, bit-identical across launches, with the caller's counters left
zeroed after each launch."""

import pytest
import torch
from triton.runtime.errors import OutOfResources

from pearl_gemm.activation_peel import (
    ActivationPeelConfig,
    activation_peel,
    activation_peel_config_is_legal,
    activation_peel_counters_shape,
)
from pearl_gemm.autotune import ACTIVATION_PEEL_SPACE
from pearl_gemm.protocol_constants import R

_FP8 = torch.float8_e4m3fn


def _operands(m: int, m_pad: int, k: int, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    a_prime = torch.zeros(m_pad, k, dtype=_FP8, device="cuda")
    a_prime[:m] = (torch.randn(m, k, generator=gen, device="cuda") * 4).to(_FP8)
    f2 = (torch.randn(R, k, generator=gen, device="cuda") * 4).to(_FP8)
    x_scale = torch.rand(m, 1, generator=gen, device="cuda") + 0.5
    return a_prime, f2, x_scale


def _counters(m_pad: int):
    return torch.zeros(activation_peel_counters_shape(m_pad), dtype=torch.int32, device="cuda")


def _launch(a_prime, f2, x_scale, counters, m, config=None):
    m_pad = a_prime.shape[0]
    peel = torch.full((m_pad, 2 * R), float("nan"), dtype=torch.bfloat16, device="cuda")
    alpha = torch.full((m_pad,), float("nan"), dtype=torch.bfloat16, device="cuda")
    activation_peel(a_prime, f2, x_scale, peel, alpha, counters, m, config=config)
    return peel, alpha


def _check(a_prime, f2, x_scale, peel, alpha, m):
    proj = a_prime[:m].float() @ f2.float().T
    assert not peel[:, :R].any()
    torch.testing.assert_close(peel[:m, R:].float(), proj, rtol=1e-2, atol=1e-1)
    assert not peel[m:].any()
    torch.testing.assert_close(alpha[:m].float(), (1 / x_scale).view(-1), rtol=1e-2, atol=0)
    assert bool((alpha[m:] == 1).all())


@pytest.mark.parametrize("m,m_pad,k", [(1, 64, 2048), (37, 256, 6144), (256, 256, 512)])
def test_matches_the_reference_and_leaves_the_counters_zeroed(m, m_pad, k):
    a_prime, f2, x_scale = _operands(m, m_pad, k)
    counters = _counters(m_pad)
    for _ in range(2):  # the second launch reuses the counters the first left
        peel, alpha = _launch(a_prime, f2, x_scale, counters, m)
        _check(a_prime, f2, x_scale, peel, alpha, m)
        assert not counters.any()


def test_row_strided_operands_match_contiguous():
    """A' rows and x_scale read through row strides (codes, then the scale
    word, in rows 1556 words apart) give the contiguous launch's peel and
    alpha bit for bit."""
    m, m_pad, k, words = 160, 160, 6144, 1556
    a_prime, f2, x_scale = _operands(m, m_pad, k, seed=5)
    packed = torch.zeros(m_pad, words, dtype=torch.int32, device="cuda")
    packed.view(_FP8)[:, :k] = a_prime
    packed[:m, k // 4] = x_scale.view(-1).view(torch.int32)
    strided_a = packed.view(_FP8)[:, :k]
    strided_scale = packed[:m, k // 4].view(torch.float32)
    assert strided_a.stride(0) == 4 * words and strided_scale.stride(0) == words
    want = _launch(a_prime, f2, x_scale, _counters(m_pad), m)
    got = _launch(strided_a, f2, strided_scale, _counters(m_pad), m)
    for g, w in zip(got, want, strict=True):
        assert torch.equal(g.view(torch.int16), w.view(torch.int16))


def test_the_peel_is_bit_identical_across_launches():
    """Splits combine in a fixed order, so repeated launches are bit-identical."""
    m, m_pad, k = 1000, 1024, 16384
    a_prime, f2, x_scale = _operands(m, m_pad, k, seed=3)
    counters = _counters(m_pad)
    config = ActivationPeelConfig(block_m=64, block_k=256, splits=16)
    first, _ = _launch(a_prime, f2, x_scale, counters, m, config)
    for _ in range(20):
        peel, _ = _launch(a_prime, f2, x_scale, counters, m, config)
        assert torch.equal(peel.view(torch.int16), first.view(torch.int16))


def test_every_legal_tuning_config_agrees():
    m, m_pad, k = 19, 128, 2048
    a_prime, f2, x_scale = _operands(m, m_pad, k, seed=1)
    counters = _counters(m_pad)
    launched = 0
    for cfg in ACTIVATION_PEEL_SPACE:
        if not activation_peel_config_is_legal(cfg, k):
            continue
        try:
            peel, alpha = _launch(a_prime, f2, x_scale, counters, m, ActivationPeelConfig(**cfg))
        except OutOfResources:
            # Exceeds this device's shared memory; the tuner skips it the same way.
            continue
        launched += 1
        _check(a_prime, f2, x_scale, peel, alpha, m)
        assert not counters.any(), cfg
    assert launched


def test_a_bucket_launch_fits_the_largest_buckets_counters():
    """Layers size one counter buffer for the largest bucket; smaller buckets use a prefix."""
    m, m_pad, k = 5, 64, 1024
    a_prime, f2, x_scale = _operands(m, m_pad, k, seed=2)
    counters = _counters(2048)
    peel, alpha = _launch(a_prime, f2, x_scale, counters, m, ActivationPeelConfig(block_m=16))
    _check(a_prime, f2, x_scale, peel, alpha, m)


@pytest.mark.parametrize(
    "case, match",
    [
        ("counters", "counters"),
        ("x_scale_row_vector", "x_scale"),
        ("rank", "rank"),
    ],
)
def test_malformed_operands_are_rejected(case, match):
    m, m_pad, k = 4, 128, 512
    a_prime, f2, x_scale = _operands(m, m_pad, k)
    counters = _counters(m_pad)
    if case == "counters":
        counters = _counters(64)
    elif case == "x_scale_row_vector":
        x_scale = x_scale.view(1, m)
    else:
        f2 = torch.zeros(R + 8, k, dtype=_FP8, device="cuda")
    with pytest.raises(ValueError, match=match):
        _launch(a_prime, f2, x_scale, counters, m)


def test_config_legality():
    assert activation_peel_config_is_legal({"block_m": 16, "block_k": 512}, 2048)
    assert not activation_peel_config_is_legal({"block_m": 16, "splits": 3}, 2048)
    assert not activation_peel_config_is_legal({"block_m": 48}, 2048)
    assert not activation_peel_config_is_legal({"block_m": 128, "block_k": 512}, 2048)
    assert not activation_peel_config_is_legal({"block_k": 512}, 768)
    assert not activation_peel_config_is_legal({}, 0)
