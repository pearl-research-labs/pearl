"""Correctness parity across noisy-quant tuning configurations.

The reference is the family's library default (``default_noisy_quant_config``);
the per-family matrices below cover every compile key that fits the family's
shared memory.
"""

from dataclasses import replace

import pytest
import torch

from pearl_gemm import (
    NoiseLoadMode,
    NoisyQuantConfig,
    default_noisy_quant_config,
    noisy_quant,
    pack_noise_factor,
    pre_quant,
    pre_quant_output_shapes,
    validate_noisy_quant_config,
)
from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.autotune import noisy_quant_space
from pearl_gemm.protocol_constants import R
from tests.helpers.preprocess import a_workspaces as _workspaces

_ARCH = arch_of()
_DEFAULT = default_noisy_quant_config(_ARCH)
# Every (bk, load mode) compile key, at a factor pipeline depth the family's
# shared memory admits: SM120 holds bk=256 stages only two deep.
_BK_MODE_MATRIX = {
    Arch.SM90: [
        {"noise_bk": bk, "noise_load_mode": mode} for bk in (128, 256) for mode in NoiseLoadMode
    ],
    Arch.SM100: [
        {"noise_bk": bk, "noise_load_mode": mode} for bk in (128, 256) for mode in NoiseLoadMode
    ],
    Arch.SM120: [{"noise_bk": 128, "noise_load_mode": mode} for mode in NoiseLoadMode]
    + [{"noise_bk": 256, "noise_stages": 2, "noise_load_mode": mode} for mode in NoiseLoadMode],
}[_ARCH]
# The rows=64 path matrix: SM120's shared memory holds rows=64 at bk=128, and
# at bk=256 only behind the half-tile ring; SM100's rows=64 (direct) orientation
# runs the merged load mode only.
_ROWS64_MATRIX = {
    Arch.SM90: [(bk, mode) for bk in (128, 256) for mode in NoiseLoadMode],
    Arch.SM100: [(bk, NoiseLoadMode.MERGED) for bk in (128, 256)],
    Arch.SM120: [(128, mode) for mode in NoiseLoadMode] + [(256, NoiseLoadMode.RING)],
}[_ARCH]


def _fits(config_fields: dict) -> bool:
    try:
        validate_noisy_quant_config(64, 512, NoisyQuantConfig(**config_fields), _ARCH)
    except ValueError as error:
        if "shared memory" not in str(error):
            raise
        return False
    return True


# The tuned space is the SM100 sweep; points beyond the family's shared
# memory are rejected by the host and skipped here.
_SPACE_PARAMS = [
    pytest.param(
        fields,
        marks=()
        if _fits(fields)
        else pytest.mark.skip(reason=f"exceeds {_ARCH.name}'s shared-memory budget"),
    )
    for fields in noisy_quant_space(_ARCH)
]


def _open_blobs(codes, scales):
    """Dequantize the two committed blobs: bf16(f32(code) * f32(scale))."""
    m, k = codes.shape
    return (
        (codes.float().reshape(m, k // 8, 8) * scales.float().reshape(m, k // 8, 1))
        .to(torch.bfloat16)
        .reshape(m, k)
    )


def _fake_noise_lines(k: int) -> torch.Tensor:
    """Noise-line-like e4m3 values (+-[0.5, ~200], the noise lines' range)."""
    magnitudes = torch.rand(R, k, device="cuda") * 200 + 0.5
    signs = torch.randint(0, 2, (R, k), device="cuda") * 2 - 1
    return (magnitudes * signs).to(torch.float8_e4m3fn)


@pytest.fixture(scope="module")
def inputs():
    torch.manual_seed(11)
    m, k = 64, 512
    a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    codes_shape, scales_shape = pre_quant_output_shapes(m, k)
    codes = torch.zeros(codes_shape, dtype=torch.int8, device="cuda")
    scales = torch.zeros(scales_shape, dtype=torch.bfloat16, device="cuda")
    pre_quant(a, codes, scales)
    torch.cuda.synchronize()
    # The hasher derives the commit stats from the opened rows, not from A.
    chunks = _open_blobs(codes, scales).float().reshape(-1, 512)
    stats = torch.stack(
        (chunks.square().sum(dim=1), chunks.abs().amax(dim=1)),
        dim=1,
    ).flatten()
    return {
        "codes": codes,
        "scales": scales,
        "c_a": torch.arange(32, dtype=torch.uint8, device="cuda"),
        "stats": stats,
        "f1_hl": pack_noise_factor(_fake_noise_lines(k)),
        "f2": torch.randn(R, k, device="cuda").to(torch.float8_e4m3fn),
    }


def _run(inputs, config):
    m, k = inputs["codes"].shape
    outputs = {
        "alpha": torch.empty(m, dtype=torch.bfloat16, device="cuda"),
        "beta": torch.empty(m, dtype=torch.bfloat16, device="cuda"),
        "e1": torch.empty(m, R, dtype=torch.float8_e4m3fn, device="cuda"),
        "a_prime": torch.empty(m, k, dtype=torch.float8_e4m3fn, device="cuda"),
        "a_peel": torch.empty(m, 2 * R, dtype=torch.bfloat16, device="cuda"),
    }
    noisy_quant(
        inputs["codes"],
        inputs["scales"],
        inputs["c_a"],
        inputs["stats"],
        inputs["f1_hl"],
        inputs["f2"],
        outputs["alpha"],
        outputs["beta"],
        outputs["e1"],
        outputs["a_prime"],
        outputs["a_peel"],
        *_workspaces(m, k, config),
        config=config,
    )
    torch.cuda.synchronize()
    return outputs


def _assert_same(got, reference):
    for name in ("alpha", "beta", "e1", "a_prime"):
        assert torch.equal(got[name].view(torch.uint8), reference[name].view(torch.uint8)), name
    assert torch.equal(
        got["a_peel"][:, :R].view(torch.uint8),
        reference["a_peel"][:, :R].view(torch.uint8),
    )
    torch.testing.assert_close(
        got["a_peel"][:, R:].float(),
        reference["a_peel"][:, R:].float(),
        rtol=1e-4,
        atol=1e-3,
    )


@pytest.mark.parametrize("fields", _BK_MODE_MATRIX)
def test_block_k_and_load_modes_match(inputs, fields):
    """Fast smoke over every ``noise_bk`` x ``NoiseLoadMode`` compile key on
    one shape: load-mode coverage alone would leave the bk-dependent staging
    paths uncompiled on the PR gate."""
    reference = _run(inputs, _DEFAULT)
    got = _run(inputs, replace(_DEFAULT, **fields))
    _assert_same(got, reference)


@pytest.mark.parametrize("bk,mode", _ROWS64_MATRIX)
def test_rows64_path_matrix_matches(inputs, bk, mode):
    reference = _run(inputs, _DEFAULT)
    got = _run(
        inputs,
        replace(
            _DEFAULT,
            noise_rows=64,
            noise_bk=bk,
            noise_stages=2,
            noise_load_mode=mode,
        ),
    )
    _assert_same(got, reference)


@pytest.mark.slow
@pytest.mark.parametrize("config_fields", _SPACE_PARAMS)
def test_autotune_space_matches_default(inputs, config_fields):
    reference = _run(inputs, _DEFAULT)
    got = _run(inputs, NoisyQuantConfig(**config_fields))
    _assert_same(got, reference)


@pytest.mark.slow
@pytest.mark.parametrize("rows", [16, 32, 64])
def test_row_block_sizes_match(inputs, rows):
    reference = _run(inputs, _DEFAULT)
    config = replace(_DEFAULT, noise_rows=rows)
    if rows == 64 and _ARCH is Arch.SM100:
        config = replace(config, noise_load_mode=NoiseLoadMode.MERGED)
    got = _run(inputs, config)
    _assert_same(got, reference)


_CONSISTENCY_ITERS = 10_000


@pytest.mark.slow
@pytest.mark.parametrize("config_fields", _SPACE_PARAMS)
def test_consistency_across_tuning_space(inputs, config_fields):
    """Relaunches under every tuned config are bit-identical. Unlike cross-config parity, this holds for every output
    including the deviable ``A' @ F2.T`` columns."""
    config = NoisyQuantConfig(**config_fields)
    first = _run(inputs, config)
    for _ in range(_CONSISTENCY_ITERS):
        got = _run(inputs, config)
        for name, tensor in first.items():
            assert torch.equal(got[name].view(torch.uint8), tensor.view(torch.uint8)), name
