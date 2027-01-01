"""``noisy_quant`` against pinned digests, over the two block-scaled A blobs.

A-side gates: E_A / alpha / beta / A' codes / peel_e bit-exact against the
protocol's operands for host-drawn inputs (``helpers/digests.py``), and the
A'@F_B.T peel half against its fp64-exact product -- with the chain driven
through the new-scheme API (``pre_quant`` -> commit over the codes and scales
blobs -> the A keys -> ``noisy_quant`` against the device F bases).

The kernel reads the committed codes and scales blobs and opens them in
registers, so the bit-exact gates also pin the in-kernel decode.
"""

from dataclasses import replace

import pytest
import torch

from pearl_gemm import (
    NoiseLoadMode,
    NoisyQuantConfig,
    PadScatter,
    default_noisy_quant_config,
    noisy_quant,
    pack_noise_factor,
    pre_quant,
    pre_quant_output_shapes,
    validate_noisy_quant_config,
)
from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.noisy_quant import PAD_RECORD_WORDS, resolve_noisy_quant_config
from pearl_gemm.protocol_constants import PACKED_NOISE_K, R
from tests.helpers.chain import commit_a, f_bases
from tests.helpers.digests import blackwell_digests, digest, fixture_input
from tests.helpers.preprocess import a_workspaces as _workspaces

_SM100_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available() or arch_of(torch.device("cuda")) is not Arch.SM100,
    reason="SM100-only",
)


def _rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.cpu().float(), ref.cpu().float()
    return ((got - ref).norm() / ref.norm().clamp_min(1e-30)).item()


# m % 32 == 0 (default noise_rows), k % 512 == 0 (commit chunks).
_SHAPES = [
    (32, 512),
    (64, 512),
    (96, 2560),
    (128, 1024),
    (128, 7680),
    (256, 2048),
    (256, 4096),
    (512, 1536),
    (512, 4096),
    (1024, 2048),
]


def _shape_id(shape):
    return "x".join(map(str, shape))


def _case_id(m, k, seed):
    return f"{m}x{k}-seed{seed}"


def _commit(a: torch.Tensor):
    """pre_quant -> commit on GPU; returns the blobs and the committed A."""
    m, k = a.shape
    codes_shape, scales_shape = pre_quant_output_shapes(m, k)
    codes = torch.zeros(codes_shape, dtype=torch.int8, device="cuda")
    scales = torch.zeros(scales_shape, dtype=torch.bfloat16, device="cuda")
    pre_quant(a, codes, scales)
    return codes, scales, commit_a(codes, scales)


def _assert_chain_matches_pinned(a: torch.Tensor, case: str, config_fields=None) -> None:
    """Run pre_quant -> commit -> noisy_quant on ``a`` and gate every A-side
    output against the pinned ``case``."""
    m, k = a.shape

    # Steps 1 + 2: block-scale quantization into the two blobs, commit both
    # blobs + fuse the stats, finalize the A keys (GPU).
    codes, scales, committed = _commit(a)
    f1, f2 = f_bases(k)

    # Step 3 on GPU.
    config = NoisyQuantConfig(**(config_fields or {}))
    alpha = torch.zeros(m, dtype=torch.bfloat16, device="cuda")
    beta = torch.zeros_like(alpha)
    e1_out = torch.zeros(m, R, dtype=torch.float8_e4m3fn, device="cuda")
    a_prime = torch.zeros(m, k, dtype=torch.float8_e4m3fn, device="cuda")
    a_peel = torch.zeros(m, 2 * R, dtype=torch.bfloat16, device="cuda")
    noisy_quant(
        codes,
        scales,
        committed.noise_key_a_dev,
        committed.commit_stats,
        pack_noise_factor(f1),
        f2,
        alpha,
        beta,
        e1_out,
        a_prime,
        a_peel,
        *_workspaces(m, k, config),
        config=config,
    )
    torch.cuda.synchronize()

    expected = blackwell_digests("noisy_quant")[case]
    assert digest(e1_out) == expected["e1"], "E_A codes"
    assert digest(alpha) == expected["alpha"], "alpha"
    assert digest(beta) == expected["beta"], "beta"
    assert digest(a_prime) == expected["a_prime"], "A' codes"
    assert digest(a_peel[:, :R]) == expected["peel_e"], "peel_e"
    # The A'F_B half is the scheme's tolerance surface: it approximates the
    # fp64-exact A'@F_B.T of the (pinned) A' codes (single fixed-order fp32
    # chains drift more at long k), within twice the reference's own error.
    af2_64 = a_prime.cpu().float().double() @ f2.cpu().float().double().t()
    gpu_rel = _rel(a_peel[:, R:], af2_64)
    assert gpu_rel < expected["peel_tol"], f"A'@F_B.T rel {gpu_rel}"


@pytest.mark.parametrize("m,k", _SHAPES, ids=[_shape_id(s) for s in _SHAPES])
@pytest.mark.parametrize("seed", [0, 1])
def test_noisy_quant_matches_pinned(m, k, seed):
    _assert_chain_matches_pinned(fixture_input(m, k, seed).cuda(), _case_id(m, k, seed))


# The pinned config families (consumer-E1 rows=64, both bk tiles) at a
# multi-row-block shape: the config never changes the bits. SM120's
# shared memory holds the bk=256 family only behind the half-tile ring.
@pytest.mark.parametrize(
    "config_fields",
    [
        {
            "noise_rows": 64,
            "noise_bk": 256,
            "noise_stages": 2,
            "noise_out_stages": 3,
            "noise_load_mode": NoiseLoadMode.MERGED,
        }
        if arch_of() is Arch.SM100
        else {
            "noise_rows": 64,
            "noise_bk": 256,
            "noise_stages": 2,
            "noise_out_stages": 2,
            "noise_load_mode": NoiseLoadMode.RING,
        },
        {
            "noise_rows": 64,
            "noise_bk": 128,
            "noise_stages": 2,
            "noise_out_stages": 3,
            # SM100's rows=64 (direct) orientation runs the merged load mode only.
            **({"noise_load_mode": NoiseLoadMode.MERGED} if arch_of() is Arch.SM100 else {}),
        },
    ],
)
def test_pinned_config_families_match_pinned(config_fields):
    a = fixture_input(512, 4096, 0).cuda()
    _assert_chain_matches_pinned(a, _case_id(512, 4096, 0), config_fields)


# 2^56 (not bf16-max): bf16-max overflows fp32 norm accum to NaN beta.
_EDGE_FILLS = {
    "zeros": 0.0,
    "ones": 1.0,
    "neg_ones": -1.0,
    "huge": 2.0**56,
    "neg_huge": -(2.0**56),
}


@pytest.mark.parametrize("fill", sorted(_EDGE_FILLS))
def test_edge_fill_activations_match_pinned(fill):
    a = torch.full((64, 512), _EDGE_FILLS[fill], dtype=torch.bfloat16, device="cuda")
    _assert_chain_matches_pinned(a, fill)


def test_strip_keeps_small_codes_small_below_s_4():
    """One value that dominates a row takes its scaled RMS ``s = alpha * l2`` below 4,
    where the strip's safe exponent is negative. It must floor at 0, as in the CPU B'
    chain: wrapped modulo 16, it turns the row's smallest codes into the largest."""
    m, k = 32, 14336  # s < 4 needs linf / l2 > 106, so k > 106^2
    a = fixture_input(m, k, 0).cuda()
    a[0, 0] = 1024.0
    zero_mix = slice(8, 12)
    a[0, zero_mix] = 0
    codes, scales, committed = _commit(a)
    f1, f2 = f_bases(k)
    f1.view(torch.uint8)[:, zero_mix] = 0
    alpha = torch.zeros(m, dtype=torch.bfloat16, device="cuda")
    beta = torch.zeros_like(alpha)
    e1 = torch.zeros(m, R, dtype=torch.float8_e4m3fn, device="cuda")
    a_prime = torch.zeros(m, k, dtype=torch.float8_e4m3fn, device="cuda")
    a_peel = torch.zeros(m, 2 * R, dtype=torch.bfloat16, device="cuda")
    noisy_quant(
        codes, scales, committed.noise_key_a_dev, committed.commit_stats,
        pack_noise_factor(f1), f2, alpha, beta, e1, a_prime, a_peel, *_workspaces(m, k),
    )  # fmt: skip
    torch.cuda.synchronize()

    opened = codes.float() * scales.float().repeat_interleave(8, dim=1)
    s = alpha.float() * opened.square().mean(dim=1).sqrt()
    assert s[0] < 4 < s[1:].min()
    # A zero mix passes the strip coin and receives field 0 with mantissa 1.
    magnitude = a_prime[0, zero_mix].view(torch.uint8) & 0x7F
    assert (magnitude == 0x01).all()
    mixed = alpha.float()[:, None] * opened + beta.float()[:, None] * (e1.float() @ f1.float())
    small = mixed.abs() < 1
    assert small[0].any()
    assert (a_prime.float()[small].abs() <= 1).all()  # false for NaN codes too


def test_consistency():
    """Repeat launches over the same committed blobs are bit-identical."""
    m, k = 128, 1024
    torch.manual_seed(11)
    a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 1.5
    codes, scales, committed = _commit(a)
    f1, f2 = f_bases(k)

    config = NoisyQuantConfig()

    def launch():
        alpha = torch.zeros(m, dtype=torch.bfloat16, device="cuda")
        beta = torch.zeros_like(alpha)
        e1_out = torch.zeros(m, R, dtype=torch.float8_e4m3fn, device="cuda")
        a_prime = torch.zeros(m, k, dtype=torch.float8_e4m3fn, device="cuda")
        a_peel = torch.zeros(m, 2 * R, dtype=torch.bfloat16, device="cuda")
        noisy_quant(
            codes,
            scales,
            committed.noise_key_a_dev,
            committed.commit_stats,
            pack_noise_factor(f1),
            f2,
            alpha,
            beta,
            e1_out,
            a_prime,
            a_peel,
            *_workspaces(m, k, config),
            config=config,
        )
        torch.cuda.synchronize()
        return alpha, beta, e1_out, a_prime, a_peel

    first = launch()
    second = launch()
    for left, right in zip(first, second, strict=True):
        assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))


@pytest.mark.parametrize(
    "config,match",
    [
        ({"noise_rows": 48}, "noise_rows"),
        ({"noise_rows": 32.0}, "noise_rows"),
        ({"noise_bk": 64}, "noise_bk"),
        ({"noise_bk": 128.0}, "noise_bk"),
        ({"noise_bk": 96}, "noise_bk"),
        ({"noise_stages": 1}, "noise_stages"),
        ({"noise_stages": 2.0}, "noise_stages"),
        ({"noise_out_stages": 1}, "noise_out_stages"),
        ({"noise_out_stages": 2.0}, "noise_out_stages"),
    ],
)
def test_rejects_invalid_config_fields(config, match):
    with pytest.raises(ValueError, match=match):
        validate_noisy_quant_config(256, 2048, NoisyQuantConfig(**config))


def test_rejects_resident_slice_exceeding_shared_memory():
    """RESIDENT keeps a row block's whole k-slice in smem, so a k no fitting
    ksplit divides (124 tiles of 128; ksplit 8 would fit) must fail
    validation instead of silently changing the layout."""
    with pytest.raises(ValueError, match="shared memory"):
        validate_noisy_quant_config(
            256,
            15872,
            NoisyQuantConfig(noise_load_mode="resident"),
        )


@_SM100_ONLY
@pytest.mark.parametrize("m,k,pad", [(256, 6144, 64), (128, 2048, 4096)])
def test_row_strided_a_prime_matches_contiguous(m, k, pad):
    """A' written through a row-strided view (packed dispatch rows) is the
    contiguous launch's A' byte for byte, every other output identical, and
    the bytes between rows untouched."""
    torch.manual_seed(m + k)
    a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    codes, scales, committed = _commit(a)
    f1, f2 = f_bases(k)

    def launch(a_prime):
        outs = (
            torch.zeros(m, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(m, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(m, R, dtype=torch.float8_e4m3fn, device="cuda"),
            a_prime,
            torch.zeros(m, 2 * R, dtype=torch.bfloat16, device="cuda"),
        )
        noisy_quant(
            codes, scales, committed.noise_key_a_dev, committed.commit_stats,
            pack_noise_factor(f1), f2, *outs, *_workspaces(m, k),
        )  # fmt: skip
        torch.cuda.synchronize()
        return outs

    want = launch(torch.zeros(m, k, dtype=torch.float8_e4m3fn, device="cuda"))
    rows = torch.full((m, k + pad), 0x5A, dtype=torch.uint8, device="cuda")
    got = launch(rows.view(torch.float8_e4m3fn)[:, :k])
    for left, right in zip(want, got, strict=True):
        assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))
    assert bool((rows[:, k:] == 0x5A).all())


def _zero_inputs(m, k):
    """Well-shaped zero inputs for checks the host refuses before any launch:
    codes, scales, key, commit stats, packed F1, F2."""
    return (
        torch.zeros(m, k, dtype=torch.int8, device="cuda"),
        torch.zeros(m, k // 8, dtype=torch.bfloat16, device="cuda"),
        torch.zeros(32, dtype=torch.uint8, device="cuda"),
        torch.zeros(2 * (m * k // 512), dtype=torch.float32, device="cuda"),
        torch.zeros(k, PACKED_NOISE_K, dtype=torch.int8, device="cuda"),
        torch.zeros(R, k, dtype=torch.float8_e4m3fn, device="cuda"),
    )


def test_row_strided_a_prime_rejects_unaligned_rows():
    m, k = 64, 2048
    rows = torch.zeros(m, k + 8, dtype=torch.uint8, device="cuda")
    outs = list(_launch_outputs(m, k))
    outs[3] = rows.view(torch.float8_e4m3fn)[:, :k]
    with pytest.raises(ValueError, match="row stride"):
        noisy_quant(*_zero_inputs(m, k), *outs, *_workspaces(m, k))


_NONCE_TAIL = 64  # the pad plane's nonce: the last row's last 64 elements


def _pad_plane(m, k, seed):
    """A zero-pad plane: zero rows, with random values in the last row's tail."""
    a = torch.zeros(m, k, dtype=torch.bfloat16, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a[-1, -_NONCE_TAIL:] = torch.randn(_NONCE_TAIL, generator=generator, device="cuda").to(a)
    return a


def _launch_outputs(m, k):
    """alpha, beta, E1, A', and an a_peel sentinel (pad_only never writes it)."""
    return (
        torch.zeros(m, dtype=torch.bfloat16, device="cuda"),
        torch.zeros(m, dtype=torch.bfloat16, device="cuda"),
        torch.zeros(m, R, dtype=torch.float8_e4m3fn, device="cuda"),
        torch.zeros(m, k, dtype=torch.float8_e4m3fn, device="cuda"),
        torch.full((m, 2 * R), 7.0, dtype=torch.bfloat16, device="cuda"),
    )


def _plane_scatter(codes, scales, stats, key):
    """A pad record holding ``key`` and the plane's own last-row tails (its
    scatter rewrites them unchanged): the launch's key, read from the record,
    and the ``PadScatter``."""
    record = torch.zeros(PAD_RECORD_WORDS, dtype=torch.uint32, device="cuda")
    record[8:16] = key.view(torch.uint32)
    record[40:56] = codes[-1, -_NONCE_TAIL:].view(torch.uint32)
    record[56:60] = scales[-1, -_NONCE_TAIL // 8 :].view(torch.uint32)
    record[60:62] = stats[-2:].view(torch.uint32)
    scatter = PadScatter(
        record,
        torch.zeros(24, dtype=torch.uint32, device="cuda"),
        torch.zeros(16, dtype=torch.uint32, device="cuda"),
    )
    return record.view(torch.uint8)[32:64], scatter


def _assert_same_bytes(left, right):
    for x, y in zip(left, right, strict=True):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


@_SM100_ONLY
@pytest.mark.parametrize(
    "m,k,config_fields",
    [
        (256, 6144, {}),
        (256, 6144, {"noise_rows": 16, "noise_bk": 256, "noise_ksplit": 4}),
        (256, 2048, {"noise_rows": 16, "noise_bk": 256, "noise_ksplit": 4}),
        (256, 2048, {"noise_rows": 32, "noise_ksplit": 8, "noise_load_mode": "merged"}),
        (128, 2048, {"noise_rows": 16, "noise_load_mode": "ring", "noise_ksplit": 1}),
        (128, 2048, {"noise_load_mode": "resident", "noise_ksplit": 2}),
    ],
)
def test_pad_only_matches_full_launch_on_pad_plane(m, k, config_fields):
    """On a zero-pad plane, pad_only's A', alpha, beta and E1 (its record
    scattering the plane's own tails) are the full launch's bit for bit, and
    it leaves a_peel untouched."""
    codes, scales, committed = _commit(_pad_plane(m, k, seed=m + k))
    f1, f2 = f_bases(k)
    config = NoisyQuantConfig(**config_fields)
    stats = committed.commit_stats
    key, scatter = _plane_scatter(codes, scales, stats, committed.noise_key_a_dev)

    def launch(key, **pad):
        outs = _launch_outputs(m, k)
        noisy_quant(
            codes, scales, key, stats,
            pack_noise_factor(f1), f2, *outs, *_workspaces(m, k, config), config=config, **pad,
        )  # fmt: skip
        torch.cuda.synchronize()
        return outs

    full = launch(committed.noise_key_a_dev)
    pad = launch(key, pad_only=True, scatter=scatter)
    _assert_same_bytes(full[:4], pad[:4])
    assert bool((pad[4] == 7.0).all())
    assert not bool((full[4] == 7.0).all())


@_SM100_ONLY
def test_pad_scatter_matches_scatter_then_pad_only():
    """The absorbed scatter lands the record's keys, HR || HO and last-row
    tails, and the launch reads the scattered tails: its outputs equal a
    pad_only launch over the plane the record describes (whose own record
    scatters it unchanged)."""
    m, k = 256, 6144
    stale = _pad_plane(m, k, seed=1)
    fresh = stale.clone()
    fresh[-1, -_NONCE_TAIL:] = _pad_plane(m, k, seed=2)[-1, -_NONCE_TAIL:]
    codes, scales, stale_commit = _commit(stale)
    want_codes, want_scales, fresh_commit = _commit(fresh)
    stats = stale_commit.commit_stats.clone()
    f1, f2 = f_bases(k)

    record = torch.randint(0, 2**31, (PAD_RECORD_WORDS,), dtype=torch.int64, device="cuda").to(
        torch.uint32
    )
    record[40:56] = want_codes[-1, -_NONCE_TAIL:].view(torch.uint32)
    record[56:60] = want_scales[-1, -_NONCE_TAIL // 8 :].view(torch.uint32)
    record[60:62] = fresh_commit.commit_stats[-2:].view(torch.uint32)
    key = record.view(torch.uint8)[32:64]
    scatter = PadScatter(
        record,
        torch.zeros(24, dtype=torch.uint32, device="cuda"),
        torch.zeros(16, dtype=torch.uint32, device="cuda"),
    )

    got = _launch_outputs(m, k)
    noisy_quant(
        codes, scales, key, stats, pack_noise_factor(f1), f2, *got, *_workspaces(m, k),
        pad_only=True, scatter=scatter,
    )  # fmt: skip
    want = _launch_outputs(m, k)
    want_stats = fresh_commit.commit_stats
    want_key, want_scatter = _plane_scatter(want_codes, want_scales, want_stats, key)
    noisy_quant(
        want_codes, want_scales, want_key, want_stats, pack_noise_factor(f1), f2,
        *want, *_workspaces(m, k), pad_only=True, scatter=want_scatter,
    )  # fmt: skip
    torch.cuda.synchronize()

    _assert_same_bytes(got, want)
    assert torch.equal(scatter.a_keys, record[:24])
    assert torch.equal(scatter.routing, record[24:40])
    assert torch.equal(codes, want_codes)
    assert torch.equal(scales.view(torch.uint16), want_scales.view(torch.uint16))
    assert torch.equal(stats.view(torch.uint32), fresh_commit.commit_stats.view(torch.uint32))


@_SM100_ONLY
def test_pad_only_rejects_the_direct_orientation():
    """pad_only supports only the transposed (rows < 64) consumer."""
    m, k = 128, 2048
    config = NoisyQuantConfig(noise_rows=64, noise_load_mode=NoiseLoadMode.MERGED)
    words = torch.zeros(PAD_RECORD_WORDS, dtype=torch.uint32, device="cuda")
    with pytest.raises(ValueError, match="noise_rows 16 or 32"):
        noisy_quant(
            *_zero_inputs(m, k), *_launch_outputs(m, k), *_workspaces(m, k, config),
            config=config, pad_only=True, scatter=PadScatter(words, words[:24], words[24:40]),
        )  # fmt: skip


@pytest.mark.parametrize("pad_only", [False, True])
def test_pad_only_and_scatter_go_together(pad_only):
    m, k = 64, 2048
    words = torch.zeros(PAD_RECORD_WORDS, dtype=torch.uint32, device="cuda")
    scatter = None if pad_only else PadScatter(words, words[:24], words[24:40])
    with pytest.raises(ValueError, match="pad_only takes a scatter"):
        noisy_quant(
            *_zero_inputs(m, k), *_launch_outputs(m, k), *_workspaces(m, k),
            pad_only=pad_only, scatter=scatter,
        )  # fmt: skip


@_SM100_ONLY
@pytest.mark.parametrize("alias", ["key", "record"])
def test_pad_scatter_rejects_destinations_aliasing_its_sources(alias):
    """Every CTA reads the key and the record while one CTA scatters it: a
    destination overlapping either is refused."""
    m, k = 256, 6144
    inputs = list(_zero_inputs(m, k))
    record = torch.zeros(PAD_RECORD_WORDS, dtype=torch.uint32, device="cuda")
    a_keys = torch.zeros(24, dtype=torch.uint32, device="cuda")
    if alias == "key":
        inputs[2] = a_keys.view(torch.uint8)[32:64]
    else:
        a_keys = record[:24]
    scatter = PadScatter(record, a_keys, torch.zeros(16, dtype=torch.uint32, device="cuda"))
    with pytest.raises(ValueError, match="must not overlap"):
        noisy_quant(
            *inputs, *_launch_outputs(m, k), *_workspaces(m, k), pad_only=True, scatter=scatter
        )


@pytest.mark.parametrize("mode", [NoiseLoadMode.RESIDENT, NoiseLoadMode.RING])
def test_sm100_direct_orientation_needs_the_merged_load_mode(mode):
    """SM100's rows=64 (direct) orientation runs the merged A pipe only."""
    config = replace(default_noisy_quant_config(Arch.SM100), noise_rows=64, noise_load_mode=mode)
    with pytest.raises(ValueError, match="noise_load_mode merged"):
        resolve_noisy_quant_config(256, 2048, config, arch=Arch.SM100)


def test_non_resident_request_without_fit_raises():
    config = replace(
        default_noisy_quant_config(Arch.SM120),
        noise_load_mode=NoiseLoadMode.RING,
        noise_rows=64,
        noise_bk=256,
        noise_stages=4,
        noise_out_stages=4,
    )
    with pytest.raises(ValueError, match="shared memory"):
        resolve_noisy_quant_config(4096, 4096, config, arch=Arch.SM120)


def test_ksplit_halves_until_it_divides_k():
    config = replace(default_noisy_quant_config(Arch.SM100), noise_ksplit=32)
    resolved = resolve_noisy_quant_config(256, 1024, config, arch=Arch.SM100)
    assert resolved.noise_ksplit == 8
