"""CUDA-free smoke and determinism tests for CPU B preparation via pearl_mining kernels, and
``exact_row_norms`` (``pearl_mining.cpu_b_row_norms``) against an exact Python reference: the
same BF16 bits for every row, and the same rows rejected."""

import math
from fractions import Fraction

import pytest
import torch
from miner_base.prequant import DEFAULT_BLOCK_SIZE, PrequantMatrix, RowNorms, round_l2_to_grid
from miner_base.protocol import Device
from vllm_miner.b_side import cpu_compute

_KEY = bytes(range(32))


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _layer(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    codes = torch.randint(-127, 128, (n, k), generator=gen, dtype=torch.int8)
    scales = (torch.rand(n, k // 8, generator=gen) * 2.0**-7).to(torch.bfloat16)
    # Small-rms rows take the other strip gain; a zero row exercises the norm floor.
    scales[: n // 4] *= 2.0**-12
    codes[n // 4] = 0
    return codes, scales


@pytest.mark.parametrize(
    "label", [cpu_compute.LABEL_F1, cpu_compute.LABEL_F2, cpu_compute.LABEL_E2]
)
def test_native_lines_shape_and_determinism(label):
    count = 300
    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        single = cpu_compute._lines(_KEY, label, count)
        torch.set_num_threads(4)
        multi = cpu_compute._lines(_KEY, label, count)
    finally:
        torch.set_num_threads(prev_threads)

    assert single.shape == (count, cpu_compute.RANK)
    assert single.dtype == torch.float8_e4m3fn
    assert torch.equal(_bits(single), _bits(multi))
    assert not ((_bits(single) & 0x7F) == 0x7F).any()


@pytest.mark.parametrize("device", [Device.BLACKWELL, Device.HOPPER])
@pytest.mark.parametrize(("n", "k"), [(37, 512), (64, 768)])
def test_native_rows_shape_peel_and_determinism(device, n, k):
    arithmetic = cpu_compute.ARITHMETIC[device]
    codes, scales = _layer(n, k, seed=n * k)
    f1 = cpu_compute._lines(_KEY, cpu_compute.LABEL_F1, k).t().contiguous()
    f2 = cpu_compute._lines(_KEY, cpu_compute.LABEL_F2, k).t().contiguous()
    e2 = cpu_compute._lines(_KEY, cpu_compute.LABEL_E2, n)
    row_scales = cpu_compute._layer_row_scales(codes, scales, arithmetic.delta, None)
    assert row_scales is not None

    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        b_prime, peel = cpu_compute._native_rows(codes, scales, row_scales, e2, f1, f2, arithmetic)
        torch.set_num_threads(4)
        b_prime_mt, peel_mt = cpu_compute._native_rows(
            codes, scales, row_scales, e2, f1, f2, arithmetic
        )
    finally:
        torch.set_num_threads(prev_threads)

    assert b_prime.shape == (n, k)
    assert b_prime.dtype == torch.float8_e4m3fn
    assert peel.shape == (n, 2 * cpu_compute.RANK)
    assert peel.dtype == torch.bfloat16
    assert torch.equal(_bits(b_prime), _bits(b_prime_mt))
    assert torch.equal(_bits(peel), _bits(peel_mt))
    expected_right = -(row_scales.beta_b.unsqueeze(1) * e2.to(torch.bfloat16))
    assert torch.equal(peel[:, cpu_compute.RANK :], expected_right)


@pytest.mark.parametrize("device", [Device.BLACKWELL, Device.HOPPER])
@pytest.mark.parametrize(("n", "k"), [(37, 512), (256, 2048)])
def test_retained_subtree_digest_equals_the_whole_plane_digest(monkeypatch, device, n, k):
    """CPU B's retained subtree digest matches the whole-plane ``commit_planes``
    digest and opens rows identically."""
    from miner_base import commitment
    from miner_base.commitment import commit_planes
    from miner_base.protocol import noise_seed_b
    from pearl_gateway.blockchain_utils.zk_certificate import CertificateVersion
    from pearl_gateway.comm.dataclasses import MiningJob
    from vllm_miner.mining.lottery import commitment_keys_for, mining_configuration

    monkeypatch.setattr(commitment, "SUBTREE_BYTES", 4096)  # several subtrees per plane
    codes, scales = _layer(n, k, seed=n + k)
    job = MiningJob(
        incomplete_header_bytes=bytes(range(76)),
        target=1,
        cert_version=CertificateVersion.PLAIN_FP8,
        ancestor_headers=[bytes(108)],
    )
    prepared, _ = cpu_compute.prepare_b_cpu(codes, scales, job, device=device, retain=True)
    plain, _ = cpu_compute.prepare_b_cpu(codes, scales, job, device=device)
    assert plain.retained is None and plain.seed_b == prepared.seed_b
    _, key_b = commitment_keys_for(job)
    config = mining_configuration(k, n, device=device)
    whole = commit_planes([codes, scales], key_b, config.chunk_size)
    assert prepared.retained.digest == whole.digest
    assert prepared.seed_b == noise_seed_b(whole.digest, key_b, config.p_b(n))
    assert prepared.b_proof.retained is prepared.retained
    rows = [0, n // 2, n - 1]
    got = prepared.retained.open(rows, lambda span: (codes[span], scales[span]))
    for g, w in zip(got, whole.open(rows), strict=True):
        assert bytes(g.proof.root) == bytes(w.proof.root)
        assert [bytes(s) for s in g.proof.siblings] == [bytes(s) for s in w.proof.siblings]
        assert [bytes(d) for d in g.proof.leaf_data] == [bytes(d) for d in w.proof.leaf_data]


# --------------------------------------------------------------------------- #
# exact_row_norms against an exact reference
# --------------------------------------------------------------------------- #

_BF16 = torch.bfloat16
_L2_FRAME_BITS = 27
_BF16_FRACTION_BITS = 7
_BF16_UNIT_EXP = 127 + _BF16_FRACTION_BITS
_BF16_INF_BITS = 0x7F80


def reference_row_norms(planes: PrequantMatrix) -> RowNorms:
    """Exact ``Fraction`` row norms; like the verifier's exact norms, it rejects a row whose
    linf is not finite (a non-finite scale, or a linf past BF16)."""
    n, k = planes.int_values.shape
    ceil_log2_k = (k - 1).bit_length()
    if ceil_log2_k > _L2_FRAME_BITS:
        raise ValueError(f"k={k} exceeds the verifier's L2 frame width")
    frame_bits = _L2_FRAME_BITS - ceil_log2_k
    ints = planes.int_values.to(torch.int64).reshape(n, -1, DEFAULT_BLOCK_SIZE)
    codes = planes.scales.view(torch.int16).to(torch.int64) & 0x7FFF
    exponent = codes >> _BF16_FRACTION_BITS
    significand = (codes & ((1 << _BF16_FRACTION_BITS) - 1)) | torch.where(
        exponent > 0, 1 << _BF16_FRACTION_BITS, 0
    )
    doubled_exp = 2 * exponent.clamp(min=1)
    block_terms = significand * significand * (ints * ints).sum(dim=-1)
    e_max = torch.where(block_terms != 0, doubled_exp, 0).amax(dim=1, keepdim=True)
    shift = (e_max - doubled_exp).clamp(min=0, max=63)
    frame_sums = ((block_terms << frame_bits) >> shift).sum(dim=1)
    l2_bits = [
        _rne_sqrt_bf16(Fraction(s) * Fraction(2) ** (e - 2 * _BF16_UNIT_EXP - frame_bits) / k)
        if s
        else 0
        for s, e in zip(frame_sums.tolist(), e_max.squeeze(1).tolist(), strict=True)
    ]
    l2 = round_l2_to_grid(torch.tensor(l2_bits, dtype=torch.int16).view(_BF16)).unsqueeze(1)
    if (l2.view(torch.int16) >= _BF16_INF_BITS).any():
        raise ValueError("a row's l2 rounds into the BF16 infinity code")
    linf = (
        (ints.abs().amax(dim=-1).float() * planes.scales.float().abs())
        .amax(dim=-1, keepdim=True)
        .to(_BF16)
    )
    # The verifier's exact norms reject a non-finite scale, and a linf past BF16.
    if not linf.isfinite().all():
        raise ValueError("a row's linf is not finite")
    return RowNorms(l2=l2, linf=linf)


def _bf16_value(bits: int) -> Fraction:
    exponent = bits >> _BF16_FRACTION_BITS
    significand = bits & ((1 << _BF16_FRACTION_BITS) - 1)
    if exponent:
        significand |= 1 << _BF16_FRACTION_BITS
    return significand * Fraction(2) ** (max(exponent, 1) - _BF16_UNIT_EXP)


def _rne_sqrt_bf16(square: Fraction) -> int:
    def past_midpoint(low: int) -> bool:
        midpoint = (_bf16_value(low) + _bf16_value(low + 1)) / 2
        boundary = midpoint * midpoint
        return square > boundary or (square == boundary and low % 2 == 1)

    seed = torch.tensor(math.sqrt(float(square)), dtype=torch.float32).to(_BF16)
    bits = int(seed.view(torch.int16))
    while past_midpoint(bits):
        bits += 1
    while bits and not past_midpoint(bits - 1):
        bits -= 1
    return bits


def outcomes(norms, codes: torch.Tensor, scales: torch.Tensor) -> list[tuple[int, int] | None]:
    """Per row ``(l2, linf)`` BF16 bits, or ``None`` for a row ``norms`` rejects (a rejected
    row fails its whole call, so failing spans are split until each row stands alone)."""
    try:
        got = norms(PrequantMatrix(codes, scales))
    except (ValueError, RuntimeError):  # the reference's int16 tensor overflows past 0x7FFF
        if len(codes) == 1:
            return [None]
        half = len(codes) // 2
        return outcomes(norms, codes[:half], scales[:half]) + outcomes(
            norms, codes[half:], scales[half:]
        )
    assert got.l2.shape == got.linf.shape == (len(codes), 1)
    assert got.l2.dtype == got.linf.dtype == _BF16
    l2, linf = (t.view(torch.int16).squeeze(1).tolist() for t in (got.l2, got.linf))
    return list(zip(l2, linf, strict=True))


def assert_matches_reference(codes: torch.Tensor, scales: torch.Tensor, chunk_rows: int = 4096):
    """Rows the native kernel accepts go to the reference in chunks; each row it rejects
    goes alone (splitting the reference's spans as ``outcomes`` does costs a sweep per level)."""
    for start in range(0, len(codes), chunk_rows):
        rows = slice(start, start + chunk_rows)
        native = outcomes(cpu_compute.exact_row_norms, codes[rows], scales[rows])
        accepted = torch.tensor([got is not None for got in native])
        reference = iter(
            outcomes(reference_row_norms, codes[rows][accepted], scales[rows][accepted])
        )
        for row, got in enumerate(native):
            if got is None:
                want = outcomes(
                    reference_row_norms, codes[rows][row : row + 1], scales[rows][row : row + 1]
                )[0]
            else:
                want = next(reference)
            assert got == want, f"row {start + row}: native {got} != reference {want}"


def planes(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random planes over every int8 code and a mix of scale regimes."""
    gen = torch.Generator().manual_seed(seed)
    codes = torch.randint(-128, 128, (n, k), generator=gen, dtype=torch.int8)
    blocks = k // DEFAULT_BLOCK_SIZE
    scales = torch.rand(n, blocks, generator=gen) * 2.0**-7
    scales *= 2.0 ** torch.randint(-120, 100, (n, 1), generator=gen)  # per-row magnitude
    scales[torch.rand(n, blocks, generator=gen) < 0.3] *= -1
    scales = scales.to(_BF16)
    bits = scales.view(torch.int16)
    regime = torch.randint(0, 8, (n,), generator=gen)
    bits[regime == 0] &= 0x807F  # subnormal (or zero) scales
    bits[regime == 1] = (bits[regime == 1] & 0x807F) | 0x3F00  # one magnitude, exact frame
    scales[regime == 2] = 0  # every block dead
    codes[regime == 3] = 0
    codes[regime == 4] = torch.where(codes[regime == 4] < 0, -128, 127).to(torch.int8)
    sparse = regime == 5  # a few live blocks
    scales[sparse] *= (torch.rand(int(sparse.sum()), blocks, generator=gen) < 0.05).to(_BF16)
    return codes, scales


@pytest.mark.parametrize(
    ("n", "k"), [(1, 8), (300, 8), (200, 24), (128, 512), (64, 6144), (16, 16384)]
)
def test_random_planes_match_the_reference(n, k):
    codes, scales = planes(n, k, seed=n * k)
    assert_matches_reference(codes, scales)


@pytest.mark.parametrize(
    ("k", "ints"),
    [
        (24, "random"),
        (24, "-128"),
        pytest.param(8, "random", marks=pytest.mark.slow),
        pytest.param(8, "-128", marks=pytest.mark.slow),
        pytest.param(8, "1", marks=pytest.mark.slow),
    ],
)
def test_every_scale_code_matches_the_reference(k, ints):
    """Every BF16 scale code (negative, subnormal, infinite and NaN included) once, in rows of
    ``k // 8`` blocks, against random, max-magnitude and unit ints."""
    blocks = k // DEFAULT_BLOCK_SIZE
    gen = torch.Generator().manual_seed(k)
    every = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
    every = every[torch.randperm(1 << 16, generator=gen)]
    scale_bits = torch.cat([every, every[: -len(every) % blocks]]).reshape(-1, blocks)
    n = len(scale_bits)
    codes = {
        "random": lambda: torch.randint(-128, 128, (n, k), generator=gen, dtype=torch.int8),
        "-128": lambda: torch.full((n, k), -128, dtype=torch.int8),
        "1": lambda: torch.ones(n, k, dtype=torch.int8),
    }[ints]()
    assert_matches_reference(codes, scale_bits.view(_BF16))


def test_roots_at_the_top_of_the_code_space_match_the_reference():
    """With ints of 1 the root is the scale itself, so these rows straddle the infinity code
    (rejected) and wrap the 4-ulp grid past 0x7FFF, as the reference does."""
    top = torch.arange(0x7E00, 0x8000, dtype=torch.int32).to(torch.int16)
    scales = top.unsqueeze(1).view(_BF16)
    codes = torch.ones(len(top), DEFAULT_BLOCK_SIZE, dtype=torch.int8)
    assert_matches_reference(codes, scales)
    got = outcomes(cpu_compute.exact_row_norms, codes, scales)
    assert got[0x7F7D - 0x7E00] is not None and got[0x7F7E - 0x7E00] is None


def test_midpoints_round_to_the_even_code():
    # Scale 2^-133: [m, m, 0 ...] has root m / 2 ulps; 0.5 rounds to 0 and 1.5 to 2.
    scales = torch.tensor([[1], [1]], dtype=torch.int16).view(_BF16)
    codes = torch.zeros(2, DEFAULT_BLOCK_SIZE, dtype=torch.int8)
    codes[0, :2], codes[1, :2] = 1, 3
    got = outcomes(cpu_compute.exact_row_norms, codes, scales)
    assert got == outcomes(reference_row_norms, codes, scales)
    assert [l2 for l2, _ in got] == [0, 4]  # code 2 on the 4-ulp grid


def test_k_past_the_frame_width_is_rejected():
    codes = torch.zeros(0, 1 << 28, dtype=torch.int8)
    scales = torch.zeros(0, 1 << 25, dtype=_BF16)
    for norms in (cpu_compute.exact_row_norms, reference_row_norms):
        with pytest.raises(ValueError, match="frame width"):
            norms(PrequantMatrix(codes, scales))
