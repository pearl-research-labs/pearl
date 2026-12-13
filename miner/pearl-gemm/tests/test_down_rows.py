"""down_rows: the mined down projection's real-row operands (SwiGLU, per-token
FP8 quant, B2' peel, alpha) against a Triton reference, bit for bit.

The reference is vLLM's ``silu_and_mul`` then dynamic per-token FP8 quant,
one routed row per step, in Triton (``num_warps=8``, whose peel summation
tree the CuTe kernel reproduces).
"""

import pytest
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.down_rows import DownRowsEarly, DownRowsFoldWeight, down_rows, down_rows_supports

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or arch_of(torch.device("cuda")) is not Arch.SM100,
    reason="down_rows is SM100-only",
)

_R, _I = 32, 2048
_FP8_MAX = 448.0
_MIN_SCALE = 1.0 / (_FP8_MAX * 512.0)
_PEEL_ROWS = 16


@triton.jit(do_not_specialize=["slots"])
def _reference_kernel(
    x,
    x_stride,
    row_index,
    end_ptr,
    f2,
    a_prime,
    a_peel,
    alpha,
    scale_out,
    slots,
    fp8_max,
    min_scale,
    INTER: tl.constexpr,
    R: tl.constexpr,
    RC: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    PEEL: tl.constexpr,
):
    end = tl.minimum(tl.load(end_ptr), slots)
    cols = tl.arange(0, INTER)
    rc = tl.arange(0, RC)
    if INTERLEAVE:
        gate_col = cols // INTERLEAVE * (2 * INTERLEAVE) + cols % INTERLEAVE
        up_col = gate_col + INTERLEAVE
    else:
        gate_col = cols
        up_col = cols + INTER
    for s in range(tl.program_id(0), end, tl.num_programs(0)):
        r64 = tl.load(row_index + s).to(tl.int64)
        gate = tl.load(x + r64 * x_stride + gate_col)
        up = tl.load(x + r64 * x_stride + up_col)
        g = gate.to(tl.float32)
        silu = (g / (1.0 + libdevice.exp(-g))).to(gate.dtype)
        h = (silu.to(tl.float32) * up.to(tl.float32)).to(gate.dtype).to(tl.float32)
        scale = tl.maximum(tl.math.div_rn(tl.max(tl.abs(h), axis=0), fp8_max), min_scale)
        q = tl.math.div_rn(h, scale)
        q = tl.minimum(tl.maximum(q, -fp8_max), fp8_max).to(a_prime.dtype.element_ty)
        tl.store(a_prime + r64 * INTER + cols, q)
        if PEEL:
            qf = q.to(tl.float32)
            for c in tl.static_range(0, R, RC):
                f = tl.load(f2 + (c + rc)[:, None] * INTER + cols[None, :]).to(tl.float32)
                acc = tl.sum(qf[None, :] * f, axis=1)
                peel = a_peel + r64 * (2 * R) + c + rc
                tl.store(peel, tl.zeros((RC,), dtype=a_peel.dtype.element_ty))
                tl.store(peel + R, acc.to(a_peel.dtype.element_ty))
        tl.store(alpha + r64, (1.0 / scale).to(alpha.dtype.element_ty))
        tl.store(scale_out + r64, scale)


def _reference(x, routed, index, f2, out, interleave, peel=True):
    """Fill ``out`` as down_rows does; return the per-row fp32 scales."""
    a_prime, a_peel, alpha = out
    slots = index.numel()
    scale = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)
    _reference_kernel[(min(slots, max(296, min(slots // 8, 2368))),)](
        x, x.stride(0), index, routed, f2, a_prime, a_peel, alpha, scale, slots,
        _FP8_MAX, _MIN_SCALE,
        INTER=_I, R=_R, RC=_PEEL_ROWS, INTERLEAVE=interleave, PEEL=peel, num_warps=8,
    )  # fmt: skip
    return scale


def _operands(rows):
    return (
        torch.full((rows, _I), 0x55, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn),
        torch.full((rows, 2 * _R), 3.0, dtype=torch.bfloat16, device="cuda"),
        torch.full((rows,), 5.0, dtype=torch.bfloat16, device="cuda"),
    )


def _same(a, b) -> bool:
    return all(
        torch.equal(p.view(torch.uint8), q.view(torch.uint8)) for p, q in zip(a, b, strict=True)
    )


def _inputs(rows, slots, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, 2 * _I, device="cuda", generator=g)
    x = (x * torch.exp(torch.randn(rows, 1, device="cuda", generator=g) * 3)).to(torch.bfloat16)
    x[0] = 0
    x[min(3, rows - 1)] = 1e-30
    f2 = (torch.randn(_R, _I, device="cuda", generator=g) * 8).to(torch.float8_e4m3fn)
    index = torch.randperm(rows, device="cuda", generator=g)[:slots].to(torch.int32)
    return x, f2, index


@pytest.mark.parametrize("interleave", [16, 0])
@pytest.mark.parametrize(
    ("rows", "slots", "routed"),
    [(2048, 768, 126), (4096, 2048, 312), (4096, 2048, 700), (64, 64, 64), (512, 300, 1)],
)
def test_routed_rows_match_the_reference(rows, slots, routed, interleave):
    """Random rows over ~20 binades (zero and tiny rows included), a shuffled
    row table and a routed count below it: every output byte equal, rows
    outside the routed slots untouched."""
    x, f2, index = _inputs(rows, slots, rows + slots + routed + interleave)
    end = torch.tensor([routed], dtype=torch.int32, device="cuda")
    want, got = _operands(rows), _operands(rows)
    _reference(x, end, index, f2, want, interleave)
    down_rows(x, end, index, f2, got, interleave=interleave, pdl=True)
    assert _same(want, got)
    untouched = torch.ones(rows, dtype=torch.bool, device="cuda")
    untouched[index[:routed].long()] = False
    assert _same([t[untouched] for t in got], [t[untouched] for t in _operands(rows)])


@pytest.mark.parametrize("interleave", [16, 0])
def test_unpeeled_rows_are_the_codes_and_alpha(interleave):
    """Without f2 the codes and alpha are the reference's and a_peel is not touched."""
    rows, slots, routed = 2048, 768, 126
    x, f2, index = _inputs(rows, slots, 17 + interleave)
    end = torch.tensor([routed], dtype=torch.int32, device="cuda")
    want, got = _operands(rows), _operands(rows)
    _reference(x, end, index, f2, want, interleave)
    down_rows(x, end, index, None, (got[0], None, got[2]), interleave=interleave, pdl=True)
    assert _same((want[0], want[2]), (got[0], got[2]))
    assert _same((got[1],), (_operands(rows)[1],))


@pytest.mark.parametrize(("experts", "max_rows", "empty"), [(32, 12, 12), (32, 60, 4), (1, 5, 0)])
def test_rows_from_the_prefix_are_the_row_tables(experts, max_rows, empty):
    """Constant 256-row expert blocks: rows derived from the routed prefix give
    the reference's codes and alpha byte for byte (empty experts included)."""
    g = torch.Generator(device="cuda").manual_seed(experts * 1000 + max_rows)
    counts = torch.randint(0, max_rows + 1, (experts,), device="cuda", generator=g)
    counts[torch.randperm(experts, device="cuda", generator=g)[:empty]] = 0
    prefix = torch.zeros(experts + 1, dtype=torch.int32, device="cuda")
    prefix[1:] = counts.cumsum(0)
    rows = 256 * experts
    x = torch.randn(rows, 2 * _I, device="cuda", generator=g).to(torch.bfloat16)
    index = torch.cat(
        [256 * e + torch.arange(int(c), device="cuda") for e, c in enumerate(counts.tolist())]
        + [torch.zeros(8, dtype=torch.int64, device="cuda")]
    ).to(torch.int32)
    end = prefix[-1:].clone()
    want, got = _operands(rows), _operands(rows)
    _reference(x, end, index, None, want, 16, peel=False)
    down_rows(x, end, index, None, (got[0], None, got[2]), interleave=16, pdl=True, blocks=prefix)
    assert _same((got[0], got[2]), (want[0], want[2]))


def test_captured_launch_replays_a_new_routed_count():
    """A captured launch reads the routed count at replay: its outputs equal an
    eager launch at the new count, byte for byte."""
    rows, slots = 4096, 4096
    x, f2, index = _inputs(rows, slots, 5)
    end = torch.tensor([64], dtype=torch.int32, device="cuda")
    got = _operands(rows)
    down_rows(x, end, index, f2, got, interleave=16, pdl=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        down_rows(x, end, index, f2, got, interleave=16, pdl=True)
    end.fill_(4096)
    graph.replay()
    want = _operands(rows)
    down_rows(x, end, index, f2, want, interleave=16, pdl=True)
    torch.cuda.synchronize()
    assert _same(want, got)


def test_supported_shapes():
    assert down_rows_supports(_I, _R)
    assert not down_rows_supports(1024, _R)
    assert not down_rows_supports(_I, 64)


_GROUP_ROWS = 256  # an early flag group: 256 launch rows


def _grouped_inputs(groups, routed, seed):
    """``(x, index, end)`` over ``groups`` 256-row groups with ``routed`` slots."""
    rows = _GROUP_ROWS * groups
    x, _, index = _inputs(rows, rows, seed)
    return x, index, torch.tensor([routed], dtype=torch.int32, device="cuda")


def _group_counts(index, routed, groups):
    rows = index[:routed].long() // _GROUP_ROWS
    return torch.bincount(rows, minlength=groups).to(torch.int32)


def _raise_early_flags(early, index, routed, groups):
    """The gate/up launch's side of the early protocol: every group's tiles
    stored and the routed tables published."""
    rows = _group_counts(index, routed, groups)
    early.store_rows.copy_(rows)
    early.stored.copy_(early.w13_n_tiles * ((rows + 127) // 128))
    early.tables.fill_(groups)


def _early_flags(groups, w13_n_tiles=3):
    def words(n):
        return torch.zeros(n, dtype=torch.int32, device="cuda")

    return DownRowsEarly(words(groups), words(1), words(groups), words(1), w13_n_tiles)


def test_early_launch_waits_on_raised_flags_and_resets_them_under_replay():
    """``early``: with the gate/up flags raised the codes and
    alpha are the reference's, and the last CTA leaves ``stored``, ``tables``
    and ``done`` at zero, eagerly and on every graph replay."""
    groups, routed = 16, 1200
    x, index, end = _grouped_inputs(groups, routed, 13)
    rows = x.shape[0]
    early = _early_flags(groups)
    want, got = _operands(rows), _operands(rows)
    _reference(x, end, index, None, want, 16, peel=False)

    def launch():
        down_rows(x, end, index, None, (got[0], None, got[2]), interleave=16, early=early)

    def assert_reset():
        for flag in (early.stored, early.tables, early.done):
            assert not flag.any()

    _raise_early_flags(early, index, routed, groups)
    launch()
    torch.cuda.synchronize()
    assert _same((want[0], want[2]), (got[0], got[2]))
    assert_reset()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for seed in (14, 15):
        fresh, _, _ = _grouped_inputs(groups, routed, seed)
        x.copy_(fresh)
        want = _operands(rows)
        _reference(x, end, index, None, want, 16, peel=False)
        _raise_early_flags(early, index, routed, groups)
        graph.replay()
        torch.cuda.synchronize()
        assert _same((want[0], want[2]), (got[0], got[2]))
        assert_reset()


@pytest.mark.parametrize(
    ("early", "blocked", "fold", "weights_stride"),
    [
        (True, True, False, 8),
        (True, False, True, 8),
        (True, True, True, 8),
        (False, False, True, 8),
        (False, False, True, 16),
    ],
)
def test_blocks_and_fold_weight(early, blocked, fold, weights_stride):
    """``blocks`` rows from the routed prefix and ``fold_weight`` row scales,
    with and without ``early``: the codes are the reference's, ``row_scale[r]``
    is the row's fp32 quant scale times the weight of the token's choice that
    routed to ``r`` (``alpha`` untouched), else ``alpha`` is the reference's;
    early flags are reset."""
    experts, tokens, top_k = 8, 64, 8
    rows = _GROUP_ROWS * experts
    seed = 31 + 2 * blocked + fold + 4 * early + weights_stride
    g = torch.Generator(device="cuda").manual_seed(seed)
    counts = [100, 30, 0, 90, 64, 128, 50, 50]  # tokens * top_k routed rows
    prefix = torch.zeros(experts + 1, dtype=torch.int32, device="cuda")
    prefix[1:] = torch.tensor(counts, device="cuda").cumsum(0)
    routed = torch.cat(
        [_GROUP_ROWS * e + torch.arange(c, device="cuda") for e, c in enumerate(counts)]
    )
    index = routed[torch.randperm(routed.numel(), device="cuda", generator=g)].to(torch.int32)
    x, _, _ = _inputs(rows, rows, seed)
    end = torch.tensor([index.numel()], dtype=torch.int32, device="cuda")
    want, got = _operands(rows), _operands(rows)
    scale = _reference(x, end, index, None, want, 16, peel=False)
    modes = {"blocks": prefix} if blocked else {}
    if early:
        modes["early"] = _early_flags(experts)
        _raise_early_flags(modes["early"], index, index.numel(), experts)
    if fold:
        # Token t's top-k choices are slots 8 t .. 8 t + 7 of the row table.
        w13_arows = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
        w13_arows[index.long()] = torch.arange(tokens, device="cuda").repeat_interleave(top_k).int()
        weights = torch.rand(tokens, weights_stride, device="cuda", generator=g)[:, :top_k]
        row_scale = torch.zeros(rows, dtype=torch.float32, device="cuda")
        positions = index.view(tokens, top_k)
        modes["fold_weight"] = DownRowsFoldWeight(w13_arows, positions, weights, row_scale)
    down_rows(x, end, index, None, (got[0], None, got[2]), interleave=16, pdl=True, **modes)
    torch.cuda.synchronize()
    assert _same((want[0],), (got[0],))
    if fold:
        assert _same((got[2],), (_operands(rows)[2],))
        want_scale = torch.zeros_like(row_scale)
        want_scale[index.long()] = scale[index.long()] * weights.reshape(-1)
        assert torch.equal(row_scale.view(torch.int32), want_scale.view(torch.int32))
    else:
        assert _same((got[2],), (want[2],))
    if early:
        for flag in (modes["early"].stored, modes["early"].tables, modes["early"].done):
            assert not flag.any()


def _invalid_launch(case):
    """``(args, kwargs, match)`` of a launch the kernel would misaddress."""
    groups = 4
    rows = _GROUP_ROWS * groups
    x, _, index = _inputs(rows, rows, 29)
    end = torch.tensor([rows], dtype=torch.int32, device="cuda")
    a_prime, _, alpha = _operands(rows)
    out = (a_prime, None, alpha)
    fold = (
        torch.zeros(rows, dtype=torch.int32, device="cuda"),
        torch.zeros(rows, 8, dtype=torch.int32, device="cuda"),
        torch.rand(rows, 8, device="cuda"),
        torch.zeros(rows, dtype=torch.float32, device="cuda"),
    )
    prefix = torch.zeros(groups + 2, dtype=torch.int32, device="cuda")
    narrow = torch.zeros(8, 2 * 1024, dtype=torch.bfloat16, device="cuda")
    narrow_out = (
        torch.empty(8, 1024, dtype=torch.float8_e4m3fn, device="cuda"),
        None,
        narrow[:, 0],
    )
    if case == "width":
        return (narrow, end, index[:8], None, narrow_out), {}, "unsupported"
    if case == "a_prime":
        return (x, end, index, None, (a_prime.view(torch.uint8), None, alpha)), {}, "a_prime"
    if case == "row_index":
        return (x, end, index.long(), None, out), {}, "row_index"
    if case in ("weights_dtype", "weights_stride"):
        weights = fold[2].bfloat16() if case == "weights_dtype" else fold[2].t().contiguous().t()
        kwargs = {"fold_weight": DownRowsFoldWeight(fold[0], fold[1], weights, fold[3])}
        return (x, end, index, None, out), kwargs, "weights"
    if case.startswith("interleave"):
        return (x, end, index, None, out), {"interleave": int(case[10:])}, "interleave"
    if case == "odd_width":
        odd = torch.zeros(rows, 2 * _I + 1, dtype=torch.bfloat16, device="cuda")
        return (odd, end, index, None, out), {}, "x must be"
    if case == "blocks":
        return (x, end, index, None, out), {"blocks": prefix}, "blocks of 5 experts"
    if case == "early_no_slots":
        args = (x, end, index[:0], None, out)
        return args, {"early": _early_flags(groups)}, "at least one slot"
    kwargs = {"early": _early_flags(groups - 1)}
    if case == "early_blocks":
        kwargs["blocks"] = prefix[: groups + 1]
    return (x, end, index, None, out), kwargs, "early flags cover 3 groups"


@pytest.mark.parametrize(
    "case",
    [
        "width",
        "a_prime",
        "row_index",
        "weights_dtype",
        "weights_stride",
        "interleave-16",
        "interleave4",
        "interleave12",
        "interleave24",
        "odd_width",
        "blocks",
        "early_no_slots",
        "early",
        "early_blocks",
    ],
)
def test_invalid_operands_raise(case):
    """Operands the kernel would misaddress are refused, not copied."""
    args, kwargs, match = _invalid_launch(case)
    with pytest.raises(ValueError, match=match):
        down_rows(*args, **kwargs)


@pytest.mark.parametrize("sweep", ["gate", "amax"])
def test_every_bf16_gate_and_amax_matches_the_reference(sweep):
    """One constant row per bf16 value, up = 1 (``gate``: every gate, NaN,
    infinities and subnormals included) or gate = 64, whose SiLU is 64, and
    up = a / 64 (``amax``: every finite amax a): codes and fp32 row scales
    equal the reference's bit for bit."""
    bits = torch.arange(-(2**15), 2**15) if sweep == "gate" else torch.arange(0x7F80)
    values = bits.to(torch.int16).view(torch.bfloat16).cuda()
    rows = values.numel()
    x = torch.empty(rows, 2 * _I, dtype=torch.bfloat16, device="cuda")
    if sweep == "gate":
        x[:, :_I], x[:, _I:] = values[:, None], 1.0
    else:
        x[:, :_I], x[:, _I:] = 64.0, (values / 64)[:, None]
    index = torch.arange(rows, dtype=torch.int32, device="cuda")
    end = torch.tensor([rows], dtype=torch.int32, device="cuda")
    want = _operands(rows)
    want_scale = _reference(x, end, index, None, want, 0, peel=False)
    got, row_scale = _operands(rows), torch.zeros(rows, dtype=torch.float32, device="cuda")
    ones = torch.ones(rows // 8, 8, device="cuda")
    fold = DownRowsFoldWeight(index // 8, index.view(-1, 8), ones, row_scale)
    down_rows(x, end, index, None, (got[0], None, got[2]), fold_weight=fold)
    assert _same((want[0],), (got[0],))
    same = (row_scale.view(torch.int32) == want_scale.view(torch.int32)) | (
        row_scale.isnan() & want_scale.isnan()
    )
    assert bool(same.all()), values[~same][:8].tolist()
