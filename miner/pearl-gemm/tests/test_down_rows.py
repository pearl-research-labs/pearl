"""down_rows: the mined down projection's real-row operands (SwiGLU, per-token
FP8 quant, folded row scale) against a Triton reference, bit for bit.

The reference is vLLM's ``silu_and_mul`` then dynamic per-token FP8 quant,
one routed row per step, in Triton.
"""

import pytest
import torch

from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.down_rows import DownRowsEarly, down_rows, down_rows_supports
from tests.helpers.down_rows import fold_weight, reference

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or arch_of(torch.device("cuda")) is not Arch.SM100,
    reason="down_rows is SM100-only",
)

_R, _I = 32, 2048


def _operands(rows):
    return (
        torch.full((rows, _I), 0x55, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn),
        torch.full((rows,), 5.0, dtype=torch.bfloat16, device="cuda"),
    )


_GROUP_ROWS = 256  # an early flag group: 256 launch rows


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
    index = torch.randperm(rows, device="cuda", generator=g)[:slots].to(torch.int32)
    return x, index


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


class _Launch:
    """down_rows as the serve launches it (early start, folded weights) over
    ``x``'s routed slots ``index[:routed]``, with the gate/up flags raised
    before each launch. The combine weights cover the first ``fold_slots``
    slots (default ``routed``)."""

    def __init__(self, x, routed, index, interleave=16, blocks=None, fold_slots=None, **fold):
        self.x, self.index, self.interleave, self.blocks = x, index, interleave, blocks
        self.end = torch.tensor([routed], dtype=torch.int32, device="cuda")
        rows = x.shape[0]
        self.groups = -(-rows // _GROUP_ROWS) if blocks is None else blocks.numel() - 1
        self.early = _early_flags(self.groups)
        self.fold = fold_weight(rows, index[: fold_slots or routed], **fold)
        self.out = _operands(rows)

    def raise_flags(self):
        _raise_early_flags(self.early, self.index, int(self.end), self.groups)

    def launch(self):
        down_rows(
            self.x, self.end, self.index, self.out,
            interleave=self.interleave, pdl=True, early=self.early,
            blocks=self.blocks, fold_weight=self.fold,
        )  # fmt: skip

    def __call__(self):
        self.raise_flags()
        self.launch()
        torch.cuda.synchronize()
        return self

    def check(self):
        """Codes and row scales are the reference's (scale times the routed
        choice's weight), ``alpha`` and unrouted rows untouched, flags reset."""
        rows, routed = self.x.shape[0], int(self.end)
        want = _operands(rows)
        scale = reference(self.x, self.end, self.index, want, self.interleave)
        assert _same((want[0],), (self.out[0],))
        assert _same((self.out[1],), (_operands(rows)[1],))
        hit = self.index[:routed].long()
        want_scale = torch.zeros_like(self.fold.row_scale)
        weights = self.fold.weights.reshape(-1)[: hit.numel()]
        want_scale[hit] = scale[hit] * weights
        got_scale = self.fold.row_scale
        same = (got_scale.view(torch.int32) == want_scale.view(torch.int32)) | (
            got_scale.isnan() & want_scale.isnan()
        )
        assert bool(same.all()), got_scale[~same][:8].tolist()
        for flag in (self.early.stored, self.early.tables, self.early.done):
            assert not flag.any()


@pytest.mark.parametrize("interleave", [16, 0])
@pytest.mark.parametrize(
    ("rows", "slots", "routed"),
    [(2048, 768, 126), (4096, 2048, 312), (4096, 2048, 700), (64, 64, 64), (512, 300, 1)],
)
def test_routed_rows_match_the_reference(rows, slots, routed, interleave):
    """Random rows over ~20 binades (zero and tiny rows included), a shuffled
    row table and a routed count below it: every output byte equal, rows
    outside the routed slots untouched."""
    x, index = _inputs(rows, slots, rows + slots + routed + interleave)
    launch = _Launch(x, routed, index, interleave)()
    launch.check()
    untouched = torch.ones(rows, dtype=torch.bool, device="cuda")
    untouched[index[:routed].long()] = False
    assert _same((launch.out[0][untouched],), (_operands(rows)[0][untouched],))


@pytest.mark.parametrize(("experts", "max_rows", "empty"), [(32, 12, 12), (32, 60, 4), (1, 5, 0)])
def test_rows_from_the_prefix_are_the_row_tables(experts, max_rows, empty):
    """Constant 256-row expert blocks: rows derived from the routed prefix give
    the reference's codes and row scales byte for byte (empty experts
    included)."""
    g = torch.Generator(device="cuda").manual_seed(experts * 1000 + max_rows)
    counts = torch.randint(0, max_rows + 1, (experts,), device="cuda", generator=g)
    counts[torch.randperm(experts, device="cuda", generator=g)[:empty]] = 0
    prefix = torch.zeros(experts + 1, dtype=torch.int32, device="cuda")
    prefix[1:] = counts.cumsum(0)
    rows = _GROUP_ROWS * experts
    x = torch.randn(rows, 2 * _I, device="cuda", generator=g).to(torch.bfloat16)
    index = torch.cat(
        [256 * e + torch.arange(int(c), device="cuda") for e, c in enumerate(counts.tolist())]
        + [torch.zeros(8, dtype=torch.int64, device="cuda")]
    ).to(torch.int32)
    _Launch(x, int(prefix[-1]), index, blocks=prefix)().check()


@pytest.mark.parametrize("weights_stride", [8, 16])
def test_blocks_from_a_shuffled_row_table(weights_stride):
    """``blocks`` rows from the routed prefix while the row table lists the
    same rows shuffled, and strided combine weights: the codes and row scales
    are the reference's."""
    experts = 8
    rows = _GROUP_ROWS * experts
    g = torch.Generator(device="cuda").manual_seed(31 + weights_stride)
    counts = [100, 30, 0, 90, 64, 128, 50, 50]
    prefix = torch.zeros(experts + 1, dtype=torch.int32, device="cuda")
    prefix[1:] = torch.tensor(counts, device="cuda").cumsum(0)
    routed = torch.cat(
        [_GROUP_ROWS * e + torch.arange(c, device="cuda") for e, c in enumerate(counts)]
    )
    index = routed[torch.randperm(routed.numel(), device="cuda", generator=g)].to(torch.int32)
    x, _ = _inputs(rows, rows, 31 + weights_stride)
    for blocks in (prefix, None):
        _Launch(x, index.numel(), index, blocks=blocks, weights_stride=weights_stride)().check()


def test_captured_launch_replays_a_new_routed_count():
    """A captured launch reads the routed count at replay: its outputs equal an
    the reference's at the new count, byte for byte."""
    rows, slots = 4096, 4096
    x, index = _inputs(rows, slots, 5)
    launch = _Launch(x, 64, index, fold_slots=slots)()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch.launch()
    launch.end.fill_(slots)
    launch.raise_flags()
    graph.replay()
    torch.cuda.synchronize()
    launch.check()


def test_supported_shapes():
    assert down_rows_supports(_I, _R)
    assert not down_rows_supports(1024, _R)
    assert not down_rows_supports(_I, 64)


def test_early_launch_waits_on_raised_flags_and_resets_them_under_replay():
    """With the gate/up flags raised the codes and row scales are the
    reference's, and the last CTA leaves ``stored``, ``tables`` and ``done``
    at zero, eagerly and on every graph replay."""
    groups, routed = 16, 1200
    rows = _GROUP_ROWS * groups
    x, index = _inputs(rows, rows, 13)
    launch = _Launch(x, routed, index)()
    launch.check()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch.launch()
    for seed in (14, 15):
        fresh, _ = _inputs(rows, rows, seed)
        x.copy_(fresh)
        launch.raise_flags()
        graph.replay()
        torch.cuda.synchronize()
        launch.check()


def _invalid_launch(case):
    """``(args, kwargs, match)`` of a launch the kernel would misaddress."""
    groups = 4
    rows = _GROUP_ROWS * groups
    x, index = _inputs(rows, rows, 29)
    end = torch.tensor([rows], dtype=torch.int32, device="cuda")
    out = a_prime, alpha = _operands(rows)
    fold = fold_weight(rows, index)
    kwargs = {"pdl": True, "early": _early_flags(groups), "fold_weight": fold}
    prefix = torch.zeros(groups + 2, dtype=torch.int32, device="cuda")
    few = _early_flags(groups - 1)
    overrides = {
        "pdl": ({"pdl": False}, "programmatic dependent"),
        "weights_dtype": (
            {"fold_weight": fold._replace(weights=fold.weights.bfloat16())},
            "weights",
        ),
        "weights_stride": (
            {"fold_weight": fold._replace(weights=fold.weights.t().contiguous().t())},
            "weights",
        ),
        "blocks": ({"blocks": prefix}, "blocks of 5 experts"),
        "early": ({"early": few}, "early flags cover 3 groups"),
        "early_blocks": ({"early": few, "blocks": prefix[: groups + 1]}, "early flags cover"),
    }
    if case.startswith("interleave"):
        overrides[case] = ({"interleave": int(case[10:])}, "interleave")
    if case in overrides:
        override, match = overrides[case]
        return (x, end, index, out), {**kwargs, **override}, match
    narrow = torch.zeros(8, 2 * 1024, dtype=torch.bfloat16, device="cuda")
    narrow_out = (torch.empty(8, 1024, dtype=torch.float8_e4m3fn, device="cuda"), narrow[:, 0])
    odd = torch.zeros(rows, 2 * _I + 1, dtype=torch.bfloat16, device="cuda")
    args, match = {
        "width": ((narrow, end, index[:8], narrow_out), "unsupported"),
        "a_prime": ((x, end, index, (a_prime.view(torch.uint8), alpha)), "a_prime"),
        "row_index": ((x, end, index.long(), out), "row_index"),
        "odd_width": ((odd, end, index, out), "x must be"),
        "early_no_slots": ((x, end, index[:0], out), "at least one slot"),
    }[case]
    return args, kwargs, match


@pytest.mark.parametrize(
    "case",
    [
        "pdl",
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
    (unit weights) equal the reference's bit for bit."""
    bits = torch.arange(-(2**15), 2**15) if sweep == "gate" else torch.arange(0x7F80)
    values = bits.to(torch.int16).view(torch.bfloat16).cuda()
    rows = values.numel()
    x = torch.empty(rows, 2 * _I, dtype=torch.bfloat16, device="cuda")
    if sweep == "gate":
        x[:, :_I], x[:, _I:] = values[:, None], 1.0
    else:
        x[:, :_I], x[:, _I:] = 64.0, (values / 64)[:, None]
    index = torch.arange(rows, dtype=torch.int32, device="cuda")
    ones = torch.ones(-(-rows // 8), 8, device="cuda")
    _Launch(x, rows, index, interleave=0, weights=ones)().check()
