"""``grouped_mixed_gemm``'s constant-block launch (``store_rows``): every group
one whole cluster tile of rows, only its first ``store_rows[g]`` rows stored and
only groups with stored rows mined -- over ``[A_real ; A_pad]`` read by index
with a real and a pad segment per expert, its in-launch peel (:class:`PeelRows`,
:class:`PeelRoutedRows`) and its token combine (:class:`Combine`)."""

import pytest
import torch

from pearl_gemm import HitSignal, HitSignalConfig
from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.grouped_mixed_gemm import Combine, PeelRoutedRows, PeelRows, SwiGLU, _host
from pearl_gemm.protocol_constants import R
from tests.helpers.grouped_mixed import launch, pinned, ragged_ops
from tests.helpers.grouped_variants import (
    EXPERT_BASE,
    pad_key,
    padded_launch,
    padded_problem,
)

pytestmark = pytest.mark.skipif(arch_of() is not Arch.SM100, reason="SM100-only launch variants")

_LTILE = {"ltile_rows": 4, "ltile_cols": 64}


def test_store_rows_is_validated():
    """``store_rows`` is ``(G,)`` int32 and needs a TMA-stored tile without the
    fused SwiGLU."""
    counts, stored, n, k = [256, 256, 256], [16, 200, 128], 512, 1024
    ops = ragged_ops(counts, n, k)

    def stored_launch(config, store_rows, swiglu=False):
        rows, width = ops["a"].shape[0], n // 2 if swiglu else n
        out = torch.full((rows, width), -7.0, dtype=torch.bfloat16, device="cuda")
        return launch(ops, SwiGLU(out) if swiglu else out, config, store_rows=store_rows)

    good = torch.tensor(stored, dtype=torch.int32, device="cuda")
    for bad in (
        torch.tensor(stored, dtype=torch.int64, device="cuda"),
        torch.tensor(stored[:-1], dtype=torch.int32, device="cuda"),
    ):
        with pytest.raises(ValueError, match="store_rows"):
            stored_launch(pinned(2, 256, **_LTILE), bad)
    # Row-stored (128-column) and SwiGLU tiles take no store_rows.
    with pytest.raises(ValueError, match="TMA-stored"):
        stored_launch(pinned(1, 128, **_LTILE), good)
    with pytest.raises(ValueError, match="without the fused SwiGLU"):
        stored_launch(pinned(2, 256, **_LTILE), good, swiglu=True)


def test_segmented_launch_reads_by_index_and_stores_the_real_rows():
    """2-CTA tile, a real and a pad segment per expert, ``a.rows`` into
    ``[A_real ; A_pad]``, ``store_rows`` the real rows: the stored real rows
    equal the launch over the materialized copy and no pad row is stored."""
    p = padded_problem([0, 3, 130, 256, 61], 256, 512)
    config = pinned(2, 256)
    want_out = padded_launch(p, config, indexed=False)
    got_out = padded_launch(p, config, indexed=True)
    assert torch.equal(got_out.view(torch.int16), want_out.view(torch.int16))
    indptr, stored = p["m_indptr"].tolist(), p["store_rows"].tolist()
    for e, r in enumerate(stored):
        rows = got_out[indptr[e] : indptr[e + 1]]
        assert bool((rows[r:] == -1.0).all()), f"expert {e}: a pad row was stored"


def test_segmented_launch_reads_row_strided_a():
    """``[A_real ; A_pad]`` in rows 6224 bytes apart: the stored rows of the
    contiguous source's launch, bit for bit."""
    p = padded_problem([0, 3, 130, 256, 61], 256, 6144)
    config = pinned(2, 256)
    want_out = padded_launch(p, config, indexed=True)
    rows = torch.zeros(p["a_src"].shape[0], 6224, dtype=torch.uint8, device="cuda")
    rows[:, : p["k"]] = p["a_src"].view(torch.uint8)
    p["a_src"] = rows.view(torch.float8_e4m3fn)[:, : p["k"]]
    got_out = padded_launch(p, config, indexed=True)
    assert torch.equal(got_out.view(torch.int16), want_out.view(torch.int16))


def _f2(k: int, g: torch.Generator) -> torch.Tensor:
    return (torch.randn(R, k, generator=g, device="cuda") * 2).to(torch.float8_e4m3fn)


def test_segmented_launch_computes_the_real_rows_peel():
    """:class:`PeelRows`: the launch writes the first ``m`` source rows'
    ``a_peel = [0 | bf16(A' F2^T)]`` itself (two F2 jobs at m = 300) and reads
    their ``alpha_a`` as ``bf16(1 / x_scale)``: the stored rows equal the launch
    over precomputed operands to bf16 rounding, and the flags are left zero."""
    p = padded_problem([0, 3, 130, 256, 61], 256, 6144)
    config = pinned(2, 256)
    m, k = 300, p["k"]
    g = torch.Generator(device="cuda").manual_seed(3)
    f2 = _f2(k, g)
    packed = torch.rand(m, 7, generator=g, device="cuda") + 0.5
    x_scale = packed[:, 3]
    proj = (p["a_src"][:m].float() @ f2.float().T).to(torch.bfloat16)
    p["peel_src"][:m, :R] = 0
    p["peel_src"][:m, R:] = proj
    p["alpha_src"][:m] = (1.0 / x_scale).to(torch.bfloat16)
    want_out = padded_launch(p, config, indexed=True)
    p["peel_src"][:m] = float("nan")
    p["alpha_src"][:m] = float("nan")
    flags = torch.zeros(2, dtype=torch.int32, device="cuda")
    for _ in range(2):  # the second launch reuses the flags the first left
        got_out = padded_launch(p, config, indexed=True, peel=PeelRows(f2, x_scale), flags=flags)
        assert not flags.any()
        assert not p["peel_src"][:m, :R].any()
        torch.testing.assert_close(
            p["peel_src"][:m, R:].float(), proj.float(), rtol=1e-2, atol=1e-2
        )
        indptr, stored = p["m_indptr"].tolist(), p["store_rows"].tolist()
        for e, r in enumerate(stored):
            rows = slice(indptr[e], indptr[e] + r)
            torch.testing.assert_close(
                got_out[rows].float(), want_out[rows].float(), rtol=2e-2, atol=2e-2
            )


def _signal(p) -> HitSignal:
    return HitSignal(HitSignalConfig(max_m=p["max_m"], max_k=p["k"]))


def test_pad_segment_hit_names_its_expert_segment_and_key():
    """At the all-ones threshold every credited tile wins and one publishes: a
    pad segment's (its group's credited one), with the table's expert id, the
    pad segment's key and its segment-local rows and tile coordinates."""
    p = padded_problem([0, 3, 130, 61], 256, 512)
    signal = _signal(p)
    padded_launch(p, pinned(2, 256), indexed=True, signal=signal)
    hit = signal.read_hit()
    assert hit is not None and hit.valid
    e = hit.group_id - EXPERT_BASE
    assert 0 <= e < len(p["store_rows"])
    indptr = p["m_indptr"].tolist()
    pad = indptr[e + 1] - indptr[e] - -(-int(p["store_rows"][e]) // 4) * 4
    assert hit.commitment_hash_A == pad_key(e)
    assert hit.m == pad
    assert 0 <= hit.tile_row < pad // 4 and 0 <= hit.tile_column < p["n"] // 128
    signal.reset_hit()


def test_only_the_groups_with_stored_rows_are_mined():
    """A group without stored rows runs no tile, so at the all-ones threshold
    every hit is the one stored group's, and the groups without stored rows
    keep ``out``."""
    p = padded_problem([0, 0, 37, 0], 256, 512)
    config = pinned(2, 256)
    got = padded_launch(p, config, indexed=True)
    assert bool((got[:512] == -1.0).all()) and bool((got[768:] == -1.0).all())
    for _ in range(3):
        signal = _signal(p)
        padded_launch(p, config, indexed=True, signal=signal)
        hit = signal.read_hit()
        assert hit is not None and hit.valid and hit.group_id == EXPERT_BASE + 2
        signal.reset_hit()


def test_peel_routed_rows_peels_the_routed_rows_in_any_order():
    """:class:`PeelRoutedRows`: the in-launch peel over routed rows (source rows
    ``order[s]``, counted by the routed prefix ``indptr``) writes the same
    ``a_peel`` rows and stores the same outputs as :class:`PeelRows` of those
    rows, bit for bit, and leaves the flags zero. Power-of-two row scales make
    ``bf16(1 / x_scale)``, which :class:`PeelRows` reads, equal the ``alpha_a``
    the routed launch is given."""
    p = padded_problem([0, 3, 130, 61], 256, 6144)
    config = pinned(2, 256)
    m, k = 300, p["k"]
    g = torch.Generator(device="cuda").manual_seed(5)
    f2 = _f2(k, g)
    x_scale = 2.0 ** torch.randint(-2, 3, (m,), generator=g, device="cuda").float()
    p["alpha_src"][:m] = (1.0 / x_scale).to(torch.bfloat16)
    flags = torch.zeros(2, dtype=torch.int32, device="cuda")
    p["peel_src"][:m] = float("nan")
    want_out = padded_launch(p, config, indexed=True, peel=PeelRows(f2, x_scale), flags=flags)
    want_peel = p["peel_src"][:m].clone()
    routed_prefix = torch.tensor([0, 75, 150, 225, m], dtype=torch.int32, device="cuda")
    order = torch.randperm(m, generator=g, device="cuda").to(torch.int32)
    # Launch after launch: the last CTA zeroes the flags only once every CTA's
    # schedule warp is past its poll of them.
    for _ in range(8):
        p["peel_src"][:m] = float("nan")
        got_out = padded_launch(
            p, config, indexed=True, peel=PeelRoutedRows(f2, order, routed_prefix), flags=flags
        )
        assert not flags.any()
        assert torch.equal(p["peel_src"][:m].view(torch.int16), want_peel.view(torch.int16))
        assert torch.equal(got_out.view(torch.int16), want_out.view(torch.int16))


@pytest.mark.parametrize("routed", [False, True], ids=["x_scale", "peel_routed_rows"])
def test_in_launch_peel_rows_past_the_grid_are_refused(monkeypatch, routed):
    """Each cluster runs at most one 64-row F2 job and every tile waits for all
    of them: rows needing more jobs than the grid has clusters (300 rows, five
    jobs, on a two-cluster grid) are refused instead of hanging the launch."""
    p = padded_problem([0, 3, 130, 61], 256, 512)
    m, k = 300, p["k"]
    f2 = torch.zeros(R, k, dtype=torch.float8_e4m3fn, device="cuda")
    flags = torch.zeros(2, dtype=torch.int32, device="cuda")
    if routed:
        peel = PeelRoutedRows(
            f2,
            torch.arange(m, dtype=torch.int32, device="cuda"),
            torch.tensor([0, 0, 0, 0, m], dtype=torch.int32, device="cuda"),
        )
    else:
        peel = PeelRows(f2, torch.ones(m, device="cuda"))
    monkeypatch.setattr(_host, "get_max_active_clusters", lambda cluster_size: 2)
    with pytest.raises(ValueError, match="need 5 F2 jobs, past the grid's 2 clusters"):
        padded_launch(p, pinned(2, 256), indexed=True, peel=peel, flags=flags)


@pytest.mark.parametrize("stray", [False, True], ids=["tokens", "stray-entries"])
def test_combine_adds_each_row_into_its_token(stray):
    """:class:`Combine`: every stored row's output is added into its token's
    row of ``out``. Each token takes two rows and bf16 addition commutes, so the
    sums equal the per-row launch's rows added on the host, bit for bit.
    Power-of-two row scales make the per-row launch's reciprocal of ``alpha_a``
    the exact fp32 factor the combining launch is given. ``stray``: an entry
    outside ``out``'s rows (-1, or past the last token) adds nothing, and the
    rows around ``out`` stay untouched."""
    tokens, groups, n, k = 96, 4, 256, 512
    g = torch.Generator(device="cuda").manual_seed(13)
    picks = torch.stack(
        [torch.randperm(groups, generator=g, device="cuda")[:2] for _ in range(tokens)]
    )
    rows_of = [(picks == e).any(1).nonzero().flatten() for e in range(groups)]
    counts = [len(rows) for rows in rows_of]
    # One constant 256-row block per group: its routed tokens, then unstored rows.
    block = 256
    cum_m = groups * block
    a_rows = torch.zeros(cum_m, dtype=torch.int32, device="cuda")
    keep = torch.zeros(cum_m, dtype=torch.bool)
    for e, rows in enumerate(rows_of):
        a_rows[e * block : e * block + len(rows)] = rows.to(torch.int32)
        keep[e * block : e * block + len(rows)] = True
    alpha = (2.0 ** torch.randint(-1, 2, (tokens,), generator=g, device="cuda")).to(torch.bfloat16)
    store_rows = torch.tensor(counts, dtype=torch.int32, device="cuda")
    ops = ragged_ops([block] * groups, n, k, generator=g, a_rows=tokens) | {"max_m": tokens}

    def stored_launch(out, alpha_a):
        return launch(
            ops | {"alpha_a": alpha_a}, out, pinned(2, 256), rows=a_rows, store_rows=store_rows
        )

    per_row = stored_launch(torch.empty(cum_m, n, dtype=torch.bfloat16, device="cuda"), alpha)
    combine_tokens = a_rows.clone()
    if stray:
        combine_tokens[0::7] = -1
        combine_tokens[3::7] = tokens
        keep[0::7] = keep[3::7] = False
    guarded = torch.zeros(tokens + 2, n, dtype=torch.bfloat16, device="cuda")
    stored_launch(Combine(guarded[1:-1], combine_tokens), 1.0 / alpha.float())
    combined = guarded[1:-1]
    keep = keep.cuda()
    want = torch.zeros(tokens, n, device="cuda").index_add_(
        0, a_rows.long()[keep], per_row.float()[keep]
    )
    assert torch.equal(combined.view(torch.int16), want.to(torch.bfloat16).view(torch.int16))
    assert not guarded[0].any() and not guarded[-1].any()
