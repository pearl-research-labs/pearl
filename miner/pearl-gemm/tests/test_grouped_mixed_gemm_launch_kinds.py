"""One end-to-end reference test per production ``grouped_mixed_gemm`` launch, built
the way ``vllm_miner`` builds it:

* the prefill MoE launch (``mining/pipeline.py``): indexed A, mined, on the
  ``auto`` tile unpaired for indexed A -- against the host output and lottery;
* the decode gate/up launch (``moe/decode_pad.py``): the route and the
  in-launch peel of the gathered tokens, signalling the down launch -- against
  the host route tables and the launch over them with a precomputed peel;
* the decode down launch (``moe/decode_pad.py``): the routed rows' in-launch
  peel and the token combine -- against the per-route launch combined on the host;
* the unmined serve (``serving.py``): :class:`Unmined` -- against the mined
  launch's bytes, lottery-free only where the tile allows it.
"""

import dataclasses

import pytest
import torch

from pearl_gemm import GroupedMixedGemmConfig, HitSignal, HitSignalConfig, grouped_mixed_gemm
from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.grouped_fp8_gemm._kernel import (
    peel_flag_words,
    stored_ready_words,
    tables_ready_word,
)
from pearl_gemm.grouped_mixed_gemm import (
    ASide,
    BSide,
    Combine,
    Groups,
    Lottery,
    PeelRoutedRows,
    PeelRows,
    Prologue,
    _host,
)
from pearl_gemm.protocol_constants import R
from tests.helpers.grouped_mixed import (
    hit_coords,
    launch,
    lottery_hashes,
    make_inputs,
    output_reference,
    pinned,
    ragged_ops,
    reference_acc,
    segment_table,
    threshold_bytes,
)
from tests.helpers.grouped_variants import (
    E,
    N,
    assert_same,
    assert_stored,
    assert_tables,
    poisoned_route,
    prefill_problem,
    route_case,
    route_launch,
    route_tables,
    serve,
)
from tests.helpers.preprocess import default_config

pytestmark = pytest.mark.skipif(arch_of() is not Arch.SM100, reason="SM100 launch kinds")


def _f2(k: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(R, k, generator=g, device="cuda") * 2).to(torch.float8_e4m3fn)


# -- the prefill MoE launch ----------------------------------------------------------


@pytest.mark.parametrize(
    "counts",
    [[4, 64, 30, 12], [96, 120, 64, 100], [256, 160, 300, 200]],
    ids=["64row", "paired", "2cta"],
)
def test_prefill_launch(counts):
    """The routed tokens' rows read by index from the unpermuted sources, on the
    ``auto`` tile of their rows (unpaired, as indexed A needs): the output tracks
    the host peel/unscale reference and the single winner is the host
    enumeration's expert-local ticket."""
    n, k = 256, 512
    inputs = make_inputs(counts, n, k, seed=sum(counts))
    cum_m, groups = inputs["a_prime"].shape[0], len(counts)
    # Scatter the permuted rows into a larger unpermuted source.
    tokens = cum_m + 37
    index = torch.randperm(tokens, device="cuda")[:cum_m]
    a_src = torch.zeros(tokens, k, dtype=torch.uint8, device="cuda")
    a_src[index] = inputs["a_prime"].view(torch.uint8)
    peel_src = torch.zeros(tokens, 2 * R, dtype=torch.bfloat16, device="cuda")
    peel_src[index] = inputs["a_peel"]
    alpha_src = torch.ones(tokens, dtype=torch.bfloat16, device="cuda")
    alpha_src[index] = inputs["alpha_a"]
    config = GroupedMixedGemmConfig.auto(cum_m, groups, n=n, arch=Arch.SM100)
    if config.cluster_n == 2:  # ``row_kernels.indexed_rows_config``
        config = dataclasses.replace(config, cluster_n=1)

    hashes = lottery_hashes(inputs, reference_acc(inputs), default_config(k))
    coord, only_winner = min(hashes.items(), key=lambda item: item[1])
    signal = inputs["hit_signal"]
    for threshold, want in ((only_winner, coord), (only_winner - 1, None)):
        out = torch.empty(cum_m, n, dtype=torch.bfloat16, device="cuda")
        grouped_mixed_gemm(
            ASide(a_src.view(torch.float8_e4m3fn), peel_src, alpha_src, rows=index.int()),
            BSide(inputs["b_prime"], inputs["b_peel"], inputs["inv_alpha_b"]),
            Groups(inputs["m_indptr"], inputs["m_valid"]),
            out,
            Lottery(
                inputs["pow_key"],
                threshold_bytes(threshold),
                signal,
                inputs["commitment_hash_b"],
                layer_id=3,
            ),
            config=config,
        )
        torch.cuda.synchronize()
        assert hit_coords(signal) == want
        if want is not None:
            assert signal.read_hit().layer_id == 3
            signal.reset_hit()
        torch.testing.assert_close(
            out.float(), output_reference(inputs, reference_acc(inputs)), rtol=5e-3, atol=0.25
        )


# -- the decode gate/up launch -------------------------------------------------------


@pytest.mark.parametrize("tokens", [64, 257])
def test_decode_gate_up_launch(tokens):
    """The route writes the reference tables and the in-launch peel the gathered
    tokens' ``[0 | A' F2^T]`` peel and ``1 / x_scale`` row scale: the stored rows
    track the launch over the reference tables and a precomputed peel, the
    flags are left zero and ``down_flags`` count each expert's stored tiles
    and raise the tables word."""
    p = route_case(tokens, 200 + tokens, empty=(5,))
    want = route_tables(p["ids"], p["id_map"], p["key"], p["d_key"])
    ops, k = p["ops"], p["ops"]["a"].shape[1]
    f2 = _f2(k, tokens)
    x_scale = (torch.rand(tokens, 3, device="cuda") + 0.5)[:, 1]  # strided, as gathered
    proj = (ops["a"][:tokens].float() @ f2.float().T).to(torch.bfloat16)
    ops["a_peel"][:tokens, R:] = proj
    ops["alpha_a"][:tokens] = (1.0 / x_scale).to(torch.bfloat16)
    ref = route_launch(p, want["segments"], want["a_rows"], want["store_rows"])

    ops["a_peel"][:tokens] = float("nan")
    ops["alpha_a"][:tokens] = float("nan")
    route, tables = poisoned_route(p, want)
    down_flags = torch.zeros(peel_flag_words(E), dtype=torch.int32, device="cuda")
    route = route._replace(down_flags=down_flags)
    got = route_launch(p, *tables, route=route, peel=PeelRows(f2, x_scale))
    assert not p["flags"].any()
    assert_tables(route, tables, want)
    assert_stored(got, ref, want, exact=False)
    assert not ops["a_peel"][:tokens, :R].any()
    torch.testing.assert_close(
        ops["a_peel"][:tokens, R:].float(), proj.float(), rtol=1e-2, atol=1e-2
    )
    stored = stored_ready_words(down_flags, E)
    assert torch.equal(stored, (N // 256) * ((want["store_rows"] + 127) // 128))
    assert int(down_flags[tables_ready_word(E)]) == E


# -- the decode down launch ----------------------------------------------------------


def _down_problem(tokens=96, groups=4, n=256, k=512, block=256, seed=17):
    """The down launch's layout: every token routes two experts, each route is its
    own source row (the gate/up launch's output row), in expert order, then a
    256-row pad plane; each expert's block is its routes (rounded up to lottery
    tiles) then pad rows, a real (uncredited) and a pad segment."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    picks = torch.stack(
        [torch.randperm(groups, generator=g, device="cuda")[:2] for _ in range(tokens)]
    )
    routed = [(picks == e).any(1).nonzero().flatten().tolist() for e in range(groups)]
    slots = sum(len(r) for r in routed)
    source, token_of, a_rows, combine, indptr, segs, order, prefix = 0, [], [], [], [0], [], [], [0]
    for e, toks in enumerate(routed):
        r = len(toks)
        rr = -(-r // 4) * 4
        own = list(range(source, source + r))
        source += r
        token_of += toks
        a_rows += own + own[-1:] * (rr - r) + [slots + j for j in range(block - rr)]
        combine += toks + [-1] * (block - r)
        base = indptr[-1]
        segs.append(
            [(base, rr, 0, bytes(range(e, e + 32))), (base + rr, block - rr, block - rr, bytes(32))]
        )
        indptr.append(base + block)
        # Each expert's routed rows, peeled in any order within its range.
        order += [own[i] for i in torch.randperm(r, generator=g, device="cuda").tolist()]
        prefix.append(prefix[-1] + r)
    ops = ragged_ops([block] * groups, n, k, generator=g, a_rows=slots + block)
    ops["a_peel"][:, :R] = 0  # zero-nonce pad rows: the zero peel head
    i32 = {"dtype": torch.int32, "device": "cuda"}
    return {
        "ops": ops,
        "alpha": (2.0 ** torch.randint(-1, 2, (slots + block,), generator=g, device="cuda")).to(
            torch.bfloat16
        ),
        "a_rows": torch.tensor(a_rows, **i32),
        "combine": torch.tensor(combine, **i32),
        "store_rows": torch.tensor([len(r) for r in routed], **i32),
        "segments": segment_table(indptr, segs, tile_rows=4).cuda(),
        "order": torch.tensor(order, **i32),
        "prefix": torch.tensor(prefix, **i32),
        "slots": slots,
        "tokens": tokens,
        "n": n,
        "k": k,
    }


def test_decode_down_launch():
    """The routed rows' in-launch peel (:class:`PeelRoutedRows`) with every stored
    route added into its token's row (:class:`Combine`, ``alpha`` the f32 factor):
    the per-route launch's rows summed on the host, bit for bit (each token takes
    two routes; power-of-two row scales make the per-route launch's ``1 / alpha``
    the exact factor), its peel ``[0 | bf16(A' F2^T)]``, and the flags left zero."""
    p = _down_problem()
    ops, slots, tokens, n = p["ops"], p["slots"], p["tokens"], p["n"]
    f2 = _f2(p["k"], 23)
    flags = torch.zeros(peel_flag_words(len(p["store_rows"])), dtype=torch.int32, device="cuda")
    proj = (ops["a"][:slots].float() @ f2.float().T).to(torch.bfloat16)

    def down(out, alpha):
        ops["a_peel"][:slots] = float("nan")
        launch(
            ops | {"alpha_a": alpha, "max_m": 256},
            out,
            pinned(2, 256),
            pow_key=torch.zeros(32, dtype=torch.uint8, device="cuda"),
            rows=p["a_rows"],
            segments=p["segments"],
            store_rows=p["store_rows"],
            prologue=Prologue(flags, peel=PeelRoutedRows(f2, p["order"], p["prefix"])),
        )
        assert not flags.any()
        assert not ops["a_peel"][:slots, :R].any()
        torch.testing.assert_close(
            ops["a_peel"][:slots, R:].float(), proj.float(), rtol=1e-2, atol=1e-2
        )
        return ops["a_peel"][:slots].clone()

    per_route = torch.full((p["a_rows"].numel(), n), -1.0, dtype=torch.bfloat16, device="cuda")
    want_peel = down(per_route, p["alpha"])
    combined = torch.zeros(tokens, n, dtype=torch.bfloat16, device="cuda")
    got_peel = down(Combine(combined, p["combine"]), 1.0 / p["alpha"].float())
    assert torch.equal(got_peel.view(torch.int16), want_peel.view(torch.int16))

    stored = p["combine"] >= 0
    want = torch.zeros(tokens, n, device="cuda").index_add_(
        0, p["combine"][stored].long(), per_route.float()[stored]
    )
    assert torch.equal(combined.view(torch.int16), want.to(torch.bfloat16).view(torch.int16))


# -- the unmined serve ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("indexed", "swiglu", "lottery_free"),
    [(True, False, True), (True, True, True), (False, False, False)],
    ids=["indexed", "indexed-swiglu", "paired-down"],
)
def test_unmined_serve(monkeypatch, indexed, swiglu, lottery_free):
    """The ``auto`` tile of the bucket's rows: unpaired for indexed A (the gate/up
    serve) it runs the lottery-free kernel, N-paired (the down serve) the
    lottery under zero key and threshold. Either way the output is the mined
    launch's, byte for byte, and nothing publishes."""
    p = prefill_problem(1024, 512, 512, seed=29)
    config = GroupedMixedGemmConfig.auto(p["cum_m"], len(p["m_valid"]), n=p["n"], arch=Arch.SM100)
    assert config.cluster_n == 2  # the paired band
    if indexed:
        config = dataclasses.replace(config, cluster_n=1)
    signal = HitSignal(HitSignalConfig(max_m=p["max_m"], max_k=p["k"]))
    kw = {"indexed": indexed, "swiglu": swiglu, "signal": signal}
    want = serve(p, config, threshold=0xFF, record_hits=False, **kw)

    compiled = _host._compile_variant
    variants = []

    def spy(capability, variant):
        variants.append(variant)
        return compiled(capability, variant)

    monkeypatch.setattr(_host, "_compile_variant", spy)
    assert_same(serve(p, config, unmined=True, **kw), want)
    assert [v.lottery for v in variants] == [not lottery_free]
    assert not signal.doorbell()
