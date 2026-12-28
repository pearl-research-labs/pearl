"""``grouped_mixed_gemm``'s in-GEMM route (``Prologue(route=GemmRoute(...))``): a
segmented constant-block launch routing its gathered rows itself, against
the tables :func:`route_tables` builds on the host from the router ids alone --
its tables, overflow count, stored rows and the ``down_flags`` an early
``down_rows`` consumes and zeroes."""

import pytest
import torch

from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.down_rows import DownRowsEarly, down_rows
from pearl_gemm.grouped_fp8_gemm._kernel import (
    early_done_word,
    peel_flag_words,
    stored_ready_words,
    tables_ready_word,
)
from pearl_gemm.grouped_mixed_gemm import GemmRoute, Prologue, _host
from tests.helpers.down_rows import fold_weight, reference
from tests.helpers.grouped_variants import (
    BLOCK,
    DROPPED,
    I32,
    E,
    N,
    assert_stored,
    assert_tables,
    poisoned_route,
    route_case,
    route_gemm,
    route_launch,
    route_tables,
)

pytestmark = pytest.mark.skipif(arch_of() is not Arch.SM100, reason="SM100-only launch variants")

_TOKENS = [1, 256, 257, 512]


def _early_down_rows(out, route: GemmRoute, store_rows, rows):
    """The down rows of the routed slots ``rows``, started early on the route
    launch's ``down_flags`` (its stored tiles and tables-ready word)."""
    down_flags = route.down_flags
    tword, dword = tables_ready_word(E), early_done_word(E)
    codes = torch.empty(out.shape[0], N // 2, dtype=torch.float8_e4m3fn, device="cuda")
    alpha = torch.empty(out.shape[0], dtype=torch.bfloat16, device="cuda")
    fold = fold_weight(out.shape[0], rows)
    down_rows(
        out,
        route.routed_indptr[-1:],
        route.ordered,
        (codes, alpha),
        pdl=True,
        early=DownRowsEarly(
            stored=stored_ready_words(down_flags, E),
            tables=down_flags[tword : tword + 1],
            store_rows=store_rows,
            done=down_flags[dword : dword + 1],
            w13_n_tiles=N // 256,
        ),
        blocks=route.routed_indptr,
        fold_weight=fold,
    )
    torch.cuda.synchronize()
    return codes, fold


@pytest.mark.parametrize("tokens", _TOKENS)
def test_route_writes_the_reference_tables_and_signals_the_down_rows(tokens):
    """The route's tables and overflow count are the reference's, its stored
    rows those of the launch over the reference tables, launch after launch
    (the flags it leaves zero are reused). Its ``down_flags`` count each
    expert's stored tiles and raise the tables word; the early ``down_rows``
    over them quantizes exactly the stored rows (the reference's codes) and zeroes them."""
    p = route_case(tokens, 100 + tokens, empty=(12, 19, 27))
    want = route_tables(p["ids"], p["id_map"], p["key"], p["d_key"])
    assert all(int(want["store_rows"][e]) == 0 for e in (12, 19, 27))
    ref = route_launch(p, want["segments"], want["a_rows"], want["store_rows"])
    route, tables = poisoned_route(p, want)
    down_flags = torch.zeros(peel_flag_words(E), dtype=torch.int32, device="cuda")
    route = route._replace(down_flags=down_flags)
    for _ in range(2):
        got = route_launch(p, *tables, route=route)
        assert not p["flags"].any()
        assert_tables(route, tables, want)
        assert_stored(got, ref, want)

        stored = stored_ready_words(down_flags, E)
        assert torch.equal(stored, (N // 256) * ((want["store_rows"] + 127) // 128))
        assert int(down_flags[tables_ready_word(E)]) == E
        rows = torch.cat(
            [
                torch.arange(BLOCK * e, BLOCK * e + routed, dtype=torch.int32, device="cuda")
                for e, routed in enumerate(want["store_rows"].tolist())
            ]
        )
        codes, fold = _early_down_rows(got, route, tables[2], rows)
        assert not down_flags.any()
        want_codes = torch.empty_like(codes)
        end = torch.tensor([rows.numel()], dtype=torch.int32, device="cuda")
        scale = reference(got, end, rows, (want_codes,), 0)
        hit = rows.long()
        assert torch.equal(codes[hit].view(torch.uint8), want_codes[hit].view(torch.uint8))
        # The folded scale of slot i is its row's scale times choice i's weight.
        want_scale = scale[hit] * fold.weights.reshape(-1)[: hit.numel()]
        assert torch.equal(fold.row_scale[hit].view(torch.int32), want_scale.view(torch.int32))


def test_an_overflowing_expert_keeps_its_block_and_drops_the_rest():
    """Past 256 tokens an expert routing ~300 of 512 tokens keeps its block's
    first 256 routes in token order; its later routes read as dropped in
    ``down_positions`` and the overflow word counts them, adding to what it
    held (the launch never resets it)."""
    p = route_case(512, 9, hot=300)
    want = route_tables(p["ids"], p["id_map"], p["key"], p["d_key"])
    assert int(want["store_rows"][0]) == BLOCK and want["overflow"] >= 300 - BLOCK
    ref = route_launch(p, want["segments"], want["a_rows"], want["store_rows"])
    route, tables = poisoned_route(p, want)
    got = route_launch(p, *tables, route=route)
    assert_tables(route, tables, want)
    assert_stored(got, ref, want)
    local = (p["id_map"][p["ids"].long()] < E).reshape(-1)
    dropped = route.down_positions == DROPPED
    assert int((dropped & local).sum()) == want["overflow"]
    route_launch(p, *tables, route=route)
    assert int(route.overflow) == 2 * want["overflow"]


_FLAG_WORDS = peel_flag_words(E)
# Each case's operand change (from the valid 64-token route launch) and its error.
_INVALID = {
    "unsegmented": (
        lambda p, r, t: {"segments": None},
        "needs an indexed-A segmented store_rows launch",
    ),
    "no-store-rows": (
        lambda p, r, t: {"store_rows": None},
        "needs an indexed-A segmented store_rows launch",
    ),
    "short-segments": (lambda p, r, t: {"segments": t[0][:-1]}, "segments needs at least"),
    "short-a-rows": (
        lambda p, r, t: {"a_rows": t[1][:-4], "rows": E * BLOCK - 4},
        r"a\.rows to hold 32 blocks",
    ),
    "negative-real-rows": (
        lambda p, r, t: {"route": r._replace(real_rows=-1)},
        "route.real_rows must be an int",
    ),
    "negative-down-real-rows": (
        lambda p, r, t: {"route": r._replace(down_real_rows=-1)},
        "route.down_real_rows must be an int",
    ),
    "empty-id-map": (
        lambda p, r, t: {"route": r._replace(id_map=r.id_map[:0])},
        "route.id_map must be 1-D with 1 to 288",
    ),
    "id-map-past-the-shared-copy": (
        lambda p, r, t: {"route": r._replace(id_map=torch.zeros(289, **I32))},
        "route.id_map must be 1-D with 1 to 288",
    ),
    "seven-columns": (
        lambda p, r, t: {"route": r._replace(ids=r.ids[:, :7])},
        r"route ids must be \(T, 8\)",
    ),
    "513-tokens": (
        lambda p, r, t: {"route": r._replace(ids=torch.zeros(513, 8, **I32))},
        r"0 < T <= 512",
    ),
    "overflow-at-64-tokens": (
        lambda p, r, t: {"route": r._replace(overflow=torch.zeros(1, **I32))},
        "overflow word past 256 tokens only",
    ),
    "no-overflow-at-257-tokens": (
        lambda p, r, t: {"route": r._replace(ids=torch.zeros(257, 8, **I32))},
        "overflow word past 256 tokens only",
    ),
    "strided-ids": (
        lambda p, r, t: {"route": r._replace(ids=torch.zeros(8, 64, **I32).t())},
        "unit-stride",
    ),
    "pad-valid-shape": (
        lambda p, r, t: {"route": r._replace(pad_valid=torch.zeros(E + 1, **I32))},
        "route.pad_valid must have shape",
    ),
    "ordered-dtype": (
        lambda p, r, t: {"route": r._replace(ordered=r.ordered.float())},
        "route.ordered must have dtype",
    ),
    "short-launch-flags": (
        lambda p, r, t: {"flags": torch.zeros(2, **I32)},
        "prologue.flags must be 1-D with at least 3",
    ),
    "short-down-flags": (
        lambda p, r, t: {"route": r._replace(down_flags=torch.zeros(_FLAG_WORDS - 1, **I32))},
        f"route.down_flags must be 1-D with at least {_FLAG_WORDS}",
    ),
    "table-aliases-the-ids": (
        lambda p, r, t: {
            "route": r._replace(down_positions=p["packed"].view(-1)[: r.down_positions.numel()])
        },
        "route.down_positions is written and must not overlap route.ids",
    ),
}


def _valid_operands(p) -> dict:
    """The operands of a valid 64-token route launch."""
    want = route_tables(p["ids"], p["id_map"], p["key"], p["d_key"])
    route, tables = poisoned_route(p, want)
    return {
        "segments": tables[0],
        "a_rows": tables[1],
        "store_rows": tables[2],
        "route": route,
        "flags": p["flags"],
        "rows": E * BLOCK,
    }


def _launch(p, f) -> torch.Tensor:
    return route_gemm(
        p,
        a_rows=f["a_rows"],
        rows=f["rows"],
        segments=f["segments"],
        store_rows=f["store_rows"],
        prologue=Prologue(f["flags"], route=f["route"]),
    )


@pytest.mark.parametrize("case", list(_INVALID), ids=list(_INVALID))
def test_invalid_route_operands_raise(case):
    """Every route operand is validated on the host before any launch."""
    change, match = _INVALID[case]
    p = route_case(64, 3)
    f = _valid_operands(p)
    tables = (f["segments"], f["a_rows"], f["store_rows"])
    with pytest.raises(ValueError, match=match):
        _launch(p, f | change(p, f["route"], tables))


def test_route_rejects_groups_past_its_32_bit_mask():
    """The router's duplicate mask (and the active-group mask) is one 32-bit
    word (experts ``e`` and ``e + 32`` would collide): a 33-group route is
    refused before launch."""
    p = route_case(64, 3)
    ops = p["ops"]
    ops["b_prime"] = ops["b_prime"][:1].expand(E + 1, -1, -1)
    ops["b_peel"] = torch.cat((ops["b_peel"], ops["b_peel"][:1]))
    ops["inv_alpha_b"] = torch.cat((ops["inv_alpha_b"], ops["inv_alpha_b"][:1]))
    with pytest.raises(ValueError, match="at most 32 groups"):
        _launch(p, _valid_operands(p))


def test_route_rejects_more_groups_than_the_grid_routes(monkeypatch):
    """Four epilogue warps per CTA route one group each: a grid of fewer than
    ``groups / 4`` CTAs (here two 2-CTA clusters) is refused instead of waiting
    forever on groups no warp routes."""
    monkeypatch.setattr(_host, "get_max_active_clusters", lambda cluster_size: 2)
    p = route_case(64, 3)
    with pytest.raises(ValueError, match="route needs at most 16 groups on this grid"):
        _launch(p, _valid_operands(p))
