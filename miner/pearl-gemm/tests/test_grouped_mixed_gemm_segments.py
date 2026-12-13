"""``grouped_mixed_gemm``'s segmented lottery (per-source MoE launches merged
into one grouped GEMM; SM100, payload-less).

Each expert's block splits into segments -- one per source launch -- each a
separate lottery: the tile lattice restarts at the segment's first row, only
tiles inside its real rows exist, and its tiles hash under its own jackpot
key. The reference is the host enumeration of ``test_grouped_mixed_gemm``
(fold of the exact integer accumulator, protocol lane assignment) run per
segment with that segment's key. Covered on every SM100 tile regime: the 1-SM 64-row
tile (<= 32 rows per group), the 1-SM 128-row N-paired tile (32..160) and the
2-CTA 256-wide tile, with empty segments, ragged real counts, an empty expert
and an expert with only empty segments.
"""

import pytest
import torch

from pearl_gemm import GroupedMixedGemmConfig, HitSignal, HitSignalConfig, grouped_mixed_gemm
from pearl_gemm._utils._arch import Arch, arch_of
from pearl_gemm.grouped_mixed_gemm._host import segment_table
from pearl_gemm.protocol_constants import R
from tests.helpers.preprocess import default_config
from tests.test_grouped_mixed_gemm import _digests

pytestmark = [
    pytest.mark.skipif(arch_of() is not Arch.SM100, reason="the segmented lottery is SM100-only"),
]

_LT = 4  # lottery tile rows
# Expert ids the tables carry: a hit's GROUP_ID comes from the table, not the
# group index.
_EXPERT_BASE = 100


# Per expert, the real row count of each source's segment. Average rows per
# expert picks the tile: <= 32 the 64-row tile, 32..160 the N-paired 128-row
# tile, >= 160 (with mma_sm=2) the 2-CTA wide tile.
_CASES = {
    "small-64row": [[5, 0, 12, 3], [], [0, 0], [9, 7], [1, 2, 3, 4, 5], [16]],
    "mid-paired": [[40, 1, 0, 37], [100], [0, 0, 0], [61, 22, 9]],
    "wide-2cta": [[130, 77, 0, 64], [300], [0], [161, 160, 3]],
}
_TILES = {"sm1_n128": {"mma_sm": 1, "tile_n": 128}, "sm2_n256": {"mma_sm": 2, "tile_n": 256}}


def _layout(segments_per_expert: list[list[int]]):
    """``(m_indptr, [(expert, row0, rows, real)])`` with every segment padded
    to whole lottery tiles."""
    indptr, segs, row = [], [], 0
    for e, reals in enumerate(segments_per_expert):
        indptr.append(row)
        for real in reals:
            rows = -(-real // _LT) * _LT
            segs.append((e, row, rows, real))
            row += rows
    indptr.append(row)
    return indptr, segs


def _run(case, tile_kw, threshold: int, seed: int = 0, header=None, layout=None, raw_table=None):
    """``layout``: an explicit ``(m_indptr, segs)`` built without tile padding
    (its table skips ``segment_table``'s alignment check, as a device-built
    table would)."""
    n, k = 256, 512
    indptr, segs = _layout(_CASES[case]) if layout is None else layout
    cum_m, groups = indptr[-1], len(indptr) - 1
    g = torch.Generator().manual_seed(seed)
    # Integer-valued e4m3 operands: the host accumulator is exact.
    a_int = torch.randint(-2, 3, (cum_m, k), generator=g)
    b_int = torch.randint(-2, 3, (groups, n, k), generator=g)
    a_prime = a_int.to(torch.float8_e4m3fn).cuda()
    b_prime = b_int.to(torch.float8_e4m3fn).cuda()
    a_peel = (torch.randn(cum_m, 2 * R, generator=g) * 0.1).to(torch.bfloat16).cuda()
    b_peel = (torch.randn(groups, n, 2 * R, generator=g) * 0.1).to(torch.bfloat16).cuda()
    alpha_a = (torch.rand(cum_m, generator=g) + 0.5).to(torch.bfloat16).cuda()
    inv_alpha_b = torch.reciprocal(torch.rand(groups, n, generator=g) + 0.5).cuda()
    keys = [
        bytes(torch.randint(0, 256, (32,), generator=g, dtype=torch.uint8).tolist()) for _ in segs
    ]
    table = segment_table(
        indptr,
        [
            [(row0, rows, real, keys[i]) for i, (e, row0, rows, real) in enumerate(segs) if e == ex]
            for ex in range(groups)
        ],
        tile_rows=_LT if layout is None else 1,
        experts=[_EXPERT_BASE + ex for ex in range(groups)],
    ).cuda()
    if raw_table is not None:
        table = torch.tensor(raw_table, dtype=torch.int32, device="cuda")
    if header is not None:  # overwrite the group header words (device-side only)
        table[: groups + 1] = torch.tensor(header(indptr, table), dtype=torch.int32)
    m_indptr = torch.tensor(indptr, dtype=torch.int32, device="cuda")
    out = torch.empty(cum_m, n, dtype=torch.bfloat16, device="cuda")
    signal = HitSignal(HitSignalConfig(max_m=256, max_k=k))
    grouped_mixed_gemm(
        a_prime,
        b_prime,
        a_peel,
        b_peel,
        alpha_a,
        inv_alpha_b,
        torch.zeros(32, dtype=torch.uint8, device="cuda"),
        torch.frombuffer(bytearray(threshold.to_bytes(32, "little")), dtype=torch.uint8).cuda(),
        out,
        m_indptr,
        signal,
        None,
        None,
        torch.zeros(32, dtype=torch.uint8, device="cuda"),
        m_indptr[1:] - m_indptr[:-1],
        config=GroupedMixedGemmConfig(**tile_kw),
        segments=table,
    )
    torch.cuda.synchronize()
    acc = torch.zeros(cum_m, n, dtype=torch.float64)
    for ex in range(groups):
        rows = slice(indptr[ex], indptr[ex + 1])
        acc[rows] = a_int[rows].double() @ b_int[ex].double().T
    return segs, keys, acc.float(), signal, k


def _reference(segs, keys, acc, k):
    """``{(segment, tile_row, tile_col): digest}`` over every segment's own
    lattice and real rows, under its own key."""
    protocol = default_config(k)
    lt, lc = protocol.tile_rows, protocol.tile_cols
    out = {}
    for s, (_, row0, _, real) in enumerate(segs):
        coords = [(r, c) for r in range(real // lt) for c in range(acc.shape[1] // lc)]
        if not coords:
            continue
        tiles = torch.stack(
            [acc[row0 + r * lt : row0 + (r + 1) * lt, c * lc : (c + 1) * lc] for r, c in coords]
        )
        for (r, c), digest in zip(coords, _digests(tiles, keys[s], protocol), strict=True):
            out[(s, r, c)] = digest
    return out


@pytest.mark.parametrize("tile", list(_TILES), ids=list(_TILES))
@pytest.mark.parametrize("case", list(_CASES), ids=list(_CASES))
def test_unique_winner_is_the_segment_ticket_under_its_key(case, tile):
    """The launch publishes exactly the host's lowest segment ticket, with the
    table's expert id, segment-local tile coordinates and rows, and that
    segment's key (which names the segment); one below it, nothing."""
    segs, keys, acc, _, k = _run(case, _TILES[tile], threshold=0)
    ordered = sorted(_reference(segs, keys, acc, k).items(), key=lambda item: item[1])
    (s, tile_row, tile_col), best = ordered[0]
    assert ordered[1][1] > best
    _, _, _, signal, _ = _run(case, _TILES[tile], threshold=best)
    hit = signal.read_hit()
    assert hit is not None and hit.valid
    assert hit.group_id == _EXPERT_BASE + segs[s][0]
    assert (hit.tile_row, hit.tile_column) == (tile_row, tile_col)
    assert hit.commitment_hash_A == keys[s]
    assert hit.m == segs[s][2]
    _, _, _, signal, _ = _run(case, _TILES[tile], threshold=best - 1)
    assert signal.read_hit() is None


def test_segment_table_rejects_starts_off_the_tile_lattice():
    key = bytes(32)
    with pytest.raises(ValueError, match="tile boundary"):
        segment_table([0, 12], [[(0, 5, 5, key), (5, 7, 7, key)]], tile_rows=4)


@pytest.mark.parametrize("tile", list(_TILES), ids=list(_TILES))
def test_overhang_rows_publish_nothing_under_a_later_groups_header(tile):
    """Group 0 names only later groups' records; every other range is empty."""

    def header(indptr, table):
        n_header = len(indptr)
        records = (table.numel() - n_header) // 12
        later = next(i for i in range(records) if int(table[n_header + i * 12]) >= indptr[1])
        return [later] + [records + 7] * (n_header - 1)

    *_, signal, _ = _run("small-64row", _TILES[tile], 2**256 - 1, header=header)
    assert signal.read_hit() is None


@pytest.mark.parametrize("tile", list(_TILES), ids=list(_TILES))
@pytest.mark.parametrize(
    "raw_table",
    [
        [-(2**31), -(2**31)],
        [0, 0],
        [0, 1, -4, 8, 8, _EXPERT_BASE, *([0] * 8)],
        [0, 1, 0, 8, 8, _EXPERT_BASE, *([0] * 8)],
        [0, 1, -(2**31), 2**31 - 1, 2**31 - 1, _EXPERT_BASE, *([0] * 8)],
        [0, 1, 0, -4, 4, _EXPERT_BASE, *([0] * 8)],
        [0, 1, 0, 4, 0, _EXPERT_BASE, *([0] * 8)],
        [0, 1, 0, 4, 3, _EXPERT_BASE, *([0] * 8)],
    ],
    ids=[
        "empty-int-min",
        "empty-zero",
        "before-group",
        "past-group",
        "int-overflow",
        "negative-rows",
        "pad-only",
        "partial-tile",
    ],
)
def test_invalid_segment_range_publishes_nothing(tile, raw_table):
    """A nonempty expert publishes no ticket from an empty or invalid range."""
    layout = ([0, 4], [(0, 0, 4, 4)])
    *_, signal, _ = _run(None, _TILES[tile], 2**256 - 1, layout=layout, raw_table=raw_table)
    assert signal.read_hit() is None


@pytest.mark.parametrize("tile", list(_TILES), ids=list(_TILES))
def test_segment_off_the_tile_lattice_publishes_nothing(tile):
    """A table that bypassed ``segment_table`` with a segment starting off its
    group's tile lattice (a 2-row segment, then 10 rows from row 2): every
    tile is admitted, yet none publishes -- the first segment has no whole
    tile and the second's tiles are misaligned, so the kernel fails closed."""
    layout = ([0, 12], [(0, 0, 2, 2), (0, 2, 10, 10)])
    *_, signal, _ = _run(None, _TILES[tile], 2**256 - 1, layout=layout)
    assert signal.read_hit() is None
