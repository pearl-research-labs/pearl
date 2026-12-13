"""Host launch of the down projection's real-row operands (``_kernel``).

The kernel addresses its operands by raw device pointers, so every operand's
dtype, shape, layout and alignment is validated here before its address is
passed.
"""

from typing import NamedTuple

import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from .._utils._arch import Arch, require_arch
from .._utils._compile import make_fake_stream, single_flight_compile
from .._utils._stream import get_stream
from .._utils._validation import require_tensor
from ._kernel import GROUP_ROWS, INTER, PEEL_RANK, _down_rows_launch

# Maximum persistent grid size for early-start launches.
EARLY_GRID = 64
# ``blocks`` prefixes are read by one warp's lanes, one expert per lane: the
# most experts a ``blocks`` launch takes.
MAX_BLOCK_EXPERTS = 32
# A routed token's combine weights (``fold_weight``): one per top-k choice,
# read by the first 8 lanes of a warp.
_FOLD_TOP_K = 8


class DownRowsEarly(NamedTuple):
    """Early start beside the gate/up launch instead of after it.

    ``tables`` is polled until it reaches the group count, then each row's
    group ``g`` waits until ``stored[g]`` reaches ``w13_n_tiles`` times its
    ``store_rows[g]`` in 128-row tiles. The last CTA resets ``tables``,
    ``stored`` and ``done`` (its CTA counter) to zero.
    """

    stored: torch.Tensor
    tables: torch.Tensor
    store_rows: torch.Tensor
    done: torch.Tensor
    w13_n_tiles: int


class DownRowsFoldWeight(NamedTuple):
    """Fold each routed row's combine weight into its scale.

    Row ``r`` is token ``w13_arows[r]``'s choice ``k`` with
    ``positions[token, k] == r``; ``row_scale[r] = scale * weights[token, k]``
    replaces ``alpha[r]``.
    """

    w13_arows: torch.Tensor
    positions: torch.Tensor
    weights: torch.Tensor
    row_scale: torch.Tensor


@single_flight_compile
def _compile_variant(capability, inter, interleave, pdl, peel, early, blocked, fold_weight):
    del capability  # keys the cache per device architecture
    z = Int64(0)
    return cute.compile(
        _down_rows_launch,
        z,
        z,
        z,
        z,
        z,
        z,
        z,
        z,
        Int32(0),
        Int32(1),
        z,
        Int32(0),
        z,
        z,
        z,
        Int32(0),
        Int32(0),
        z,
        z,
        z,
        z,
        z,
        make_fake_stream(),
        inter=inter,
        interleave=interleave,
        pdl=pdl,
        peel=peel,
        early=early,
        blocked=blocked,
        fold_weight=fold_weight,
        options="--enable-tvm-ffi",
    )


def down_rows_supports(inter: int, rank: int) -> bool:
    """Whether the kernel covers an ``(I, R)`` shape: the serving shape
    ``(2048, 32)``, the one its fixed peel summation tree covers."""
    return rank == PEEL_RANK and inter == INTER


def _word(name: str, tensor: torch.Tensor, device: torch.device, words: int = 1) -> int:
    require_tensor(name, tensor, dtype=torch.int32, shape=(words,), device=device, alignment=4)
    return tensor.data_ptr()


def _require_rows(name, tensor, dtype, rows, cols, device, alignment):
    """A contiguous output with at least ``rows`` rows (of ``cols`` columns,
    or 1D): row ``r`` of ``x`` writes its row ``r``."""
    require_tensor(name, tensor, dtype=dtype, device=device, alignment=alignment)
    if tensor.ndim != (1 if cols is None else 2) or tensor.shape[0] < rows:
        raise ValueError(f"down rows: {name} must have at least {rows} rows")
    if cols is not None and tensor.shape[1] != cols:
        raise ValueError(f"down rows: {name} must have {cols} columns")


def _validate_width(x, f2, interleave: int) -> int:
    """``I``: x is ``(rows, 2 I)`` at a supported ``(I, R)``, and ``interleave``
    blocks hold whole 16-byte gate and up loads (8 columns)."""
    if x.ndim != 2 or x.shape[1] % 2:
        raise ValueError(f"down rows: x must be (rows, 2 I), got {tuple(x.shape)}")
    inter = x.shape[1] // 2
    rank = PEEL_RANK if f2 is None else f2.shape[0]
    if not down_rows_supports(inter, rank):
        raise ValueError(f"down rows: unsupported (I, R) = ({inter}, {rank})")
    if interleave < 0 or interleave % 8 or (interleave and inter % interleave):
        raise ValueError(
            f"down rows: interleave must be 0 or a multiple of 8 dividing I = {inter}, "
            f"got {interleave}"
        )
    return inter


def _row_groups(x, blocks, device) -> int:
    """The 256-row groups a routed row can fall in: every row of ``x``, or
    with ``blocks`` its ``G`` expert blocks, which ``x`` must hold."""
    if blocks is None:
        return -(-x.shape[0] // GROUP_ROWS)
    require_tensor("blocks", blocks, dtype=torch.int32, device=device)
    if blocks.ndim != 1 or not 2 <= blocks.numel() <= MAX_BLOCK_EXPERTS + 1:
        raise ValueError("down rows: blocks must be a (G + 1,) int32 prefix, G <= 32")
    experts = blocks.numel() - 1
    if x.shape[0] < GROUP_ROWS * experts:
        raise ValueError(
            f"down rows: blocks of {experts} experts need x to have at least "
            f"{GROUP_ROWS * experts} rows, got {x.shape[0]}"
        )
    return experts


def _validate_operands(x, routed, row_index, f2, out, device):
    rows, inter = x.shape[0], x.shape[1] // 2
    a_prime, a_peel, alpha = out
    require_tensor("x", x, dtype=torch.bfloat16, device=device, contiguous=False, alignment=16)
    if x.ndim != 2 or x.stride(1) != 1 or x.stride(0) % 8:
        raise ValueError("down rows: x must be 2D bf16 rows with a 16-byte aligned row stride")
    # The kernel indexes A' code rows with 32-bit offsets.
    if rows * inter > 2**31 - 1:
        raise ValueError(f"down rows: {rows} rows of {inter} codes exceed 32-bit indexing")
    require_tensor("routed", routed, dtype=torch.int32, shape=(1,), device=device)
    require_tensor("row_index", row_index, dtype=torch.int32, device=device)
    if row_index.ndim != 1:
        raise ValueError("down rows: row_index must be 1D")
    _require_rows("a_prime", a_prime, torch.float8_e4m3fn, rows, inter, device, 16)
    _require_rows("alpha", alpha, torch.bfloat16, rows, None, device, 2)
    if (f2 is None) != (a_peel is None):
        raise ValueError("down rows: f2 and a_peel come together")
    if f2 is not None:
        require_tensor(
            "f2",
            f2,
            dtype=torch.float8_e4m3fn,
            shape=(PEEL_RANK, inter),
            device=device,
            alignment=16,
        )
        _require_rows("a_peel", a_peel, torch.bfloat16, rows, 2 * PEEL_RANK, device, 16)


def _early_words(early: DownRowsEarly | None, peel: bool, device) -> tuple:
    """``(tables, groups, stored, store_rows, done)``: the early flag
    addresses (0 when unused) and the flag group count."""
    if early is None:
        return 0, 0, 0, 0, 0
    if peel:
        raise ValueError("down rows: early mode requires peel=False")
    groups = early.stored.numel()
    stored = _word("early.stored", early.stored, device, groups)
    store_rows = _word("early.store_rows", early.store_rows, device, groups)
    tables = _word("early.tables", early.tables, device)
    if early.done is None:
        raise ValueError("down rows: early mode needs a done word")
    done = _word("early.done", early.done, device)
    return tables, groups, stored, store_rows, done


def _fold_weight_addresses(fold: DownRowsFoldWeight, rows: int, device) -> tuple:
    """``(w13_arows, positions, weights, weights row stride, row_scale)``."""
    tokens = fold.positions.shape[0]
    _require_rows("fold_weight.w13_arows", fold.w13_arows, torch.int32, rows, None, device, 4)
    require_tensor(
        "fold_weight.positions",
        fold.positions,
        dtype=torch.int32,
        shape=(tokens, _FOLD_TOP_K),
        device=device,
    )
    require_tensor(
        "fold_weight.weights",
        fold.weights,
        dtype=torch.float32,
        shape=(tokens, _FOLD_TOP_K),
        device=device,
        contiguous=False,
    )
    if fold.weights.stride(1) != 1:
        raise ValueError("down rows: fold_weight.weights rows must be unit-stride")
    _require_rows("fold_weight.row_scale", fold.row_scale, torch.float32, rows, None, device, 4)
    return (
        fold.w13_arows.data_ptr(),
        fold.positions.data_ptr(),
        fold.weights.data_ptr(),
        fold.weights.stride(0),
        fold.row_scale.data_ptr(),
    )


def down_rows(
    x: torch.Tensor,
    routed: torch.Tensor,
    row_index: torch.Tensor,
    f2: torch.Tensor | None,
    out: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor],
    *,
    interleave: int = 0,
    pdl: bool = False,
    early: DownRowsEarly | None = None,
    blocks: torch.Tensor | None = None,
    fold_weight: DownRowsFoldWeight | None = None,
) -> None:
    """``out = (a_prime, a_peel, alpha)`` of routed slots ``s < routed[0]``.

    Row ``r = row_index[s]`` of the ``(rows, 2 I)`` bf16 gate/up ``x``
    (``interleave``: blocks of that many gate then up columns) goes through
    vLLM's ``silu_and_mul``, as per-token FP8 codes ``a_prime[r]``,
    ``alpha[r] = 1 / scale`` and the B2' peel ``a_peel[r] = [0 | A' F2^T]``.
    ``pdl``: a programmatic dependent launch that waits on its predecessor
    only after staging F2. Without ``f2`` (and ``a_peel``) only the codes and
    ``alpha``: the down launch peels the rows itself.

    ``early`` (without ``f2``) is ``DownRowsEarly``'s flag protocol;
    ``fold_weight`` stores ``DownRowsFoldWeight``'s row scales instead of ``alpha``.
    ``blocks``: the routed rows' ``(G + 1,)`` int32 prefix (``G <= 32``) of a
    launch whose experts sit in constant 256-row blocks, real rows first: slot
    ``s`` of expert ``e`` is then row ``256 e + s - blocks[e]`` (``blocks[0]``
    is 0, the count is ``min(blocks[G], row_index.numel())``), and neither
    ``row_index`` (which then only sizes the grid) nor ``routed`` is read.
    """
    early = None if early is None else DownRowsEarly(*early)
    fold_weight = None if fold_weight is None else DownRowsFoldWeight(*fold_weight)
    device = x.device
    inter = _validate_width(x, f2, interleave)
    _validate_operands(x, routed, row_index, f2, out, device)
    a_prime, a_peel, alpha = out
    peel = f2 is not None
    tables, groups, stored, store_rows, done = _early_words(early, peel, device)
    row_groups = _row_groups(x, blocks, device)
    if early is not None and groups < row_groups:
        raise ValueError(
            f"down rows: early flags cover {groups} groups of {GROUP_ROWS} rows, "
            f"the routed rows reach {row_groups}"
        )
    fold = (0, 0, 0, 0, 0)
    if fold_weight is not None:
        fold = _fold_weight_addresses(fold_weight, x.shape[0], device)
    slots = row_index.numel()
    if not slots:
        if early is not None:
            # The early flags are reset only by the launch's last CTA.
            raise ValueError("down rows: early mode needs at least one slot")
        return
    require_arch("down_rows", device, Arch.SM100)
    compiled = _compile_variant(
        torch.cuda.get_device_capability(device),
        inter,
        interleave,
        pdl,
        peel,
        early is not None,
        blocks is not None,
        fold_weight is not None,
    )
    grid = min(torch.cuda.get_device_properties(device).multi_processor_count, slots)
    if early is not None:
        grid = min(EARLY_GRID, grid)
    w13_arows, positions, weights, weights_stride, row_scale = fold
    compiled(
        Int64(x.data_ptr()),
        Int64(x.stride(0)),
        Int64(row_index.data_ptr()),
        Int64((routed if blocks is None else blocks).data_ptr()),
        Int64(f2.data_ptr() if peel else 0),
        Int64(a_prime.data_ptr()),
        Int64(a_peel.data_ptr() if peel else 0),
        Int64(alpha.data_ptr()),
        Int32(slots),
        Int32(grid),
        Int64(tables),
        Int32(groups),
        Int64(stored),
        Int64(store_rows),
        Int64(done),
        Int32(0 if early is None else early.w13_n_tiles),
        Int32(0 if blocks is None else blocks.numel() - 1),
        Int64(w13_arows),
        Int64(positions),
        Int64(weights),
        Int64(weights_stride),
        Int64(row_scale),
        get_stream(device.index),
    )
