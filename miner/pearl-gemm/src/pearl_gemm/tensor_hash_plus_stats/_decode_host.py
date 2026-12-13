"""Single-launch commitment for complete small activations (SM90, SM100 and SM120)."""

from typing import TYPE_CHECKING

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch

from .._utils._arch import Arch, arch_of
from .._utils._compile import make_fake_stream, make_fake_tensor, single_flight_compile
from .._utils._stream import get_stream
from ._blake3 import CHAINING_VALUE_SIZE
from ._decode_kernel import (
    THREADS_PER_CTA,
    LeafPlan,
    commit_smem_bytes,
    decode_commit_kernel,
    grid_ctas,
    leaves_per_cta,
    plane_ctas,
)
from ._decode_route import ROUTE_BLOBS, route_ctas, route_workspace_words
from ._finalize_kernel import A_KEYS_BYTES, ROUTING_COMMITMENTS_BYTES
from ._merkle_host import tensor_hash_smem_capacity

if TYPE_CHECKING:
    from ._host import TensorHashConfig

# The kernel's leaf plan by codes elements (m * k), first bound that holds:
# size cutoffs selecting the leaf size and lane-team width (128-byte quad/duo
# leaves, then 256-byte leaves on duos, then 512-byte leaves one per thread).
# Larger shapes use the generic kernel (1024-byte leaves).
_LEAF_PLANS = (
    (1 << 20, LeafPlan(128)),
    (1 << 21, LeafPlan(256, lanes=2, preload=False)),
    (1 << 25, LeafPlan(512, lanes=1, preload=False)),
)
_ROW_MULTIPLE = 64
_COL_MULTIPLE = 512
# Admission uses a fixed granule independent of the quad/duo execution slice.
_LEAF_GRANULE = 128
# Plain BLAKE3 over shared memory (no tcgen05, TMEM or clusters): one source
# for every family.
_SUPPORTED_ARCHS = (Arch.SM90, Arch.SM100, Arch.SM120)


def leaf_plan(m: int, k: int) -> LeafPlan | None:
    """The kernel's :class:`LeafPlan` for an ``(m, k)`` launch, or ``None``
    when it is too large for the single-launch kernel."""
    for bound, plan in _LEAF_PLANS:
        if m * k <= bound:
            return plan
    return None


def plane_leaf_counts(m: int, k: int, leaf_bytes: int) -> tuple[int, int]:
    """Leaves in the codes plane (``m * k`` bytes) and the scales plane (a
    quarter of it) at ``leaf_bytes``: what eligibility and sizing count."""
    return m * k // leaf_bytes, m * k // (4 * leaf_bytes)


def shape_is_eligible(m: int, k: int) -> bool:
    plan = leaf_plan(m, k) if m > 0 and k > 0 else None
    if plan is None or m % _ROW_MULTIPLE or k % _COL_MULTIPLE:
        return False
    # Both planes need multiple subtrees; a remainder subtree must be perfect.
    return all(
        -(-leaves // _LEAF_GRANULE) >= 2
        and (leaves % _LEAF_GRANULE) & ((leaves % _LEAF_GRANULE) - 1) == 0
        for leaves in plane_leaf_counts(m, k, plan.leaf_bytes)
    )


def workspace_split(m: int, k: int) -> tuple[int, int]:
    plan = leaf_plan(m, k)
    codes_leaves, scales_leaves = plane_leaf_counts(m, k, plan.leaf_bytes)
    slice_size = leaves_per_cta(plan, codes_leaves, scales_leaves)
    return (
        plane_ctas(codes_leaves, slice_size) * CHAINING_VALUE_SIZE,
        plane_ctas(scales_leaves, slice_size) * CHAINING_VALUE_SIZE,
    )


def _cuda_capability(device: torch.device | int | None) -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    if device is None:
        return torch.cuda.get_device_capability()
    if isinstance(device, int):
        return torch.cuda.get_device_capability(device)
    resolved = torch.device(device)
    if resolved.type != "cuda":
        return None
    return torch.cuda.get_device_capability(resolved)


def tensor_hash_decode_commit_eligible(
    m: int, k: int, device: torch.device | int | None = None
) -> bool:
    """True when a countered launch at :func:`tensor_hash_decode_commit_leaf`
    bytes would take the single-launch decode kernel.

    This is the shape-and-device half of dispatch. The launch still has to
    pass ``counter``, ``stats``, and
    ``TensorHashConfig(chunk_size=tensor_hash_decode_commit_leaf(m, k))``.
    """
    if not shape_is_eligible(m, k):
        return False
    capability = _cuda_capability(device)
    if capability is None:
        return False
    try:
        arch = arch_of(capability)
    except ValueError:
        return False
    if arch not in _SUPPORTED_ARCHS:
        return False
    # The closer stages every CTA root in shared memory; a plan past its
    # capacity on this family takes the generic pipeline instead.
    plan = leaf_plan(m, k)
    smem = commit_smem_bytes(plan, *plane_leaf_counts(m, k, plan.leaf_bytes))
    return smem <= tensor_hash_smem_capacity(arch)


def tensor_hash_decode_commit_leaf(
    m: int, k: int, device: torch.device | int | None = None
) -> int | None:
    """Merkle leaf the single-launch decode path commits an ``(m, k)`` launch
    at (128, 256 or 512 bytes by size), or ``None`` when it does not take
    it. When this returns an int, callers that pass a ``counter`` pin
    ``TensorHashConfig.chunk_size`` to it. On ``None``, pin the generic
    1024-byte leaf instead of passing ``None``."""
    if not tensor_hash_decode_commit_eligible(m, k, device):
        return None
    return leaf_plan(m, k).leaf_bytes


def is_eligible(
    codes: torch.Tensor, stats: torch.Tensor | None, config: "TensorHashConfig"
) -> bool:
    return (
        stats is not None
        and codes.is_cuda
        and config.chunk_size == tensor_hash_decode_commit_leaf(*codes.shape, codes.device)
    )


@cute.jit
def _decode_launch(
    codes: cute.Tensor,
    scales: cute.Tensor,
    key: cute.Tensor,
    seed_b: cute.Tensor,
    roots: cute.Tensor,
    root_codes: cute.Tensor,
    root_scales: cute.Tensor,
    a_keys: cute.Tensor,
    stats: cute.Tensor,
    counter: cute.Tensor,
    routing: cute.Tensor | None,
    route_blobs: cute.Tensor | None,
    route_words: cute.Tensor | None,
    route_ws: cute.Tensor | None,
    stream: cuda_drv.CUstream,
    codes_leaves: cutlass.Constexpr,
    scales_leaves: cutlass.Constexpr,
    p_a: cutlass.Constexpr,
    plan: cutlass.Constexpr,
    route_capacity: cutlass.Constexpr,
):
    decode_commit_kernel(
        codes,
        scales,
        key,
        seed_b,
        roots,
        root_codes,
        root_scales,
        a_keys,
        stats,
        counter,
        routing,
        route_blobs,
        route_words,
        route_ws,
        codes_leaves,
        scales_leaves,
        p_a,
        plan,
        route_capacity,
    ).launch(
        grid=[
            route_ctas(route_capacity, plan.leaf_bytes)
            + grid_ctas(plan, codes_leaves, scales_leaves),
            1,
            1,
        ],
        block=[THREADS_PER_CTA, 1, 1],
        stream=stream,
    )


@single_flight_compile
def _compile_decode(
    capability: tuple, m: int, k: int, p_a: tuple[int, ...], moe: bool, route_capacity: int = 0
):
    """``capability`` keys the cache per device family (as ``_compile_finalize``
    does): a module built for one family must not serve a device of the other
    on a mixed-GPU host. ``moe`` adds the ``HR || HO`` input and seedA block;
    ``route_capacity`` the routing role that writes it."""

    def fake(dtype, size, alignment=1):
        return make_fake_tensor(dtype, (size,), leading_dim=0, divisibility=alignment)

    plan = leaf_plan(m, k)
    codes_leaves, scales_leaves = plane_leaf_counts(m, k, plan.leaf_bytes)
    return cute.compile(
        _decode_launch,
        fake(cutlass.Uint8, cute.sym_int64(), 16),
        fake(cutlass.Uint8, cute.sym_int64(), 16),
        fake(cutlass.Int32, 8),
        fake(cutlass.Uint32, 8),
        fake(cutlass.Int32, cute.sym_int64()),
        fake(cutlass.Uint32, 8),
        fake(cutlass.Uint32, 8),
        fake(cutlass.Uint32, A_KEYS_BYTES // 4),
        fake(cutlass.Float32, cute.sym_int64(), 2),
        fake(cutlass.Int32, 1),
        fake(cutlass.Uint32, ROUTING_COMMITMENTS_BYTES // 4) if moe else None,
        fake(cutlass.Int32, ROUTE_BLOBS * route_capacity) if route_capacity else None,
        fake(cutlass.Int32, ROUTE_BLOBS) if route_capacity else None,
        fake(cutlass.Int32, route_workspace_words(route_capacity, plan.leaf_bytes), 4)
        if route_capacity
        else None,
        make_fake_stream(),
        codes_leaves=codes_leaves,
        scales_leaves=scales_leaves,
        p_a=p_a,
        plan=plan,
        route_capacity=route_capacity,
        options="--enable-tvm-ffi",
    )


def decode_commit_launch(
    codes: torch.Tensor,
    scales: torch.Tensor,
    key: torch.Tensor,
    seed_b: torch.Tensor,
    root_codes: torch.Tensor,
    root_scales: torch.Tensor,
    roots: torch.Tensor,
    a_keys: torch.Tensor,
    stats: torch.Tensor,
    counter: torch.Tensor,
    p_a: tuple[int, ...],
    routing_commitments: torch.Tensor | None = None,
    route: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """One decode commitment launch. With ``route`` = ``(blobs, words,
    workspace)`` the same grid also hashes the routing blobs (``(2,
    capacity)`` int32, device prefix lengths ``words`` ``(2,)`` int32) into
    ``routing_commitments`` (``HR || HO``, as ``tensor_hash_prefix`` hashes
    them at the launch's leaf) before the finalize binds it; ``workspace`` is
    ``route_workspace_words`` int32 words, zero before its first use."""
    route_capacity = 0 if route is None else route[0].shape[1]
    # The finalize reads four pA words; shorter encodings are zero-padded.
    p_a = tuple(p_a) + (0,) * (4 - len(p_a))
    _compile_decode(
        torch.cuda.get_device_capability(codes.device),
        *codes.shape,
        p_a,
        routing_commitments is not None,
        route_capacity,
    )(
        codes.view(torch.uint8).reshape(-1),
        scales.view(torch.uint8).reshape(-1),
        key.view(torch.int32),
        seed_b.view(torch.uint32),
        roots.view(torch.int32),
        root_codes.view(torch.uint32),
        root_scales.view(torch.uint32),
        a_keys.view(torch.uint32),
        stats,
        counter,
        None if routing_commitments is None else routing_commitments.view(torch.uint32),
        *((None, None, None) if route is None else (route[0].reshape(-1), route[1], route[2])),
        get_stream(codes.device.index or 0),
    )
