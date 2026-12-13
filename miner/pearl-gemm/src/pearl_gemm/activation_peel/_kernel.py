"""Triton device kernel for ``activation_peel``; the contract is in ``_host.py``."""

import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait


@triton.jit(do_not_specialize=["m"])
def _activation_peel_kernel(
    a_ptr,
    f2_ptr,
    scale_ptr,
    peel_ptr,
    alpha_ptr,
    part_ptr,
    count_ptr,
    m,
    m_pad,
    k,
    k_per_split,
    stride_a,
    stride_scale,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PDL: tl.constexpr = False,
):
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    splits = tl.num_programs(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    live = rows < m
    owned = rows < m_pad
    cols = tl.arange(0, R)
    offs = tl.arange(0, BLOCK_K)

    # This split's slice of A' @ F2^T on the tensor cores (e4m3 x e4m3 -> f32).
    acc = tl.zeros((BLOCK_M, R), dtype=tl.float32)
    k_lo = pid_k * k_per_split
    # int64: a large bucket's m_pad * stride_a can exceed int32.
    a_rows = a_ptr + rows.to(tl.int64)[:, None] * stride_a
    for k0 in range(k_lo, k_lo + k_per_split, BLOCK_K):
        a = tl.load(a_rows + k0 + offs[None, :], mask=live[:, None], other=0.0)
        f = tl.load(f2_ptr + cols[None, :] * k + k0 + offs[:, None])
        # max_num_imprecise_acc=0: on SM90 Triton's FP8 dot otherwise accumulates
        # the whole K in the tensor core's reduced-precision accumulator, and
        # the peel must cancel the noise in B' to fp32 accuracy. No-op elsewhere.
        acc = tl.dot(a, f, acc, max_num_imprecise_acc=0)

    # Each split stores its partial into its own slot; the combine below
    # sums the slots in split order, so the peel is deterministic.
    slot = rows.to(tl.int64)[:, None] * R + cols[None, :]
    tl.store(part_ptr + pid_k.to(tl.int64) * m_pad * R + slot, acc, mask=live[:, None])
    tl.debug_barrier()
    # The last split to arrive for this row tile publishes the peel and
    # alpha_a, and leaves its counter zeroed for the next launch (so graph
    # replays need no host-side reset).
    ticket = tl.atomic_add(count_ptr + pid_m, 1, sem="acq_rel")
    if ticket == splits - 1:
        total = tl.zeros((BLOCK_M, R), dtype=tl.float32)
        for s in range(0, splits):
            # .cg: read the other splits' stores from L2, not a stale L1 line.
            part = part_ptr + s.to(tl.int64) * m_pad * R + slot
            total += tl.load(part, mask=live[:, None], other=0.0, cache_modifier=".cg")
        peel = peel_ptr + rows[:, None] * (2 * R) + cols[None, :]
        tl.store(peel, tl.zeros((BLOCK_M, R), dtype=tl.bfloat16), mask=owned[:, None])
        tl.store(peel + R, total.to(tl.bfloat16), mask=owned[:, None])
        scale = tl.load(scale_ptr + rows * stride_scale, mask=live, other=1.0)
        tl.store(alpha_ptr + rows, tl.where(live, 1.0 / scale, 1.0).to(tl.bfloat16), mask=owned)
        tl.atomic_xchg(count_ptr + pid_m, 0)
