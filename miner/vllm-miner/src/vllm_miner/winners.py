"""Persistent hit-signal decoding and proof handoff."""

import collections
import threading
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from miner_base.async_loop_manager import AsyncLoopManager
from miner_base.block_submission import MoEBlockInfo, OpenedBlockInfo, PrebuiltCommitment
from miner_base.commitment import commit_planes
from miner_base.protocol import a_keys
from miner_utils import get_logger

from .capture import disable_device_mining
from .mining_config import activation_commit_leaf, threshold_bytes_for, tile_indices
from .state import JobContext, LayerState, all_states, lookup_state_by_layer_id

if TYPE_CHECKING:
    from pearl_gemm import Hit, HitSignal

    from .moe import MoeLaunch
    from .pipeline import LeasePool

_LOGGER = get_logger(__name__)
_WINNER_HANDOFF_TIMEOUT_S = 30.0
_hit_path_failures: collections.Counter[tuple[str, str]] = collections.Counter()
_hit_path_failures_lock = threading.Lock()


def record_hit_path_failure(stage: str, exc: BaseException) -> None:
    """Count a hit-path failure whose hit is dropped.

    The first failure of each (stage, exception type) is logged with its
    traceback; repeats log one line with the running count.
    """
    name = type(exc).__name__
    with _hit_path_failures_lock:
        _hit_path_failures[(stage, name)] += 1
        count = _hit_path_failures[(stage, name)]
    logger = _LOGGER.opt(exception=exc) if count == 1 else _LOGGER
    logger.error(f"hit path {stage} failed ({name}: {exc}); hit dropped [count={count}]")


def _matching_context(
    hit: "Hit", state: LayerState, manager: AsyncLoopManager
) -> JobContext | None:
    """The live context a persistent record names, if any. A dense record must
    carry its payload (the tile's committed A rows); an MoE record is
    payload-less by design and opens the launch's retained or frozen planes
    (:meth:`WinnerCheckCallback._moe_planes`)."""
    with state.lock:
        ctx = state.job_ctx
    if ctx is None:
        _LOGGER.info(f"dropping stale winner for {state.layer_name}")
        return None
    if ctx.job != manager.get_mining_job():
        _LOGGER.info(f"dropping winner for replaced job on {state.layer_name}")
        return None
    if (
        (hit.n, hit.k) != (state.lottery_n, state.k)
        or hit.ltile_rows != ctx.config.tile_rows
        or hit.ltile_cols != ctx.config.tile_cols
    ):
        _LOGGER.warning(
            "dropping hit with mismatched layer geometry: "
            f"layer_id={hit.layer_id} dims=({hit.m}, {hit.n}, {hit.k}) "
            f"tile=({hit.tile_row}, {hit.tile_column}) "
            f"ltile=({hit.ltile_rows}, {hit.ltile_cols})"
        )
        return None
    if hit.commitment_hash_B != ctx.seed_b:
        _LOGGER.info(f"dropping stale B seed for {state.layer_name}")
        return None
    if hit.target != threshold_bytes_for(
        ctx.job, state.k, state.lottery_n, device=ctx.config.device
    ):
        _LOGGER.info(f"dropping stale target for {state.layer_name}")
        return None
    if not state.experts and (hit.codes is None or hit.scales is None):
        _LOGGER.warning(f"dropping payload-less hit for {state.layer_name}")
        return None
    if state.experts and hit.group_id >= state.experts:
        _LOGGER.warning(
            f"dropping MoE hit with expert {hit.group_id} outside {state.experts} "
            f"experts for {state.layer_name}"
        )
        return None
    return ctx


@dataclass
class WinnerCheckCallback:
    """Consume at most one record after an admitted launch event completes."""

    signal: "HitSignal"
    leases: "LeasePool"
    manager: AsyncLoopManager
    pow_key_host: torch.Tensor | None = None
    moe: "MoeLaunch | None" = None
    # A captured graph's launches have no per-launch key on the host: the
    # step's check takes any self-contained record, committed at the
    # launch's :func:`activation_commit_leaf`, and the payload-less MoE
    # records, read with the device's MoE freeze slot (their epilogue froze
    # the launch's routing and planes).
    graph: bool = False

    def __post_init__(self) -> None:
        if self.moe is not None and self.pow_key_host is None:
            raise ValueError("an MoE winner check must own its launch's pow_key")
        if self.graph and self.pow_key_host is not None:
            raise ValueError("a graph winner check owns no launch's pow_key")

    def __call__(self) -> None:
        try:
            if self.pow_key_host is None:
                # A key-less take can meet a captured MoE record: pass the
                # freeze slot so one its epilogue has not inspected stays put.
                from . import graph_replay

                hit = self.signal.take_owned_hit(
                    moe_slot=graph_replay.moe_freeze_slot(self.signal.device),
                )
            else:
                hit = self.signal.take_owned_hit(bytes(self.pow_key_host.tolist()))
            if hit is None:
                return
            if not hit.valid:
                _LOGGER.warning("dropping malformed persistent hit record (valid=False)")
                return
            self._handle_hit(hit)
        except Exception as exc:
            from pearl_gemm import HitSignalPoisonedError

            if isinstance(exc, HitSignalPoisonedError):
                disable_mining_after_poisoning(self.signal)
            else:
                _LOGGER.opt(exception=True).warning("persistent winner validation crashed")
        finally:
            self.leases.release()

    def _handle_hit(self, hit: "Hit") -> None:
        try:
            state = lookup_state_by_layer_id(hit.layer_id)
        except RuntimeError:
            _LOGGER.warning(f"dropping hit for unknown layer id {hit.layer_id}")
            return

        ctx = _matching_context(hit, state, self.manager)
        if ctx is None:
            return

        a_rows = tile_indices(ctx.config.tile_rows, hit.tile_row)
        b_rows = tile_indices(ctx.config.tile_cols, hit.tile_column)
        moe_info = None
        if state.experts:
            resolved = self._moe_planes(hit, state, ctx)
            if resolved is None:
                return
            (tokens, m_indptr, codes_cpu, scales_cpu), config, comm_a, expected_key = resolved
            # The record's ``m`` and ``tile_row`` are the winning expert's; the
            # committed A is the launch's full padded activation, and the
            # tile's rows are that expert's tokens at the expert-local rows.
            moe_info = MoEBlockInfo(
                expert_index=hit.group_id,
                inner_a_rows=tuple(a_rows),
                # Slots past the last offset were routed to no expert.
                routing=tuple(tokens[: int(m_indptr[-1])].tolist()),
                offsets=tuple(m_indptr[1:].tolist()),
            )
            expert_rows = moe_info.expert_rows()
            a_rows = [expert_rows[i] for i in a_rows]
            b_rows = [hit.group_id * state.lottery_n + r for r in b_rows]
        else:
            codes_cpu, scales_cpu = hit.codes, hit.scales
            leaf = activation_commit_leaf(hit.m, hit.k, state.weight.device) if self.graph else None
            config, comm_a, expected_key = _a_side_chain(
                ctx, codes_cpu, scales_cpu, leaf=leaf, m=hit.m
            )
            if expected_key != hit.commitment_hash_A:
                _LOGGER.info(f"dropping winner keyed by another header on {state.layer_name}")
                return
        m = hit.m if moe_info is None else codes_cpu.shape[0]

        expert = "" if moe_info is None else f" expert={moe_info.expert_index}"
        _LOGGER.info(
            f"block candidate! layer={state.layer_name} "
            f"tile=({hit.tile_row}, {hit.tile_column}){expert} "
            f"m={m} n={state.n} k={state.k} jackpot_key={expected_key.hex()[:16]}..."
        )

        b_opening = ctx.b_proof.opening()
        opening = OpenedBlockInfo(
            a_row_indices=tuple(a_rows),
            b_column_indices=tuple(b_rows),
            a_codes=codes_cpu,
            a_scales=scales_cpu,
            b_codes=b_opening.codes,
            b_scales=b_opening.scales,
            mining_config=config,
            b_commitment=b_opening.commitment,
            a_commitment=PrebuiltCommitment(comm_a, ctx.key_a),
            b_regenerated=b_opening.regenerated,
            moe=moe_info,
            b_ancestor_header=ctx.b_proof.ancestor_header,
        )
        submitted = ctx.job == self.manager.get_mining_job() and self.manager.handle_submit_block(
            opening,
            ctx.job,
            timeout=_WINNER_HANDOFF_TIMEOUT_S,
        )
        if submitted:
            _LOGGER.info(f"winner handed off for canonical proof validation ({state.layer_name})")
        else:
            _LOGGER.error(
                "validated lottery winner became stale or was not queued for submission "
                f"({state.layer_name})"
            )

    def _moe_planes(self, hit: "Hit", state: LayerState, ctx: JobContext):
        """``((tokens, m_indptr, codes, scales), config, comm_a, jackpot_key)``
        of the MoE launch that produced ``hit``, or None (dropped).

        A graph-replayed launch's routing and planes were frozen into the
        device's slot by its epilogue and read with the record
        (``Hit.moe_launch``); an eager launch's are the ones this callback
        retained. The CPU re-derives the jackpot key from them as a safety
        net: planes that do not reproduce the hit's ``commitment_hash_A``
        never open a proof.
        """
        from .zero_pad import ZERO_PAD_LEAF, stages_layer

        frozen = hit.moe_launch
        if frozen is not None:
            # A record frozen by an epilogue belongs to a graph replay
            # regardless of which callback took it.
            planes = (frozen.tokens, frozen.m_indptr, frozen.codes, frozen.scales)
            commitments = frozen.commitments
            # A layer that stages LPS pad planes may also replay ordinary
            # captured launches (committed at activation_commit_leaf); the
            # frozen record does not say which, so its key picks the leaf.
            m, k = frozen.codes.shape
            leaves: tuple[int | None, ...] = (activation_commit_leaf(m, k, state.weight.device),)
            if stages_layer(state):
                leaves += (ZERO_PAD_LEAF,)
        elif self.moe is not None:
            routing = self.moe.routing
            planes = (
                routing.tokens.cpu(),
                routing.m_indptr.cpu(),
                self.moe.codes.cpu(),
                self.moe.scales.cpu(),
            )
            commitments = bytes(routing.commitments.cpu())
            leaves = (None,)
        elif self.graph:
            _LOGGER.warning(
                f"dropping MoE hit on {state.layer_name}: no epilogue froze its replay's planes"
            )
            return None
        else:
            _LOGGER.warning(
                f"dropping MoE hit on {state.layer_name}: consumed by a callback that "
                "retained no launch"
            )
            return None
        for leaf in leaves:
            config, comm_a, key = _a_side_chain(ctx, planes[2], planes[3], commitments, leaf=leaf)
            if key == hit.commitment_hash_A:
                return planes, config, comm_a, key
        _LOGGER.info(f"dropping MoE winner keyed by another header on {state.layer_name}")
        return None


def _a_side_chain(
    ctx: JobContext,
    codes_cpu: torch.Tensor,
    scales_cpu: torch.Tensor,
    routing_commitments: bytes = b"",
    *,
    leaf: int | None = None,
    m: int | None = None,
):
    """``(config, comm_a, jackpot_key)`` of a launch's committed planes: its
    mining configuration (at ``leaf``, the committed A-tree leaf, when given),
    the A commitment and the jackpot key the GPU finalize derived from it.
    ``m``: the launch's rows (default: the planes')."""
    config = ctx.config if leaf is None else replace(ctx.config, a_chunk_size=leaf)
    comm_a = commit_planes([codes_cpu, scales_cpu], ctx.key_a, config.a_hash_id)
    rows = codes_cpu.shape[0] if m is None else m
    key = a_keys(
        comm_a.digest, ctx.seed_b, ctx.key_a, config.p_a(rows), routing_commitments
    ).jackpot_key
    return config, comm_a, key


def disable_mining_after_poisoning(signal: "HitSignal") -> None:
    reason = "persistent hit signal could not be re-armed"
    disable_device_mining(signal.device, reason)
    for state in all_states():
        if state.weight.device == signal.device:
            state.disable_mining(reason)
    _LOGGER.opt(exception=True).error(
        f"device mining disabled after hit-signal poisoning on {signal.device}"
    )
