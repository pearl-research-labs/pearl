"""vLLM worker extensions for the GLM-5.3 end-to-end test (``worker_extension_cls``).

``MiningCounters`` reads, over ``collective_rpc``, the credit each mined layer
earned from replayed CUDA graphs and the serialized proofs built for found blocks.
With ``PEARL_E2E_ALWAYS_WIN=1``, importing this module in a worker also gives the
offline gateway client an always-win job (every lottery tile wins and the header
nbits admit the jackpot) and turns each found block into a locally built and
verified proof instead of a submission. Like the gateway handoff, the proof is
built off the serving step: building it in the step stalls every DP rank's
collectives past vLLM's RPC timeout. The test process verifies the serialized
proofs after the serving ranks exit.
"""

import collections
import os
import threading
import time
from dataclasses import replace

from miner_base import gateway_client
from miner_base.async_loop_manager import AsyncLoopManager
from miner_base.block_submission import OpenedBlockInfo, create_proof
from pearl_gateway.comm.dataclasses import MiningJob
from pearl_mining import IncompleteBlockHeader
from vllm_miner import pipeline
from vllm_miner.state import lookup_state_by_layer_id

ALWAYS_WIN_ENV = "PEARL_E2E_ALWAYS_WIN"
_MAX_TARGET = (1 << 256) - 1
_EASY_NBITS = 0x207FFFFF
# The always-win lottery still finds dense tiles that the jackpot policy
# filters. Sample more dense tiles so the test can observe an admitted one.
_MAX_PROOFS_PER_KIND = {"dense": 8, "moe": 4}

_PROOF_WAIT_S = 240.0

_proofs: list[dict] = []
_proofs_lock = threading.Lock()
_handed_off: collections.Counter[str] = collections.Counter()
_proof_builders: list[threading.Thread] = []
_replay_credit: collections.Counter[str] = collections.Counter()
_replay_credit_lock = threading.Lock()


def _always_win_job(client: gateway_client.DummyMiningClient) -> MiningJob:
    job = _offline_job(client)
    header = IncompleteBlockHeader.from_bytes(job.incomplete_header_bytes)
    easy = IncompleteBlockHeader(
        version=header.version,
        prev_block=bytes(header.prev_block),
        merkle_root=bytes(header.merkle_root),
        timestamp=header.timestamp,
        nbits=_EASY_NBITS,
    )
    return replace(job, incomplete_header_bytes=bytes(easy.to_bytes()), target=_MAX_TARGET)


def _verify_found_block(
    _manager: AsyncLoopManager,
    opening: OpenedBlockInfo,
    job: MiningJob,
    *,
    timeout: float | None = None,
) -> bool:
    kind = "dense" if opening.moe is None else "moe"
    with _proofs_lock:
        if _handed_off[kind] >= _MAX_PROOFS_PER_KIND[kind]:
            return False
        _handed_off[kind] += 1
        builder = threading.Thread(target=_build_proof, args=(opening, job, kind))
        _proof_builders.append(builder)
    builder.start()
    return True


def _build_proof(opening: OpenedBlockInfo, job: MiningJob, kind: str) -> None:
    header = IncompleteBlockHeader.from_bytes(job.incomplete_header_bytes)
    try:
        encoded = create_proof(opening, header, job.parent_header).to_base64()
        message = ""
    except Exception as exc:
        encoded, message = None, f"proof build failed: {exc!r}"
    with _proofs_lock:
        _proofs.append(
            {
                "header": bytes(header.to_bytes()).hex(),
                "proof": encoded,
                "message": message,
                "kind": kind,
                "regenerated_b": opening.b_regenerated is not None,
                "routed_tokens": 0 if opening.moe is None else len(opening.moe.routing),
                "a_leaf": opening.mining_config.a_chunk_size,
            }
        )


def _credit_by_layer(manifest: tuple[tuple[int, int], ...], job: object) -> int:
    """Credit one replay launch by launch and keep each launch's share under its layer name."""
    total = 0
    for launch in manifest:
        credit = _manifest_credit((launch,), job)
        if credit:
            name = lookup_state_by_layer_id(launch[0]).layer_name
            with _replay_credit_lock:
                _replay_credit[name] += credit
            total += credit
    return total


_manifest_credit = pipeline.replay_manifest_credit
pipeline.replay_manifest_credit = _credit_by_layer


def _step_credit_by_layer(self: pipeline._StepCredit) -> int:
    """Record each layer's share of captured MoE credit from the drained counters."""
    total = _step_credit(self)
    drained = self.moe_rows
    if drained is not None:
        for layer_id, rows in zip(drained.layer_ids, drained.rows.tolist(), strict=True):
            if not rows or layer_id not in drained.creditable:
                continue
            try:
                state = lookup_state_by_layer_id(layer_id)
            except RuntimeError:
                continue
            credit = pipeline.effective_work_per_matmul(
                rows, state.lottery_n, state.k, device=state.committed_device
            )
            with _replay_credit_lock:
                _replay_credit[state.layer_name] += credit
    return total


_step_credit = pipeline._StepCredit.__call__
pipeline._StepCredit.__call__ = _step_credit_by_layer

_offline_job = gateway_client.DummyMiningClient.get_mining_info
if os.environ.get(ALWAYS_WIN_ENV) == "1":
    gateway_client.DummyMiningClient.get_mining_info = _always_win_job
    AsyncLoopManager.handle_submit_block = _verify_found_block


class MiningCounters:
    def pearl_replay_credit(self) -> dict[str, int]:
        with _replay_credit_lock:
            return dict(_replay_credit)

    def pearl_built_proofs(self) -> list[dict]:
        """Return serialized proofs and report builders that exceeded the deadline."""
        with _proofs_lock:
            builders = list(_proof_builders)
        deadline = time.monotonic() + _PROOF_WAIT_S
        for builder in builders:
            builder.join(max(0.0, deadline - time.monotonic()))
        unfinished = sum(builder.is_alive() for builder in builders)
        timed_out = {"message": f"proof not built in {_PROOF_WAIT_S} s"}
        with _proofs_lock:
            built = list(_proofs)
        return built + [timed_out] * unfinished
