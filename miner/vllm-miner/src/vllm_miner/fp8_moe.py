"""Block-FP8 MoE layers served from their published B', under gathered expert parallelism too.

``PearlFp8MoEMethod`` encodes the checkpoint ``w13`` and ``w2`` into a gate/up and a
down-projection (B2') state at load, serves every forward from their published B', mines
decode forwards in FULL graphs through LPS launches (:mod:`.lps`) and prefill-size forwards
through gathered-row launches.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, override

import torch
from miner_utils import get_logger
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from vllm.model_executor.utils import is_weights_pre_processed

from . import graph_replay
from .capture import cuda_device_index
from .graph_config import GRAPH_REPLAY
from .moe import MoeRouting, combine_local_rows, route_local_tokens
from .state import LayerState, can_mine_layer, create_layer_state, register_state, unregister_state

if TYPE_CHECKING:
    from .lps import CapturedLps
    from .pipeline import MoeOutput, PlanesInput

_LOGGER = get_logger("vllm.pearl_miner")
_AG_RS_BACKEND = "allgather_reducescatter"
# Modular block-FP8 backends, in preference order. The delegate's own pick on Blackwell (FlashInfer
# TRT-LLM) is monolithic: it routes inside its kernel, so the mined path never sees the
# ``topk_ids`` it routes over. FlashInfer CUTLASS has no SM100 block-FP8 kernel.
_MODULAR_BACKENDS = ("deep_gemm", "triton")
# Rows dequantized at a time when the checkpoint experts are decoded for encoding (a whole
# number of 128-row FP8 blocks): bounds the FP32 transient.
_DECODE_ROWS = 8192


def _parallel_unsupported_reason(parallel: FusedMoEParallelConfig) -> str | None:
    """Why this deployment's MoE parallelism cannot serve block-FP8 experts from B', or None."""
    if not parallel.use_ep:
        # Without EP the experts are TP-sharded across the DP ranks and the kernel's
        # all-gather / reduce-scatter runs inside ``apply``, which the B' serve skips.
        return "data parallelism without expert parallelism" if parallel.dp_size > 1 else None
    # The unmined B' serve gathers through the EP group's all-gather / reduce-scatter, which only
    # this all2all backend implements.
    if parallel.use_all2all_kernels and parallel.all2all_backend != _AG_RS_BACKEND:
        return f"all2all backend {parallel.all2all_backend!r} (mining needs {_AG_RS_BACKEND!r})"
    if parallel.enable_eplb:
        return "expert load balancing (rebalances the stacked weight under the mining state)"
    if parallel.pcp_size > 1:
        return "prefill context parallelism"
    if parallel.is_sequence_parallel:
        return "sequence parallelism"
    return None


def _has_zero_experts() -> bool:
    """Whether the model routes to zero experts (LongCat-Flash): vLLM passes each zero-expert
    pick as expert 0 at weight 0, so real router rows would repeat an expert."""
    vllm_config = get_current_vllm_config_or_none()
    model_config = vllm_config.model_config if vllm_config is not None else None
    hf_config = model_config.hf_text_config if model_config is not None else None
    return getattr(hf_config, "zero_expert_type", None) is not None


def _config_unsupported_reason(layer: RoutedExperts) -> str | None:
    """Why this layer's configuration cannot mine, or None: what the config shows before the
    method is built."""
    from .vllm_pearl_config import moe_kernel_unsupported_reason

    moe = layer.moe_config
    reason = moe_kernel_unsupported_reason(moe) or _parallel_unsupported_reason(
        moe.moe_parallel_config
    )
    if reason is None and getattr(layer, "apply_router_weight_on_input", False):
        reason = "router weights applied on the input"
    if reason is None and _has_zero_experts():
        reason = "zero experts"
    graph_replay.detect_graph_capture()
    if reason is None and not graph_replay.enabled():
        # Block-FP8 experts mine and serve from B' only inside captured graphs.
        reason = "no mining in CUDA graphs (eager serving)"
    return reason


def _expert_slot_map(layer: torch.nn.Module) -> torch.Tensor | None:
    """vLLM's physical-slot -> local-slot map, before any kernel re-layout."""
    manager = getattr(layer, "expert_map_manager", None)
    return manager.expert_map if manager is not None else getattr(layer, "_expert_map", None)


def _ep_all_true(flags: tuple[bool, ...]) -> tuple[bool, ...]:
    """Per flag, whether it holds on every rank of the EP group: one all-reduce on the
    group's CPU process group (never on the device: a vote may run inside a capture)."""
    ep = get_ep_group()
    if ep.world_size <= 1:
        return flags
    if not isinstance(ep.cpu_group, torch.distributed.ProcessGroup):
        raise RuntimeError("pearl: the EP group has no CPU process group to vote on")
    agreed = torch.tensor(flags, dtype=torch.int32)
    torch.distributed.all_reduce(agreed, op=torch.distributed.ReduceOp.MIN, group=ep.cpu_group)
    return tuple(bool(flag) for flag in agreed.tolist())


def _gathered_tokens(m_local: int) -> int:
    """The EP group's token count after the unmined B' serve's all-gather."""
    dp_metadata = get_forward_context().dp_metadata
    sizes = None if dp_metadata is None else dp_metadata.get_chunk_sizes_across_dp_rank()
    return m_local if sizes is None else int(sum(sizes))


def _prefill_rows_forward(gathered_tokens: int) -> bool:
    """Whether a released layer's forward mines its gathered real rows: recorded into a
    graph capture inside the miner's window (any mode: vLLM's V2 runner replays prefill
    steps in PIECEWISE graphs) of at least ``GRAPH_REPLAY.moe_rows_min_tokens`` gathered
    rows. Decode-size graphs never reach the floor."""
    return (
        gathered_tokens >= GRAPH_REPLAY.moe_rows_min_tokens
        and torch.cuda.is_current_stream_capturing()
        and graph_replay.in_capture_window()
    )


def _drop_padding_routes(
    topk_ids: torch.Tensor, gathered_tokens: int, is_sequence_parallel: bool
) -> torch.Tensor:
    """``topk_ids`` with vLLM's padding rows (``get_moe_padding_mask``) routed nowhere (id -1)
    when the captured LPS launch takes the 512-row in-GEMM route; otherwise ``topk_ids``.

    Unmasked padding rows route identically and can overflow an expert's block, dropping real
    routes; their outputs are discarded. Unchanged under sequence parallelism."""
    from pearl_gemm.grouped_mixed_gemm import ROUTE_MAX_ROWS

    from .lps import PAD_ROWS

    if is_sequence_parallel or not PAD_ROWS < gathered_tokens <= ROUTE_MAX_ROWS:
        return topk_ids
    from vllm.model_executor.layers.fused_moe.router import base_router

    is_padding = base_router.get_moe_padding_mask(topk_ids.shape[0])
    if is_padding is None or is_padding.shape[0] != topk_ids.shape[0]:
        return topk_ids
    return topk_ids.masked_fill(is_padding.unsqueeze(1), -1)


def _serve_spans(m_tokens: int) -> list[slice]:
    """Split ``m_tokens`` into near-equal spans capped at the largest graph bucket."""
    limit = max(GRAPH_REPLAY.buckets)
    if m_tokens <= limit:
        return [slice(0, m_tokens)]
    count = -(-m_tokens // limit)
    size = -(-m_tokens // count)
    return [slice(start, min(start + size, m_tokens)) for start in range(0, m_tokens, size)]


def _serve_rows(
    up: LayerState,
    down: LayerState,
    a_prime: torch.Tensor,
    x_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    local_ids: torch.Tensor,
    activation: Callable[[torch.Tensor, MoeRouting], torch.Tensor],
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The unmined layer output of per-token FP8 rows (``x_scale`` their scale; router ids
    mapped onto ``up``'s stack, ``>= up.experts`` dropped) from the published B' of the gate/up
    state ``up`` and its B2' state ``down``, in :func:`_serve_spans`, each combined straight
    into its rows of the output (``out`` when given). ``activation`` serves an unfused
    gate/up."""
    m = a_prime.shape[0]
    if out is None:
        out = torch.empty(m, up.k, dtype=torch.bfloat16, device=a_prime.device)
    for span in _serve_spans(m):
        _serve_span(
            up,
            down,
            a_prime[span],
            x_scale[span],
            topk_weights[span],
            local_ids[span],
            activation,
            out[span],
        )
    return out


def _serve_span(
    up: LayerState,
    down: LayerState,
    a_prime: torch.Tensor,
    x_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    local_ids: torch.Tensor,
    activation: Callable[[torch.Tensor, MoeRouting], torch.Tensor],
    out: torch.Tensor,
) -> None:
    from .pipeline import pick_bucket
    from .unmined_gemm import peel_unmined, unmined_moe_forward_quantized
    from .w2_lps import serve_down

    m = a_prime.shape[0]
    if m == 0:
        return
    bucket = pick_bucket(m)
    assert bucket is not None  # a span is at most the largest bucket
    # The peel is this rank's: every rank's noise factor differs.
    a_peel, alpha_a = peel_unmined(up, a_prime, x_scale)
    routing = route_local_tokens(local_ids, up.experts)
    gate_up = unmined_moe_forward_quantized(up, a_prime, a_peel, alpha_a, routing, bucket)
    hidden = gate_up if up.swiglu else activation(gate_up, routing)
    rows = serve_down(down, hidden, routing, bucket, global_experts=down.global_experts)
    combine_local_rows(rows, topk_weights, routing, out)


def fp8_moe_method(
    source_config: Fp8Config, layer: RoutedExperts, prefix: str, source_method: Fp8MoEMethod
) -> Fp8MoEMethod:
    """The quant method of a block-FP8 routed-expert layer: :class:`PearlFp8MoEMethod`, or the
    untouched delegate (with its own backend) for a deployment that cannot mine."""
    reason = _config_unsupported_reason(layer)
    if reason is not None:
        _LOGGER.info(f"MoE layer {prefix} not mineable here ({reason}); serving unmined")
        return source_method
    return PearlFp8MoEMethod(source_config, layer, prefix)


class PearlFp8MoEMethod(Fp8MoEMethod):
    """Serves a block-FP8 MoE layer from its published B' (see the module docstring).

    A layer this rank cannot encode keeps the delegate, and the group keeps it unless every
    rank published both B', so a forward dispatches the same format on every rank.
    """

    def __init__(self, quant_config: Fp8Config, layer: RoutedExperts, prefix: str):
        super().__init__(quant_config, layer)
        self.prefix = prefix
        self._state: LayerState | None = None
        self._w2_state: LayerState | None = None
        self._released = False
        # ``_expert_slot_map`` with other ranks' experts replaced by the dropped-route id plus
        # one trailing dropped id (a -1 router id), and the map it was built from.
        self._local_ids: torch.Tensor | None = None
        self._local_ids_source: torch.Tensor | None = None
        # The int32 id map the captured LPS launches route through (``_local_ids``, or the
        # identity without expert parallelism), with every map a captured graph may still
        # read: a graph keeps the address it recorded.
        self._lps_id_map: torch.Tensor | None = None
        self._lps_id_maps: list[torch.Tensor] = []
        # The words of the packed dispatch rows the LPS launch gathers into (None: unpacked).
        self._lps_row_words: int | None = None
        moe = layer.moe_config
        self._unmineable = self._static_unsupported_reason()
        if self.is_monolithic and self._unmineable is None:
            self._unmineable = self._select_modular_backend(quant_config, layer)
        # The fused epilogue implements plain SwiGLU only; a SILU with a model clamp runs
        # through vLLM's configured activation.
        self._fuses_swiglu = (
            moe.activation == MoEActivation.SILU
            and getattr(moe, "swiglu_limit", None) is None
            and getattr(layer, "swiglu_limit", None) is None
        )

    def _static_unsupported_reason(self) -> str | None:
        """Why this layer cannot mine, from what the method knows before its weights load."""
        # Imported here: pearl_gemm queries the device (via quack) at import, and the plugin
        # registers this module before the worker binds its device.
        from pearl_gemm.grouped_fp8_gemm import SCALE_GRANULARITY_MNK
        from pearl_gemm.protocol_constants import SM100_CC_MAJOR

        moe = self.moe
        device = torch.device("cuda", torch.cuda.current_device())
        # The B2' down serve is SM100-only.
        major, minor = torch.cuda.get_device_capability(device)
        if major != SM100_CC_MAJOR:
            return f"block-FP8 down-proj on sm{major}{minor} (SM100 only)"
        block = SCALE_GRANULARITY_MNK[1:]
        if not self.block_quant or tuple(self.weight_block_size) != block:
            return f"weight block size {self.weight_block_size} (B2' down-proj needs {block})"
        # The delegate refines the scales to a finer grid when the TP shard is not a whole
        # number of blocks; the decode reads them at the checkpoint block size.
        if self.weight_scale_refine is not None:
            return f"block scales refined to {self.moe_block_shape} for the TP shard"
        if self.quant_config.activation_scheme != "dynamic":
            return f"{self.quant_config.activation_scheme} activation scales"
        experts, n_e, k = (
            moe.num_local_experts,
            2 * moe.intermediate_size_per_partition,
            moe.hidden_dim,
        )
        if experts < moe.experts_per_token:
            return f"{experts} local experts, fewer than top_k={moe.experts_per_token}"
        if not can_mine_layer(experts * n_e, k, device, experts):
            return f"shape (experts={experts}, n_e={n_e}, k={k})"
        return None

    def _select_modular_backend(self, quant_config: Fp8Config, layer: RoutedExperts) -> str | None:
        """Rebuild the delegate on a modular backend (the B' serve needs the router's ids);
        returns why none fits, or None."""
        moe = layer.moe_config
        requested = moe.moe_backend
        for backend in _MODULAR_BACKENDS:
            moe.moe_backend = backend
            try:
                super().__init__(quant_config, layer)
            except ValueError:
                continue
            if not self.is_monolithic:
                _LOGGER.info(
                    f"MoE layer {self.prefix}: serving unmined forwards with the {backend} "
                    f"FP8 backend ({requested!r} selects a monolithic kernel)"
                )
                return None
        moe.moe_backend = requested
        super().__init__(quant_config, layer)
        return f"no modular block-FP8 backend (tried {_MODULAR_BACKENDS})"

    @property
    @override
    def supports_internal_mk(self) -> bool:
        """Still true once the delegate is released (``moe_kernel`` is None): the unmined B' serve
        dispatches and combines itself, instead of vLLM's naive DP path."""
        return super().supports_internal_mk or self._released

    def _load_unsupported_reason(self, layer: torch.nn.Module) -> str | None:
        if self._unmineable is not None:
            return self._unmineable
        if is_weights_pre_processed():
            return "pre-processed weights"
        if _expert_slot_map(layer) is not None and not self.moe.moe_parallel_config.use_ep:
            return "expert parallelism"
        return None

    def _uses_ue8m0_weight_requant(self) -> bool:
        """Whether the delegate requantizes the FP32 block scales to UE8M0 in place."""
        from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
        from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

        return (
            getattr(self, "fp8_backend", None)
            in (Fp8MoeBackend.DEEPGEMM, Fp8MoeBackend.BATCHED_DEEPGEMM)
            and is_deep_gemm_e8m0_used()
        )

    def _block(self) -> tuple[int, int]:
        block_n, block_k = (int(dim) for dim in self.weight_block_size)
        return block_n, block_k

    def _served_bf16(self, data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """The ``(experts * rows, cols)`` BF16 of the weight the delegate serves: the
        checkpoint codes and block scales, UE8M0-requantized first exactly as a DeepGEMM
        delegate does in place (on copies: the delegate requantizes its own)."""
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            requant_weight_ue8m0_inplace,
        )

        from .checkpoint_planes import BlockFp8Rows

        data, scale = data.flatten(0, 1), scale.flatten(0, 1)
        if self._uses_ue8m0_weight_requant() and scale.dtype == torch.float32:
            data, scale = data.clone(), scale.clone()
            requant_weight_ue8m0_inplace(data, scale, block_size=self.weight_block_size)
        rows = BlockFp8Rows(data, scale, *self._block())
        out = torch.empty(rows.shape, dtype=torch.bfloat16, device=data.device)
        for start in range(0, rows.shape[0], _DECODE_ROWS):
            out[start : start + _DECODE_ROWS] = rows[start : start + _DECODE_ROWS]
        return out

    def _checkpoint_experts(
        self, layer: torch.nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """This rank's checkpoint experts as BF16 ``(w13, w2)`` rows, decoded before the
        delegate's re-layout: ``(experts * 2I, H)`` (gate rows then up rows per expert) and
        ``(experts * H, I)``."""
        if self._state is not None:
            raise RuntimeError(
                f"pearl: {self.prefix} reloaded weights over a mined FP8 MoE state; restart "
                "the worker (its B' serving state was built from the previous weights)"
            )
        reason = self._load_unsupported_reason(layer)
        if reason is not None:
            _LOGGER.info(f"MoE layer {self.prefix} not mineable here ({reason}); serving unmined")
            return None
        try:
            return (
                self._served_bf16(
                    layer.w13_weight.data, getattr(layer, f"w13_{self.weight_scale_name}").data
                ),
                self._served_bf16(
                    layer.w2_weight.data, getattr(layer, f"w2_{self.weight_scale_name}").data
                ),
            )
        except torch.cuda.OutOfMemoryError as exc:
            _LOGGER.warning(
                f"MoE layer {self.prefix}: its experts do not fit decoded for encoding; "
                f"serving unmined. ({exc})"
            )
            return None

    def _plane_source(
        self, layer: torch.nn.Module, rows_per_expert: int, projs: tuple[str, ...]
    ) -> Any:
        """Re-reader of this rank's stacked ``projs`` checkpoint rows in committed order, for
        proofs under ``MINER_PIN_MINING_JOB``; None keeps the host planes."""
        from pearl_gemm.grouped_fp8_gemm._kernel import SWIGLU_INTERLEAVE

        from .checkpoint_planes import CheckpointExpertRows, local_global_experts
        from .vllm_pearl_config import _checkpoint_plane_source

        experts = local_global_experts(_expert_slot_map(layer), layer.w13_weight.shape[0])
        interleave = SWIGLU_INTERLEAVE if self._fuses_swiglu and len(projs) == 2 else 0
        return _checkpoint_plane_source(
            lambda model, revision: CheckpointExpertRows(
                self.prefix,
                experts,
                rows_per_expert,
                model,
                revision,
                projs=projs,
                block=self._block(),
                ue8m0=self._uses_ue8m0_weight_requant(),
                interleave=interleave,
            )
        )

    def _create_state(self, name: str, weight: torch.Tensor, **kwargs: Any) -> LayerState:
        parallel = self.moe.moe_parallel_config
        state = create_layer_state(
            name,
            weight,
            experts=self.moe.num_local_experts,
            top_k=self.moe.experts_per_token,
            serve_from_published_weights=True,
            global_experts=self.moe.num_experts if parallel.use_ep else None,
            **kwargs,
        )
        try:
            register_state(state)
        except BaseException:
            unregister_state(state)
            raise
        return state

    def _install_states(
        self, layer: torch.nn.Module, experts: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """The gate/up state and the down projection's B2' state (``w2_lps.link``) of the
        ``(w13, w2)`` rows, or neither when either does not fit."""
        w13, w2 = experts
        from .w2_lps import down_name, link

        # A layer's own FP8 activation clamp may be set after the method was constructed.
        self._fuses_swiglu = self._fuses_swiglu and getattr(layer, "swiglu_limit", None) is None
        n_e, hidden = layer.w13_weight.shape[1], layer.w13_weight.shape[2]
        try:
            self._state = self._create_state(
                self.prefix,
                w13,
                swiglu=self._fuses_swiglu,
                plane_source=self._plane_source(layer, n_e, ("gate_proj", "up_proj")),
            )
            self._w2_state = self._create_state(
                down_name(self.prefix),
                w2,
                plane_source=self._plane_source(layer, hidden, ("down_proj",)),
            )
        except torch.cuda.OutOfMemoryError:
            _LOGGER.warning(
                f"Pearl state allocation ran out of memory for {self.prefix}; serving this MoE "
                "layer unmined."
            )
            for state in (self._state, self._w2_state):
                if state is not None:
                    unregister_state(state)
            self._state = self._w2_state = None
            return
        link(self._state, self._w2_state)
        if self.moe.moe_parallel_config.use_ep:
            from .dispatch_pack import row_words

            # vLLM's router weights are FP32.
            self._lps_row_words = row_words(
                self._state.k, self.moe.experts_per_token, torch.float32
            )
            self._map_local_ids(layer)
        else:
            experts = self._state.experts
            # The trailing entry (read for a -1 router id) drops the route.
            self._set_lps_id_map(
                torch.arange(experts + 1, dtype=torch.int32, device=self._state.weight.device)
            )

    @override
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        experts = self._checkpoint_experts(layer)
        if experts is not None:
            # Encoded before the delegate re-lays the checkpoint weights out (in place for
            # some kernels).
            self._install_states(layer, experts)
            del experts
        super().process_weights_after_loading(layer)
        self._release_delegate(layer, self._publish_at_load())

    def _publish_at_load(self) -> bool:
        """Publish both states' B' before the first forward (vLLM's profile run and captures
        serve from it): under ``MINER_PIN_MINING_JOB`` CPU B prepares the pinned job's B and
        evicts the GPU planes. Whether both are published."""
        from .job_prep import publish_serving_weights
        from .vllm_pearl_config import _publish_at_load

        states = (self._state, self._w2_state)
        if any(state is None for state in states):
            return False
        published = True
        for state in states:
            assert state is not None
            _publish_at_load(state)
            published = publish_serving_weights(state) and published
        return published

    def _release_delegate(self, layer: torch.nn.Module, published: bool) -> None:
        """Drop the delegate's FP8 weights once every EP rank serves from both B'.

        Every rank of an EP group calls this for every layer (mineable or not): the group
        releases only when every rank published, so a forward's dispatch format is the same
        on every rank."""
        from . import dispatch_pack

        parallel = self.moe.moe_parallel_config
        if parallel.use_ep:
            (published,) = _ep_all_true((published,))
        if not published:
            return
        assert self._state is not None
        for name in ("w13_weight", "w2_weight"):
            _empty_parameter(layer, name)
        for name in ("w13", "w2"):
            _empty_parameter(layer, f"{name}_{self.weight_scale_name}")
        self._released = True
        self.moe_kernel = None
        device = self._state.weight.device
        if parallel.use_ep:
            top_k = self.moe.experts_per_token
            dispatch_pack.warm(self._state.k, top_k, cuda_device_index(device))
            dispatch_pack.allocate_staging(device, self._state.k, top_k, get_ep_group().world_size)

    def _local_ids_current(self, layer: torch.nn.Module) -> bool:
        """Whether the local id table matches vLLM's expert map, rebuilding it when vLLM
        replaced the map (a new expert placement). Never inside a capture: the graph would
        record the rebuild unrun."""
        if self._local_ids_source is None or _expert_slot_map(layer) is self._local_ids_source:
            return True
        if torch.cuda.is_current_stream_capturing():
            return False
        self._map_local_ids(layer)
        return True

    def _map_local_ids(self, layer: torch.nn.Module) -> None:
        assert self._state is not None
        expert_map = _expert_slot_map(layer)
        dropped = self._state.experts
        local = torch.where(expert_map < 0, dropped, expert_map)
        # A -1 router id (CUDA-graph padding) indexes the last entry: the trailing dropped id,
        # not another expert's.
        self._local_ids = torch.cat((local, local.new_full((1,), dropped))).to(
            self._state.weight.device
        )
        self._local_ids_source = expert_map
        self._set_lps_id_map(self._local_ids.to(torch.int32))

    def _set_lps_id_map(self, id_map: torch.Tensor) -> None:
        from .lps import set_id_map

        assert self._state is not None
        self._lps_id_map = id_map
        self._lps_id_maps.append(id_map)
        set_id_map(self._state, id_map, self._lps_row_words)

    def _to_local(self, topk_ids: torch.Tensor) -> torch.Tensor:
        return topk_ids if self._local_ids is None else self._local_ids[topk_ids]

    @override
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self._released:
            return super().apply(
                layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )
        out = self._forward(layer, x, topk_weights, topk_ids)
        # The runner runs the shared experts itself unless the modular kernel would have
        # run them inside its finalize; mirror that one case so the B' serve drops nothing.
        if shared_experts is not None and self.mk_can_overlap_shared_experts:
            shared_experts(shared_experts_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)
        return out

    def _forward(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """The released layer's output, served from the published B'."""

        if x.dtype != torch.bfloat16:
            raise TypeError(f"Pearl B' MoE serving requires bfloat16 activations, got {x.dtype}")
        if not self._local_ids_current(layer):
            raise RuntimeError(
                f"{self.prefix}: the expert map changed during CUDA graph capture, and the "
                "released delegate leaves no other path to record"
            )
        parallel = self.moe.moe_parallel_config
        gathered = _gathered_tokens(x.shape[0]) if parallel.use_all2all_kernels else x.shape[0]
        if _prefill_rows_forward(gathered):
            out = self._prefill_rows(x, topk_weights, topk_ids, gathered)
            if out is not None:
                return out
        if not parallel.use_all2all_kernels:
            # The runner already gathered ``x`` around ``apply``.
            return self._forward_gathered(x, topk_weights, topk_ids)
        from .dispatch_pack import dispatch_unmined

        ep = get_ep_group()
        is_sp = parallel.is_sequence_parallel
        # The pad chains fork before the all-gather, which then gathers the rows straight
        # into the launch's source.
        captured = self._fork_lps(gathered)
        if captured is not None:
            topk_ids = _drop_padding_routes(topk_ids, gathered, is_sp)
        codes, weights, ids, x_scale = dispatch_unmined(
            ep,
            x,
            topk_weights,
            topk_ids,
            is_sp,
            into=None if captured is None else captured.stage_packed,
        )
        a_prime = codes.view(torch.float8_e4m3fn)
        out = None
        if captured is not None:
            out = self._mine_lps(captured, a_prime, x_scale, weights, ids)
        if out is None:
            out = self._serve(a_prime, x_scale, weights, ids)
        return ep.combine(out, is_sp)

    def _forward_gathered(
        self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> torch.Tensor:
        """The released layer's output for rows the runner already gathered."""
        from .act_quant import quantize_per_token

        captured = self._fork_lps(x.shape[0])
        a_prime, x_scale = quantize_per_token(x.contiguous())
        x_scale = x_scale.reshape(-1)
        out = None
        if captured is not None:
            out = self._mine_lps(captured, a_prime, x_scale, topk_weights, topk_ids)
        if out is None:
            out = self._serve(a_prime, x_scale, topk_weights, topk_ids)
        return out

    def _fork_lps(self, gathered_tokens: int) -> "CapturedLps | None":
        """The decode LPS launch's pad chains forked onto the pad streams, or None (served
        unmined) unless both the gate/up and the down launch can record in this FULL capture."""
        from . import lps, w2_lps
        from .linear_op import captured_moe_admission
        from .pipeline import MoeCapture

        up, down = self._state, self._w2_state
        if (
            not torch.cuda.is_current_stream_capturing()
            or up is None
            or down is None
            or self._lps_id_map is None
            or not lps.supported(up)
        ):
            return None
        admitted = captured_moe_admission(up, gathered_tokens)
        if admitted is None:
            return None
        with down.lock:
            down_ctx = down.job_ctx
        if not down.mineable or down_ctx is None:
            return None
        capture = MoeCapture.primed(up, admitted[1])
        down_capture = MoeCapture.primed(down, down_ctx)
        # The down launch rides on the gate/up's: without it the layer would need the
        # unmined tail over the routed launch rows, which the unmined B' serve replaces.
        if (
            capture is None
            or down_capture is None
            or not w2_lps.is_warm(up)
            or not lps.fits_pad_launch(down_capture, down)
        ):
            return None
        return lps.fork_captured_pad(
            up,
            capture,
            gathered_tokens,
            down_capture=down_capture,
            row_words=self._lps_row_words,
        )

    def _mine_lps(
        self,
        captured: "CapturedLps",
        a_prime: torch.Tensor,
        x_scale: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        """The layer output through the captured LPS gate/up and down launches over the
        gathered unmined rows (router ids through the id map), or None (served unmined)."""
        assert self._lps_id_map is not None
        ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
        launch = captured.mine(a_prime, x_scale, ids, self._lps_id_map)
        if launch is None:
            return None
        out = captured.mine_down(launch, topk_weights)
        assert out is not None, "the down launch was laid out"
        return out

    def _serve(
        self,
        a_prime: torch.Tensor,
        x_scale: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self._state is not None and self._w2_state is not None
        return _serve_rows(
            self._state,
            self._w2_state,
            a_prime,
            x_scale,
            topk_weights,
            self._to_local(topk_ids),
            self._activation,
            out,
        )

    def _prefill_rows(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        gathered_tokens: int,
    ) -> torch.Tensor | None:
        """The layer output of a prefill-size capture with its gathered rows' gate/up mined,
        or None when any rank declines (the caller serves unmined). The group all-gathers each
        rank's committed planes, not BF16 rows."""
        from .linear_op import prepare_moe_planes
        from .pipeline import PlanesInput

        assert self._state is not None
        parallel = self.moe.moe_parallel_config
        launch_rows = min(gathered_tokens, GRAPH_REPLAY.moe_rows_max_bucket)
        planes = prepare_moe_planes(self._state, x, launch_rows)
        if not parallel.use_all2all_kernels:
            return (
                None if planes is None else self._mine_prefill_rows(planes, topk_weights, topk_ids)
            )
        (ready,) = _ep_all_true((planes is not None,))
        if not ready:
            return None
        assert planes is not None
        ep = get_ep_group()
        is_sp = parallel.is_sequence_parallel
        codes, weights, ids, (scales,) = ep.dispatch(
            planes.codes.view(torch.uint8),
            topk_weights,
            topk_ids,
            is_sp,
            extra_tensors=[planes.scales],
        )
        out = self._mine_prefill_rows(PlanesInput(codes.view(torch.int8), scales), weights, ids)
        return ep.combine(out, is_sp)

    def _mine_prefill_rows(
        self, planes: "PlanesInput", topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> torch.Tensor:
        """The gathered rows' layer output, their gate/up mined in launches of at most
        ``GRAPH_REPLAY.moe_rows_max_bucket`` rows (bounding the graph-pool scratch); a span
        the runtime declines serves from B'."""
        from .act_quant import open_rows, quantize_per_token
        from .linear_op import try_mine_moe
        from .pipeline import PlanesInput

        assert self._state is not None
        rows = planes.codes.shape[0]
        local_ids = self._to_local(topk_ids)
        out = torch.empty(rows, self._state.k, dtype=torch.bfloat16, device=planes.codes.device)
        span = GRAPH_REPLAY.moe_rows_max_bucket
        for start in range(0, rows, span):
            part = slice(start, min(start + span, rows))
            chunk = PlanesInput(planes.codes[part], planes.scales[part])
            weights = topk_weights[part]

            def tail(
                gate_up: "MoeOutput", routing: MoeRouting, w=weights, o=out[part]
            ) -> torch.Tensor:
                return self._mined_tail(gate_up, routing, w, o)

            if try_mine_moe(self._state, chunk, local_ids[part], tail) is None:
                opened = open_rows(chunk.codes, chunk.scales).to(torch.bfloat16)
                a_prime, x_scale = quantize_per_token(opened)
                self._serve(a_prime, x_scale.reshape(-1), weights, topk_ids[part], out[part])
        return out

    def _mined_tail(
        self,
        gate_up: "MoeOutput",
        routing: MoeRouting,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """The activation, the B2' down projection and the router-weighted combine of a
        mined gate/up, into (and returning) ``out``."""
        from .pipeline import pick_bucket
        from .w2_lps import serve_down

        down = self._w2_state
        assert self._state is not None and down is not None
        hidden, hidden_scale = gate_up if isinstance(gate_up, tuple) else (gate_up, None)
        if not self._state.swiglu:
            hidden = self._activation(hidden, routing)
        bucket = pick_bucket(topk_weights.shape[0])
        assert bucket is not None  # a launch is at most the largest bucket
        rows = serve_down(
            down,
            hidden,
            routing,
            bucket,
            global_experts=down.global_experts,
            hidden_scale=hidden_scale,
        )
        return combine_local_rows(rows, topk_weights, routing, out)

    def _activation(self, gate_up: torch.Tensor, routing: MoeRouting) -> torch.Tensor:
        """vLLM's configured activation over the routed rows of an unfused gate/up."""
        hidden = torch.empty(
            gate_up.shape[0], gate_up.shape[1] // 2, dtype=gate_up.dtype, device=gate_up.device
        )
        apply_moe_activation(
            self.moe.activation,
            hidden,
            gate_up,
            activation_config=ApplyMoEActivationConfig.from_configs(
                self.moe, self.moe_quant_config
            ),
            valid_token_counts=routing.m_indptr[-1:],
        )
        return hidden


def _empty_parameter(layer: torch.nn.Module, name: str) -> None:
    """Free a delegate parameter's storage while keeping the attribute vLLM reads."""
    param = getattr(layer, name, None)
    if torch.is_tensor(param):
        param.data = torch.empty(0, dtype=param.dtype, device=param.device)
