"""Block-FP8 MoE layers served from their published B', under gathered expert parallelism too:
``PearlFp8MoEMethod`` encodes ``w13`` and ``w2`` into a gate/up and a down (B2') state at load,
mines decode forwards through decode pad launches (:mod:`.decode_pad`) and prefill-size
forwards through gathered-row launches."""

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

from ..act_quant import open_rows, quantize_per_token
from ..layer_state import (
    LayerState,
    can_mine_layer,
    create_layer_state,
    register_state,
    unregister_state,
)
from ..mining import graphs
from ..mining.gate import cuda_device_index
from ..mining.linear_op import captured_moe_admission, prepare_moe_planes, try_mine_moe
from ..mining.pipeline import MoeCapture, PlanesInput, pick_bucket
from ..plugin.runtime import all_ranks_agree
from ..serving import peel_unmined, unmined_moe_forward_quantized
from . import decode_pad, ep_dispatch
from .pad_plane import PAD_ROWS
from .routing import MoeRouting, route_local_tokens
from .row_kernels import combine_committed_rows

if TYPE_CHECKING:
    from ..mining.pipeline import MoeOutput

_LOGGER = get_logger("vllm.pearl_miner")
_AG_RS_BACKEND = "allgather_reducescatter"
# Modular block-FP8 backends, in preference order. The delegate's own pick on Blackwell (FlashInfer
# TRT-LLM) is monolithic: it routes inside its kernel, so the mined path never sees the
# ``topk_ids`` it routes over. FlashInfer CUTLASS has no SM100 block-FP8 kernel.
_MODULAR_BACKENDS = ("deep_gemm", "triton")
# Rows decoded at a time for encoding (whole 128-row FP8 blocks): bounds the FP32 transient.
_DECODE_ROWS = 8192


def _parallel_unsupported_reason(parallel: FusedMoEParallelConfig) -> str | None:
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


def _config_unsupported_reason(layer: RoutedExperts) -> str | None:
    """Why this layer cannot mine, from its config alone, or None."""
    from ..plugin.quant_method import moe_kernel_unsupported_reason

    moe = layer.moe_config
    reason = moe_kernel_unsupported_reason(moe) or _parallel_unsupported_reason(
        moe.moe_parallel_config
    )
    if reason is None and getattr(layer, "apply_router_weight_on_input", False):
        reason = "router weights applied on the input"
    # LongCat-Flash's zero-expert picks reach the experts as expert 0 at weight 0, so real
    # router rows would repeat an expert.
    model_config = getattr(get_current_vllm_config_or_none(), "model_config", None)
    hf_config = getattr(model_config, "hf_text_config", None)
    if reason is None and getattr(hf_config, "zero_expert_type", None) is not None:
        reason = "zero experts"
    graphs.detect_graph_capture()
    if reason is None and not graphs.enabled():
        reason = "no mining in CUDA graphs (eager serving)"
    return reason


def _expert_slot_map(layer: torch.nn.Module) -> torch.Tensor | None:
    """vLLM's physical-slot -> local-slot map, before any kernel re-layout."""
    manager = getattr(layer, "expert_map_manager", None)
    return manager.expert_map if manager is not None else getattr(layer, "_expert_map", None)


def _prefill_rows_forward(gathered_tokens: int) -> bool:
    """Whether a released layer's forward mines its gathered rows: at least
    ``graphs.MOE_ROWS_MIN_TOKENS`` of them, recorded in a capture inside the miner's window
    (any graph mode: vLLM's V2 runner replays prefill steps in PIECEWISE graphs)."""
    return (
        gathered_tokens >= graphs.MOE_ROWS_MIN_TOKENS
        and torch.cuda.is_current_stream_capturing()
        and graphs.in_capture_window()
    )


def _drop_padding_routes(
    topk_ids: torch.Tensor, gathered_tokens: int, is_sequence_parallel: bool
) -> torch.Tensor:
    """``topk_ids`` with vLLM's padding rows routed nowhere (id -1) when the decode pad launch
    takes the 512-row in-GEMM route: unmasked, they route identically and can overflow an
    expert's block, dropping real routes. Unchanged under sequence parallelism."""
    from pearl_gemm.grouped_mixed_gemm import ROUTE_MAX_ROWS

    if is_sequence_parallel or not PAD_ROWS < gathered_tokens <= ROUTE_MAX_ROWS:
        return topk_ids
    from vllm.model_executor.layers.fused_moe.router import base_router

    is_padding = base_router.get_moe_padding_mask(topk_ids.shape[0])
    if is_padding is None or is_padding.shape[0] != topk_ids.shape[0]:
        return topk_ids
    return topk_ids.masked_fill(is_padding.unsqueeze(1), -1)


def _serve_spans(m_tokens: int) -> list[slice]:
    """Split ``m_tokens`` into near-equal spans capped at the largest graph bucket."""
    limit = max(graphs.BUCKETS)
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
    """The unmined layer output of per-token FP8 rows from the published B' of ``up`` and
    ``down``, span by span (local ids ``>= up.experts`` are dropped routes)."""
    m = a_prime.shape[0]
    if out is None:
        out = torch.empty(m, up.k, dtype=torch.bfloat16, device=a_prime.device)
    for span in _serve_spans(m):
        rows, weights = a_prime[span], topk_weights[span]
        if rows.shape[0] == 0:
            continue
        # The peel is this rank's: every rank's noise factor differs.
        a_peel, alpha_a = peel_unmined(up, rows, x_scale[span])
        routing = route_local_tokens(local_ids[span], up.experts)
        gate_up = unmined_moe_forward_quantized(
            up, rows, a_peel, alpha_a, routing, _bucket(weights)
        )
        _down_tail(up, down, gate_up, routing, weights, activation, out[span])
    return out


def _bucket(topk_weights: torch.Tensor) -> int:
    bucket = pick_bucket(topk_weights.shape[0])
    assert bucket is not None  # a span or a launch is at most the largest bucket
    return bucket


def _down_tail(
    up: LayerState,
    down: LayerState,
    gate_up: "MoeOutput",
    routing: MoeRouting,
    topk_weights: torch.Tensor,
    activation: Callable[[torch.Tensor, MoeRouting], torch.Tensor],
    out: torch.Tensor,
) -> torch.Tensor:
    """Activation (unfused gate/up only), B2' down projection and router-weighted combine of
    ``gate_up`` into ``out``; a dropped route counts zero."""
    hidden, hidden_scale = gate_up if isinstance(gate_up, tuple) else (gate_up, None)
    if not up.swiglu:
        hidden = activation(hidden, routing)
    rows = decode_pad.serve_down(
        down, hidden, routing, _bucket(topk_weights), hidden_scale=hidden_scale
    )
    assert routing.positions is not None
    return combine_committed_rows(
        rows, routing.positions, topk_weights, routing.m_indptr[-1:], routing.top_k, out=out
    )


def fp8_moe_method(
    source_config: Fp8Config, layer: RoutedExperts, prefix: str, source_method: Fp8MoEMethod
) -> Fp8MoEMethod:
    reason = _config_unsupported_reason(layer)
    if reason is not None:
        _LOGGER.info(f"MoE layer {prefix} not mineable here ({reason}); serving unmined")
        return source_method
    return PearlFp8MoEMethod(source_config, layer, prefix)


class PearlFp8MoEMethod(Fp8MoEMethod):
    """A layer this rank cannot encode keeps the delegate, and the EP group keeps it unless
    every rank published both B', so a forward dispatches the same format on every rank."""

    def __init__(self, quant_config: Fp8Config, layer: RoutedExperts, prefix: str):
        super().__init__(quant_config, layer)
        self.prefix = prefix
        self._state: LayerState | None = None
        self._w2_state: LayerState | None = None
        self._released = False
        # ``_expert_slot_map`` with other ranks' experts (and a trailing entry for a -1
        # router id) mapped to the dropped-route id, and the map it was built from.
        self._local_ids: torch.Tensor | None = None
        self._local_ids_source: torch.Tensor | None = None
        # The int32 id map decode pad launches route through, and every earlier one: a
        # captured graph keeps the address it recorded.
        self._pad_id_map: torch.Tensor | None = None
        self._pad_id_maps: list[torch.Tensor] = []
        # Words of the packed dispatch rows the decode pad launch gathers into (None: unpacked).
        self._pad_row_words: int | None = None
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
        # pearl_gemm queries the device at import: not before the worker binds it.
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
        # The down projection's state is created with the gate/up's: both must fit.
        inter = moe.intermediate_size_per_partition
        if not can_mine_layer(experts * k, inter, device, experts):
            return f"down shape (experts={experts}, n_e={k}, k={inter})"
        return None

    def _select_modular_backend(self, quant_config: Fp8Config, layer: RoutedExperts) -> str | None:
        """Rebuild the delegate on a modular backend (the B' serve needs the router's ids;
        a monolithic kernel routes internally); returns why none fits, or None."""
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

    def _uses_ue8m0_weight_requant(self) -> bool:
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
        """``(experts * rows, cols)`` BF16 of the weight the delegate serves, UE8M0-requantized
        (on copies) exactly as a DeepGEMM delegate does in place."""
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            requant_weight_ue8m0_inplace,
        )

        from ..b_side.proof_rows import BlockFp8Rows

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
        """This rank's checkpoint experts as BF16 ``(experts * 2I, H)`` w13 and
        ``(experts * H, I)`` w2 rows, or None when the layer cannot mine."""
        if self._state is not None:
            raise RuntimeError(
                f"pearl: {self.prefix} reloaded weights over a mined FP8 MoE state; restart "
                "the worker (its B' serving state was built from the previous weights)"
            )
        reason = self._unmineable
        if reason is None and is_weights_pre_processed():
            reason = "pre-processed weights"
        if (
            reason is None
            and _expert_slot_map(layer) is not None
            and not self.moe.moe_parallel_config.use_ep
        ):
            reason = "expert parallelism"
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
        """Re-reader of this rank's ``projs`` checkpoint rows for proofs under
        ``MINER_PIN_MINING_JOB``; None keeps the host planes."""
        from pearl_gemm.grouped_fp8_gemm._kernel import SWIGLU_INTERLEAVE

        from ..b_side.proof_rows import CheckpointExpertRows, local_global_experts
        from ..plugin.quant_method import checkpoint_plane_source

        experts = local_global_experts(_expert_slot_map(layer), layer.w13_weight.shape[0])
        interleave = SWIGLU_INTERLEAVE if self._fuses_swiglu and len(projs) == 2 else 0
        return checkpoint_plane_source(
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
        """The gate/up and the linked down (B2') states, or neither when either does not fit."""
        w13, w2 = experts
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
                decode_pad.down_name(self.prefix),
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
        decode_pad.link(self._state, self._w2_state)
        if self.moe.moe_parallel_config.use_ep:
            # vLLM's router weights are FP32.
            self._pad_row_words = ep_dispatch.row_words(
                self._state.k, self.moe.experts_per_token, torch.float32
            )
            self._map_local_ids(layer)
        else:
            experts = self._state.experts
            # The trailing entry (a -1 router id) drops the route.
            self._set_pad_id_map(
                torch.arange(experts + 1, dtype=torch.int32, device=self._state.weight.device)
            )

    @override
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        experts = self._checkpoint_experts(layer)
        if experts is not None:
            # Before the delegate re-lays the weights out (in place for some kernels).
            self._install_states(layer, experts)
            del experts
        super().process_weights_after_loading(layer)
        self._release_delegate(layer, self._publish_at_load())

    def _publish_at_load(self) -> bool:
        """Publish both states' B' before vLLM's profile run and captures; whether both are."""
        from ..b_side.prepare import publish_serving_weights
        from ..plugin.quant_method import publish_layer_at_load

        if self._state is None or self._w2_state is None:
            return False
        published = True
        for state in (self._state, self._w2_state):
            publish_layer_at_load(state)
            published = publish_serving_weights(state) and published
        return published

    def _release_delegate(self, layer: torch.nn.Module, published: bool) -> None:
        """Drop the delegate's FP8 weights once every EP rank published both B' (every rank
        votes for every layer, mineable or not)."""
        parallel = self.moe.moe_parallel_config
        if parallel.use_ep:
            published = all_ranks_agree(published, get_ep_group())
        if not published:
            return
        assert self._state is not None
        scale = self.weight_scale_name
        for name in ("w13_weight", "w2_weight", f"w13_{scale}", f"w2_{scale}"):
            _empty_parameter(layer, name)
        self._released = True
        self.moe_kernel = None
        device = self._state.weight.device
        if parallel.use_ep:
            top_k = self.moe.experts_per_token
            ep_dispatch.warm(self._state.k, top_k, cuda_device_index(device))
            ep_dispatch.allocate_staging(device, self._state.k, top_k, get_ep_group().world_size)

    def _local_ids_current(self, layer: torch.nn.Module) -> bool:
        """Whether the local id table matches vLLM's expert map, rebuilding it when the map
        was replaced; never inside a capture (the graph would record the rebuild unrun)."""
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
        # A -1 router id (CUDA-graph padding) indexes the trailing dropped id.
        self._local_ids = torch.cat((local, local.new_full((1,), dropped))).to(
            self._state.weight.device
        )
        self._local_ids_source = expert_map
        self._set_pad_id_map(self._local_ids.to(torch.int32))

    def _set_pad_id_map(self, id_map: torch.Tensor) -> None:
        assert self._state is not None
        self._pad_id_map = id_map
        self._pad_id_maps.append(id_map)
        decode_pad.set_id_map(self._state, id_map, self._pad_row_words)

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
        if x.dtype != torch.bfloat16:
            raise TypeError(f"Pearl B' MoE serving requires bfloat16 activations, got {x.dtype}")
        if not self._local_ids_current(layer):
            raise RuntimeError(
                f"{self.prefix}: the expert map changed during CUDA graph capture, and the "
                "released delegate leaves no other path to record"
            )
        parallel = self.moe.moe_parallel_config
        gathered = x.shape[0]
        if parallel.use_all2all_kernels:
            # The token count after the unmined serve's all-gather.
            dp_metadata = get_forward_context().dp_metadata
            sizes = None if dp_metadata is None else dp_metadata.get_chunk_sizes_across_dp_rank()
            gathered = gathered if sizes is None else int(sum(sizes))
        if _prefill_rows_forward(gathered):
            out = self._prefill_rows(x, topk_weights, topk_ids, gathered)
            if out is not None:
                return out
        if not parallel.use_all2all_kernels:
            # The runner already gathered ``x`` around ``apply``.
            captured = self._fork_pad(gathered)
            a_prime, x_scale = quantize_per_token(x.contiguous())
            return self._mine_or_serve(
                captured, a_prime, x_scale.reshape(-1), topk_weights, topk_ids
            )
        ep = get_ep_group()
        is_sp = parallel.is_sequence_parallel
        # The pad chains fork before the all-gather, which gathers the rows straight into
        # the launch's source.
        captured = self._fork_pad(gathered)
        if captured is not None:
            topk_ids = _drop_padding_routes(topk_ids, gathered, is_sp)
        codes, weights, ids, x_scale = ep_dispatch.dispatch_unmined(
            ep,
            x,
            topk_weights,
            topk_ids,
            is_sp,
            into=None if captured is None else captured.stage_packed,
        )
        out = self._mine_or_serve(captured, codes.view(torch.float8_e4m3fn), x_scale, weights, ids)
        return ep.combine(out, is_sp)

    def _fork_pad(self, gathered_tokens: int) -> decode_pad.CapturedGateUp | None:
        """The decode pad launch's pad chains forked onto the pad streams, or None (served
        unmined) unless both the gate/up and the down launch can record in this capture."""
        up, down = self._state, self._w2_state
        assert up is not None and down is not None
        if not torch.cuda.is_current_stream_capturing() or not decode_pad.supported(up):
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
        if capture is None or down_capture is None:
            return None
        return decode_pad.fork_captured_pad(
            up, capture, gathered_tokens, down_capture, row_words=self._pad_row_words
        )

    def _mine_or_serve(
        self,
        captured: decode_pad.CapturedGateUp | None,
        a_prime: torch.Tensor,
        x_scale: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """The layer output through the captured decode pad launches, else served unmined."""
        if captured is not None:
            assert self._pad_id_map is not None
            ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
            launch = captured.mine(a_prime, x_scale, ids, self._pad_id_map)
            if launch is not None:
                return captured.mine_down(launch, topk_weights)
        return self._serve(a_prime, x_scale, topk_weights, topk_ids)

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
        """The output of a prefill-size capture with its gathered rows' gate/up mined, or None
        when any rank declines. The group all-gathers committed planes, not BF16 rows."""
        assert self._state is not None
        parallel = self.moe.moe_parallel_config
        launch_rows = min(gathered_tokens, graphs.MOE_ROWS_MAX_BUCKET)
        planes = prepare_moe_planes(self._state, x, launch_rows)
        if not parallel.use_all2all_kernels:
            return (
                None if planes is None else self._mine_prefill_rows(planes, topk_weights, topk_ids)
            )
        ep = get_ep_group()
        if not all_ranks_agree(planes is not None, ep):
            return None
        assert planes is not None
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
        self, planes: PlanesInput, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> torch.Tensor:
        """The gathered rows' output, gate/up mined in launches of at most
        ``graphs.MOE_ROWS_MAX_BUCKET`` rows; a declined span serves from B'."""
        up, down = self._state, self._w2_state
        assert up is not None and down is not None
        rows = planes.codes.shape[0]
        local_ids = self._to_local(topk_ids)
        out = torch.empty(rows, up.k, dtype=torch.bfloat16, device=planes.codes.device)
        span = graphs.MOE_ROWS_MAX_BUCKET
        for start in range(0, rows, span):
            part = slice(start, min(start + span, rows))
            chunk = PlanesInput(planes.codes[part], planes.scales[part])
            weights = topk_weights[part]

            def tail(
                gate_up: "MoeOutput", routing: MoeRouting, w=weights, o=out[part]
            ) -> torch.Tensor:
                return _down_tail(up, down, gate_up, routing, w, self._activation, o)

            if try_mine_moe(up, chunk, local_ids[part], tail) is None:
                opened = open_rows(chunk.codes, chunk.scales).to(torch.bfloat16)
                a_prime, x_scale = quantize_per_token(opened)
                self._serve(a_prime, x_scale.reshape(-1), weights, topk_ids[part], out[part])
        return out

    def _activation(self, gate_up: torch.Tensor, routing: MoeRouting) -> torch.Tensor:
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
    param = getattr(layer, name, None)
    if torch.is_tensor(param):
        param.data = torch.empty(0, dtype=param.dtype, device=param.device)
