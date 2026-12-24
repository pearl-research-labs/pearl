#!/usr/bin/env bash
# AgentX on GLM-5.3 FP8, one 8xB200 node, with the serving setup the
# pearl-vllm-miner numbers were measured with:
#
# - DP8 + EP8, 1M context, NVFP4 MLA KV cache, sparse FlashMLA attention
# - MTP with 5 draft tokens and a synthetic acceptance length of 3.61
# - 4096-token steps, the plugin's strict-48 prefill cadence
# - an LMCache CPU tier of 1000 GiB
# - mining the routed experts of layers 3-78 and o_proj of layers 0-77 on a
#   pinned job
#
# Usage, from the repository root:
#   CONCURRENCY=32 miner/vllm-miner/bench/agentx-glm53.sh [more vllm serve args...]
#
# MINER_NO_MINING=true serves the same setup without mining. The rest of the
# environment is agentx.sh's.
set -euo pipefail

export LMCACHE_L1_GB=${LMCACHE_L1_GB:-1000}
export MINER_PIN_MINING_JOB=${MINER_PIN_MINING_JOB:-true}
export PEARL_IGNORED_LAYERS=${PEARL_IGNORED_LAYERS-'re:^(?!model\.layers\.(?:(?:[3-9]|[1-6][0-9]|7[0-8])\.mlp\.experts|(?:[0-9]|[1-6][0-9]|7[0-7])\.self_attn\.o_proj)$).*'}
export PYTHONHASHSEED=0
export NCCL_NVLS_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=600

revision=aca966e4e02791568aa6a4ced368624b3d897f42

exec "$(dirname "$0")/agentx.sh" zai-org/GLM-5.3 \
    --revision "$revision" --code-revision "$revision" --tokenizer-revision "$revision" \
    --data-parallel-size 8 --enable-expert-parallel \
    --all2all-backend allgather_reducescatter --kernel-config.moe_backend deep_gemm \
    --max-model-len 1048576 --max-num-seqs 64 --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.97 \
    --kv-cache-dtype nvfp4_ds_mla --block-size 64 --no-enable-extensible-kv-cache \
    --attention-backend FLASHMLA_SPARSE \
    --attention-config '{"indexer_kv_dtype": "mxfp4", "sparse_mla_force_mqa": true}' \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 5, "rejection_sample_method": "synthetic", "synthetic_acceptance_length": 3.61}' \
    --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096], "max_cudagraph_capture_size": 4096}' \
    --async-scheduling --prefill-schedule-interval 48 --api-server-count 8 \
    --language-model-only --enable-prompt-tokens-details \
    --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice \
    "$@"
