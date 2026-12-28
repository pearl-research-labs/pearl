#!/usr/bin/env bash
# Run the SemiAnalysis InferenceX AgentX benchmark against this checkout's vLLM
# plugin while it mines. The server mines the miner's built-in offline job
# (MINER_NO_GATEWAY=true), so no node or gateway is needed; winners are dropped.
# The client is the released agentx-harness, run as InferenceX's standalone
# AgentX guide does (inferencex-e2e/docs/agentx-standalone.md in
# SemiAnalysisAI/InferenceX): its agentx preset fixes the methodology.
#
# Usage, from the repository root:
#   miner/vllm-miner/bench/agentx.sh MODEL [vllm serve args...]
#
# Environment (all optional):
#   CONCURRENCY  sessions replayed at once (default 8)
#   DATASET      AgentX corpus (default semianalysis_cc_traces_weka_062126, the
#                full corpus, whose longest sessions need a 1M context)
#   DURATION     measured seconds (default: the preset's 3600; at least 900)
#   PORT         server port (default 8000)
#   OUT          result directory (default bench-agentx/c<concurrency>-<UTC time>)
#   BOOT_TIMEOUT seconds to wait for the server (default 3600)
#   LMCACHE_L1_GB  start an LMCache multiprocess server with a CPU tier of this
#                many GiB and connect vLLM to it (default: no LMCache)
#   LMCACHE      LMCache release to run (default lmcache==0.5.8)
#   MINER_NO_MINING=true  serves the same setup without mining
#
# Run one concurrency per server start, as InferenceX does. Any MINER_* or
# PEARL_* variable you export reaches the server. agentx-glm53.sh runs this
# with the GLM-5.3 FP8 serving setup.
set -euo pipefail

AGENTX_HARNESS="agentx-harness==1.0.14"

usage() {
    sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
}

[[ $# -ge 1 && $1 != -* ]] || usage
model=$1
shift

concurrency=${CONCURRENCY:-8}
dataset=${DATASET:-semianalysis_cc_traces_weka_062126}
port=${PORT:-8000}
out=${OUT:-bench-agentx/c${concurrency}-$(date -u +%Y%m%dT%H%M%SZ)}
boot_timeout=${BOOT_TIMEOUT:-3600}
url="http://127.0.0.1:$port"

client_args=()
if [[ -n ${DURATION:-} ]]; then
    client_args+=(--benchmark-duration "$DURATION")
fi
for arg in "$@"; do
    if [[ $arg == --trust-remote-code ]]; then
        client_args+=(--tokenizer-trust-remote-code)
    fi
done

mkdir -p "$out"
out=$(cd "$out" && pwd)
echo "model=$model concurrency=$concurrency dataset=$dataset results=$out"
git rev-parse HEAD > "$out/commit" 2>/dev/null || true
printf '%s\n' "$model" "$@" > "$out/serve_args"

server_pid=
lmcache_pid=
stop() {
    local pid=$1
    if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
        kill -INT "$pid" 2>/dev/null || true
        for _ in $(seq 60); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "$pid" 2>/dev/null || true
    fi
}
cleanup() {
    stop "$server_pid"
    stop "$lmcache_pid"
}
trap cleanup EXIT INT TERM

run=(uv run --package vllm-miner)
if [[ -n ${LMCACHE_L1_GB:-} ]]; then
    lmcache=${LMCACHE:-lmcache==0.5.8}
    lmcache_port=$((port + 100))
    lmcache_http_port=$((port + 101))
    # Install LMCache into the plugin's environment without moving any locked
    # package: its protobuf and opentelemetry pins are older than the lock's, so
    # it goes in without dependencies, and then only what it needs and the
    # environment lacks, held at the locked versions. Run without re-syncing.
    py=$("${run[@]}" python -c 'import sys; print(sys.executable)')
    uv pip freeze --python "$py" --exclude-editable | grep -v ' @ ' > "$out/constraints.txt"
    uv pip install -q --python "$py" --no-deps "$lmcache"
    uv pip install -q --python "$py" -c "$out/constraints.txt" aiofile aiofiles \
        cufile-python cupy-cuda13x opentelemetry-exporter-prometheus setuptools-scm \
        sortedcontainers
    run+=(--no-sync)
    # One server holds the CPU tier for every engine; vLLM reaches it over CUDA IPC.
    "${run[@]}" python -m lmcache.cli.main server \
        --port "$lmcache_port" --http-port "$lmcache_http_port" --http-host 127.0.0.1 \
        --l1-size-gb "$LMCACHE_L1_GB" --chunk-size 256 --eviction-policy LRU \
        --max-workers 8 > "$out/lmcache.log" 2>&1 &
    lmcache_pid=$!
    echo "Waiting for LMCache (log: $out/lmcache.log) ..."
    until curl -sf "http://127.0.0.1:$lmcache_http_port/metrics" > /dev/null; do
        if ! kill -0 "$lmcache_pid" 2>/dev/null; then
            echo "LMCache exited during startup; last lines of its log:" >&2
            tail -n 40 "$out/lmcache.log" >&2
            exit 1
        fi
        sleep 2
    done
    kv_transfer='{"kv_connector": "LMCacheMPConnector", "kv_role": "kv_both",'
    kv_transfer+=' "kv_load_failure_policy": "recompute", "kv_connector_extra_config": {'
    kv_transfer+="\"lmcache.mp.port\": $lmcache_port, \"lmcache.mp.use_vmm_api\": false,"
    kv_transfer+=' "lmcache.mp.mq_timeout": 1800, "lmcache.mp.save_decode_cache": true}}'
    set -- "$@" --kv-transfer-config "$kv_transfer"
    printf '%s\n' "$lmcache" "--kv-transfer-config $kv_transfer" >> "$out/serve_args"
fi

MINER_NO_GATEWAY=true MINER_NO_MINING=${MINER_NO_MINING:-false} \
    "${run[@]}" vllm serve "$model" \
    --quantization pearl --host 127.0.0.1 --port "$port" "$@" \
    > "$out/server.log" 2>&1 &
server_pid=$!

echo "Waiting for the server (log: $out/server.log) ..."
deadline=$((SECONDS + boot_timeout))
until curl -sf "$url/health" > /dev/null; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "The server exited during startup; last lines of its log:" >&2
        tail -n 40 "$out/server.log" >&2
        exit 1
    fi
    if ((SECONDS > deadline)); then
        echo "The server was not ready after ${boot_timeout}s" >&2
        exit 1
    fi
    sleep 5
done
echo "Server ready; running AgentX at concurrency $concurrency ..."

uvx --python 3.12 --from "$AGENTX_HARNESS" agentx profile \
    --url "$url" --endpoint /v1/chat/completions \
    --model "$model" --tokenizer "$model" \
    --concurrency "$concurrency" \
    --public-dataset "$dataset" \
    --server-metrics "$url/metrics" \
    --output-artifact-dir "$out/aiperf_artifacts" \
    ${client_args[@]+"${client_args[@]}"} 2>&1 | tee "$out/aiperf.log"

echo "Done. Results: $out/aiperf_artifacts (server log: $out/server.log)"
