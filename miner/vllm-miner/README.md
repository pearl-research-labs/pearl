# vLLM - PearlMiner

A vLLM plugin that mines the Pearl FP8/FP10 scheme inside serving forwards on
Hopper GPUs -- SM90 (H100) -- and Blackwell GPUs -- SM100 (B200) and SM120
(RTX PRO 6000, GeForce RTX 50) -- over BF16 or quantized HuggingFace checkpoints.

## How it works

Select the plugin with `--quantization pearl` (BF16 checkpoints carry no
quantization config; the plugin default-constructs). At load time every
supported linear layer is encoded to the schema's committed FP10 planes (one
int8 code per value + one BF16 scale per 8 values) with the reference
`PrequantMatrix.encode`. Unmined forwards serve from the published B'; an FP8
weight copy derived from the planes serves them instead when mining in graphs
is off, or when a layer's B' cannot be published at load. Mining runs only
inside captured CUDA graphs (see
[Mining in CUDA graphs](#mining-in-cuda-graphs)): an eligible captured launch
records the four-op mined pipeline
(`pre_quant -> tensor_hash_plus_stats -> noisy_quant -> mixed_gemm`), and every
replay mines. Eager forwards, captured sizes outside the mining bounds, no-job
periods, and mining failures serve unmined; startup also remains available
unmined when initial B preparation is not yet ready. Under `--enforce-eager`
(no captured graphs) nothing mines: the worker logs once that mining is
disabled and serves every forward unmined. Excluded and unsupported layers
keep vLLM's unquantized BF16 path. All mined launches share one persistent
`pearl_gemm.HitSignal` per CUDA device; the event-gated consumer atomically
copies and re-arms it before validating a candidate, so the first-wins latch is
reusable across launches.

Lottery candidates are opened from the retained FP10 planes into
certificate-v4 `PlainProofV4` objects and canonically verified. Jackpot-policy-inadmissible candidates are filtered;
admissible proofs are submitted to `pearl-gateway`. B-side per-job preparation runs the GPU chain
(`tensor_hash_plus_stats_b -> noise_lines -> noisy_quant_b`) on the serving stream, with an optional background CPU helper preparing the next B ahead of time.

Capability gates:

- SM90, SM100 and SM120 only: the `pearl` quantization method refuses to load
  on any other GPU. Each worker commits its GPU's device into every job
  (`Device.HOPPER` on SM90, `Device.BLACKWELL` on SM100 and SM120). Hopper
  commits only the 4-row lottery tiles (4x64, 4x128) and SM120 has no kernel
  for the tall 16x32 tile, so on both, layers only that tile can mine (`n` not
  a multiple of 64, or `k > 61440`) keep their original BF16 path. TP, DP,
  and EP workers independently commit and mine each eligible process-local
  dense shard; there is no cross-rank weight reconstruction or proof
  aggregation.
- Dense linear layers: a mined local shard needs `k % 512 == 0`,
  `n % 128 == 0`, and `n, k % 16 == 0` (FP8 fallback alignment). Layers that
  cannot mine on this device/shape keep their original BF16 path.
- MoE expert layers mine only from block-FP8 checkpoints (see
  [MoE expert mining](#moe-expert-mining)); BF16 routed experts keep vLLM's own
  unquantized MoE method. MLA `.kv_b_proj` parameters stay on their source scheme
  because the model reads those weights directly instead of exclusively
  through the linear quantization method.
- The worker subtracts a bounded post-profile allowance for the persistent hit
  signal and one reusable A-side workspace for each runtime CUDA stream that can
  retain an allocator population. The allowance counts one workspace per
  runtime CUDA stream; completion callbacks retain only host continuations.
  Same-stream allocator blocks are ordered and reused. The allowance uses the
  larger of these runtime workspaces and the mutually exclusive
  checkpoint-reload transient.
- Pearl-owned dense operands must remain CUDA-resident after registration.

### Quantized source checkpoints

`--quantization pearl` also accepts a checkpoint that carries its own
`quant_method` — plain `fp8` (block or per-tensor) and `compressed-tensors`
FP8 / NVFP4 / MXFP4. The plugin claims such a checkpoint through
`override_quantization_method` and delegates loading to the matching vLLM quant
method, so the model keeps its compact footprint. Only mineable dense linears
are then decoded back to BF16 through the delegate's own kernels and encoded to
FP10; every other layer — quantized MoE experts, KV cache, embeddings, MLA
`.kv_b_proj`, `PEARL_IGNORED_LAYERS` matches, and unsupported local shards —
keeps the checkpoint's source scheme.

### MoE expert mining

A block-FP8 routed-expert layer (vLLM `RoutedExperts`) is served by
`PearlFp8MoEMethod`, which mines the layer's fused gate/up projection `w13`
(and, at decode, `w2`; see [Mining in CUDA graphs](#mining-in-cuda-graphs)).
The stacked `(E, 2I, H)` weight is committed as one `(E * 2I, H)` B operand
whose expert count is bound into `pB`. A mined forward commits, seeds and
noises the activation once at its token addresses, exactly like a dense layer;
the router's expert ids are then sorted into the canonical routing table (each
expert's tokens ascending), whose keyed roots `HR || HO` are bound into
`noise seedA`. `pearl_gemm.grouped_mixed_gemm` reads the noised rows in
expert order by token index and runs every expert's `x_e @ w13_e^T` with the
lottery on an expert-local lattice. A winning tile is opened from the full
committed activation at its routed tokens, plus the routing witness (`R[w]`'s
opening and the offsets), into a cert-v4 MoE proof.

Gates (a layer outside them keeps the checkpoint's own MoE method):

- SM100, 128x128 weight blocks and dynamic activation scales; the worker must
  capture CUDA graphs (an eager worker keeps the checkpoint method). Expert
  parallelism is supported.
- Per-expert `n_e = 2I` must be a multiple of the 128-column MoE lottery
  lattice (no lottery tile straddles two experts) and `(n_e, H)` must be a
  mineable dense shape (`H % 512 == 0`, `2048 <= H`).
- An act-and-mul activation; no SwiGLU gate parameters, expert biases, LoRA,
  or router weights applied on the input.
- BF16 (unquantized) routed experts are not mined: `pearl` returns no method
  for them, so vLLM serves them with its own `UnquantizedFusedMoEMethod`.

This upcast is **lossy in the sense that it cannot recover what the checkpoint
already discarded**: mining and serving then run over already-quantized
weights. Prefer a dynamic-activation checkpoint; a checkpoint-provided static
activation scale adds a further uniform rounding factor and is warned about
once at load.

### CPU B preparation

A layer's B side is keyed by a complete ancestor header and is reused while
that ancestor stays in the four-header state window. A helper process prepares
each mined layer's next B on the host CPU before its ancestor leaves the window:
the committed planes' digest, the noise lines, and B' and its peel, bit-identical
to the GPU chain (the `pearl_mining` CPU B kernels, AVX-512 where available).
Each result lands in a page-locked shared slot that carries every
`JOB_B_TENSORS` upload (`lottery.py`), sized for the largest mined layer.
The helper's worker thread uploads the slot off the serving path, on a stream of
its own, into one device staging of the same size (reserved off the KV cache with
the rest of the mining memory). Between two steps, `prepare.publish_live_job`
copies a staged result device to device into the layer's steady GPU buffers that
the captured graphs read: on a B200 a 0.8 GiB B copies in about 0.3 ms from the
staging, against about 15 ms from host memory ahead of a serving step. The
staging holds one result, so layers are swapped one at a time. A layer with no
ready result prepares its B on the GPU instead. Layers without host planes
(`MINER_PIN_MINING_JOB`) prepare their B once at load and are not served by
the helper.

`MINER_HOST_PLANES_DIR` keeps the host planes CPU B reads in unnamed files in that
directory (local disk, not tmpfs) instead of anonymous memory. The planes depend only on
the weights, so they are written once at load. They stay in the page cache while memory
is free and are read back from disk otherwise, so they do not take memory from a pinned
host KV cache tier. If the directory cannot hold a plane, that plane stays in memory.

## Installation

The package is a member of the top-level `uv` workspace (see `pyproject.toml`
at the repository root). Install it with `uv sync` from the repository root:

```bash
uv sync --package vllm-miner
```

## Serving

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization pearl ...
```

The authoritative names, defaults, bounds, and example for all `PEARL_*`
execution controls are under [Runtime configuration](#runtime-configuration).
Initial mining readiness and job loss fail open to unmined serving; a job change
re-prepares each mined layer's B operands in place on the serving thread between
two steps. CUDA ownership failures remain
fail-closed and require worker restart.

Shared miner knobs (`MINER_`-prefixed, `miner_base.settings`): `MINER_NO_MINING`,
`MINER_NO_GATEWAY`, `MINER_SKIP_BLOCK_SUBMISSION`,
`MINER_SUBMISSION_INFLIGHT_LIMIT` (bounded CPU proof/RPC handoffs, default `8`),
and `MINER_PIN_MINING_JOB` (default `false`; see
[Pinned mining job](#pinned-mining-job)).

### Prefill cadence

The plugin makes `vllm_miner.plugin.scheduler.StrictCadenceAsyncScheduler` vLLM's
default scheduler (the log names the active one; a `--scheduler-cls` you pass
is kept, and then the rules below are off). With data parallelism and
`--prefill-schedule-interval N`, every prefill runs on a step that is a
multiple of `N`, on all ranks together: a backlog left by the last cadence step
waits for the next one, and a rank with only prefill work runs a dummy step
until then instead of prefilling alone. Without `--prefill-schedule-interval`
(default `1`) scheduling is stock.

## Running the Docker image

```bash
# /metrics is unauthenticated: the image keeps it on loopback, so this binds it
# inside the container and publishes it on the host's loopback only.
docker run --rm -it --gpus all -p 8000:8000 -p 8337:8337 \
  -p 127.0.0.1:8339:8339 -e GATEWAY_METRICS_BIND=0.0.0.0:8339 \
  -e MINER_NO_GATEWAY=0 -e PEARLD_RPC_URL=http://172.17.0.1:44107/ -e HF_TOKEN=<TOKEN> \
  -v /.cache/huggingface:/root/.cache/huggingface --shm-size 8g \
  vllm_miner:latest meta-llama/Llama-3.1-8B-Instruct \
  --quantization pearl --host 0.0.0.0 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.9
```

`--quantization pearl` encodes the mineable layers and every eligible
captured-graph replay mines; the container passes `"$@"` through to `vllm serve` unchanged.
Set `MINER_NO_MINING=true` to run serve-only.

### Container lifecycle

The entrypoint starts `pearl-gateway` in the background, waits for its miner
RPC socket, then `exec`s `vllm serve`. vLLM's worker shutdown closes mining
admission, waits for process-local CUDA and continuation memory safety, and
then runs native cleanup. Final hash accounting or an in-flight proof may be
dropped.

### Kernel compiles at startup

An unquantized mixture-of-experts model on Blackwell makes vLLM compile FlashInfer
kernels at engine startup. The plugin sets `MAX_JOBS`, the number of parallel compilers,
so that they fit in half of the container's memory limit, or of the machine's memory
without one. It assumes that one vLLM server has that memory. If several servers share
a host without memory limits and each has its own FlashInfer cache
(`~/.cache/flashinfer`), set `MAX_JOBS` yourself: the host's memory in GiB, divided by 9
and by the number of servers. For 8 servers on 512 GiB, that is `-e MAX_JOBS=7`.

### Mining kill switch

`MINER_NO_MINING=true` is the operator kill switch and stops mining
altogether: no captured mining, no B preparation and no kernel warmup.
Selected layers are still FP10-encoded at load and serve on the FP8 fallback
GEMM.

Notes / constraints:

- Mining runs only inside captured CUDA graphs (vLLM's default `cudagraph_mode`),
  at the sizes set in [Mining in CUDA graphs](#mining-in-cuda-graphs); every other
  captured size replays the unmined B' fallback. Under `--enforce-eager` (or
  `cudagraph_mode` `NONE`) the worker serves without mining.
- TP/DP/EP workers own independent runtime, accounting, winner, and admission
  state. Dense `LinearBase` shards route through Pearl, as do block-FP8 routed
  experts; other fused expert GEMMs, BF16 routed experts included, remain native.

## Runtime configuration

`RuntimeSettings` reads case-insensitive `PEARL_*` environment variables once
per worker process. These controls configure the launch runtime; the current
schema-mining kernels require SM90, SM100 or SM120 and supported layer shapes.
Unsupported devices or layer shapes stay on the serving fallback.

| Variable | Default | Valid values | Applies to | Effect |
|---|---:|---|---|---|
| `PEARL_IGNORED_LAYERS` | empty | comma-separated exact prefixes or `re:` regular expressions | registration | Excludes matching framework layer prefixes from mining. |
| `PEARL_WINNER_CHECK_INFLIGHT_LIMIT` | `8` | integer `>= 1` | mined graph replays | Caps winner checks awaiting event-gated inspection of the persistent hit signal. At the cap, a step's check falls to a background sweep of the signal. |
| `PEARL_OOM_COOLDOWN_S` | `30` | finite float `> 0` | all mining GPU work | Suspends mining device-wide after OOM, then admits exactly one recovery probe; a no-op/stale attempt does not reopen ordinary admission. Serving continues on fallback without cache flush or device synchronization. |
| `PEARL_RECON_CHUNK_ROWS` | `4096` | integer `>= 1` | quantized-checkpoint load | Identity rows fed per delegate `apply` when decoding a quantized weight back to BF16. Bounds the upcast's transient workspace; the free-memory budget check is the real OOM gate, so lower this only for a pathological shape whose per-chunk transient is too large. |
| `PEARL_CPU_B_PREPARE_THREADS` | `8` | integer `>= 1` | job changes | Threads (torch and native kernels) of the helper process that prepares each layer's next B side on the host CPU, before the state window drops the ancestor its current B is keyed by (see [CPU B preparation](#cpu-b-preparation)). Blackwell commitments; other devices keep inline GPU preparation. |
| `PEARL_CPU_B_PREPARE_CPUS` | empty | Linux cpulist, or `auto` | job changes | The CPUs the CPU B helper runs on; empty leaves it on every CPU. `auto` gives each GPU's helper its own share of that GPU's NUMA-local CPUs. A data-parallel group sharing one list deals it evenly by rank. |
| `PEARL_CPU_B_REPLACE_LEAD` | `1` | integer `1..3` | job changes | Tip changes ahead of the state window dropping a layer's B ancestor at which CPU B prepares its replacement: `1` replaces it one tip change early (once per four new parents), `3` on every new parent. |

`PEARL_MERKLE_BUILD_THREADS` (default `8`, integer, at least `1`) sets how many threads build Merkle trees. The
`pearl_blake3` package reads it, in upper case only, when it builds its first tree of more than one leaf.
`RAYON_NUM_THREADS` doesn't change it.

Every credited launch reports **difficulty-normalized effective work** (`m*n*k`)
to the gateway, so `total_hash`/hashrate is comparable across shapes/`k` and to
network difficulty.

Proof/RPC occupancy intentionally does not gate mining:
`MINER_SUBMISSION_INFLIGHT_LIMIT` bounds actual proof work, while the independent
winner-check limit and the graph-step completions in flight bound retained state.
If a rare winner arrives with every proof slot occupied, its handoff waits up to
30 seconds.

### Mining in CUDA graphs

Mining runs only inside captured CUDA graphs, and its shapes are constants,
not environment variables. Token counts are per rank; MoE row counts are the
rows gathered across the expert-parallel group. A worker that captures no
graphs (`--enforce-eager`) does not mine: it logs once that mining is disabled,
skips B preparation, kernel warmup and the mining memory reserve, and serves
every forward unmined.

What mines in a captured graph:

- Block-FP8 routed experts at decode: w13 and w2, in FULL graphs.
- MoE prefill: w13 on the gathered rows; the down projection is served unmined.
- Attention `o_proj` in prefill-size captures only; decode serves it from B'.
- The MTP layer in prefill only (its minimum is above the decode cap).

The token and row ranges, the captured launch buckets and the graph-step
completions in flight are constants in
`vllm_miner/mining/graphs.py`.

`PEARL_IGNORED_LAYERS` selects the mined layers. For example, to mine only the
routed experts and the attention `o_proj` of every decoder layer:

```bash
PEARL_IGNORED_LAYERS='re:^(?!model\.layers\.[0-9]+\.(?:mlp\.experts|self_attn\.o_proj)$).*'
```

### Pinned mining job

`MINER_PIN_MINING_JOB=true` keeps the first mining job for the life of the
worker: B is prepared once by CPU B at load, the GPU planes are released after
publication, and an opened block's planes are regenerated on the CPU from the
checkpoint rows at proof time. It is a benchmark mode, and the worker logs it: a
pinned miner keeps mining a stale parent. Without it, job changes re-prepare
B as described under [CPU B preparation](#cpu-b-preparation).

`MINER_CPU_B_ONLY=true` follows job changes with the pinned mode's memory
footprint: every mined layer publishes its first B at load and releases its GPU
planes, but keeps its host planes, and CPU B prepares the B of every later job.
Nothing can prepare B on the GPU in this mode, so a layer whose next B is not
ready when its ancestor leaves the window stops mining until it arrives (the
worker logs it once per layer). Use it where the resident GPU planes do not fit
next to the KV cache.

### Worker sleep, wake-up and reload

Level-1 `sleep` is supported: vLLM maps the offloaded weights back at the same
addresses, so captured graphs and published B stay valid. Mining producers are
held from `sleep` until every sleeping tag is awake again, and wake-up checks
that no Pearl tensor moved. Level-2 `sleep` and `reload_weights` rewrite the
weights the mining state was encoded from and are refused while any layer is
registered with Pearl, even with mining disabled, because those layers serve
from the copies encoded at load; restart the worker to serve new weights. A
failed sleep, or a Pearl tensor that moved, disables mining for the process
while serving continues.

Example (SM100):

```bash
PEARL_IGNORED_LAYERS='' \
PEARL_WINNER_CHECK_INFLIGHT_LIMIT=8 \
PEARL_OOM_COOLDOWN_S=30 \
PEARL_RECON_CHUNK_ROWS=4096 \
vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization pearl
```

## Benchmarking with AgentX

`bench/agentx.sh` runs SemiAnalysis InferenceX's AgentX benchmark (393 recorded
Claude Code sessions) against this plugin while it mines. The server mines the
miner's built-in offline job (`MINER_NO_GATEWAY=true`), so no node or gateway is
needed. The client is the released `agentx-harness`, run the way
[InferenceX's standalone AgentX guide](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/agentx-standalone.md)
runs it, so results compare with InferenceX's.

Setup, once per machine (Linux, CUDA 13 driver, B200-class GPUs):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                  # uv
curl --proto '=https' -sSf https://sh.rustup.rs | sh -s -- -y     # Rust, builds py-pearl-mining
git clone https://github.com/pearl-research-labs/pearl.git && cd pearl
uv sync --package vllm-miner                                      # vLLM, torch and the plugin
uvx --from huggingface_hub hf download zai-org/GLM-5.3 \
    --revision aca966e4e02791568aa6a4ced368624b3d897f42           # the model (FP8, about 760 GB)
```

`agentx-harness` and the AgentX corpus need no separate step: the script runs the
pinned harness with `uvx`, and the harness downloads the corpus from Hugging Face
on its first run. Then, from the repository root:

```bash
CONCURRENCY=8 miner/vllm-miner/bench/agentx.sh zai-org/GLM-5.3 \
    --data-parallel-size 8 --enable-expert-parallel
```

Arguments after the model go to `vllm serve`. The corpus is the full one, whose
longest sessions need a 1M context. `DURATION` shortens the one-hour measured
window (at least 900 s). Run one concurrency per server start. Results land in
`bench-agentx/c<concurrency>-<time>/`: the AgentX artifacts under
`aiperf_artifacts/`, the server and LMCache logs and the commit.
`LMCACHE_L1_GB` adds an LMCache multiprocess server with a CPU tier of that many
GiB, and `MINER_NO_MINING=true` serves the same setup without mining.

`bench/agentx-glm53.sh` runs it with a GLM-5.3 FP8 serving setup on one 8xB200
node: DP8 + EP8, a 1M context with the NVFP4 MLA KV cache and
sparse FlashMLA, MTP with 5 draft tokens at a synthetic acceptance length of
3.61, 4096-token steps with the strict-48 prefill cadence, and a 1000 GiB
LMCache tier, mining the routed experts and attention `o_proj` on a pinned job.
For example, mined and unmined at concurrency 32:

```bash
CONCURRENCY=32 DURATION=1800 miner/vllm-miner/bench/agentx-glm53.sh
CONCURRENCY=32 DURATION=1800 MINER_NO_MINING=true miner/vllm-miner/bench/agentx-glm53.sh
```

The offline job never wins the lottery (its target is 1), so mining costs the
same work as on a live chain without opening proofs that could never be
submitted.

### Mining without a pinned job

On a live chain the job changes with every block. To measure that, run without
the pinned job and let the offline job move to a new block on a timer. At this
context length, B for later jobs has to be prepared on the CPU, with its host
planes on local disk:

```bash
CONCURRENCY=32 DURATION=1800 MINER_PIN_MINING_JOB=false MINER_CPU_B_ONLY=true \
    MINER_HOST_PLANES_DIR=/path/to/local/disk MINER_OFFLINE_JOB_ROTATE_S=180 \
    miner/vllm-miner/bench/agentx-glm53.sh
```

The rotating offline jobs form one chain and carry their recent ancestors, as a
live chain does, so each layer prepares its next B before the current one
expires.

### Results

GLM-5.3 FP8 on one 8xB200 node, `agentx-glm53.sh` at concurrency 32 with a
30-minute measured window (`DURATION=1800`):

| Mining | ITL p90 | p90 interactivity | Input tok/s | Output tok/s | Errors |
|---|---|---|---|---|---|
| Off | 14.54 ms | 68.8 | 121,800 | 898 | 0.8% |
| Pinned job | 14.99 ms | 66.7 | 117,450 | 871 | 1.5% |
| Job every 180 s, CPU B | 15.61 ms | 64.1 | 118,245 | 857 | 0.8% |

Interactivity is 1 / ITL in tokens per second per user. One run per row;
identical runs can differ by a few percent.

## Running Tests

The suite runs on the B200 GPU CI job. Device-heavy files such as
`tests/plugin/test_vllm_adapter.py` and `tests/mining/test_runtime_gpu.py` need an
SM90, SM100 or SM120 GPU; SM90 and SM120 skip the 16x32 lottery cases.

```bash
pytest miner/vllm-miner/tests
```

## Building the Docker Image

```bash
docker buildx build -t vllm_miner . -f miner/vllm-miner/Dockerfile
```
