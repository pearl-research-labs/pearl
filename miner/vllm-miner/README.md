# vLLM - PearlMiner

A vLLM plugin that mines the Pearl FP8/FP10 scheme inside serving forwards on
Hopper GPUs -- SM90 (H100) -- and Blackwell GPUs -- SM100 (B200) and SM120
(RTX PRO 6000, GeForce RTX 50) -- over BF16 or quantized HuggingFace checkpoints.

## How it works

Select the plugin with `--quantization pearl` (BF16 checkpoints carry no
quantization config; the plugin default-constructs). At load time every
supported linear layer is encoded to the schema's committed FP10 planes (one
int8 code per value + one BF16 scale per 8 values) with the reference
`PrequantMatrix.encode`, and an FP8 fallback operand is derived from those
planes. Eligible prefills run the four-op mined pipeline
(`pre_quant -> tensor_hash_plus_stats -> noisy_quant -> mixed_gemm`). Decode,
small batches, capture windows, no-job periods, and mining failures serve
through the FP8 fallback GEMM; startup also remains available on that fallback
when initial B preparation is not yet ready. Excluded and unsupported layers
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
- MoE expert layers (BF16 routed experts, see
  [MoE expert mining](#moe-expert-mining)) mine their first grouped GEMM on
  SM90, SM100 and SM120. MLA `.kv_b_proj` parameters stay on their source scheme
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

A BF16 routed-expert layer (vLLM `RoutedExperts`) is served by
`PearlMoEMethod`, which mines the layer's first grouped GEMM, the fused
gate/up projection `w13`. Its stacked `(E, 2I, H)` weight is committed as one
`(E * 2I, H)` B operand whose expert count is bound into `pB`. A mined forward
commits, seeds and noises the activation once at its token addresses, exactly
like a dense layer; the router's expert ids are then sorted into the canonical
routing table (each expert's tokens ascending), whose keyed roots `HR || HO`
are bound into `noise seedA`. The noised rows are gathered into expert order
and `pearl_gemm.grouped_mixed_gemm` runs every expert's `x_e @ w13_e^T` with
the lottery on an expert-local lattice. The activation, the `w2` grouped GEMM
and the router-weighted combine stay plain PyTorch. A winning tile is opened
from the full committed activation at its routed tokens, plus the routing
witness (`R[w]`'s opening and the offsets), into a cert-v4 MoE proof.

Gates (a layer outside them keeps the engine's own unmined MoE path):

- SM90, SM100 or SM120 with `pearl_gemm.supports_grouped_mixed_gemm`; SM120 runs the
  grouped kernel's static tile schedule.
- Per-expert `n_e = 2I` must be a multiple of the 128-column MoE lottery
  lattice (no lottery tile straddles two experts) and `(n_e, H)` must be a
  mineable dense shape (`H % 512 == 0`, `2048 <= H`).
- BF16 checkpoint experts with an act-and-mul activation; no SwiGLU gate
  parameters, expert biases, shared experts, LoRA, expert parallelism, or
  router weights applied on the input. Quantized expert checkpoints keep
  their source scheme.
- `PearlMoEMethod` forces vLLM's Triton MoE backend for the layer (the
  FlashInfer backends re-lay the expert weights out); ignored but otherwise
  mineable expert layers also take it, unmined.
- BF16 experts mine only on the eager path (`--enforce-eager`): CUDA-graph
  captures and declined forwards (small batches, no job, oversize buckets)
  serve the inherited Triton path. A mined forward is credited with the whole
  lottery tiles of every expert. Block-FP8 routed experts mine inside
  captured graphs instead, under expert parallelism too; see
  [Mining in CUDA graphs](#mining-in-cuda-graphs).

This upcast is **lossy in the sense that it cannot recover what the checkpoint
already discarded**: mining and serving then run over already-quantized
weights. Prefer a dynamic-activation checkpoint; a checkpoint-provided static
activation scale adds a further uniform rounding factor and is warned about
once at load.

### CPU B preparation

A layer's B side is keyed by a complete ancestor header and is reused while
that ancestor stays in the four-header state window; once the window drops
it, the first launch prepares a fresh B on the GPU inline, so every mined
layer pays that preparation on the serving path at once. Instead, a helper process
prepares the fresh B side on the host CPU ahead of time: the committed planes' digest,
the noise lines, and B' and its peel, bit-identical to the GPU chain (the
`pearl_mining` CPU B kernels, AVX-512 where the CPU has it). The next launch of that layer uploads
it in place on the serving stream instead of running the GPU chain; a layer
whose result is not ready in time still prepares inline. The helper maps the
layers' host planes once (about one byte per weight element plus scales) and
returns B' through a few page-locked shared slots, each the size of the
largest mined layer (Hopper and Blackwell commitments).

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
Initial mining readiness and job loss fail open to FP8 serving; a job change
re-prepares each layer's B operands in place on the serving stream the first
time that layer launches under the new job. CUDA ownership failures remain
fail-closed and require worker restart.

Shared miner knobs (`MINER_`-prefixed, `miner_base.settings`): `MINER_NO_MINING`,
`MINER_NO_GATEWAY`, `MINER_SKIP_BLOCK_SUBMISSION`,
`MINER_SUBMISSION_INFLIGHT_LIMIT` (bounded CPU proof/RPC handoffs, default `8`),
and `MINER_PIN_MINING_JOB` (default `false`; see
[Pinned mining job](#pinned-mining-job)).

### Prefill cadence

The plugin makes `vllm_miner.scheduler.StrictCadenceAsyncScheduler` vLLM's
default scheduler (the log names the active one; a `--scheduler-cls` you pass
is kept, and then the rules below are off). With data parallelism and
`--prefill-schedule-interval N`, every prefill runs on a step that is a
multiple of `N`, on all ranks together: a backlog left by the last cadence step
waits for the next one, and a rank with only prefill work runs a dummy step
until then instead of prefilling alone. Without `--prefill-schedule-interval`
(default `1`) scheduling is stock.

## Running the Docker image

```bash
docker run --rm -it --gpus all -p 8000:8000 -p 8337:8337 -p 8339:8339 \
  -e MINER_NO_GATEWAY=0 -e PEARLD_RPC_URL=http://172.17.0.1:44107/ -e HF_TOKEN=<TOKEN> \
  -v /.cache/huggingface:/root/.cache/huggingface --shm-size 8g \
  vllm_miner:latest meta-llama/Llama-3.1-8B-Instruct \
  --quantization pearl --host 0.0.0.0 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.9
```

`--quantization pearl` encodes the mineable layers and every eligible served
forward mines; the container passes `"$@"` through to `vllm serve` unchanged.
Set `MINER_NO_MINING=true` to run serve-only.

### Container lifecycle

The entrypoint starts `pearl-gateway` in the background, waits for its miner
RPC socket, then `exec`s `vllm serve`. vLLM's worker shutdown closes mining
admission, waits for process-local CUDA and continuation memory safety, and
then runs native cleanup. Final hash accounting or an in-flight proof may be
dropped.

### Mining kill switch

`MINER_NO_MINING=true` is the operator kill switch and stops mining
altogether: no request-time mining, no B preparation and no kernel warmup.
Selected layers are still FP10-encoded at load and serve on the FP8 fallback
GEMM.

Notes / constraints:

- With CUDA graphs (vLLM's default `cudagraph_mode`), mining runs only inside
  captured graphs, at the sizes listed under
  [Mining in CUDA graphs](#mining-in-cuda-graphs); every other captured size replays
  the unmined B' fallback. Under `--enforce-eager` the eager request-time path
  below (`PEARL_MIN_MINING_TOKENS`, `PEARL_M_BUCKETS`) applies unchanged.
- TP/DP/EP workers own independent runtime, accounting, winner, and drain
  state. Dense `LinearBase` shards route through Pearl, as do BF16 routed
  experts without expert parallelism and block-FP8 routed experts; other fused
  expert GEMMs remain native.

## Runtime configuration

`RuntimeSettings` reads case-insensitive `PEARL_*` environment variables once
per worker process. These controls configure the launch runtime; the current
schema-mining kernels require SM90, SM100 or SM120 and supported layer shapes.
Unsupported devices or layer shapes stay on the serving fallback.

| Variable | Default | Valid values | Applies to | Effect |
|---|---:|---|---|---|
| `PEARL_IGNORED_LAYERS` | empty | comma-separated exact prefixes or `re:` regular expressions | registration | Excludes matching framework layer prefixes from mining. |
| `PEARL_MIN_MINING_TOKENS` | `1024` | integer `>= 4` | request-time/busy | Sends smaller serving forwards through the FP8 fallback. |
| `PEARL_M_BUCKETS` | `2048,8192` | non-empty comma-separated positive multiples of 64 | request-time | Bounds compiled kernel variants. Request-time mining uses the smallest fitting bucket and falls back above the largest. |
| `PEARL_WARMUP_COMPILE` | `true` | boolean | startup/job preparation | Compiles every configured pipeline variant off the serving path before mining engages. |
| `PEARL_WINNER_CHECK_INFLIGHT_LIMIT` | `8` | integer `>= 1` | all mining launches | Caps retained launches awaiting event-gated inspection of the persistent hit signal. At the cap, mining is declined and serving falls back. |
| `PEARL_COMPLETION_INFLIGHT_LIMIT` | `8` | integer `1..256` | all mining launches | Caps all event-gated credited launches, including no-gateway launches that retain no winner. At the cap, mining is declined before GPU allocation. Also sizes the mining memory kept off the KV cache (peak reservation scales ~linearly with it); raise only when profiling shows spare memory. |
| `PEARL_OOM_COOLDOWN_S` | `30` | finite float `> 0` | all mining GPU work | Suspends mining device-wide after OOM, then admits exactly one recovery probe; a no-op/stale attempt does not reopen ordinary admission. Serving continues on fallback without cache flush or device synchronization. |
| `PEARL_RECON_CHUNK_ROWS` | `4096` | integer `>= 1` | quantized-checkpoint load | Identity rows fed per delegate `apply` when decoding a quantized weight back to BF16. Bounds the upcast's transient workspace; the free-memory budget check is the real OOM gate, so lower this only for a pathological shape whose per-chunk transient is too large. |
| `PEARL_CPU_B_PREPARE_THREADS` | `8` | integer `>= 1` | job changes | Threads (torch and native kernels) of the helper process that prepares each layer's next B side on the host CPU, before the state window drops the ancestor its current B is keyed by (see [CPU B preparation](#cpu-b-preparation)). Blackwell commitments; other devices keep inline GPU preparation. |
| `PEARL_CPU_B_PREPARE_CPUS` | empty | Linux cpulist, or `auto` | job changes | The CPUs the CPU B helper runs on; empty leaves it on every CPU. `auto` gives each GPU's helper its own share of that GPU's NUMA-local CPUs. A data-parallel group sharing one list deals it evenly by rank. |
| `PEARL_CPU_B_REPLACE_LEAD` | `1` | integer `1..3` | job changes | Tip changes ahead of the state window dropping a layer's B ancestor at which CPU B prepares its replacement: `1` replaces it one tip change early (once per four new parents), `3` on every new parent. |

Every credited launch reports **difficulty-normalized effective work** (`m*n*k`)
to the gateway, so `total_hash`/hashrate is comparable across shapes/`k` and to
network difficulty.

Proof/RPC occupancy intentionally does not gate mining launches:
`MINER_SUBMISSION_INFLIGHT_LIMIT` bounds actual proof work, while the independent
winner/completion limits bound retained launch state. If a rare winner arrives
with every proof slot occupied, its handoff waits up to 30 seconds.

`PEARL_COMPLETION_INFLIGHT_LIMIT` also sizes the mining memory reserved off the
KV cache. The default of `8` keeps enough concurrency to overlap mining with
serving while leaving KV headroom; raise it only after confirming spare device
memory in the startup log's `Reserved ... for bounded Pearl mining work` line.

### Mining in CUDA graphs

When the worker captures CUDA graphs, mining runs only inside captured graphs
and its shapes are constants, not environment variables. Token counts are per
rank; MoE row counts are the rows gathered across the expert-parallel group.
`PEARL_MIN_MINING_TOKENS`, `PEARL_M_BUCKETS` and `PEARL_COMPLETION_INFLIGHT_LIMIT`
configure only the eager path (`--enforce-eager`).

| Value | Hard-wired | Constant |
|---|---|---|
| Decode MoE mining (w13 + w2, FULL graphs) | `64..512` gathered tokens | `GraphReplayConfig.moe_min_tokens`, `.moe_max_bucket` |
| In-GEMM routed rows of a decode launch | `512` | `pearl_gemm.grouped_mixed_gemm.ROUTE_MAX_ROWS` |
| MoE prefill mining (w13 on gathered rows; the down projection is served unmined) | `8192..32768` rows | `GraphReplayConfig.moe_rows_min_tokens`, `.moe_rows_max_bucket` |
| Attention `o_proj` mining (decode serves it from B') | `2048..4096` tokens | `GraphReplayConfig.dense_min_tokens`, `.dense_max_bucket` |
| MTP layer minimum (above the decode cap: the drafter mines in prefill only) | `1024` tokens | `GraphReplayConfig.mtp_min_tokens` |
| Captured launch buckets | `64,128,256,384,512,768,1024,2048,3072,4096,6144,8192,16384,32768` | `GraphReplayConfig.buckets` |
| Graph-step completions in flight | `2` | `GraphReplayConfig.completion_inflight_limit` |
| w2 decode launch schedule | static | `vllm_miner/w2_lps.py` |

`GraphReplayConfig` is in `vllm_miner/graph_config.py`.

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

Example (SM100 request-time mining):

```bash
PEARL_IGNORED_LAYERS='' \
PEARL_MIN_MINING_TOKENS=1024 \
PEARL_M_BUCKETS=2048,8192 \
PEARL_WARMUP_COMPILE=true \
PEARL_WINNER_CHECK_INFLIGHT_LIMIT=8 \
PEARL_COMPLETION_INFLIGHT_LIMIT=8 \
PEARL_OOM_COOLDOWN_S=30 \
PEARL_RECON_CHUNK_ROWS=4096 \
vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization pearl
```

## Running Tests

The suite runs on the B200 GPU CI job. Device-heavy files such as
`tests/test_vllm_adapter.py` and `tests/test_runtime_gpu.py` need an
SM90, SM100 or SM120 GPU; SM90 and SM120 skip the 16x32 lottery cases.

```bash
pytest miner/vllm-miner/tests
```

## Building the Docker Image

```bash
docker buildx build -t vllm_miner . -f miner/vllm-miner/Dockerfile
```
