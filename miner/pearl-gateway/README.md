# Pearl Gateway

A lightweight bridge between a Pearl full node and a local Miner process, providing low-latency work distribution and safe submission of candidate blocks.

## Overview

PearlGateway sits between your Pearl node (e.g., pearld) and a local Miner process, exposing a minimal JSON-RPC surface to the Miner while managing the full Pearl Core RPC dialogue internally.

### Features

- Low-latency work distribution via dedicated memory cache
- Safe block submission with full template management
- JSON-RPC interface with validation using JSON Schema
- Support for Unix Domain Socket and TCP communication
- Configurable refresh intervals and authentication

### Architecture

```
                 Miner Process
             (JSON-RPC via UDS/loopback)

          ▲                        ▼
 getMiningInfo              submitPlainProof(PlainProof)
          │                        │
 ┌────────────────────────────────────────────┐
 │             PearlGateway                   │
 │                                            │
 │ ┌────────────┐   ┌───────────────────────┐ │
 │ │ Miner RPC  │──►│      Work Cache       │ │
 │ │  Server    │   └───────────────────────┘ │
 │ └────────────┘               ▲             │
 │         │                    │             │
 │         ▼                    │             │
 │ ┌───────────────────┐  ┌─────────────────┐ │
 │ │  ProofGenerator   │──►│ Submission Svc │ │
 │ └───────────────────┘  └─────────────────┘ │
 └────────────────────────────────────────────┘
           │ getblocktemplate      │ submitblock
           ▼                       ▲
      PearlNode Client (pearld)
```

### Data Flow

```mermaid
sequenceDiagram
    participant Miner
    participant AsyncLoopManager
    participant Gateway
    participant ProofPool
    participant ProofGenerator
    participant PearlNode

    Miner->>AsyncLoopManager: OpenedBlockInfo (A, B, A_noised, B_noised)
    AsyncLoopManager->>AsyncLoopManager: secondary_testing (uses noised)
    AsyncLoopManager->>AsyncLoopManager: create_proof (uses non-noised A, B)
    AsyncLoopManager->>Gateway: submitPlainProof(base64_string)
    Gateway->>ProofPool: prove(cert_version, header, plain_proof) [worker process]
    ProofPool-->>Gateway: (public_data, proof_data)
    Gateway->>ProofGenerator: build_block(public_data, proof_data, template)
    ProofGenerator-->>Gateway: PearlBlock
    Gateway->>PearlNode: submit block
```

ZK proof generation is CPU-bound and holds the GIL, so it runs in a separate
worker process (the `ProofPool`) rather than on the gateway's event loop; the
loop assembles and submits the block from the returned proof bytes.


### Installation

To install the package from this directory:

```bash
# Standard installation
uv pip install .

# Development installation (includes test dependencies)
uv pip install -e . --group dev
```

The `zk-pow-rust` module will be automatically built and installed from the local `zk-pow` directory.

## Configuration

PearlGateway uses environment variables for configuration with sensible defaults built-in. No configuration file is required.

### Configuration Options

All configuration can be set via environment variables:

**Pearl Node Connection:**
- `PEARLD_RPC_URL` - Pearl node RPC URL
- `PEARLD_RPC_USER` - RPC username (default: `user`)
- `PEARLD_RPC_PASSWORD` - RPC password (default: `pass`)
- `PEARLD_REFRESH_INTERVAL_SECONDS` - Template refresh interval (default: `1`)
- `PEARLD_MINING_ADDRESS` - Taproot address for block rewards (optional, overrides node's mining address)

**Miner RPC Server:**
- `MINER_RPC_TRANSPORT` - Transport type: `uds` or `tcp` (default: `uds`)
- `MINER_RPC_SOCKET_PATH` - Unix socket path (default: `/tmp/pearlgw.sock`)
- `MINER_RPC_PORT` - TCP port for miners (default: `8337`)
- `MINER_RPC_HOST` - TCP host (default: `localhost`)
- `MINER_RPC_MAX_PENDING` - Max proof submissions queued before new ones are
  rejected (positive integer, default: `64`). Bounds gateway memory when miners
  outpace the worker.

**Logging:**
- `LOGGING_LEVEL` - Log level: `debug`, `info`, `warning`, `error` (default: `info`)

**Metrics:**
- `GATEWAY_METRICS_BIND` - Prometheus endpoint address, served at `/metrics` (default: `127.0.0.1:8339`; empty disables it). `/metrics` is unauthenticated, so firewall it if you bind beyond loopback.

| Metric | Type | Description |
|--------|------|-------------|
| `pearl_gateway_total_hash_count_total` | Counter | Difficulty-normalized mining work reported by miners (`m * n * k` per dense launch), in trillions of work units. Work rate per second: `rate(pearl_gateway_total_hash_count_total[5m]) * 1e12`. Approximate: a report whose reply is lost is resent after reconnecting, so it can overcount by one report interval of work |
| `pearl_gateway_connected_miners` | Gauge | Connected miner processes |
| `pearl_gateway_blocks_submitted_total` | Counter | Blocks submitted to the node (shares sent to the pool in pool mode) |
| `pearl_gateway_blocks_accepted_total` | Counter | Blocks (or shares) accepted |
| `pearl_gateway_blocks_rejected_total` | Counter | Blocks rejected by the node (pool share attempts without confirmed acceptance, including timeouts and disconnects) |
| `pearl_gateway_stale_proofs_dropped_total` | Counter | Proofs dropped because their job was no longer current (it changed, or the pool session ended): on arrival, while queued, or (pool mode) during proving |
| `pearl_gateway_proofs_rejected_queue_full_total` | Counter | Proofs for the current job rejected on arrival because the submission queue was full, after queued proofs for previous jobs were evicted. The miner gets a `proof submission queue full` error. A rising value means proofs arrive faster than the gateway processes them. Not included in `pearl_gateway_blocks_rejected_total` or `pearl_gateway_stale_proofs_dropped_total` |
| `pearl_gateway_getblocktemplate_errors_total` | Counter | Failed `getblocktemplate` calls (solo mode) |

The standard `python_*` and `process_*` metrics are exported too.

**Pool Mode:**

Setting `POOL_STRATUM_URL` switches the gateway from solo mode (templates from
pearld, blocks submitted to pearld) to pool mode: it takes work from a Pearl
Stratum v1 pool and sends each proof to the pool as a share. Proving still
happens locally, and the pool receives the ZK certificate. Miners need no
changes: their job target becomes the pool's share target. pearld is not used,
so the `PEARLD_RPC_*` settings are ignored.

- `POOL_STRATUM_URL` - Pool endpoint, e.g. `stratum+ssl://host:3443` (`ssl`/`tls` = TLS, `tcp` = plaintext; port defaults to `3333`)
- `POOL_MINING_ADDRESS` - Your mining address, from your wallet: the pool pays it, and it is sent as the Stratum username (default: `PEARLD_MINING_ADDRESS`). Required by a real pool; leave both unset behind a [pearl-stratum-proxy](../pearl-stratum-proxy/README.md), which pays its own wallet, and the gateway sends just `POOL_WORKER`.
- `POOL_WORKER` - Required. Names this rig on the pool (sent as `address.worker`) and in a proxy's per-worker metrics
- `POOL_PASSWORD` - Stratum password (default: `x`)
- `POOL_DIFFICULTY` - Start share difficulty, a whole number ≥ 1 in the pool's difficulty unit (the one its dashboard shows). Sent as `d=N` appended to the password, e.g. `x;d=128`. Unset: the pool default. The pool then adjusts it.
- `POOL_RECONNECT_DELAY_SECONDS` / `POOL_MAX_RECONNECT_DELAY_SECONDS` - Reconnect backoff (defaults: `1` / `60`)

```bash
export PEARLD_MINING_ADDRESS="prl1p..."
export POOL_STRATUM_URL="stratum+ssl://pool.example.com:3443"
export POOL_WORKER="rig-01"
pearl-gateway start
```

Running many gateways? Point them at a [pearl-stratum-proxy](../pearl-stratum-proxy/README.md)
instead of the pool: it relays the whole fleet over one pool connection.

## Usage

### Starting the Gateway

After installing the package, you can use the `pearl-gateway` command:

```bash
# Start with default configuration
pearl-gateway start

# Start with custom configuration via environment variables
export PEARLD_RPC_URL="https://my-pearl-node:44107"
export PEARLD_RPC_USER="myuser"
export PEARLD_RPC_PASSWORD="mypassword"
export LOGGING_LEVEL="debug"
# Start with a custom mining address (Taproot only)
export PEARLD_MINING_ADDRESS="bc1p5cyxnuxmeuwuvkwfem96lqzszd02n6xdcjrs20cac6yqjjwudpxqkedrcr"
pearl-gateway start

# Enable verbose logging
pearl-gateway start -v
```

### Running Tests

The project uses pytest for testing:

```bash
# Run all tests
pytest
```


