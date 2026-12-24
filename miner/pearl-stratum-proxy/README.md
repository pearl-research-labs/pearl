# pearl-stratum-proxy

A Stratum v1 proxy for large mining fleets. Gateways connect to it instead of
the pool, and it relays the whole fleet over one pool connection:

```
gateway ─┐
gateway ─┼─ Stratum ─▶ pearl-stratum-proxy ─ Stratum ─▶ pool
gateway ─┘
```

The pool sees one miner: one connection, one payout address, one share stream.
Each gateway sees an ordinary pool and runs unchanged in pool mode.

- Every gateway gets the pool's extranonce1. Pearl's PoW draws fresh random
  matrices per attempt and rolls no nonce, so gateways on the same job never
  overlap. Each gateway's extranonce2 is forwarded unchanged.
- Shares go upstream as `POOL_MINING_ADDRESS.POOL_WORKER`. Shares for an old job are
  answered locally; a gateway that sends `PROXY_MAX_INVALID_SUBMITS`
  malformed messages is dropped locally, not at the pool. A gateway address
  whose shares the pool keeps refusing (`PROXY_MAX_POOL_REJECTS`) is quarantined,
  so one bad rig cannot get the fleet's shared pool connection banned.
- The pool connection opens at startup and reconnects with backoff if it drops.
  If the pool hands out a new extranonce, every gateway is dropped and
  resubscribes.

It is a standalone package: it shares the gateway's Stratum client code through
`miner-utils`, but does not need torch, a node or a GPU.

## Run

```bash
uv sync --package pearl-stratum-proxy
export POOL_STRATUM_URL="stratum+ssl://pool.example.com:3443"
export POOL_MINING_ADDRESS="prl1p..."   # your wallet; the pool pays the whole fleet here
export POOL_WORKER="proxy-01"
export POOL_DIFFICULTY=8192      # start near the fleet's total hashrate
uv run pearl-stratum-proxy
```

Or with Docker, from the repository root:

```bash
docker build -f miner/pearl-stratum-proxy/Dockerfile -t pearl-stratum-proxy .
docker run -p 3333:3333 -p 8340:8340 \
  -e POOL_STRATUM_URL="stratum+ssl://pool.example.com:3443" \
  -e POOL_MINING_ADDRESS="prl1p..." -e POOL_WORKER="proxy-01" \
  -e PROXY_METRICS_BIND_HOST=0.0.0.0 pearl-stratum-proxy
```

Then point each gateway at it, in plaintext, with its own worker name (the
worker labels the proxy's per-worker metrics). Gateways need no wallet
address: the pool pays the proxy's.

```bash
export POOL_STRATUM_URL="stratum+tcp://proxy.lan:3333"
export POOL_WORKER="rig-01"
pearl-gateway start
```

## Configuration

The pool side uses the same `POOL_*` variables as the gateway:

| Variable | Default | Description |
|---|---|---|
| `POOL_STRATUM_URL` | | Pool endpoint, e.g. `stratum+ssl://pool.example.com:3443`. Required. |
| `POOL_MINING_ADDRESS` | | Your wallet's mining address; the pool pays the whole fleet here. Required. |
| `POOL_WORKER` | | Worker name sent to the pool as `POOL_MINING_ADDRESS.POOL_WORKER`. Required. |
| `POOL_PASSWORD` | `x` | Password sent to the pool. |
| `POOL_DIFFICULTY` | | Start share difficulty, sent to the pool as `d=N` in the password. Set it for the whole fleet's hashrate. |
| `POOL_RECONNECT_DELAY_SECONDS` | `1` | First pool reconnect delay; doubles on each failure. |
| `POOL_MAX_RECONNECT_DELAY_SECONDS` | `60` | Cap on the pool reconnect delay. |

The gateway side uses `PROXY_*`:

| Variable | Default | Description |
|---|---|---|
| `PROXY_BIND_HOST` | `0.0.0.0` | Listen address for gateways. |
| `PROXY_BIND_PORT` | `3333` | Listen port for gateways. Plaintext: keep it on the fleet's private network. |
| `PROXY_PASSWORD` | | When set, gateways must use it as `POOL_PASSWORD` (their `d=N` part is ignored). |
| `PROXY_MAX_INVALID_SUBMITS` | `50` | Drop a gateway after this many malformed messages. `0` disables. |
| `PROXY_MAX_POOL_REJECTS` | `20` | Quarantine a gateway address once the pool has refused this many more of its shares than it accepted. Gateways behind one NAT address share the count. `0` disables. |
| `PROXY_QUARANTINE_SECONDS` | `600` | How long a quarantined address is refused. |
| `PROXY_AUTH_TIMEOUT_SECONDS` | `15` | Drop a connection that has not authorized in time. |
| `PROXY_METRICS_PORT` | `8340` | Prometheus `/metrics` port (`pearl_stratum_proxy_*`, per worker). `0` disables. |
| `PROXY_METRICS_BIND_HOST` | `127.0.0.1` | Listen address for `/metrics`. It is unauthenticated: widen it only on a trusted network. |
