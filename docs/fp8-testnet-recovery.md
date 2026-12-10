# FP8 testnet recovery

The updated FP8 verifier requires replacement V4 blocks starting at the existing
activation heights. Blocks through the predecessor stay on the recovered chain.

| Network | Preserved through | First replacement height |
| --- | ---: | ---: |
| Testnet | 67,414 | 67,415 |
| Testnet2 | 150,282 | 150,283 |


| Network | Verified predecessor hash | Old first V4 hash |
| --- | --- | --- |
| Testnet | `e2819ebe9dfa8da0f43f63171da31fd3b00b0807282fbaba0743e8ef4816be74` | `1f6e799e6e50618798eaee715aa969021f69a2b6bee9c037ceb816db21f88923` |
| Testnet2 | `141308b03b9e1778d95441789dcc40619efa83e97438d92d2894cb0d20960be9` | `764f8c01eef28c2df5ee31fe3942b9ed8ac5d5863801fe0bdd40b04310b45b93` |

The predecessor timestamps are 2026-11-17 22:23:57 UTC on Testnet and
2026-11-18 15:25:36 UTC on Testnet2. The planned stock candidate is
`v1.6.1-fp8-testnet-rc.1`, built from verifier commit
`8954be4d5448212b27e725d842eb97b758c63c65`. Replacement hashes will be
published after mining and independent stock-node verification.

## For node and miner operators

Use the stock `pearld` release named in the recovery announcement. Pause
testnet mining and take a consistent backup before changing chain state. The
announcement must provide each network's full predecessor hash, old first V4
block hash or affected branch hashes, and accepted replacement hash. Use the
announcement for the exact verifier and miner artifact revisions.

- When syncing a fresh node from updated peers, check the predecessor and
  replacement hashes at the heights above before resuming use.
- If an existing node has the old branch, isolate it from old peers. Use
  `getblockhash` at both heights and compare the results to the announcement.
  When its active branch contains the announced old block, invalidate that block
  with `invalidateblock <old-first-v4-hash>`. A competing branch can become
  active, so verify the predecessor and check `getchaintips`. If the hashes
  differ from the announcement, keep the backup and use the branch or snapshot
  supplied by the recovery operators.
- Restart on the stock release and connect to updated peers, or submit the
  published replacement block bytes with the stock node's `submitblock` RPC.
  Verify the active hash at the first replacement height before resuming services.
  Miners also need the corresponding FP8 gateway and proof stack.

## Isolated mining canary

Repeat independently for each testnet. The operators producing the first
replacement blocks use this procedure on scratch data. The public release
build uses the ordinary build command without an overlay.

### Prepare two scratch copies

1. Pin the stock verifier revision and its native libraries. Pin a matching
   full miner and solo gateway revision. The miner-side reference is
   [fp8-scheme at 1406165cb](https://github.com/pearl-research-labs/pearl/tree/1406165cbf74f7d90d9fbfb11ee77ebdb4968942).
   Record the binary and image digests. Use GPU hardware supported by that miner.
2. From authenticated node RPC or a trusted snapshot, get the full hashes of
   the predecessor and old first V4 block. Verify the latter's
   `previousblockhash` against the predecessor. Compare the values with a
   second trusted source or independently computed hashes of the serialized
   blocks. Record the original tip, predecessor timestamp and both hashes.
3. Stop the source node before copying its datadir, or use a consistent backup
   or snapshot. Use one local scratch copy to mine and a second to validate
   independently. Keep the original backup untouched. Start a stock node on
   each clone with no public peers. If the old branch is present, invalidate
   the pinned old first V4 hash. Confirm `getbestblock` returns the exact
   predecessor height and hash, including after restarting. Confirm former
   V4 tips are invalid or absent. If another old branch is selected, identify
   its first incompatible block or use a trusted pre-FP8 snapshot. Stop both
   clone processes before proceeding.

### Build and run the temporary canary

Build from the recovery checkout. Use a new scratch output directory and keep
the canary binary out of release artifacts.

~~~sh
task build:pearl
FP8_OVERLAY_DIR="$(mktemp -d)/overlay"
python3 tools/testnet-fp8/build_overlay.py "$FP8_OVERLAY_DIR"
CGO_ENABLED=1 CGO_LDFLAGS_ALLOW='.*zk_pow_ffi.*' \
  go build -tags xmss,zkpow -overlay "$FP8_OVERLAY_DIR/overlay.json" \
  -o "$FP8_OVERLAY_DIR/pearld-fp8-bootstrap" ./node
~~~

Set `FP8_NETWORK` to `testnet` or `testnet2`, `FP8_PARENT` to the verified
predecessor, and `FP8_MINING_COPY` to the stopped mining clone's datadir root.
Set `FP8_CANARY_CONF` to a private config file with fresh `rpcuser` and
`rpcpass` values. Choose an unused RPC port and verify that nothing is listening
on the loopback peer endpoint at port 1. Keep the scratch host isolated from the
public Pearl network.

~~~sh
PEARL_FP8_BOOTSTRAP_PARENT="$FP8_PARENT" \
  "$FP8_OVERLAY_DIR/pearld-fp8-bootstrap" "--$FP8_NETWORK" \
  --configfile="$FP8_CANARY_CONF" --datadir="$FP8_MINING_COPY" \
  --nolisten --nodnsseed --blocksonly --connect=127.0.0.1:1 \
  --rpclisten=127.0.0.1:45107 --notls
~~~

Query `getblocktemplate` on the canary before starting the gateway. Check
height, `previousblockhash`, `requiredcertversion: 4`, `bits: 1b00ffff`,
and four 108-byte `ancestorheaders` in parent-first order. Verify the first
ancestor header hashes to the pinned predecessor. Use an accurate local clock.
The node's template generator uses the later of current time and the parent
timestamp plus one second. Both testnets permit minimum difficulty only when
the template timestamp is strictly more than four hours after the parent.
Consensus rejects timestamps over five minutes in the future.

### Mine, validate and release

1. Start a fresh solo gateway against `http://127.0.0.1:45107`. Set its
   `PEARLD_RPC_USER`, `PEARLD_RPC_PASSWORD`, and a controlled Taproot testnet
   `PEARLD_MINING_ADDRESS`. Unset `POOL_STRATUM_URL`. Use a dedicated
   `MINER_RPC_SOCKET_PATH`. Start the pinned FP8 vLLM miner against that socket
   using `vllm serve Qwen/Qwen3-0.6B --quantization pearl`. Set
   `MINER_NO_GATEWAY=false`, `MINER_NO_MINING=false`, and
   `MINER_SKIP_BLOCK_SUBMISSION=false`. Send long prefills above the configured
   `PEARL_MIN_MINING_TOKENS` threshold. The gateway uses the same template while
   the parent is unchanged. Restart the gateway and refresh its mining job
   before the work becomes 24 hours old.
2. After submission, verify that the canary's best block is the expected V4
   child and save its exact serialized block hex using `getblock <hash> 0`.
   Record network, height, parent, hash, time and digest of the serialized bytes.
   The canary stops serving bootstrap templates when its tip advances.
3. Start the independent clone with the **stock** release and with its active
   tip still pinned to the predecessor. Submit the exact saved hex using
   `submitblock`. Confirm a successful response, an active tip matching the
   recorded candidate hash and height, and persistence after clean restart.
   Keep any failed canary isolated and preserve its proof, logs and scratch
   database for diagnosis.
4. Stage updated testnet peers and public services only after operator sign-off
   on the stock-node results for both networks. Publish the network-specific
   hashes, artifact revisions and rollback instructions. Check that updated
   peers converge, that stock `getblocktemplate` works with a connected peer,
   and that stock verification accepts the next normally mined block. Retire
   the temporary binary and gateway after recovery.

For the raw-block handoff, set each control configuration to the matching
private RPC endpoint and credentials. Read the accepted hash from
`getbestblock` and set `FP8_REPLACEMENT` to that hash. Use stdin to send
large raw blocks through `prlctl`.

~~~sh
bin/prlctl --configfile="$FP8_CANARY_CTL" getblock "$FP8_REPLACEMENT" 0 > replacement.hex
bin/prlctl --configfile="$FP8_STOCK_CTL" submitblock - < replacement.hex
bin/prlctl --configfile="$FP8_STOCK_CTL" getbestblock
~~~

During staged deployment, hold mining and public services at the current gate
if a stock node rejects the block or pins a different tip. Retain the original
snapshots and candidate bytes. Restore a known snapshot to roll back a failed
local rehearsal, then verify its best hash before reconnecting it.

The overlay retains the normal template builder, difficulty rules and
`submitblock` validation. It confines the stale-tip template path to a named
testnet and a single exact predecessor. The builder checks the stock RPC source
layout from this recovery branch before it writes the replacements.
