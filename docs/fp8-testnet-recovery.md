# FP8 testnet recovery

## For node and miner operators

Upgrade to the stock `pearld` release named in the recovery announcement,
then check the active block at the first replacement height against the
published replacement hash for your network.

- **The replacement hash matches and the tip is advancing.** Recovery is
  complete. Resume your usual node operation. Miners also need the FP8 gateway
  and proof stack named in the announcement.
- **The published old hash is active and your node is archival.** Pause mining,
  isolate the node from old peers, and take a consistent backup. Follow the
  isolated rewind procedure below. Check the exact predecessor before connecting
  to updated peers or submitting the published replacement.
- **The node is pruned, the hash is missing or different, or rewind failed.**
  Start a fresh chain-only sync with a pinned updated peer. Preserve your
  existing wallet and signing state.

If the replacement matches but the tip has stopped advancing, check the node's
updated peers and compare your height and tip with a recovered peer before
resuming dependent services.

## Reference heights and hashes

The updated verifier requires replacement V4 blocks starting at the existing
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
2026-11-18 15:25:36 UTC on Testnet2.

The final candidate is `v1.6.1-fp8-testnet-rc.2`, built from commit
`4d4a3e971fbb56a67c525b47f804c0278b585ca4`. The timed rewinds and private
rehearsals in this guide used `v1.6.1-fp8-testnet-rc.1`, built from
`8954be4d5448212b27e725d842eb97b758c63c65`. Use the canonical replacement
hashes and artifact revisions from the recovery announcement. Blocks produced
in an isolated rehearsal have their own hashes.

Use the applicable RPC control configuration to check both heights. After
recovery, the second hash must match the announced replacement.

~~~sh
bin/prlctl --testnet --configfile="$FP8_TESTNET_CTL" getblockhash 67414
bin/prlctl --testnet --configfile="$FP8_TESTNET_CTL" getblockhash 67415
bin/prlctl --testnet2 --configfile="$FP8_TESTNET2_CTL" getblockhash 150282
bin/prlctl --testnet2 --configfile="$FP8_TESTNET2_CTL" getblockhash 150283
~~~

### Rewind an archival node

With the old block still active and the node isolated, use
`invalidateblock <old-first-v4-hash>` as described below. A competing branch
can become active, so check `getchaintips` and the predecessor's exact
height and hash. Once verified, connect to updated peers or submit the
announced replacement bytes with stock `submitblock`. Verify the replacement
hash and an advancing tip before resuming services.

### Monitor a deep rewind through completion

Use an authenticated RPC client with a long timeout for `invalidateblock`.
The command can outlast the normal 60-second control-client timeout. In the
Testnet2 rehearsal, stopping the daemon after a client timeout interrupted the
rewind. After restart the tip was still above the expected predecessor, but
the same invalidation returned immediately because the original block had
already been marked invalid.

On the isolated Linux amd64 rehearsal VM, Testnet rewound from 77,176 to
67,414 in 20 seconds with 2.11 GiB of peak service memory. A fresh Testnet2
clone rewound from 166,798 to 150,282 in 102 seconds with 2.85 GiB of peak
service memory. Both exact predecessors persisted after restart. These
measurements come from one VM and will vary with the database and host.

Run the following against a private endpoint with no public peers after
verifying that the old hash is active. Set `FP8_OLD_BLOCK` to the old first
V4 hash from the applicable table row. Set `FP8_PRIVATE_RPC_URL` to the
authenticated RPC endpoint. Put the credentials in a private netrc file
(`chmod 600`) at `FP8_RPC_NETRC`, with a `machine` entry for that endpoint's
host and `login` and `password` fields. Keep the credentials out of the
URL, command line, logs and shared artifacts.

~~~sh
printf '{"jsonrpc":"1.0","id":"rewind","method":"invalidateblock","params":["%s"]}\n' "$FP8_OLD_BLOCK" |
  curl --silent --show-error --fail-with-body --max-time 900 \
    --netrc-file "$FP8_RPC_NETRC" --header 'Content-Type: application/json' \
    --data-binary @- "$FP8_PRIVATE_RPC_URL"
~~~

Check the RPC response's `error` and verify the exact active predecessor
with `getbestblock` even when the RPC returns successfully. If the client
times out, keep the daemon running, monitor its process and rewind logs, and
poll `getbestblock` when RPC responds until the predecessor hash is active.
A timeout is not evidence the server stopped the operation. If a restarted
node remains at an intermediate tip, use a fresh chain-only sync or restore a
consistent pre-rewind backup into scratch storage and retry with a long
timeout. `reconsiderblock` re-enables the discarded branch and is unsuitable
for this recovery.

### Clean sync when rewind is unavailable

Use a fresh chain-only datadir if the node is pruned, the active branch is
unknown, undo data is missing, or the host cannot complete the rewind within its
memory budget. Stop the existing node and preserve its datadir and config.
Choose an empty path for the stock node and keep the existing wallet appdata,
`wallet.db`, seeds, keys, and signing state in place. Wait for the recovery
operators to supply a full, updated peer for that network which has verified the
predecessor and replacement. Restrict initial sync to that P2P address.
Use a dedicated private config with the appropriate RPC settings and scratch
logs. Set `FP8_CLEAN_CONF` to its path and `FP8_CLEAN_LOGS` to a scratch
log directory.

Use a compatible peer from the start of sync. In rehearsal, an unchanged peer
advertised an old V4 tip while the fresh node was at height 500. The upgraded
node rejected the old proof and disconnected before reaching the fork height.

~~~sh
bin/pearld --testnet --configfile="$FP8_CLEAN_CONF" \
  --datadir="$FP8_FRESH_TESTNET_DATA" --logdir="$FP8_CLEAN_LOGS" \
  --nolisten --nodnsseed --connect="$FP8_UPDATED_TESTNET_P2P"
bin/pearld --testnet2 --configfile="$FP8_CLEAN_CONF" \
  --datadir="$FP8_FRESH_TESTNET2_DATA" --logdir="$FP8_CLEAN_LOGS" \
  --nolisten --nodnsseed --connect="$FP8_UPDATED_TESTNET2_P2P"
~~~

Run only the command for the network you operate. Verify both hashes above and
catch up to the updated peer's tip before restoring the normal peer configuration
or restarting dependent services.

### Blockbook index and Oyster wallet gates

- **Blockbook.** Stop the affected indexer until its private stock pearld
  backend is on the published replacement. Compare its indexed hashes and tip
  with the backend. Both Pearl testnet configurations keep 300 blocks of
  rollback records by default. If every required undo record exists, let
  Blockbook reconcile from the recovered backend and verify its indexed hashes.
  If the fork is deeper than its available undo records or rewind fails, keep
  the stopped RocksDB and rebuild into a fresh index directory. On the managed
  fleet move only `/var/lib/blockchain/apps/blockbook-<network>/db` out of the
  app's datadir before redeploying the app. Verify the backend and index at
  the predecessor, the replacement, and the current tip through
  `/api/v2` and `/api/v2/block/<height>` before restoring public traffic.
- **Oyster.** Upgrade to the approved wallet build and preserve an encrypted
  wallet backup. The desktop app's **Testnet** selection uses Testnet2. Quit
  the desktop app and Oyster before changing local files. Restart the existing
  wallet on recovered peers or an updated RPC backend and let synchronization
  finish. If a stale SPV cache blocks recovery, close both processes and move
  `neutrino.db`, `block_headers.bin` and `reg_filter_headers.bin` together
  out of the affected network's wallet data subdirectory. Preserve
  `wallet.db`, seeds, keys, and other signing state. Reopen and resync, then
  check transaction history and confirmations against the recovered network
  before spending. Standalone Oyster users should confirm their actual
  `--testnet` or `--testnet2` setting.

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
4. Recover Testnet first. After sign-off on its stock-node result, stage an
   updated anchor and a second peer, admit the Testnet replacement, and
   check convergence. Verify stock `getblocktemplate` with a connected peer
   and stock acceptance of the next normally mined block. Publish Testnet's
   hashes, artifact revisions and recovery instructions once all gates pass.
   Start Testnet2 rollout only after Testnet completes end to end. Apply the
   same stock-node, peer, mining, Blockbook and wallet checks to Testnet2 before
   publishing its replacement. Retire each temporary binary and gateway after
   that network recovers.

If cutover is delayed long enough that the rehearsal tip is stale and stock
`getblocktemplate` refuses work, start again from a clean copy of the retained
predecessor. Mine a fresh replacement with the exact-parent canary, verify it
with stock, and mine its fresh successor with stock. Publish only the hashes
of the branch actually adopted at cutover.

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
