# Upgrading to P2P-only Oyster

Upgrade Oyster and its clients together. Stop the wallet and back up the
wallet directory, including `wallet.db`, before switching versions. Use the
existing database. This update does not require a migration or seed restore.

**Before launching**, [remove obsolete settings](#update-configuration-and-integrations)
from `oyster.conf` and any startup scripts. Both installers keep your file
unchanged and list obsolete key names. Old configurations created by an
installer can prevent startup until you edit them. If you previously used
a local node, configure `connect` before restarting to keep that restriction.

## Choose peers before the first launch

**Automatic** is the default, even with an old configuration containing only
`username` and `password`. Oyster makes outbound connections using normal
network discovery, including DNS seeds where available. It opens no inbound
P2P listener. `addpeer` supplements discovery.

**Only my node** restricts wallet connections to the specified P2P endpoints.
To keep a standalone wallet local, set this in `oyster.conf` before starting it.

```ini
[Application Options]
connect=127.0.0.1:44108
```

Keep your existing wallet RPC credentials. For a single launch the equivalent
daemon option is `--connect=127.0.0.1:44108`. Use the node's **P2P port**.

| Network | Default P2P port |
| --- | --- |
| Mainnet | 44108 |
| Testnet | 44110 |
| Testnet2 (Desktop Testnet) | 44112 |

- Repeat `connect` for a set of allowed peers. Do not combine it with
  `addpeer`. Empty or malformed endpoints prevent startup.
- An IP literal avoids peer DNS lookups. A hostname allows lookup of that
  name and use of its returned addresses. Oyster retries the configured peers
  without switching to seeds, learned addresses or cached public peers.
  Use an authenticated tunnel if you need to verify a remote node's identity.
- Run a synchronized, unpruned pearld with P2P listening, witness data,
  compact filters and transaction relay enabled. Oyster requires neither
  node RPC credentials nor a transaction index. Check `getsyncprogress`
  for peer counts, header and wallet progress, and why sending is unavailable.
- Desktop stores the choice per network. If it finds a previous custom
  peer, review it before connecting. Desktop waits until you open a wallet
  in Automatic mode before enabling external fee estimates and update
  checks. In Only my node mode, choose a manual fee rate and check for
  software updates separately.

## Update configuration and integrations

Remove these obsolete settings from daemon launch scripts and `oyster.conf`.
Oyster rejects unknown settings. If the file has no wallet RPC credentials,
add them or supply them when starting Oyster.

| Remove from Oyster | What to do |
| --- | --- |
| `usespv` or `--usespv` | Delete the switch. P2P is always enabled. |
| `rpcconnect` or `-c` | Choose `connect` for an exclusive peer, using its P2P port. Omit it for Automatic. |
| `pearldusername`, `pearldpassword`, `cafile`, `noclienttls` | Remove these outgoing node RPC settings. |
| `proxy`, `proxyuser`, `proxypass` | Oyster no longer proxies connections. Choose peers before reconnecting. |
| `rpcmaxwebsockets` | Switch wallet RPC clients to HTTP POST. |
| `createtemp` | Use `--create` or `--createfromfile` in a separate data directory for testing. |

Keep `username`, `password`, `rpclisten` and the wallet server's TLS settings.
`oystercli --connect` and `oystercli --cafile` still select and authenticate
the wallet RPC server. `prlctl --wallet` continues to call Oyster. Call pearld
directly for node methods such as `getrawmempool`, `estimatefee` and
`sendrawtransaction`. Oyster returns method not found for them.
Oyster also removed the wallet methods `sendtoaddress` and `sendfrom`. Use
`sendpayment` for one recipient, or `sendmany` with one entry.

Oyster now allocates change only when sending. Remove calls to
`getrawchangeaddress`. The account methods `createnewaccount`,
`renameaccount`, `getaccount` and `getaccountaddress` are also gone.
Use `getnewaddress` for a fresh receiving address and `validateaddress` to
find the account of an address. Existing accounts keep their names and a
new wallet has one account. To keep funds apart, use separate wallets.

`getpaymentquote` and `sendpayment` use the whole wallet. For `sendmany`,
pass `"*"` for the whole wallet or the current name of a single account.
An empty string does not select the default account.

Oyster tries to pay from one account using confirmed coins before it
considers pending change. If no single account can pay, a whole-wallet
payment can link accounts on-chain. Whole-wallet change goes to account
zero. See [account selection](json-rpc.md#addresses-and-accounts).

## First synchronization

Oyster verifies header proofs, downloads compact filter headers and scans
wallet history. On one testnet2 run at about 162,000 blocks, this took
18 minutes for a new Desktop wallet and 28 minutes for a large restore.
Time varies with hardware, peers and history. A normal restart resumes
from the last committed checkpoint.

Check `prlctl --wallet getsyncprogress`. A peer's advertised height is an
estimate. Oyster needs a compatible peer to acknowledge the verified tip
and a matching wallet checkpoint. A wallet can finish recovery with a
peer that declines transaction relay. Check `send_unavailable` before
sending. If the only configured peer is unavailable, Oyster keeps trying
it without switching to public peers. For an incomplete header cache, see
[Repairing the SPV cache](force_rescans.md#repairing-the-spv-cache).

## Payments and balances

Oyster normally learns about incoming funds and spends made elsewhere when
they are mined. An old unconfirmed receipt may still be visible after
upgrade. It is tentative. Wallet balances remain readable offline and can
lag the chain. Check synchronization before relying on them.

- `minconf=0` still works for reads. Spending at zero depth can use verified
  wallet change after confirmed funds. Incoming unconfirmed payments are
  ineligible. Desktop requests zero depth. Oystercli defaults to one confirmation.
- Review the amount, fee and pending parents before sending. Desktop
  unlocks for the session. **Sign and send once** sends without a second
  password prompt. In oystercli, pressing Enter at final review cancels.
  Oyster announces only the new payment. A missing parent can delay it.
  You can wait or explicitly rebroadcast the reviewed chain.
- Oyster saves the signed payment and reserves its inputs before announcing
  it once. Peer silence, rejection and a lost reply can all leave a payment
  pending. Check history before sending again. Restart, reconnect, rescan,
  recovery and rollback never trigger rebroadcast.
- **Rebroadcast** uses the original signed bytes, even when locked. Review
  pending parents first. Peers may already hold a transaction they do not
  request. Allow about five seconds per transaction when peers are silent.
  Rebroadcast leaves the original inputs reserved, even if a peer requests
  the transaction. Confirmation consumes those inputs.
- During submission or rebroadcast, change from the transaction temporarily
  counts as `pending`. Available funds can drop until the call finishes.
  Oyster checks whether the change is eligible again before spending it.
- **Remove** forgets the payment and its reviewed descendants locally and
  can release their inputs. It cannot guarantee cancellation. Reusing funds
  can pay twice. If the reply is lost, check Activity or transaction history
  before making another payment.
- A confirmed competing spend removes the displaced payment and its
  descendants. If that block detaches, the competing spend may stay pending
  and reserve the inputs. Displaced payments return only if observed again.

The [wallet RPC guide](json-rpc.md#coins-and-sending) covers quotes,
integer-grain balances, approval arguments and relay warnings. Clients that
sum history must count the fee only once. Only the first send row carries it.

## Restoring history

When restoring from seed, include the default account in the account count.
For example, a count of three scans `default`, `account-1` and `account-2`
from the beginning. A new wallet has one account. If you created more
accounts with an older release, count all of them. A restore cannot search
for accounts: with too low a count it misses the funds of the accounts
above it. If you are unsure, use a higher number. Accounts that were never
used stay empty. To find missed funds, restore again with a higher count.
Desktop shows the balance of all accounts and pays from all of them,
preferring the coins of one account. It receives to the default account.
Use oystercli to see individual accounts. For historical
omissions in an existing database, follow
[Rebuilding transaction history](force_rescans.md).

For each restored account, Oyster checks the next 250 valid addresses
on each of the receiving and change branches. The window advances as it
finds payments. These watches stay active while the wallet is locked, so a
first payment mined after restore can be discovered too. The seed does
not record how many unpaid addresses you gave out. A gap of 250 unused
addresses can hide a later payment. Keep the original database if you
issued many unused addresses. Repeating the same scan cannot widen the gap
limit.

For `--createfromfile`, omitting `Seed` **generates a new wallet**. A restore
requires a nonempty seed. Supply one JSON object with the documented fields.
Oyster rejects unknown fields, extra JSON and negative `Bday` values. Omit
the birthday to restore from genesis if you are unsure.

A seed reproduces ordinary BIP86 accounts. Keep the database for original
account names, unpublished signed transactions and any legacy Taproot
commitments with an extra script root. The seed lacks those roots.
Downgrading can bring back older peer selection and automatic rebroadcast
behavior. Test an older binary only on a separate copy with networking
configured deliberately.
