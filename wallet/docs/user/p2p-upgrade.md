# Upgrading to P2P-only Oyster

Upgrade Oyster and its clients together. Stop the wallet and back up the
wallet directory, including `wallet.db`, before switching versions. Use the
existing database. This update does not require a migration or seed restore.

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
  peer, review it before connecting. In Only my node mode, Desktop disables
  external fee estimates and in-app update checks. Use a manual fee rate
  and check for software updates separately.

## Update configuration and integrations

Remove these obsolete settings from daemon launch scripts and `oyster.conf`.
Unknown daemon settings stop startup. Both installers preserve an existing
`oyster.conf`, including one without credentials. In that case, add the
wallet RPC credentials or supply them when starting Oyster.

| Remove from Oyster | What to do |
| --- | --- |
| `usespv` or `--usespv` | Delete the switch. P2P is always enabled. |
| `rpcconnect` or `-c` | Choose `connect` for an exclusive peer, using its P2P port. Omit it for Automatic. |
| `pearldusername`, `pearldpassword`, `cafile`, `noclienttls` | Remove these outgoing node RPC settings. |

Keep `username`, `password`, `rpclisten` and the wallet server's TLS settings.
`oystercli --connect` and `oystercli --cafile` still select and authenticate
the wallet RPC server. `prlctl --wallet` continues to call Oyster. Call pearld
directly for node methods such as `getrawmempool`, `estimatefee` and
`sendrawtransaction`. Oyster returns method not found for them.

## Payments and balances

Oyster normally learns about incoming funds and spends made elsewhere when
they are mined. An old unconfirmed receipt may still be visible after
upgrade. It is tentative. Wallet balances remain readable offline and can
lag the chain. Check synchronization before relying on them.

- `minconf=0` still works for reads. Spending at zero depth can use verified
  wallet change after confirmed funds. Incoming unconfirmed payments are
  ineligible. Desktop requests zero depth. Oystercli defaults to one confirmation.
- Review the amount, fee and pending parents before unlocking. A new payment
  announces only itself. If peers lack a parent, the child may be delayed.
  You can wait or explicitly rebroadcast the reviewed chain.
- Oyster saves the signed payment and reserves its inputs before announcing
  it once. Peer silence, rejection and a lost reply can all leave a payment
  pending. Check history before sending again. Restart, reconnect, rescan,
  recovery and rollback never trigger rebroadcast.
- **Rebroadcast** uses the original signed bytes, even when locked. Review
  pending parents first. Peers may already hold a transaction they do not
  request. **Remove** forgets the payment and its reviewed descendants
  locally. It cannot guarantee cancellation. Reusing funds can pay twice.
- A confirmed competing spend removes the displaced payment and its
  descendants. If that block detaches, the competing spend may stay pending
  and reserve the inputs. Displaced payments return only if observed again.

The [wallet RPC guide](json-rpc.md#coins-and-sending) covers quotes,
integer-grain balances, approval arguments and relay warnings. Clients that
sum history must count the fee only once. Only the first send row carries it.

## Restoring history

When restoring from seed, include the default account in the account count.
For example, a count of three scans `default`, `account-1` and `account-2`
from the beginning. Desktop displays the default account. Use oystercli
to manage additional accounts. For historical omissions in an existing
database, follow [Rebuilding transaction history](force_rescans.md).

A seed reproduces ordinary BIP86 accounts. Keep the database for original
account names, unpublished signed transactions and any legacy Taproot
commitments with an extra script root. The seed lacks those roots.
Downgrading can bring back older peer selection and automatic rebroadcast
behavior. Test an older binary only on a separate copy with networking
configured deliberately.
