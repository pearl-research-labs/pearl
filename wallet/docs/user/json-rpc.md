# Oyster JSON-RPC

Oyster's wallet RPC is JSON-RPC over HTTP. This is the supported interface.
`oystercli` and `prlctl --wallet` speak it, and so can any HTTP client.

`help` prints each method's parameters and result fields. This page is the
contract around that: how to connect, which methods exist, and what is stable.

## Connecting

The server speaks HTTP POST only: send each request as a POST to `/`. It does
not accept websocket connections, and it does not push notifications; clients
poll.

Requests require HTTP Basic authentication. Oyster will not start the RPC
server unless `--username` and `--password` are set. A missing or wrong
password is HTTP 401.

POST bodies are JSON-RPC 1.0 (`jsonrpc`, `method`, `params`, `id`) and are
limited to 4 MiB. Use integer JSON literals for grain amounts and counts,
without decimal points or exponents. At most 10 clients are served at once (`--rpcmaxclients`).

## TLS

Oyster generates a self-signed certificate at startup and writes it next to
the key (`rpc.cert` and `rpc.key` under the app data directory). Clients
should trust that certificate.

| Flag | Effect |
| --- | --- |
| `--rpccert`, `--rpckey` | Use this certificate pair instead of the generated one |
| `--onetimetlskey` | Generate a new pair each startup and write only the certificate. Refuses to start if the key file already exists |
| `--noservertls` | Serve plain HTTP. Only allowed when every `--rpclisten` address is a loopback address |

With `--noservertls`, Oyster refuses to start unless every RPC listener is a
loopback address: `localhost`, an address in 127.0.0.0/8, or `::1`. A wildcard
(`0.0.0.0`, `::`), an empty host (`:44207`), any other IP address and any other
host name (host names are not resolved) are not loopback. The default
listeners are loopback.

When TLS is on, the server requires TLS 1.3 and pins ALPN to HTTP/1.1.
Clients that only support TLS 1.2 cannot connect.

## Listen address

With no `--rpclisten`, Oyster listens on localhost at the network's wallet
port. Setting `--rpclisten` replaces that default. Repeat the flag to listen
on more than one address.

| Network | Wallet RPC port |
| --- | --- |
| Mainnet | 44207 |
| Testnet | 44209 |
| Testnet2 | 44211 |
| Simnet | 18554 |
| Signet | 38332 |
| Regtest | 18332 |

Logs for this server use the `RPCS` subsystem (`--debuglevel=RPCS=trace`).

## Methods

Oyster uses outbound P2P connections to sync and relay payments. Its wallet
RPC server still accepts calls from clients. It no longer forwards any method
to pearld. Unsupported calls, including `sendrawtransaction`, return
`Method not found` (-32601). Use `help` with a wallet method name for the
current parameters and result fields. `getinfo` reports wallet fields only.

### Addresses and accounts

The default account is account zero even if it was renamed. In address
requests and balances, an empty account string selects account zero. An
explicit name always follows the named account.

`getbalancesnapshot`, `getpaymentquote` and `sendpayment` always use the
whole wallet. For `sendmany`, pass `"*"` for the whole wallet or the current
account name to spend from that account and return change to it. An empty
string does not select account zero in `sendmany`.

For a whole-wallet payment, Oyster tries each account in numerical order
using confirmed coins first. At `minconf=0` it then tries each account
with eligible pending change. Only if no single account can pay does it
combine coins across accounts, linking them on-chain. Max considers all
eligible coins together. With many pending inputs, the search is bounded.
A different combination may become spendable once a parent confirms.
Whole-wallet change goes to account zero.
Legacy sends cannot approve pending ancestors. With `sendmany` and `"*"`,
Oyster considers only confirmed coins, even at `minconf=0`.

Oyster allocates change internally. `getrawchangeaddress`, `createnewaccount`,
`renameaccount`, `getaccount` and `getaccountaddress` return `Method not found`
(-32601). A new wallet has one account, `default`. Oyster lists existing
accounts under their current names, shows their balances and addresses,
and continues to receive and pay from them.
`getnewaddress` returns a fresh address on every call, and
`validateaddress` reports the account of a wallet address. To keep funds
apart, use separate wallets.

- `dumpprivkey`
- `getaddressesbyaccount`
- `getnewaddress`
- `validateaddress`

### Balances and history

- `getbalance`
- `getbalancesnapshot`
- `getreceivedbyaddress`
- `gettransaction`
- `listaccounts`
- `listaddresstransactions`
- `listalltransactions`
- `listsinceblock`
- `listtransactions`

**Compatibility change for `gettransaction`**

`amount` is the net payment in PRL, excluding the known fee. A transfer to
another receive address in the same wallet has an amount of zero. The wallet
reports a known fee as a negative value when it paid every input. The
top-level `fee` is omitted for zero or unknown fees, including transactions
where another party contributed inputs.

For exact values use `amount_grains` and `fee_grains` in `gettransaction`,
its details, and transaction listings. Both use the same signs as their PRL
counterparts. Zero values and unknown fees are omitted.

`details` follows the same per-output rules as `listtransactions`. The wallet
omits individual change outputs and reports the fee only on the first send
row. An internal transfer with only change outputs has one zero-amount send
row with its fee, so the pending transaction remains manageable.
`listtransactions` counts transactions for `count` and `from`, even if one
transaction has several rows.

`listaddresstransactions` matches the complete output script, including the
witness version. Each transaction that credits a requested address contributes
all its usual history rows once, even when several credits match. Confirmed
transactions appear oldest first, followed by pending transactions. An empty
address list returns no rows.

Use `lastblock` from `listsinceblock` as the next request's block hash. It
comes from the same chain view as the results. After a reorganization, retry
from a known common ancestor if the wallet reports `Block not found`.

### Coins and sending

- `getpaymentquote`
- `listlockunspent`
- `listunspent`
- `lockunspent`
- `sendmany`
- `sendpayment`

#### Review and submit

1. Call `getbalancesnapshot` with the spending depth. It returns integer
   grains and the verified wallet tip. Confirmed funds include locked coins
   and exclude the confirmed inputs shown under `reserved`. Verified change,
   tentative receipts and immature coinbase credits are separate.
   `available` counts eligible inputs before fees. Balances can be stale
   offline. Check `status.send_unavailable`.
2. Call `getpaymentquote` with positional arguments
   `[address, amountGrains, grainsPer1000vB, minconf, max]`.
   Set amount to zero for Max. A locked wallet can quote. Review `amount`,
   `fee`, `total_debit`, `change`, `input_count`, `vsize` and `ancestors`.
   `inputs` lists the selected inputs in transaction order as
   `{"txid":"...","vout":n}` objects. No input is reserved yet.
3. Call `sendpayment` with
   `[address, amountGrains, grainsPer1000vB, minconf, review]`.
   Pass the quoted recipient amount even for Max. For example, the review
   `{"fee_limit":154,"max":false,"ancestors":[],"inputs":[{"txid":"...","vout":0}]}`
   authorizes a total fee of at most 154 grains, no pending parents and
   only the quoted inputs. Copy `inputs` from the quote unchanged. Changes
   to Max, higher fees, different parents or different inputs require a
   new review. A review is good for one submission: once a payment is
   recorded from those inputs the same review is refused, so a client
   that lost a reply checks history instead of sending again. The result
   contains `txid` and an optional `warning`. Legacy `sendmany` continues
   to accept PRL amounts and rates and returns a transaction ID string, or
   this result with `verbose` (see Legacy sends).
   Use an integer-preserving JSON decoder for grain values.

Handle these errors in the review flow.

| Code | Client action |
| --- | --- |
| `-6` | The quote or send lacks eligible funds. Check fees, reservations and the confirmation requirement. |
| `-8` | Check parameters. If the approved payment changed, quote again and ask for a new review. |
| `-9` | Oyster refused to send before signing. Inspect `getsyncprogress` and let the user decide when to retry. |

After recording a payment, Oyster returns its transaction ID even if relay
is uncertain. Show any `warning` and keep the ID for follow-up. A lost
HTTP response leaves the outcome unknown.

The minimum new payment rate is 1,000 grains per 1,000 virtual bytes
(0.00001 PRL). The reviewed `fee_limit` is an absolute amount in grains,
including dust absorbed into the fee.

Spending defaults to one confirmation. At `minconf=0` only verified wallet
change can supplement confirmed inputs. Incoming pending credits remain
visible in read queries and appear as unspendable in `listunspent`.
Show all pending parent IDs before signing. A peer may lack those parents,
which can delay confirmation. Users can wait for confirmation instead.
Oyster submits only the new transaction and never retries automatically.

#### Legacy sends

`sendmany` is the one call that pays several recipients in one
transaction, with amounts and the fee rate in PRL. It records and announces
the payment once. By default it returns only the transaction ID string,
which does not tell whether a peer took the payment. Oyster never
rebroadcasts it automatically, and its inputs stay reserved until it
confirms or you act. Pass `true` as the optional last argument, `verbose`,
to get the `sendpayment` result instead: `txid` and an optional `warning`.
`verbose` follows `minconf` and `comment`. Pass `null` for the optional
arguments you skip. Oyster also logs each warning of a legacy send with
its transaction ID, whether or not the caller asked for it.

Oyster no longer offers `sendtoaddress` and `sendfrom`. They return
`Method not found` (-32601). To pay one recipient, use `sendpayment` with a
reviewed quote, or `sendmany` with one entry and the account as its first
argument.

A `warning` means the payment is recorded but a peer rejected it, no peer
requested it, or Oyster could not watch it until the next sync. After a
relay warning, rebroadcast the payment with `rebroadcasttransaction` or
forget it with `removetransaction`, as described under Manage a pending
payment. A warning is never an error: an error still means nothing
was recorded or announced, and sending again after a warning could pay
the recipient twice.

#### Manage a pending payment

Disable automatic HTTP retries for wallet writes. The Go RPC client always
attempts each individual payment, removal or rebroadcast once. Submit these
calls separately. Check history before submitting again after a lost reply.
`gettransaction` with `[txid, false, true]` includes pending `ancestors` and
`descendants` when present. Show the affected IDs and get explicit approval.

- `rebroadcasttransaction` takes `[txid, ancestors]`. It reuses the original
  signed bytes, parents first. A silent peer may already have the payment.
  Check `announced` for the IDs requested by peers, including those
  subsequently rejected. A request does not imply acceptance. A `warning` can
  accompany an empty list when no peer requested the payment, or a partial
  list if the relay stopped early. Allow three minutes for a full chain
  of 25 transactions. A lost reply leaves the relay outcome uncertain.
- `removetransaction` takes `[txid, descendants]`. It forgets the payment
  and those pending descendants locally and releases their inputs. **This
  cannot guarantee cancellation.** Peers may still confirm the original.
  Creating another payment could pay the recipient twice.

If a removal reply is lost, read `gettransaction` once. Positive
confirmations mean it was mined. A record with zero confirmations and
an empty `blockhash` is still pending locally. If a block is listed above
the wallet checkpoint, wait for synchronization. Error `-5` means the
local record is absent. If history cannot be read, report the outcome
as unknown. Local absence cannot rule out confirmation
on the network.

Rebroadcast keeps inputs reserved. During relay, `getbalancesnapshot`
counts change from the transaction as `pending` and excludes it from
`available`, even with `minconf=0`. Eligibility is recalculated on the
next read after relay finishes.

Omitting a list approves an empty list. Both calls reject a changed set.
A confirmed competing spend removes the displaced payment and descendants.
If that block detaches, the competing spend may remain pending. The wallet
can recover displaced records only if it observes them again.

Keys imported with earlier releases are not supported. The wallet ignores
them: it has no `imported` account, does not watch their addresses, and does
not count or spend coins on them. Earlier payments to them stay in the
transaction history. The keys stay in `wallet.db`. To get such a key, run
oyster v1.6.3 on a copy of the wallet directory, unlock the wallet with
`walletpassphrase`, and use `dumpprivkey`.

### Chain

- `chainsynced`
- `getbestblock`
- `getbestblockhash`
- `getblockcount`
- `getsyncprogress`

Use `prlctl --wallet chainsynced` and `prlctl --wallet walletislocked`
over HTTP. `getinfo.connections` reports the peer count when available.
For send readiness use `getsyncprogress`. Check `send_unavailable` even
when `synced` is true because a peer may decline transaction relay.

### Messages and locking

- `signmessage`
- `verifymessage`
- `walletislocked`
- `walletlock`
- `walletpassphrase`
- `walletpassphrasechange`

`signmessage` and `verifymessage` use Oyster’s original Taproot message
format. It encodes the message in an `OP_RETURN` output of a virtual
version-2 transaction. BIP-322 verifiers use a different transaction format.

### Oyster extensions

These are not part of the Bitcoin Core wallet API. They are stable under the
policy below.

- `chainsynced`
- `getbalancesnapshot`
- `getbestblock`
- `getpaymentquote`
- `getsyncprogress`
- `listaddresstransactions`
- `listalltransactions`
- `rebroadcasttransaction`
- `removetransaction`
- `walletislocked`

### Process

- `stop` shuts the oyster process down. It is not a wallet method; any
  authorized client may call it.

## Stability

Method names, parameters, and result fields listed by `help` are stable.

Removing a method, renaming it, or changing the meaning of a parameter or
result field is a breaking change and is called out as one.

Adding a method, or adding a parameter or result field that existing clients
can ignore, can ship in any release.
