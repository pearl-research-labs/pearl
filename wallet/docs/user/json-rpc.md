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
limited to 4 MiB. At most 10 clients are served at once (`--rpcmaxclients`).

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
listeners are loopback. The same rule applies to `--noclienttls`, which is
only allowed when `--rpcconnect` (the pearld address) is a loopback address;
in SPV mode `--rpcconnect` is not used and the option is not checked.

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

## Methods that use pearld

These methods behave differently when the chain backend is a pearld RPC client.
With `--usespv`, before Oyster has opened its pearld connection, or while that
connection is down:

- `getinfo` succeeds but reports only what the wallet knows: `walletversion`,
  `balance`, `paytxfee`, `blocks` (the wallet's sync height) and `testnet`. The
  node fields (`version`, `protocolversion`, `connections`, `relayfee`, and the
  rest) are zero or empty.

A method that Oyster does not implement and that is not a wallet method is
forwarded to pearld on that same connection. Without it, forwarding returns
`Chain RPC is inactive`. `sendrawtransaction` is one of those forwarded
methods: Oyster does not implement it, and it is not available in SPV mode.

A wallet method that Oyster does not implement is never forwarded. It returns
`Method not found` (-32601) in every mode. `importprivkey` is one of them: a
wallet is created or restored from its seed only.

## Methods

Parameter and result details come from `help` with the method name. `help`
describes Oyster's own methods only, the same way with every chain backend. For
a method forwarded to pearld it returns `No help for method` (-8); ask pearld's
RPC server for that method's help.

### Addresses and accounts

Oyster no longer creates or renames accounts. Existing accounts still work.
`createnewaccount`, `renameaccount` and `getrawchangeaddress` return
`Method not found` (-32601). Use `getnewaddress` to receive funds. Oyster
allocates change internally.

- `dumpprivkey`
- `getaccount`
- `getaccountaddress`
- `getaddressesbyaccount`
- `getnewaddress`
- `validateaddress`

### Balances and history

- `getbalance`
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

`details` follows the same per-output rules as `listtransactions`. The wallet
omits change. Each send row repeats the transaction fee, so count it once per
transaction. `listtransactions` counts transactions for `count` and `from`,
even if one transaction has several rows.

`listaddresstransactions` matches the complete output script, including the
witness version. Each transaction that credits a requested address contributes
all its usual history rows once, even when several credits match. Confirmed
transactions appear oldest first, followed by pending transactions. An empty
address list returns no rows.

Use `lastblock` from `listsinceblock` as the next request's block hash. It
comes from the same chain view as the results. After a reorganization, retry
from a known common ancestor if the wallet reports `Block not found`.

### Coins and sending

- `listlockunspent`
- `listunspent`
- `lockunspent`
- `sendfrom`
- `sendmany`
- `sendtoaddress`

A returned transaction ID identifies a recorded payment. Relay can still be
uncertain if the reply from pearld was lost or SPV peers did not accept it.
Use `rebroadcasttransaction` with that ID to retry. Creating another payment
could pay the recipient twice. `removetransaction` releases the inputs and
forgets pending descendants locally. A peer can still mine the original.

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
- `getbestblock`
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
