# Oyster

[![Blockchain / Build and Test](https://github.com/pearl-research-labs/pearl/actions/workflows/blockchain_ci.yml/badge.svg)](https://github.com/pearl-research-labs/pearl/actions/workflows/blockchain_ci.yml)
[![ISC License](https://img.shields.io/badge/license-ISC-blue.svg)](http://copyfree.org)

Oyster is the Pearl wallet daemon. It syncs over outbound P2P connections
and serves an authenticated JSON-RPC interface for wallet clients.
Read the [upgrade guide](docs/user/p2p-upgrade.md) before replacing an
earlier version, especially if you only want to connect to your own node.

Public and private keys are derived using the hierarchical deterministic format
described by [BIP0032](https://github.com/bitcoin/bips/blob/master/bip-0032.mediawiki).
Unencrypted private keys are not supported and are never written to disk. Oyster
uses the `m/86'/<coin type>'/<account>'/<branch>/<address index>` HD path for
new addresses, as described by
[BIP0086](https://github.com/bitcoin/bips/blob/master/bip-0086.mediawiki). Every
address is a pay-to-taproot (P2TR) address.

Public data of the address manager, such as extended public keys, is encrypted
in the wallet database as well, with a key protected by a separate public
passphrase. By default that passphrase is a well-known constant, which protects
nothing. A wallet created with its own public passphrase (`--create` offers to
set one, and `--walletpass` supplies it on later starts) does not reveal its
extended public keys, and with them its future addresses, to someone who obtains
the wallet file. The public passphrase cannot be changed after the wallet is
created. Transaction history is stored unencrypted, so addresses that have
already received funds are visible either way.

Wallet clients use the JSON-RPC server, which is enabled by default.
The interface is documented in [JSON-RPC](docs/user/json-rpc.md).

For day-to-day use from a terminal, [oystercli](cmd/oystercli/) provides an
interactive menu-driven client over the JSON-RPC server, including guided
wallet creation and troubleshooting tools.

## Requirements

- [Go](https://golang.org) 1.26 or newer
- [Task](https://taskfile.dev) runner

## Building

From the repository root:

```bash
task build:blockchain
```

This builds Oyster (along with pearld, prlctl, and oystercli) into `bin/`.

## Getting Started

Run `oystercli` for guided setup, or set `username` and `password` in
`oyster.conf` for the wallet RPC server. For a new wallet, run `oyster --create`
and back up the seed before starting Oyster.

```sh
oyster                            # Automatic peer discovery
```

To connect exclusively to your local mainnet node, start Oyster with
`oyster --connect=127.0.0.1:44108` instead. Put `connect=127.0.0.1:44108`
in `oyster.conf` to make that choice persist across launches.

See [sample-oyster.conf](sample-oyster.conf) for the full list of options.

## Backups and restores

Stop Oyster before copying the wallet directory. Back up the database and
seed separately and keep the passphrases safe. Before retiring an older
wallet, compare a known receive address and the balance after syncing.

- Seed recovery derives standard BIP86 addresses. It skips the experimental
  `pq=true` addresses offered by earlier releases. An existing `wallet.db`
  retains recorded addresses, named accounts and pending payments.
- See the [instructions for imported keys](docs/user/json-rpc.md#coins-and-sending)
  if you used `importprivkey`.
- With `--createfromfile`, omit `Seed` to generate a new wallet. An empty
  or null seed now fails so an incomplete restore cannot generate new keys.
- Set `AccountCount` in `--createfromfile` or enter the account count when
  restoring. Include the default account. The default count is one. If unsure,
  use a higher number: a restore cannot search for accounts, and unused ones
  stay empty. Additional accounts are recreated as `account-1`, `account-2`
  and so on before the first scan. A seed cannot recover account names or unpublished transactions.
  Oyster scans from genesis unless you supply `Bday` in `--createfromfile`.
  Set it no later than the first use of the wallet. Discovery checks 250
  unused addresses ahead on each branch of each account. For an incomplete
  earlier scan, see [rebuilding history](docs/user/force_rescans.md).
- Oyster normalizes English mnemonic words to lowercase and single spaces.
  An older release may have derived keys from the exact whitespace you
  entered. Keep the original database if the addresses differ.

## Issue Tracker

The [integrated GitHub issue tracker](https://github.com/pearl-research-labs/pearl/issues)
is used for this project.

## License

Oyster is licensed under the [copyfree](http://copyfree.org) ISC License.
