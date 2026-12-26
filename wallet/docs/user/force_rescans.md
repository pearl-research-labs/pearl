# Rebuilding transaction history

If Oyster cannot open its header index, follow [Repairing the SPV cache](#repairing-the-spv-cache)
below. The following steps rebuild transaction history inside `wallet.db`.

Normal restarts resume synchronization from the last committed block. Use
this procedure for missing historical payments or accounts added after an
earlier scan. An ordinary rescan cannot recover a missing seed, an unpublished
transaction absent from the database, or payments before the wallet birthday.

1. Make sure all required accounts are present. Stop Desktop, Oyster and any
   launcher that might restart the daemon. Back up the whole wallet directory
   to a separate location. Keep the seed and passphrases safe.
2. Use `dropwtxmgr` from the **same version** as the upgraded wallet. Older
   versions can discard pending payments. To build from the repository root,
   run the following command.

   ```sh
   go build -o bin/dropwtxmgr ./wallet/cmd/dropwtxmgr
   ```

3. Select the correct network's `wallet.db` explicitly. Replace the example
   path, check the prompt and confirm.

   ```sh
   ./bin/dropwtxmgr --db=/absolute/path/to/wallet.db
   ```

   The tool resets mined history and the scan checkpoint in one database
   update. Signed pending transactions, receipt times, pending credits and
   input reservations survive. An unreadable pending record aborts the reset.
   The `-f` option skips the prompt only.
4. Restart Oyster with the usual peer settings. It scans from the first
   relevant block, including the birthday block. Wait for `getsyncprogress`
   to report `synced` before comparing addresses, history and balances.
   If interrupted, restart normally to resume from the committed checkpoint.

Oyster does not announce any payment during the scan. As blocks arrive, a
pending payment may confirm or a confirmed competing spend may remove it
and its descendants. See the [upgrade guide](p2p-upgrade.md#payments-and-balances)
before taking any manual action.

## Repairing the SPV cache

Use this procedure if the header index is missing or inconsistent with
the header files. Deleting just `neutrino.db` leaves its header files
without an index. Routine upgrades and temporary peer outages do not need
a cache reset.

1. Stop Desktop, Oyster and any service that restarts the wallet. Find the
   affected network directory under Oyster's data directory, for example
   `mainnet` or `testnet2`. Back up the directory to a safe location.
2. Move **all three** cache files that are present into a separate backup
   directory. They are `neutrino.db`, `block_headers.bin` and
   `reg_filter_headers.bin`. **Leave `wallet.db` in place.** Skip
   `dropwtxmgr` for this repair.
3. Restart with the same network and peer settings. Oyster downloads and
   verifies headers again and checks wallet history against the chain.
   This can take as long as a first sync. Monitor `getsyncprogress`.
   Pending payments stay in the wallet and are never automatically relayed.
