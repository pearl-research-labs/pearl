# Rebuilding transaction history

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
