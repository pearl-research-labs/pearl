// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// importedKeyAddr is the address of the private key stored in the imported account of testdata/imported_keys/wallet.db.
// Wallet.ImportPrivateKey and Wallet.ImportPublicKey wrote that wallet at commit 045bed268, the last one that had them.
// The wallet is on testnet parameters with the key scope the tests use, waddrmgr.KeyScopeBIP0086, whose coin type is
// the package default and not the testnet one. Its public passphrase is "hello" and its private passphrase "world".
const importedKeyAddr = "tprl1p5e6v9v2j5wp3y6c79gaqdqltq7jdv45fswnnm7exmmp2020mqepsgyhqnq"

// copyImportedKeyWallet copies testdata/imported_keys/wallet.db to a new directory and returns that directory.
func copyImportedKeyWallet(t *testing.T) string {
	t.Helper()

	db, err := os.ReadFile(filepath.Join("testdata", "imported_keys", WalletDBName))
	require.NoError(t, err)
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, WalletDBName), db, 0o600))
	return dir
}

// openImportedKeyWallet opens the wallet in dir, a copy of testdata/imported_keys/wallet.db, with the given chain
// client, and unlocks it.
func openImportedKeyWallet(t *testing.T, dir string, client *countingChainClient) *Wallet {
	t.Helper()

	loader := NewLoader(&chaincfg.TestNetParams, dir, true, defaultDBTimeout, 250)
	w, err := loader.OpenExistingWallet([]byte("hello"))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })
	w.chainClient = client
	require.NoError(t, w.Unlock([]byte("world"), time.After(10*time.Minute)))
	return w
}

// countingChainClient records the transactions passed to SendRawTransaction.
type countingChainClient struct {
	mockChainClient
	sent []chainhash.Hash
}

func (c *countingChainClient) SendRawTransaction(tx *wire.MsgTx, _ bool) (*chainhash.Hash, error) {
	hash := tx.TxHash()
	c.sent = append(c.sent, hash)
	return &hash, nil
}

// TestSendFromImportedAccountRefused checks that a send from the imported account fails and publishes nothing, even
// when the account holds a confirmed coin: no change address can be derived for the account, and the signing check
// does not find it.
func TestSendFromImportedAccountRefused(t *testing.T) {
	t.Parallel()

	keyScope := waddrmgr.KeyScopeBIP0086
	for _, scope := range []*waddrmgr.KeyScope{nil, &keyScope} {
		client := &countingChainClient{}
		w := openImportedKeyWallet(t, copyImportedKeyWallet(t), client)

		importedAddr, err := btcutil.DecodeAddress(importedKeyAddr, w.chainParams)
		require.NoError(t, err)
		importedScript, err := txscript.PayToAddrScript(importedAddr)
		require.NoError(t, err)
		addUtxo(t, w, &wire.MsgTx{TxIn: []*wire.TxIn{{}}, TxOut: []*wire.TxOut{wire.NewTxOut(100000, importedScript)}})

		addr, err := w.CurrentAddress(waddrmgr.DefaultAccountNum, keyScope)
		require.NoError(t, err)
		pkScript, err := txscript.PayToAddrScript(addr)
		require.NoError(t, err)

		tx, err := w.SendOutputs(
			[]*wire.TxOut{wire.NewTxOut(10000, pkScript)}, scope, waddrmgr.ImportedAddrAccount, 1, 1000,
			CoinSelectionLargest,
		)
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAccountNumTooHigh), "unexpected error: %v", err)
		require.Nil(t, tx)
		require.Empty(t, client.sent)

		err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
			_, err := w.Manager.IsWatchOnlyAccount(
				tx.ReadBucket(waddrmgrNamespaceKey), keyScope, waddrmgr.ImportedAddrAccount,
			)
			return err
		})
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAccountNotFound), "unexpected error: %v", err)
	}
}
