// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

// The addresses of the imported account of testdata/imported_keys/wallet.db: one stored with its private key and one
// stored with its public key only. Wallet.ImportPrivateKey and Wallet.ImportPublicKey wrote that wallet at commit
// 045bed268, the last one that had them. The wallet is on testnet parameters with the key scope the tests use,
// the historical mainnet coin type. Its public passphrase is
// "hello" and its private passphrase "world".
const (
	importedKeyAddr    = "tprl1p5e6v9v2j5wp3y6c79gaqdqltq7jdv45fswnnm7exmmp2020mqepsgyhqnq"
	importedPubKeyAddr = "tprl1p6wsds2al4cnjx209fcangy80exryd6hsddakha72mnhwqkapg3lqdyc4xh"
)

// This fixture predates network-specific test scopes.
func importedWalletParams() *chaincfg.Params {
	params := chaincfg.TestNetParams
	params.HDCoinType = chaincfg.MainNetParams.HDCoinType
	return &params
}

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

	loader := NewLoader(importedWalletParams(), dir, defaultDBTimeout)
	w, err := loader.OpenExistingWallet([]byte("hello"))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })
	w.chainClient = client
	require.NoError(t, w.Unlock([]byte("world"), 10*time.Minute))
	return w
}

// countingChainClient records the transactions passed to SendRawTransaction.
type countingChainClient struct {
	mockChainClient
	sent []chainhash.Hash
}

func (c *countingChainClient) SendRawTransaction(tx *wire.MsgTx) (*chainhash.Hash, error) {
	hash := tx.TxHash()
	c.sent = append(c.sent, hash)
	return &hash, nil
}

// dumpAddrMgrNamespace returns every key/value pair under the waddrmgr namespace of w, keyed by bucket path and key.
func dumpAddrMgrNamespace(t *testing.T, w *Wallet) map[string][]byte {
	t.Helper()

	rows := make(map[string][]byte)
	var walk func(path string, b walletdb.ReadBucket) error
	walk = func(path string, b walletdb.ReadBucket) error {
		return b.ForEach(func(k, v []byte) error {
			if v == nil {
				return walk(path+"/"+string(k), b.NestedReadBucket(k))
			}
			rows[path+"/"+string(k)] = append([]byte(nil), v...)
			return nil
		})
	}
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		return walk("", tx.ReadBucket(waddrmgrNamespaceKey))
	})
	require.NoError(t, err)
	return rows
}

// TestImportedKeyWalletOpens checks that a wallet holding imported keys opens, unlocks, changes its private passphrase
// and reopens, that it does not know the imported addresses or the imported account, and that the only rows of the
// address manager that change are the ones the passphrase change rewrites.
func TestImportedKeyWalletOpens(t *testing.T) {
	t.Parallel()

	dir := copyImportedKeyWallet(t)
	loader := NewLoader(importedWalletParams(), dir, defaultDBTimeout)
	w, err := loader.OpenExistingWallet([]byte("hello"))
	require.NoError(t, err)
	w.chainClient = &mockChainClient{}
	before := dumpAddrMgrNamespace(t, w)

	require.NoError(t, w.Unlock([]byte("world"), 10*time.Minute))

	for _, s := range []string{importedKeyAddr, importedPubKeyAddr} {
		addr, err := btcutil.DecodeAddress(s, w.chainParams)
		require.NoError(t, err)
		_, err = w.DumpWIFPrivateKey(addr)
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound), "DumpWIFPrivateKey %s: %v", s, err)
		_, err = w.AccountOfAddress(addr)
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound), "AccountOfAddress %s: %v", s, err)
	}
	_, err = w.AccountNumber(waddrmgr.ImportedAddrAccountName)
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAccountNotFound), "AccountNumber: %v", err)

	require.NoError(t, w.ChangePrivatePassphrase([]byte("world"), []byte("world2")))
	w.Lock()
	require.NoError(t, loader.UnloadWallet())

	loader = NewLoader(importedWalletParams(), dir, defaultDBTimeout)
	w, err = loader.OpenExistingWallet([]byte("hello"))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })
	w.chainClient = &mockChainClient{}
	require.Error(t, w.Unlock([]byte("world"), 10*time.Minute))
	require.NoError(t, w.Unlock([]byte("world2"), 10*time.Minute))
	w.Lock()
	after := dumpAddrMgrNamespace(t, w)

	// The passphrase change rewrites the private master key parameters and the crypto keys it encrypts.
	passphraseRows := []string{"/main/mpriv", "/main/cpriv", "/main/cscript"}
	require.Equal(t, len(before), len(after))
	for k, v := range before {
		if slices.Contains(passphraseRows, k) {
			continue
		}
		require.Equal(t, v, after[k], "row %q changed", k)
	}
}

// TestImportedKeyCredits checks that coins the transaction store holds on an imported address count in no balance, are
// not listed as unspent and are never selected for a send, while a coin on a default address counts everywhere.
func TestImportedKeyCredits(t *testing.T) {
	t.Parallel()

	client := &countingChainClient{}
	w := openImportedKeyWallet(t, copyImportedKeyWallet(t), client)

	// addUtxo mines its credits at testBlockHeight. Sync the wallet five blocks past it, so they are confirmed.
	// Rollback, unlike SetSyncedTo, does not need the hash of the preceding block.
	syncedTo := &waddrmgr.BlockStamp{Height: testBlockHeight + 5, Timestamp: time.Unix(1387737310, 0)}
	require.NoError(t, walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.Manager.Rollback(tx.ReadWriteBucket(waddrmgrNamespaceKey), syncedTo)
	}))

	client.progress = readyAt(syncedTo.Height, syncedTo.Hash)
	w.SetChainSynced(true)
	importedAddr, err := btcutil.DecodeAddress(importedKeyAddr, w.chainParams)
	require.NoError(t, err)
	importedScript, err := txscript.PayToAddrScript(importedAddr)
	require.NoError(t, err)

	// A mined and an unmined credit on the imported address.
	addUtxo(t, w, &wire.MsgTx{TxIn: []*wire.TxIn{{}}, TxOut: []*wire.TxOut{wire.NewTxOut(100000, importedScript)}})
	unmined := &wire.MsgTx{
		Version: 2,
		TxIn:    []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Index: 7}}},
		TxOut:   []*wire.TxOut{wire.NewTxOut(50000, importedScript)},
	}
	rec, err := wtxmgr.NewTxRecordFromMsgTx(unmined, time.Now())
	require.NoError(t, err)
	require.NoError(t, walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(wtxmgrNamespaceKey)
		if err := w.TxStore.InsertTx(ns, rec, nil); err != nil {
			return err
		}
		return w.TxStore.AddCredit(ns, rec, nil, 0, false)
	}))

	// A mined credit on an address of the default account.
	const defaultCredit = btcutil.Amount(70000)
	defAddr, err := w.CurrentAddress(waddrmgr.DefaultAccountNum)
	require.NoError(t, err)
	defScript, err := txscript.PayToAddrScript(defAddr)
	require.NoError(t, err)
	addUtxo(t, w, &wire.MsgTx{
		TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Index: 9}}},
		TxOut: []*wire.TxOut{wire.NewTxOut(int64(defaultCredit), defScript)},
	})

	// The transaction store holds all three coins unspent.
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		unspent, err := w.TxStore.UnspentOutputs(tx.ReadBucket(wtxmgrNamespaceKey))
		var bal btcutil.Amount
		for _, c := range unspent {
			bal += c.Amount
		}
		require.Equal(t, 100000+50000+defaultCredit, bal)
		return err
	})
	require.NoError(t, err)

	// Ignore historical imported-key credits during both recovery and live rescans.
	scan, err := w.newRecoveryScan()
	require.NoError(t, err)
	require.NotContains(t, scan.request.Scripts, string(importedScript))
	require.Len(t, scan.request.WatchedOutPoints, 1)
	for _, script := range scan.request.WatchedOutPoints {
		require.Equal(t, defScript, script)
	}

	// Every balance view counts the default coin only.
	for _, minConf := range []int32{0, 1} {
		total, err := w.CalculateBalance(minConf)
		require.NoError(t, err)
		require.Equal(t, defaultCredit, total, "CalculateBalance(%d)", minConf)

		accts, err := w.AccountBalances(minConf)
		require.NoError(t, err)
		var sum btcutil.Amount
		for _, a := range accts {
			require.NotEqual(t, waddrmgr.ImportedAddrAccountName, a.AccountName)
			sum += a.AccountBalance
		}
		require.Equal(t, total, sum, "AccountBalances(%d)", minConf)

		balance, err := w.CalculateAccountBalance(waddrmgr.DefaultAccountNum, minConf)
		require.NoError(t, err)
		require.Equal(t, defaultCredit, balance)
	}

	unspent, err := w.ListUnspent(0, 9999999)
	require.NoError(t, err)
	require.Len(t, unspent, 1)
	require.Equal(t, defAddr.EncodeAddress(), unspent[0].Address)
	require.Equal(t, defaultCredit.ToPRL(), unspent[0].Amount)

	// A send that needs more than the default coin fails, and nothing is published.
	_, err = w.SendOutputs(
		[]*wire.TxOut{wire.NewTxOut(80000, defScript)}, waddrmgr.DefaultAccountNum, 0, 1000,
	)
	require.ErrorIs(t, err, txauthor.ErrInsufficientFunds)
	require.Empty(t, client.sent)

	// So does a send from the number of the imported account: none of its coins is eligible, so coin selection
	// fails before anything is signed.
	_, err = w.SendOutputs(
		[]*wire.TxOut{wire.NewTxOut(10000, defScript)}, waddrmgr.ImportedAddrAccount, 0, 1000,
	)
	require.ErrorIs(t, err, txauthor.ErrInsufficientFunds)
	require.Empty(t, client.sent)

	// A payment from all accounts cannot select them either, and the all-accounts snapshot leaves them out.
	_, err = w.QuotePayment(wire.NewTxOut(80000, defScript), nil, 0, 1000, false)
	require.ErrorIs(t, err, txauthor.ErrInsufficientFunds)
	snapshot, err := w.BalanceSnapshot(nil, 0)
	require.NoError(t, err)
	require.Equal(t, int64(defaultCredit), snapshot.Available)

	// A send that fits spends the default coin only.
	tx, err := w.SendOutputs(
		[]*wire.TxOut{wire.NewTxOut(10000, defScript)}, waddrmgr.DefaultAccountNum, 0, 1000,
	)
	require.NoError(t, err)
	require.Equal(t, []chainhash.Hash{tx.TxHash()}, client.sent)
	require.Len(t, tx.TxIn, 1)
	require.Equal(t, unspent[0].TxID, tx.TxIn[0].PreviousOutPoint.Hash.String())
	require.Equal(t, unspent[0].Vout, tx.TxIn[0].PreviousOutPoint.Index)

	// The imported account and the imported key are unknown; the keys of the default account are not.
	_, err = w.AccountNumber(waddrmgr.ImportedAddrAccountName)
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAccountNotFound), "AccountNumber: %v", err)
	_, err = w.DumpWIFPrivateKey(importedAddr)
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound), "DumpWIFPrivateKey: %v", err)
	_, err = w.DumpWIFPrivateKey(defAddr)
	require.NoError(t, err)
}
