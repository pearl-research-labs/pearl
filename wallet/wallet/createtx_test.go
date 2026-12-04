// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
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
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

var (
	testBlockHash, _ = chainhash.NewHashFromStr(
		"00000000000000017188b968a371bab95aa43522665353b646e41865abae" +
			"02a4",
	)
	testBlockHeight int32 = 276425

	alwaysAllowUtxo = func(utxo wtxmgr.Credit) bool { return true }
)

// TestTxToOutput checks that no new address is added to he database if we
// request a dry run of the txToOutputs call. It also makes sure a subsequent
// non-dry run call produces a similar transaction to the dry-run.
func TestTxToOutputsDryRun(t *testing.T) {
	t.Parallel()

	w, cleanup := testWallet(t)
	defer cleanup()

	// Create an address we can use to send some coins to.
	keyScope := waddrmgr.KeyScopeBIP0086
	addr, err := w.CurrentAddress(0, keyScope)
	if err != nil {
		t.Fatalf("unable to get current address: %v", addr)
	}
	taprootAddr, err := txscript.PayToAddrScript(addr)
	if err != nil {
		t.Fatalf("unable to convert wallet address to p2sh: %v", err)
	}

	// Add an output paying to the wallet's address to the database.
	txOut := wire.NewTxOut(100000, taprootAddr)
	incomingTx := &wire.MsgTx{
		TxIn: []*wire.TxIn{
			{},
		},
		TxOut: []*wire.TxOut{
			txOut,
		},
	}
	addUtxo(t, w, incomingTx)

	// Now tell the wallet to create a transaction paying to the specified
	// outputs.
	txOuts := []*wire.TxOut{
		{
			PkScript: taprootAddr,
			Value:    10000,
		},
		{
			PkScript: taprootAddr,
			Value:    20000,
		},
	}

	// First do a few dry-runs, making sure the number of addresses in the
	// database us not inflated.
	dryRunTx, err := w.txToOutputs(
		txOuts, nil, nil, 0, 1, 1000, CoinSelectionLargest, true,
		nil, alwaysAllowUtxo,
	)
	if err != nil {
		t.Fatalf("unable to author tx: %v", err)
	}
	change := dryRunTx.Tx.TxOut[dryRunTx.ChangeIndex]

	addresses, err := w.AccountAddresses(0)
	if err != nil {
		t.Fatalf("unable to get addresses: %v", err)
	}

	if len(addresses) != 1 {
		t.Fatalf("expected 1 address, found %v", len(addresses))
	}

	dryRunTx2, err := w.txToOutputs(
		txOuts, nil, nil, 0, 1, 1000, CoinSelectionLargest, true,
		nil, alwaysAllowUtxo,
	)
	if err != nil {
		t.Fatalf("unable to author tx: %v", err)
	}
	change2 := dryRunTx2.Tx.TxOut[dryRunTx2.ChangeIndex]

	addresses, err = w.AccountAddresses(0)
	if err != nil {
		t.Fatalf("unable to get addresses: %v", err)
	}

	if len(addresses) != 1 {
		t.Fatalf("expected 1 address, found %v", len(addresses))
	}

	// The two dry-run TXs should be invalid, since they don't have
	// signatures.
	err = validateMsgTx(
		dryRunTx.Tx, dryRunTx.PrevScripts, dryRunTx.PrevInputValues,
	)
	if err == nil {
		t.Fatalf("Expected tx to be invalid")
	}

	err = validateMsgTx(
		dryRunTx2.Tx, dryRunTx2.PrevScripts, dryRunTx2.PrevInputValues,
	)
	if err == nil {
		t.Fatalf("Expected tx to be invalid")
	}

	// Now we do a proper, non-dry run. This should add a change address
	// to the database.
	tx, err := w.txToOutputs(
		txOuts, nil, nil, 0, 1, 1000, CoinSelectionLargest, false,
		nil, alwaysAllowUtxo,
	)
	if err != nil {
		t.Fatalf("unable to author tx: %v", err)
	}
	change3 := tx.Tx.TxOut[tx.ChangeIndex]

	addresses, err = w.AccountAddresses(0)
	if err != nil {
		t.Fatalf("unable to get addresses: %v", err)
	}

	if len(addresses) != 2 {
		t.Fatalf("expected 2 addresses, found %v", len(addresses))
	}

	err = validateMsgTx(tx.Tx, tx.PrevScripts, tx.PrevInputValues)
	if err != nil {
		t.Fatalf("Expected tx to be valid: %v", err)
	}

	// Finally, we check that all the transaction were using the same
	// change address.
	if !bytes.Equal(change.PkScript, change2.PkScript) {
		t.Fatalf("first dry-run using different change address " +
			"than second")
	}
	if !bytes.Equal(change2.PkScript, change3.PkScript) {
		t.Fatalf("dry-run using different change address " +
			"than wet run")
	}
}

// importedKeyAddr is the address of the private key imported into testdata/imported_keys/wallet.db.
const importedKeyAddr = "tprl1p5e6v9v2j5wp3y6c79gaqdqltq7jdv45fswnnm7exmmp2020mqepsgyhqnq"

// openImportedKeyWallet opens a copy of testdata/imported_keys/wallet.db and unlocks it. Wallet.ImportPrivateKey and
// Wallet.ImportPublicKey wrote that wallet at commit 045bed268, the last one that had them. Its imported account holds
// importedKeyAddr, stored with its private key, and a second address that was stored with a public key only, which is
// returned. The wallet is on testnet parameters with the key scope the tests use, waddrmgr.KeyScopeBIP0086, whose coin
// type is the package default and not the testnet one.
func openImportedKeyWallet(t *testing.T) (*Wallet, btcutil.Address) {
	t.Helper()

	db, err := os.ReadFile(filepath.Join("testdata", "imported_keys", WalletDBName))
	require.NoError(t, err)
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, WalletDBName), db, 0o600))

	loader := NewLoader(&chaincfg.TestNetParams, dir, true, defaultDBTimeout, 250)
	w, err := loader.OpenExistingWallet([]byte("hello"))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })
	w.chainClient = &mockChainClient{}
	require.NoError(t, w.Unlock([]byte("world"), time.After(10*time.Minute)))

	addrs, err := w.AccountAddresses(waddrmgr.ImportedAddrAccount)
	require.NoError(t, err)
	require.Len(t, addrs, 2)
	pubKeyOnly := addrs[0]
	if pubKeyOnly.String() == importedKeyAddr {
		pubKeyOnly = addrs[1]
	}
	require.NotEqual(t, importedKeyAddr, pubKeyOnly.String())

	return w, pubKeyOnly
}

// TestSendFromImportedAccount checks that a transaction funded from the imported account is signed with the imported
// private key and returns its change to the default account, and that the wallet returns an error, never an unsigned
// transaction, when it cannot sign.
func TestSendFromImportedAccount(t *testing.T) {
	t.Parallel()

	keyScope := waddrmgr.KeyScopeBIP0086

	// fund credits a confirmed output of 100000 to addr and returns its script.
	fund := func(t *testing.T, w *Wallet, addr btcutil.Address) []byte {
		t.Helper()

		pkScript, err := txscript.PayToAddrScript(addr)
		require.NoError(t, err)
		addUtxo(t, w, &wire.MsgTx{TxIn: []*wire.TxIn{{}}, TxOut: []*wire.TxOut{wire.NewTxOut(100000, pkScript)}})

		return pkScript
	}

	// payment returns one output of 10000 to the default account.
	payment := func(t *testing.T, w *Wallet) []*wire.TxOut {
		t.Helper()

		addr, err := w.CurrentAddress(0, keyScope)
		require.NoError(t, err)
		pkScript, err := txscript.PayToAddrScript(addr)
		require.NoError(t, err)

		return []*wire.TxOut{{PkScript: pkScript, Value: 10000}}
	}

	scopes := []struct {
		name     string
		keyScope *waddrmgr.KeyScope
	}{
		{name: "all key scopes", keyScope: nil},
		{name: "taproot key scope", keyScope: &keyScope},
	}
	for _, tt := range scopes {
		t.Run("signed, "+tt.name, func(t *testing.T) {
			t.Parallel()

			w, _ := openImportedKeyWallet(t)
			importedAddr, err := btcutil.DecodeAddress(importedKeyAddr, w.chainParams)
			require.NoError(t, err)
			importedScript := fund(t, w, importedAddr)

			tx, err := w.txToOutputs(
				payment(t, w), tt.keyScope, tt.keyScope, waddrmgr.ImportedAddrAccount, 1, 1000,
				CoinSelectionLargest, false, nil, alwaysAllowUtxo,
			)
			require.NoError(t, err)

			// The only input is the imported output, and its signature passes the script engine.
			require.Len(t, tx.Tx.TxIn, 1)
			require.Equal(t, [][]byte{importedScript}, tx.PrevScripts)
			require.True(t, tx.Tx.TxIn[0].HasWitness())
			require.NoError(t, validateMsgTx(tx.Tx, tx.PrevScripts, tx.PrevInputValues))

			// The change belongs to the default account.
			require.GreaterOrEqual(t, tx.ChangeIndex, 0)
			_, changeAddrs, _, err := txscript.ExtractPkScriptAddrs(
				tx.Tx.TxOut[tx.ChangeIndex].PkScript, w.chainParams,
			)
			require.NoError(t, err)
			require.Len(t, changeAddrs, 1)
			changeAccount, err := w.AccountOfAddress(changeAddrs[0])
			require.NoError(t, err)
			require.Equal(t, uint32(waddrmgr.DefaultAccountNum), changeAccount)
		})
	}

	t.Run("CreateSimpleTx", func(t *testing.T) {
		t.Parallel()

		w, _ := openImportedKeyWallet(t)
		importedAddr, err := btcutil.DecodeAddress(importedKeyAddr, w.chainParams)
		require.NoError(t, err)
		fund(t, w, importedAddr)

		tx, err := w.CreateSimpleTx(
			&keyScope, waddrmgr.ImportedAddrAccount, payment(t, w), 1, 1000, CoinSelectionLargest, false,
		)
		require.NoError(t, err)
		require.NoError(t, validateMsgTx(tx.Tx, tx.PrevScripts, tx.PrevInputValues))
	})

	t.Run("no private key", func(t *testing.T) {
		t.Parallel()

		// The only coin of the imported account belongs to the address that was imported without a private key.
		w, pubKeyOnly := openImportedKeyWallet(t)
		fund(t, w, pubKeyOnly)

		tx, err := w.txToOutputs(
			payment(t, w), &keyScope, &keyScope, waddrmgr.ImportedAddrAccount, 1, 1000,
			CoinSelectionLargest, false, nil, alwaysAllowUtxo,
		)
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrWatchingOnly), "unexpected error: %v", err)
		require.Nil(t, tx)
	})

	t.Run("locked", func(t *testing.T) {
		t.Parallel()

		w, _ := openImportedKeyWallet(t)
		importedAddr, err := btcutil.DecodeAddress(importedKeyAddr, w.chainParams)
		require.NoError(t, err)
		fund(t, w, importedAddr)
		outputs := payment(t, w)
		w.Lock()

		tx, err := w.txToOutputs(
			outputs, &keyScope, &keyScope, waddrmgr.ImportedAddrAccount, 1, 1000,
			CoinSelectionLargest, false, nil, alwaysAllowUtxo,
		)
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrLocked), "unexpected error: %v", err)
		require.Nil(t, tx)
	})
}

// addUtxo add the given transaction to the wallet's database marked as a
// confirmed UTXO .
func addUtxo(t *testing.T, w *Wallet, incomingTx *wire.MsgTx) {
	var b bytes.Buffer
	if err := incomingTx.Serialize(&b); err != nil {
		t.Fatalf("unable to serialize tx: %v", err)
	}
	txBytes := b.Bytes()

	rec, err := wtxmgr.NewTxRecord(txBytes, time.Now())
	if err != nil {
		t.Fatalf("unable to create tx record: %v", err)
	}

	// The block meta will be inserted to tell the wallet this is a
	// confirmed transaction.
	block := &wtxmgr.BlockMeta{
		Block: wtxmgr.Block{
			Hash:   *testBlockHash,
			Height: testBlockHeight,
		},
		Time: time.Unix(1387737310, 0),
	}

	if err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(wtxmgrNamespaceKey)
		err = w.TxStore.InsertTx(ns, rec, block)
		if err != nil {
			return err
		}
		// Add all tx outputs as credits.
		for i := 0; i < len(incomingTx.TxOut); i++ {
			err = w.TxStore.AddCredit(
				ns, rec, block, uint32(i), false,
			)
			if err != nil {
				return err
			}
		}
		return nil
	}); err != nil {
		t.Fatalf("failed inserting tx: %v", err)
	}
}

// addTxAndCredit adds the given transaction to the wallet's database marked as
// a confirmed UTXO specified by the creditIndex.
func addTxAndCredit(t *testing.T, w *Wallet, tx *wire.MsgTx,
	creditIndex uint32) {

	var b bytes.Buffer
	require.NoError(t, tx.Serialize(&b), "unable to serialize tx")

	txBytes := b.Bytes()

	rec, err := wtxmgr.NewTxRecord(txBytes, time.Now())
	require.NoError(t, err)

	// The block meta will be inserted to tell the wallet this is a
	// confirmed transaction.
	block := &wtxmgr.BlockMeta{
		Block: wtxmgr.Block{
			Hash:   *testBlockHash,
			Height: testBlockHeight,
		},
		Time: time.Unix(1387737310, 0),
	}

	err = walletdb.Update(w.db, func(dbTx walletdb.ReadWriteTx) error {
		ns := dbTx.ReadWriteBucket(wtxmgrNamespaceKey)
		err = w.TxStore.InsertTx(ns, rec, block)
		if err != nil {
			return err
		}

		// Add the specified output as credit.
		err = w.TxStore.AddCredit(ns, rec, block, creditIndex, false)
		if err != nil {
			return err
		}

		return nil
	})
	require.NoError(t, err, "failed inserting tx")
}

// TestInputYield verifies the functioning of the inputYieldsPositively.
func TestInputYield(t *testing.T) {
	t.Parallel()

	// Use a Taproot address for Taproot-only wallet
	addr, _ := btcutil.DecodeAddress("prl1p5d7rjq7g6rdk2yhzks9smlaqtedr4dekq08ge8ztwac72sfr9rus7mymn2", &chaincfg.MainNetParams)
	pkScript, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)

	credit := &wire.TxOut{
		Value:    1000,
		PkScript: pkScript,
	}

	// At 10 sat/b this input is yielding positively.
	require.True(t, inputYieldsPositively(credit, 10000))

	// At 50 sat/b this input should yield negatively for Taproot.
	// (Higher threshold needed due to Taproot's efficiency - smaller input size)
	require.False(t, inputYieldsPositively(credit, 50000))
}

// TestTxToOutputsRandom tests random coin selection.
func TestTxToOutputsRandom(t *testing.T) {
	t.Parallel()

	w, cleanup := testWallet(t)
	defer cleanup()

	// Create an address we can use to send some coins to.
	keyScope := waddrmgr.KeyScopeBIP0086
	addr, err := w.CurrentAddress(0, keyScope)
	if err != nil {
		t.Fatalf("unable to get current address: %v", addr)
	}
	taprootAddr, err := txscript.PayToAddrScript(addr)
	if err != nil {
		t.Fatalf("unable to convert wallet address to p2sh: %v", err)
	}

	// Add a set of utxos to the wallet.
	incomingTx := &wire.MsgTx{
		TxIn: []*wire.TxIn{
			{},
		},
		TxOut: []*wire.TxOut{},
	}
	for amt := int64(5000); amt <= 125000; amt += 10000 {
		incomingTx.AddTxOut(wire.NewTxOut(amt, taprootAddr))
	}

	addUtxo(t, w, incomingTx)

	// Now tell the wallet to create a transaction paying to the specified
	// outputs.
	txOuts := []*wire.TxOut{
		{
			PkScript: taprootAddr,
			Value:    50000,
		},
		{
			PkScript: taprootAddr,
			Value:    100000,
		},
	}

	const (
		feeSatPerKb   = 100000
		maxIterations = 100
	)

	createTx := func() *txauthor.AuthoredTx {
		tx, err := w.txToOutputs(
			txOuts, nil, nil, 0, 1, feeSatPerKb,
			CoinSelectionRandom, true, nil, alwaysAllowUtxo,
		)
		require.NoError(t, err)
		return tx
	}

	firstTx := createTx()
	var isRandom bool
	for iteration := 0; iteration < maxIterations; iteration++ {
		tx := createTx()

		// Check to see if we are getting a total input value.
		// We consider this proof that the randomization works.
		if tx.TotalInput != firstTx.TotalInput {
			isRandom = true
		}

		// At the used fee rate of 100 sat/b, the 5000 sat input is
		// negatively yielding. We don't expect it to ever be selected.
		for _, inputValue := range tx.PrevInputValues {
			require.NotEqual(t, inputValue, btcutil.Amount(5000))
		}
	}

	require.True(t, isRandom)
}

// TestCreateSimpleCustomChange tests that it's possible to let the
// CreateSimpleTx use all coins for coin selection, but specify a custom scope
// that isn't the current default scope.
func TestCreateSimpleCustomChange(t *testing.T) {
	t.Parallel()

	w, cleanup := testWallet(t)
	defer cleanup()

	// First, we'll make a P2TR and a P2WKH address to send some coins to
	// (two different coin scopes).
	p2trAddr, err := w.CurrentAddress(0, waddrmgr.KeyScopeBIP0086)
	require.NoError(t, err)

	p2trAddr2, err := w.CurrentAddress(0, waddrmgr.KeyScopeBIP0086)
	require.NoError(t, err)

	// We'll now make a transaction that'll send coins to both outputs,
	// then "credit" the wallet for that send.
	p2trScript, err := txscript.PayToAddrScript(p2trAddr)
	require.NoError(t, err)
	p2trScript2, err := txscript.PayToAddrScript(p2trAddr2)
	require.NoError(t, err)

	const testAmt = 1_000_000

	incomingTx := &wire.MsgTx{
		TxIn: []*wire.TxIn{
			{},
		},
		TxOut: []*wire.TxOut{
			wire.NewTxOut(testAmt, p2trScript),
			wire.NewTxOut(testAmt, p2trScript2),
		},
	}
	addUtxo(t, w, incomingTx)

	// With the amounts credited to the wallet, we'll now do a dry run coin
	// selection w/o any default args.
	targetTxOut := &wire.TxOut{
		Value:    1_500_000,
		PkScript: p2trScript,
	}
	tx1, err := w.txToOutputs(
		[]*wire.TxOut{targetTxOut}, nil, nil, 0, 1, 1000,
		CoinSelectionLargest, true, nil, alwaysAllowUtxo,
	)
	require.NoError(t, err)

	// We expect that all inputs were used and also the change output is a
	// taproot output (the current default).
	require.Len(t, tx1.Tx.TxIn, 2)
	require.Len(t, tx1.Tx.TxOut, 2)
	for _, txOut := range tx1.Tx.TxOut {
		scriptType, _, _, err := txscript.ExtractPkScriptAddrs(
			txOut.PkScript, w.chainParams,
		)
		require.NoError(t, err)

		require.Equal(t, scriptType, txscript.WitnessV1TaprootTy)
	}

	// Next, we'll do another dry run, but this time, specify a custom
	// change key scope. We'll also require that only inputs of P2TR are used.
	targetTxOut = &wire.TxOut{
		Value:    500_000,
		PkScript: p2trScript,
	}
	tx2, err := w.txToOutputs(
		[]*wire.TxOut{targetTxOut}, &waddrmgr.KeyScopeBIP0086,
		&waddrmgr.KeyScopeBIP0086, 0, 1, 1000, CoinSelectionLargest,
		true, nil, alwaysAllowUtxo,
	)
	require.NoError(t, err)

	// The resulting transaction should spend a single input, and use P2TR
	// as the output script.
	require.Len(t, tx2.Tx.TxIn, 1)
	require.Len(t, tx2.Tx.TxOut, 2)
	for i, txOut := range tx2.Tx.TxOut {
		if i != tx2.ChangeIndex {
			continue
		}

		scriptType, _, _, err := txscript.ExtractPkScriptAddrs(
			txOut.PkScript, w.chainParams,
		)
		require.NoError(t, err)

		require.Equal(t, scriptType, txscript.WitnessV1TaprootTy)
	}
}

// TestSelectUtxosTxoToOutpoint tests that it is possible to use passed
// selected utxos to craft a transaction in `txToOutpoint`.
func TestSelectUtxosTxoToOutpoint(t *testing.T) {
	t.Parallel()

	w, cleanup := testWallet(t)
	defer cleanup()

	// First, we'll make two P2TR addresses to send some coins to.
	p2trAddr, err := w.CurrentAddress(0, waddrmgr.KeyScopeBIP0086)
	require.NoError(t, err)
	p2trAddr2, err := w.CurrentAddress(0, waddrmgr.KeyScopeBIP0086)
	require.NoError(t, err)

	// We'll now make a transaction that'll send coins to both outputs,
	// then "credit" the wallet for that send.
	p2trScript, err := txscript.PayToAddrScript(p2trAddr)
	require.NoError(t, err)

	p2trScript2, err := txscript.PayToAddrScript(p2trAddr2)
	require.NoError(t, err)

	incomingTx := &wire.MsgTx{
		TxIn: []*wire.TxIn{
			{},
		},
		TxOut: []*wire.TxOut{
			wire.NewTxOut(1_000_000, p2trScript2),
			wire.NewTxOut(2_000_000, p2trScript),
			wire.NewTxOut(3_000_000, p2trScript),
			wire.NewTxOut(7_000_000, p2trScript),
		},
	}
	addUtxo(t, w, incomingTx)

	// We expect 4 unspent UTXOs.
	unspent, err := w.ListUnspent(0, 80, "")
	require.NoError(t, err)
	require.Len(t, unspent, 4, "expected 4 unspent UTXOs")

	tCases := []struct {
		name        string
		selectUTXOs []wire.OutPoint
		errString   string
	}{
		{
			name: "Duplicate utxo values",
			selectUTXOs: []wire.OutPoint{
				{
					Hash:  incomingTx.TxHash(),
					Index: 1,
				},
				{
					Hash:  incomingTx.TxHash(),
					Index: 1,
				},
			},
			errString: "selected UTXOs contain duplicate values",
		},
		{
			name: "all selected UTXOs not eligible for spending",
			selectUTXOs: []wire.OutPoint{
				{
					Hash:  chainhash.Hash([32]byte{1}),
					Index: 1,
				},
				{
					Hash:  chainhash.Hash([32]byte{3}),
					Index: 1,
				},
			},
			errString: "selected outpoint not eligible for " +
				"spending",
		},
		{
			name: "some select UTXOs not eligible for spending",
			selectUTXOs: []wire.OutPoint{
				{
					Hash:  chainhash.Hash([32]byte{1}),
					Index: 1,
				},
				{
					Hash:  incomingTx.TxHash(),
					Index: 1,
				},
			},
			errString: "selected outpoint not eligible for " +
				"spending",
		},
		{
			name: "select utxo, no duplicates and all eligible " +
				"for spending",
			selectUTXOs: []wire.OutPoint{
				{
					Hash:  incomingTx.TxHash(),
					Index: 1,
				},
				{
					Hash:  incomingTx.TxHash(),
					Index: 2,
				},
			},
		},
	}

	for _, tc := range tCases {
		t.Run(tc.name, func(t *testing.T) {
			// Test by sending 200_000.
			targetTxOut := &wire.TxOut{
				Value:    200_000,
				PkScript: p2trScript,
			}
			tx1, err := w.txToOutputs(
				[]*wire.TxOut{targetTxOut}, nil, nil, 0, 1,
				1000, CoinSelectionLargest, true,
				tc.selectUTXOs, alwaysAllowUtxo,
			)
			if tc.errString != "" {
				require.ErrorContains(t, err, tc.errString)
				require.Nil(t, tx1)

				return
			}

			require.NoError(t, err)
			require.NotNil(t, tx1)

			// We expect all and only our select UTXOs to be input
			// in this transaction.
			require.Len(t, tx1.Tx.TxIn, len(tc.selectUTXOs))

			lookupSelectUtxos := make(map[wire.OutPoint]struct{})
			for _, utxo := range tc.selectUTXOs {
				lookupSelectUtxos[utxo] = struct{}{}
			}

			for _, tx := range tx1.Tx.TxIn {
				_, ok := lookupSelectUtxos[tx.PreviousOutPoint]
				require.True(t, ok)
			}

			// Expect two outputs, change and the actual payment to
			// the address.
			require.Len(t, tx1.Tx.TxOut, 2)
		})
	}
}
