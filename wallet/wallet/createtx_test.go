// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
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
)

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

// TestCreateTxSpendsLargestFirst checks that coin selection spends the largest eligible outputs first, so a send that
// one output covers spends only the largest one and a send that needs two spends the two largest, and that change
// goes to a BIP0086 internal address of the same account.
func TestCreateTxSpendsLargestFirst(t *testing.T) {
	t.Parallel()

	w, cleanup := testWallet(t)
	defer cleanup()

	addr, err := w.CurrentAddress(0, waddrmgr.KeyScopeBIP0086)
	require.NoError(t, err)
	pkScript, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)

	incomingTx := &wire.MsgTx{
		TxIn: []*wire.TxIn{{}},
		TxOut: []*wire.TxOut{
			wire.NewTxOut(10_000, pkScript),
			wire.NewTxOut(50_000, pkScript),
			wire.NewTxOut(30_000, pkScript),
			wire.NewTxOut(40_000, pkScript),
		},
	}
	addUtxo(t, w, incomingTx)
	outPoint := func(index uint32) wire.OutPoint {
		return wire.OutPoint{Hash: incomingTx.TxHash(), Index: index}
	}

	tests := []struct {
		name   string
		amount int64
		inputs []wire.OutPoint
	}{
		{name: "one input", amount: 35_000, inputs: []wire.OutPoint{outPoint(1)}},
		{name: "two inputs", amount: 80_000, inputs: []wire.OutPoint{outPoint(1), outPoint(3)}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			tx, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, test.amount)}, 0, 1, 1000, nil)
			require.NoError(t, err)

			inputs := make([]wire.OutPoint, 0, len(tx.Tx.TxIn))
			for _, txIn := range tx.Tx.TxIn {
				inputs = append(inputs, txIn.PreviousOutPoint)
			}
			require.Equal(t, test.inputs, inputs)

			require.GreaterOrEqual(t, tx.ChangeIndex, 0)
			_, changeAddrs, _, err := txscript.ExtractPkScriptAddrs(
				tx.Tx.TxOut[tx.ChangeIndex].PkScript, w.chainParams,
			)
			require.NoError(t, err)
			require.Len(t, changeAddrs, 1)
			changeInfo, err := w.AddressInfo(changeAddrs[0])
			require.NoError(t, err)
			require.True(t, changeInfo.Internal())
			require.Equal(t, uint32(0), changeInfo.InternalAccount())
			scope, _ := changeInfo.(waddrmgr.ManagedPubKeyAddress).DerivationInfo()
			require.Equal(t, waddrmgr.KeyScopeBIP0086, scope)
		})
	}
}
