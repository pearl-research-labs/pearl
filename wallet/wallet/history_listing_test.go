// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

// Two credits to the same address and a third to another select one
// transaction, including the rows for both addresses. The two transactions
// share a block, so their order also tests within-block traversal.
func TestListAddressTransactions(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()
	defer w.Stop()
	a, err := w.NewAddress(0)
	require.NoError(t, err)
	b, err := w.NewAddress(0)
	require.NoError(t, err)
	sa, err := txscript.PayToAddrScript(a)
	require.NoError(t, err)
	sb, err := txscript.PayToAddrScript(b)
	require.NoError(t, err)
	incoming := func(index uint32, outputs ...*wire.TxOut) *wire.MsgTx {
		tx := wire.NewMsgTx(2)
		tx.AddTxIn(wire.NewTxIn(&wire.OutPoint{Index: index}, nil, nil))
		tx.TxOut = outputs
		return tx
	}
	first := incoming(1, wire.NewTxOut(10000, sa), wire.NewTxOut(20000, sa), wire.NewTxOut(30000, sb))
	second := incoming(2, wire.NewTxOut(40000, sb))
	addUtxo(t, w, first)
	addUtxo(t, w, second)

	all, err := w.ListAllTransactions()
	require.NoError(t, err)
	require.Len(t, all, 4)
	require.Equal(t, second.TxHash().String(), all[0].TxID)
	require.Equal(t, first.TxHash().String(), all[1].TxID)
	rows, err := w.ListAddressTransactions(map[string]struct{}{string(a.ScriptAddress()): {}})
	require.NoError(t, err)
	require.Equal(t, all[1:], rows)
	rows, err = w.ListAddressTransactions(map[string]struct{}{string(a.ScriptAddress()): {}, string(b.ScriptAddress()): {}})
	require.NoError(t, err)
	require.Len(t, rows, 4)
	require.Equal(t, all[1:], rows[:3])
	require.Equal(t, all[0], rows[3])
	empty, err := w.ListAddressTransactions(nil)
	require.NoError(t, err)
	require.Equal(t, []btcjson.ListTransactionsResult{}, empty)

	// An unconfirmed transaction comes last. Only the first output
	// belongs to the wallet, so the second must never select it.
	other := externalTaprootOutput(t, 60000)
	pending := incoming(3, wire.NewTxOut(50000, sa), other)
	rec, err := wtxmgr.NewTxRecordFromMsgTx(pending, time.Now())
	require.NoError(t, err)
	require.NoError(t, walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(wtxmgrNamespaceKey)
		if err := w.TxStore.InsertTx(ns, rec, nil); err != nil {
			return err
		}
		return w.TxStore.AddCredit(ns, rec, nil, 0, false)
	}))
	rows, err = w.ListAddressTransactions(map[string]struct{}{string(a.ScriptAddress()): {}})
	require.NoError(t, err)
	require.Len(t, rows, 4)
	require.Equal(t, all[1:], rows[:3])
	require.Equal(t, pending.TxHash().String(), rows[3].TxID)
	require.Zero(t, rows[3].Confirmations)
	_, addrs, _, err := txscript.ExtractPkScriptAddrs(other.PkScript, w.chainParams)
	require.NoError(t, err)
	require.Len(t, addrs, 1)
	rows, err = w.ListAddressTransactions(map[string]struct{}{string(addrs[0].ScriptAddress()): {}})
	require.NoError(t, err)
	require.Empty(t, rows)
}
