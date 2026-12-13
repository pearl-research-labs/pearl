package wallet

import (
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/stretchr/testify/require"
)

func TestMaxQuoteLocked(t *testing.T) {
	w := testWallet(t)
	addr, err := w.CurrentAddress(0)
	require.NoError(t, err)
	tx := recoveryTransaction(t, addr)
	script := tx.TxOut[0].PkScript
	tx.TxOut = nil
	for range 30 {
		tx.AddTxOut(wire.NewTxOut(10000, script))
	}
	tx.AddTxOut(wire.NewTxOut(10, script))
	addUtxo(t, w, tx)
	w.Lock()
	dest := externalTaprootOutput(t, 0)
	before := dumpAddrMgrNamespace(t, w)
	q, err := w.QuotePayment(dest, 0, 1, 1000, true)
	require.NoError(t, err)
	require.Equal(t, btcutil.Amount(298221), q.Amount)
	require.Equal(t, int64(1779), q.VSize)
	require.Equal(t, btcutil.Amount(1779), q.Fee)
	require.Equal(t, 30, q.InputCount)
	require.Zero(t, q.Change)
	require.Zero(t, dest.Value)
	dest.Value = 10000
	regular, err := w.QuotePayment(dest, 0, 1, 1000, false)
	require.NoError(t, err)
	require.Positive(t, regular.Change)
	require.Equal(t, before, dumpAddrMgrNamespace(t, w))
	require.True(t, w.Locked())
	pending, unspent := walletTxState(t, w)
	require.Empty(t, pending)
	require.Len(t, unspent, 31)
	require.NoError(t, w.Unlock([]byte("world"), time.Minute))
	dest.Value = int64(q.Amount)
	signed, err := w.createTx([]*wire.TxOut{dest}, 0, 1, 1000, nil)
	require.NoError(t, err)
	require.Equal(t, q.Fee, signed.Fee)
	require.Equal(t, q.VSize, signed.VSize)
}

func TestQuoteDustAndAncestors(t *testing.T) {
	pc := newPendingChain(t)
	pc.w.Lock()
	q, err := pc.w.QuotePayment(externalTaprootOutput(t, 10000), 0, 0, 1000, false)
	require.NoError(t, err)
	require.Equal(t, []chainhash.Hash{pc.parent.TxHash(), pc.child.TxHash()}, q.Ancestors)
	w := testWallet(t)
	fundWallet(t, w, 100000)
	q, err = w.QuotePayment(externalTaprootOutput(t, 99600), 0, 1, 1000, false)
	require.NoError(t, err)
	require.Equal(t, btcutil.Amount(400), q.Fee)
	require.Zero(t, q.Change)
}
