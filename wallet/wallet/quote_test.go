package wallet

import (
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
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
	signed, err := w.createTx([]*wire.TxOut{dest}, 0, 1, 1000)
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

func TestPaymentRequiresReviewedParents(t *testing.T) {
	pc := newPendingChain(t)
	w := pc.w
	out := externalTaprootOutput(t, 10000)
	outputs := []*wire.TxOut{out}
	q, err := w.QuotePayment(out, 0, 0, 1000, false)
	require.NoError(t, err)
	before := internalKeyCount(t, w)
	var sent []chainhash.Hash
	pc.client.send = func(tx *wire.MsgTx) error {
		sent = append(sent, tx.TxHash())
		return chain.ErrTxNotRelayed
	}
	for _, review := range []*PaymentReview{nil, {FeeLimit: q.Fee, Ancestors: q.Ancestors[:1]}, {FeeLimit: q.Fee - 1, Ancestors: q.Ancestors}} {
		_, _, err = w.SendPayment(outputs, 0, 0, 1000, review)
		require.ErrorIs(t, err, ErrReviewRequired)
	}
	require.Equal(t, before, internalKeyCount(t, w))
	require.Empty(t, sent)
	tx, warning, err := w.SendPayment(outputs, 0, 0, 1000, &PaymentReview{FeeLimit: q.Fee, Ancestors: q.Ancestors})
	require.NoError(t, err)
	require.Contains(t, warning, "No peer requested")
	require.Equal(t, []chainhash.Hash{tx.TxHash()}, sent)
	pending, _ := walletTxState(t, w)
	require.Len(t, pending, 3)
}

func TestRecordRechecksInputAndTip(t *testing.T) {
	for _, change := range []string{"locked", "detached", "offline", "witness"} {
		t.Run(change, func(t *testing.T) {
			pc := newPendingChain(t)
			w := pc.w
			plan, err := w.planPayment([]*wire.TxOut{externalTaprootOutput(t, 10000)}, 0, 0, 1000, false)
			require.NoError(t, err)
			require.NoError(t, w.signPayment(plan, 0))
			tip := readyAt(testBlockHeight, *testBlockHash)
			switch change {
			case "locked":
				w.LockOutpoint(plan.authored.Tx.TxIn[0].PreviousOutPoint)
			case "detached":
				tip.TipHash[0] ^= 1
			case "offline":
				tip.Connections = 0
			case "witness":
				plan.proofs[pc.parent.TxHash()] = chainhash.Hash{}
			}
			_, err = w.recordTransaction(plan.authored.Tx, plan, tip)
			require.ErrorIs(t, err, ErrReviewRequired)
			pending, _ := walletTxState(t, w)
			require.Len(t, pending, 2)
		})
	}
}

func TestMaxMustStillMatchReview(t *testing.T) {
	w := testWallet(t)
	fundWallet(t, w, 100000)
	out := externalTaprootOutput(t, 0)
	q, err := w.QuotePayment(out, 0, 1, 1000, true)
	require.NoError(t, err)
	out.Value = int64(q.Amount)
	fundWallet(t, w, 50000)
	_, _, err = w.SendPayment([]*wire.TxOut{out}, 0, 1, 1000, &PaymentReview{Max: true, FeeLimit: 1000})
	require.ErrorIs(t, err, ErrReviewRequired)
	pending, _ := walletTxState(t, w)
	require.Empty(t, pending)
}

func TestLargePaymentHistoryInGrains(t *testing.T) {
	const amount int64 = 7_010_000_000_000_005
	w := testWallet(t)
	fundWallet(t, w, amount+10_000)
	id := sendTo(t, w, amount, 1).TxHash()
	result, err := w.GetTransaction(&id)
	require.NoError(t, err)
	require.Equal(t, -amount, result.AmountGrains)
	require.EqualValues(t, -154, result.FeeGrains)
	require.Equal(t, -amount, result.Details[0].AmountGrains)
	list, err := w.ListAllTransactions()
	require.NoError(t, err)
	require.Equal(t, -amount, list[0].AmountGrains)
	require.Equal(t, result.FeeGrains, list[0].FeeGrains)
}
