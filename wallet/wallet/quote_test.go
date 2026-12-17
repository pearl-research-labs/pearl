package wallet

import (
	"slices"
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
	addr, err := receiveAddress(w, 0)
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
	q, err := w.QuotePayment(dest, 1, 1000, true)
	require.NoError(t, err)
	require.Equal(t, btcutil.Amount(298221), q.Amount)
	require.Equal(t, int64(1779), q.VSize)
	require.Equal(t, btcutil.Amount(1779), q.Fee)
	require.Equal(t, 30, q.InputCount)
	require.Zero(t, q.Change)
	require.Zero(t, dest.Value)
	dest.Value = 10000
	regular, err := w.QuotePayment(dest, 1, 1000, false)
	require.NoError(t, err)
	require.Positive(t, regular.Change)
	require.Equal(t, before, dumpAddrMgrNamespace(t, w))
	require.True(t, w.Locked())
	pending, unspent := walletTxState(t, w)
	require.Empty(t, pending)
	require.Len(t, unspent, 31)
	require.NoError(t, w.Unlock([]byte("world"), time.Minute))
	dest.Value = int64(q.Amount)
	signed, err := w.createTx(dest, 1)
	require.NoError(t, err)
	require.Equal(t, q.Fee, signed.Fee)
	require.Equal(t, q.VSize, signed.VSize)
}

func TestFinalizeReviewedPayment(t *testing.T) {
	for _, tc := range []struct {
		name    string
		amount  int64
		maximum bool
		change  uint32
	}{
		{"with change", 50_000, false, 1},
		{"exact", 99_889, false, 0},
		{"Max", 0, true, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := testWallet(t)
			var sent []chainhash.Hash
			client := &scriptedChainClient{send: func(tx *wire.MsgTx) error {
				sent = append(sent, tx.TxHash())
				return nil
			}}
			w.chainClient = client
			funding := fundWallet(t, w, 100_000)
			before := internalKeyCount(t, w)
			w.Lock()
			out := externalTaprootOutput(t, tc.amount)
			q, err := w.QuotePayment(out, 1, 1000, tc.maximum)
			require.NoError(t, err)
			repeat, err := w.QuotePayment(out, 1, 1000, tc.maximum)
			require.NoError(t, err)
			require.Equal(t, q, repeat)
			require.True(t, w.Locked())
			require.Equal(t, before, internalKeyCount(t, w))

			require.NoError(t, w.Unlock([]byte("world"), time.Minute))
			out.Value = int64(q.Amount)
			outputs := []*wire.TxOut{out}
			plan, err := w.planPayment(outputs, nil, 1, 1000, tc.maximum)
			require.NoError(t, err)
			review := &PaymentReview{Max: tc.maximum, FeeLimit: q.Fee, Inputs: q.Inputs}
			require.NoError(t, plan.checkReview(outputs, review))
			require.Equal(t, before, internalKeyCount(t, w))
			require.NoError(t, w.finalizePayment(plan))
			require.Equal(t, before+tc.change, internalKeyCount(t, w))
			tx := plan.authored.Tx
			require.False(t, tx.HasWitness())
			final := tx.Copy()
			require.NoError(t, plan.authored.Sign())
			require.True(t, tx.HasWitness())
			require.Equal(t, final.TxHash(), tx.TxHash())
			require.Equal(t, final.TxOut, tx.TxOut)
			pending, coins := walletTxState(t, w)
			require.Empty(t, pending)
			require.Len(t, coins, 1)
			require.Equal(t, funding, coins[0].OutPoint)
			addrs, err := w.recordTransaction(plan, readyAt(testBlockHeight, *testBlockHash))
			require.NoError(t, err)
			pending, _ = walletTxState(t, w)
			require.Len(t, pending, 1)
			require.Equal(t, final.TxHash(), pending[0].TxHash())
			require.Empty(t, sent)
			require.Empty(t, w.publishPayment(client, tx, addrs))
			require.Equal(t, []chainhash.Hash{final.TxHash()}, sent)
		})
	}
}

func TestQuoteDustAndAncestors(t *testing.T) {
	pc := newPendingChain(t)
	pc.w.Lock()
	q, err := pc.w.QuotePayment(externalTaprootOutput(t, 10000), 0, 1000, false)
	require.NoError(t, err)
	require.Equal(t, []chainhash.Hash{pc.parent.TxHash(), pc.child.TxHash()}, q.Ancestors)
	w := testWallet(t)
	fundWallet(t, w, 100000)
	q, err = w.QuotePayment(externalTaprootOutput(t, 99600), 1, 1000, false)
	require.NoError(t, err)
	require.Equal(t, btcutil.Amount(400), q.Fee)
	require.Zero(t, q.Change)
}

func TestPaymentRequiresReviewedParents(t *testing.T) {
	pc := newPendingChain(t)
	w := pc.w
	out := externalTaprootOutput(t, 10000)
	outputs := []*wire.TxOut{out}
	q, err := w.QuotePayment(out, 0, 1000, false)
	require.NoError(t, err)
	before := internalKeyCount(t, w)
	var sent []chainhash.Hash
	pc.client.send = func(tx *wire.MsgTx) error {
		sent = append(sent, tx.TxHash())
		return chain.ErrTxNotRelayed
	}
	for _, review := range []*PaymentReview{
		nil,
		{FeeLimit: q.Fee, Ancestors: q.Ancestors[:1], Inputs: q.Inputs},
		{FeeLimit: q.Fee - 1, Ancestors: q.Ancestors, Inputs: q.Inputs},
	} {
		_, _, err = w.SendPayment(outputs, new(uint32(0)), 0, 1000, review)
		require.ErrorIs(t, err, ErrReviewRequired)
	}
	require.Equal(t, before, internalKeyCount(t, w))
	require.Empty(t, sent)
	review := &PaymentReview{FeeLimit: q.Fee, Ancestors: q.Ancestors, Inputs: q.Inputs}
	tx, warning, err := w.SendPayment(outputs, new(uint32(0)), 0, 1000, review)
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
			plan, err := w.planPayment([]*wire.TxOut{externalTaprootOutput(t, 10000)}, new(uint32(0)), 0, 1000, false)
			require.NoError(t, err)
			require.NoError(t, w.finalizePayment(plan))
			require.NoError(t, plan.authored.Sign())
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
			_, err = w.recordTransaction(plan, tip)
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
	q, err := w.QuotePayment(out, 1, 1000, true)
	require.NoError(t, err)
	out.Value = int64(q.Amount)
	fundWallet(t, w, 50000)
	review := &PaymentReview{Max: true, FeeLimit: 1000, Inputs: q.Inputs}
	_, _, err = w.SendPayment([]*wire.TxOut{out}, new(uint32(0)), 1, 1000, review)
	require.ErrorIs(t, err, ErrReviewRequired)
	pending, _ := walletTxState(t, w)
	require.Empty(t, pending)
}

// A review approves one payment from the quoted inputs. Sending the same reviewed request again, as a client might
// after a lost reply, must not pay twice from other inputs.
func TestReviewedPaymentSendsOnce(t *testing.T) {
	w := testWallet(t)
	var sent []chainhash.Hash
	w.chainClient = &scriptedChainClient{send: func(tx *wire.MsgTx) error {
		sent = append(sent, tx.TxHash())
		return nil
	}}
	fundWallet(t, w, 100_000)
	larger := fundWallet(t, w, 100_001)
	out := externalTaprootOutput(t, 50_000)
	q, err := w.QuotePayment(out, 1, 1000, false)
	require.NoError(t, err)
	require.Equal(t, []wire.OutPoint{larger}, q.Inputs)
	review := &PaymentReview{FeeLimit: q.Fee, Ancestors: q.Ancestors, Inputs: q.Inputs}

	first, _, err := w.SendPayment([]*wire.TxOut{out}, new(uint32(0)), 1, 1000, review)
	require.NoError(t, err)
	require.Equal(t, larger, first.TxIn[0].PreviousOutPoint)
	keys := internalKeyCount(t, w)
	pending, unspent := walletTxState(t, w)
	balance, err := w.BalanceSnapshot(1)
	require.NoError(t, err)

	_, _, err = w.SendPayment([]*wire.TxOut{out}, new(uint32(0)), 1, 1000, review)
	require.ErrorIs(t, err, ErrReviewRequired)
	require.Equal(t, []chainhash.Hash{first.TxHash()}, sent)
	require.Equal(t, keys, internalKeyCount(t, w), "the refusal derived a change address")
	again, unspentAgain := walletTxState(t, w)
	require.Len(t, again, 1)
	require.Equal(t, pending, again)
	require.Equal(t, unspent, unspentAgain)
	balanceAgain, err := w.BalanceSnapshot(1)
	require.NoError(t, err)
	require.Equal(t, balance, balanceAgain)

	// Removing the payment releases its input, so a fresh quote and review can spend it.
	_, err = w.RemoveTransaction(first.TxHash())
	require.NoError(t, err)
	q, err = w.QuotePayment(out, 1, 1000, false)
	require.NoError(t, err)
	require.Equal(t, []wire.OutPoint{larger}, q.Inputs)
	review = &PaymentReview{FeeLimit: q.Fee, Ancestors: q.Ancestors, Inputs: q.Inputs}
	second, _, err := w.SendPayment([]*wire.TxOut{out}, new(uint32(0)), 1, 1000, review)
	require.NoError(t, err)
	require.Equal(t, []chainhash.Hash{first.TxHash(), second.TxHash()}, sent)
	pending, _ = walletTxState(t, w)
	require.Len(t, pending, 1)
}

func TestReviewMustRepeatQuotedInputs(t *testing.T) {
	w := testWallet(t)
	var sent int
	w.chainClient = &scriptedChainClient{send: func(*wire.MsgTx) error {
		sent++
		return nil
	}}
	fundWallet(t, w, 100_000)
	fundWallet(t, w, 100_001)
	out := externalTaprootOutput(t, 150_000)
	q, err := w.QuotePayment(out, 1, 1000, false)
	require.NoError(t, err)
	require.Len(t, q.Inputs, 2)
	changed := slices.Clone(q.Inputs)
	changed[1].Index++
	keys := internalKeyCount(t, w)
	for _, tc := range []struct {
		name   string
		inputs []wire.OutPoint
	}{
		{"none", nil},
		{"empty", []wire.OutPoint{}},
		{"one missing", q.Inputs[:1]},
		{"one changed", changed},
		{"reordered", []wire.OutPoint{q.Inputs[1], q.Inputs[0]}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			review := &PaymentReview{FeeLimit: q.Fee, Ancestors: q.Ancestors, Inputs: tc.inputs}
			_, _, err := w.SendPayment([]*wire.TxOut{out}, new(uint32(0)), 1, 1000, review)
			require.ErrorIs(t, err, ErrReviewRequired)
			pending, unspent := walletTxState(t, w)
			require.Empty(t, pending)
			require.Len(t, unspent, 2)
		})
	}
	require.Equal(t, keys, internalKeyCount(t, w))
	require.Zero(t, sent)
	tx, _, err := w.SendPayment([]*wire.TxOut{out}, new(uint32(0)), 1, 1000,
		&PaymentReview{FeeLimit: q.Fee, Ancestors: q.Ancestors, Inputs: q.Inputs})
	require.NoError(t, err)
	got := make([]wire.OutPoint, len(tx.TxIn))
	for i, in := range tx.TxIn {
		got[i] = in.PreviousOutPoint
	}
	require.Equal(t, q.Inputs, got)
}

func TestMaxQuoteListsInputs(t *testing.T) {
	w := testWallet(t)
	w.chainClient = &scriptedChainClient{}
	first := fundWallet(t, w, 100_000)
	second := fundWallet(t, w, 50_000)
	out := externalTaprootOutput(t, 0)
	q, err := w.QuotePayment(out, 1, 1000, true)
	require.NoError(t, err)
	require.Equal(t, []wire.OutPoint{first, second}, q.Inputs)
	out.Value = int64(q.Amount)
	review := &PaymentReview{Max: true, FeeLimit: q.Fee, Inputs: q.Inputs}
	_, _, err = w.SendPayment([]*wire.TxOut{out}, new(uint32(0)), 1, 1000, &PaymentReview{Max: true, FeeLimit: q.Fee})
	require.ErrorIs(t, err, ErrReviewRequired)
	_, _, err = w.SendPayment([]*wire.TxOut{out}, new(uint32(0)), 1, 1000, review)
	require.NoError(t, err)
}
