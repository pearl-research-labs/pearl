package wallet

import (
	"sync"
	"testing"

	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/stretchr/testify/require"
)

func TestLocalProposalCannotReplacePendingChain(t *testing.T) {
	w := testWallet(t)
	c := &scriptedChainClient{}
	w.chainClient = c
	funding := fundWallet(t, w, 100_000)
	proposal, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 40_000)}, 0, 1, 1000)
	require.NoError(t, err)
	parent := sendTo(t, w, 50_000, 1)
	child := sendTo(t, w, 20_000, 0)
	c.send = func(*wire.MsgTx) error {
		t.Fatal("local conflict reached the backend")
		return nil
	}
	require.Error(t, w.PublishTransaction(proposal.Tx))
	pending, spendable := walletTxState(t, w)
	require.Len(t, pending, 2)
	require.Equal(t, parent.TxHash(), pending[0].TxHash())
	require.Equal(t, child.TxHash(), pending[1].TxHash())
	require.False(t, hasOutPoint(spendable, funding))
}

func TestPendingSubmissionIsReserved(t *testing.T) {
	w := testWallet(t)
	funding := fundWallet(t, w, 100_000)
	c := &scriptedChainClient{}
	w.chainClient = c
	c.send = func(tx *wire.MsgTx) error {
		_, err := w.RebroadcastTransaction(tx.TxHash())
		require.ErrorIs(t, err, errSubmitting)
		_, err = w.RemoveTransaction(tx.TxHash())
		require.ErrorIs(t, err, errSubmitting)
		// Its change might still disappear. Don't select it or derive
		// another change address for a zero-confirmation spend.
		before := internalKeyCount(t, w)
		_, err = w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 10_000)}, 0, 0, 1000)
		require.ErrorIs(t, err, txauthor.ErrInsufficientFunds)
		require.Equal(t, before, internalKeyCount(t, w))
		return spvInvalid(t)
	}
	_, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000)
	require.NoError(t, err)
	pending, spendable := walletTxState(t, w)
	require.Len(t, pending, 1)
	require.False(t, hasOutPoint(spendable, funding))
}

func TestSendRequiresRecipient(t *testing.T) {
	w := testWallet(t)
	fundWallet(t, w, 100_000)
	before := internalKeyCount(t, w)
	_, err := w.SendOutputs(nil, 0, 1, 1000)
	require.ErrorIs(t, err, txauthor.ErrNoOutputs)
	require.Equal(t, before, internalKeyCount(t, w))
}

func TestParentRemovedDuringSigning(t *testing.T) {
	w := testWallet(t)
	w.chainClient = &scriptedChainClient{}
	funding := fundWallet(t, w, 100_000)
	parent := sendTo(t, w, 50_000, 1)
	plan, err := w.planPayment([]*wire.TxOut{externalTaprootOutput(t, 10000)}, 0, 0, 1000, false)
	require.NoError(t, err)
	require.NoError(t, w.signPayment(plan, 0))
	_, err = w.RemoveTransaction(parent.TxHash())
	require.NoError(t, err)
	_, err = w.recordTransaction(plan.authored.Tx, plan, readyAt(testBlockHeight, *testBlockHash))
	require.ErrorContains(t, err, "no longer available")
	pending, spendable := walletTxState(t, w)
	require.Empty(t, pending)
	require.True(t, hasOutPoint(spendable, funding))
}

// TestConcurrentSendsDoNotDoubleSpend sends twice at once from a wallet with a single eligible output that covers
// only one of the payments. The second send must not select the output the first one is spending: every output may
// be spent by at most one successful send. Each round funds the wallet with one new confirmed output; the change of
// earlier rounds is unconfirmed and so not eligible at minconf 1.
func TestConcurrentSendsDoNotDoubleSpend(t *testing.T) {
	t.Parallel()

	w := testWallet(t)
	w.chainClient = &scriptedChainClient{}

	addr, err := w.CurrentAddress(0)
	require.NoError(t, err)
	pkScript, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)

	const rounds = 50
	spentBy := make(map[wire.OutPoint]int)
	doubleSpends := 0
	for round := range rounds {
		// A distinct previous outpoint gives each funding transaction its own hash.
		funding := &wire.MsgTx{
			TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Index: uint32(round)}}},
			TxOut: []*wire.TxOut{wire.NewTxOut(100_000, pkScript)},
		}
		addUtxo(t, w, funding)

		var (
			wg   sync.WaitGroup
			sent [2]*wire.MsgTx
		)
		outputs := [2]*wire.TxOut{externalTaprootOutput(t, 60_000), externalTaprootOutput(t, 60_000)}
		var errs [2]error
		for i, output := range outputs {
			wg.Go(func() {
				sent[i], errs[i] = w.SendOutputs([]*wire.TxOut{output}, 0, 1, 1000)
			})
		}
		wg.Wait()

		succeeded := 0
		for i, tx := range sent {
			if errs[i] != nil {
				continue
			}
			require.NotNil(t, tx)
			succeeded++
			for _, txIn := range tx.TxIn {
				spentBy[txIn.PreviousOutPoint]++
			}
		}
		require.NotZero(t, succeeded, "round %d: neither send succeeded: %v", round, errs)
		if succeeded == 2 {
			doubleSpends++
		}
	}

	require.Zero(t, doubleSpends, "%d of %d rounds let both sends spend the same output", doubleSpends, rounds)
	for outPoint, spends := range spentBy {
		require.Equal(t, 1, spends, "output %v was spent by %d successful sends", outPoint, spends)
	}
}
