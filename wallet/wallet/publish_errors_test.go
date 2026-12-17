package wallet

import (
	"errors"
	"sync"
	"testing"

	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

type rollbackDB struct {
	walletdb.DB
	err error
}

func (db rollbackDB) Update(write func(walletdb.ReadWriteTx) error, reset func()) error {
	return db.DB.Update(func(tx walletdb.ReadWriteTx) error {
		if err := write(tx); err != nil {
			return err
		}
		return db.err
	}, reset)
}

func TestPaymentWriteFailure(t *testing.T) {
	w := testWallet(t)
	funding := fundWallet(t, w, 100_000)
	w.chainClient = &scriptedChainClient{send: func(*wire.MsgTx) error {
		t.Fatal("announced an uncommitted payment")
		return nil
	}}

	// No change output, so the only write records the signed payment.
	failure := errors.New("payment write failed")
	w.db = rollbackDB{w.db, failure}
	output := externalTaprootOutput(t, 99_600)
	tx, warning, err := w.SendPayment([]*wire.TxOut{output}, new(uint32(0)), 1, 1000, nil)
	require.ErrorIs(t, err, failure)
	require.Nil(t, tx)
	require.Empty(t, warning)
	require.Empty(t, w.submitting)
	pending, unspent := walletTxState(t, w)
	require.Empty(t, pending)
	require.True(t, hasOutPoint(unspent, funding))
}

func TestLocalProposalCannotReplacePendingChain(t *testing.T) {
	w := testWallet(t)
	w.chainClient = &scriptedChainClient{}
	funding := fundWallet(t, w, 100_000)
	outputs := []*wire.TxOut{externalTaprootOutput(t, 40_000)}
	proposal, err := w.planPayment(outputs, new(uint32(0)), 1, 1000, false)
	require.NoError(t, err)
	require.NoError(t, w.finalizePayment(proposal))
	require.NoError(t, proposal.authored.Sign())
	parent := sendTo(t, w, 50_000, 1)
	child := sendTo(t, w, 20_000, 0)
	_, err = w.recordTransaction(proposal, readyAt(testBlockHeight, *testBlockHash))
	require.ErrorIs(t, err, ErrReviewRequired)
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
	plan, err := w.planPayment([]*wire.TxOut{externalTaprootOutput(t, 10000)}, new(uint32(0)), 0, 1000, false)
	require.NoError(t, err)
	require.NoError(t, w.finalizePayment(plan))
	require.NoError(t, plan.authored.Sign())
	_, err = w.RemoveTransaction(parent.TxHash())
	require.NoError(t, err)
	_, err = w.recordTransaction(plan, readyAt(testBlockHeight, *testBlockHash))
	require.ErrorIs(t, err, ErrReviewRequired)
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

	addr, err := receiveAddress(w, 0)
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
