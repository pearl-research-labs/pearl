package wallet

import (
	"testing"

	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/stretchr/testify/require"
)

func TestLocalProposalCannotReplacePendingChain(t *testing.T) {
	w := testWallet(t)
	c := &scriptedChainClient{backEnd: "pearld"}
	w.chainClient = c
	funding := fundWallet(t, w, 100_000)
	proposal, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 40_000)}, 0, 1, 1000, nil)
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

func TestFullNodeFirstAttemptIsPrivate(t *testing.T) {
	w := testWallet(t)
	funding := fundWallet(t, w, 100_000)
	c := &scriptedChainClient{backEnd: "pearld"}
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
		return pearldDoubleSpend
	}
	_, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000)
	require.ErrorIs(t, err, pearldDoubleSpend)
	pending, spendable := walletTxState(t, w)
	require.Empty(t, pending)
	require.True(t, hasOutPoint(spendable, funding))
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
	w.chainClient = &scriptedChainClient{backEnd: "pearld"}
	funding := fundWallet(t, w, 100_000)
	parent := sendTo(t, w, 50_000, 1)
	_, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 10_000)}, 0, 0, 1000, func(tx *txauthor.AuthoredTx) error {
		_, err := w.RemoveTransaction(parent.TxHash())
		require.NoError(t, err)
		_, err = w.recordTransaction(tx.Tx, fullNodeSend)
		return err
	})
	require.ErrorContains(t, err, "no longer available")
	pending, spendable := walletTxState(t, w)
	require.Empty(t, pending)
	require.True(t, hasOutPoint(spendable, funding))
}
