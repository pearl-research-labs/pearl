package wallet

import (
	"errors"
	"fmt"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// pearld's sendrawtransaction errors for a fee below the relay minimum and for inputs it cannot find, with the texts
// of checkTransactionFees and maybeAcceptTransaction in node/mempool/mempool.go and the codes handleSendRawTransaction
// in node/rpcserver.go gives them.
var (
	pearldMempoolFee = pearldReject(btcjson.ErrRPCTxRejected, "transaction "+chainhash.Hash{0xdd}.String()+
		" has 100 fees which is under the required amount of 200")
	pearldMissingInputs = pearldReject(btcjson.ErrRPCTxError, "orphan transaction "+chainhash.Hash{0xdd}.String()+
		" references outputs of unknown or fully-spent transaction "+chainhash.Hash{0xee}.String())
)

// TestFullNodePublishTransactionErrors pins what PublishTransaction returns to its caller on the pearld backend for
// each kind of broadcast outcome, and whether the transaction it recorded stays in the unmined store. A duplicate in
// the mempool or in the chain succeeds. Every other error is returned exactly as the backend returned it, unwrapped,
// and the record is removed.
func TestFullNodePublishTransactionErrors(t *testing.T) {
	tests := []struct {
		name string
		// sendErr returns the error the backend's SendRawTransaction returns, nil for an accepted transaction.
		sendErr func(t *testing.T) error
		// wantSentinel is the chain sentinel the backend error matches, nil for none.
		wantSentinel error
		wantErr      bool
		wantPending  bool
	}{
		{
			name:        "accepted",
			sendErr:     func(*testing.T) error { return nil },
			wantPending: true,
		},
		{
			name:         "already in mempool",
			sendErr:      func(t *testing.T) error { return pearldSendError(t, pearldInMempool) },
			wantSentinel: chain.ErrTxAlreadyInMempool,
			wantPending:  true,
		},
		{
			name:         "already confirmed",
			sendErr:      func(t *testing.T) error { return pearldSendError(t, pearldConfirmed) },
			wantSentinel: chain.ErrTxAlreadyConfirmed,
		},
		{
			name:    "double spend",
			sendErr: func(t *testing.T) error { return pearldSendError(t, pearldDoubleSpend) },
			wantErr: true,
		},
		{
			name:    "missing or spent inputs",
			sendErr: func(t *testing.T) error { return pearldSendError(t, pearldMissingInputs) },
			wantErr: true,
		},
		{
			name:    "mempool fee not met",
			sendErr: func(t *testing.T) error { return pearldSendError(t, pearldMempoolFee) },
			wantErr: true,
		},
		{
			// Possibly a bug: a transport failure does not say pearld rejected the transaction, which may already
			// be in its mempool, yet the record is removed.
			name:    "unclassified backend error",
			sendErr: func(*testing.T) error { return errors.New("websocket connection lost") },
			wantErr: true,
		},
		{
			// Known open bug: a classified outcome other than the two duplicates falls through to the generic
			// rejection path, which removes the record. pearld's client never returns this sentinel; SPV does.
			name:         "not relayed",
			sendErr:      func(*testing.T) error { return fmt.Errorf("%w: no peers", chain.ErrTxNotRelayed) },
			wantSentinel: chain.ErrTxNotRelayed,
			wantErr:      true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w, cleanup := testWallet(t)
			t.Cleanup(cleanup)
			funding := fundWallet(t, w, 100_000)
			created, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000, nil)
			require.NoError(t, err)

			sendErr := tt.sendErr(t)
			if tt.wantSentinel != nil {
				require.ErrorIs(t, sendErr, tt.wantSentinel)
			}
			var sent int
			w.chainClient = &scriptedChainClient{backEnd: "pearld", send: func(*wire.MsgTx) error {
				sent++
				return sendErr
			}}

			err = w.PublishTransaction(created.Tx)
			require.Equal(t, 1, sent)
			if tt.wantErr {
				// The backend's error itself, not a wrapper around it.
				require.Equal(t, sendErr, err)
				if tt.wantSentinel != nil {
					assert.ErrorIs(t, err, tt.wantSentinel)
				}
				for _, sentinel := range []error{chain.ErrTxAlreadyInMempool, chain.ErrTxAlreadyConfirmed} {
					assert.NotErrorIs(t, err, sentinel)
				}
			} else {
				require.NoError(t, err)
			}

			unmined, unspent := walletTxState(t, w)
			if tt.wantPending {
				require.Len(t, unmined, 1)
				assert.Equal(t, created.Tx.TxHash(), unmined[0].TxHash())
				assert.False(t, hasOutPoint(unspent, funding))
			} else {
				assert.Empty(t, unmined)
				assert.True(t, hasOutPoint(unspent, funding))
			}
		})
	}
}
