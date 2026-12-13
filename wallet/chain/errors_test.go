package chain

import (
	"errors"
	"fmt"
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/spv/pushtx"
	"github.com/stretchr/testify/require"
)

// Identifiers that fill pearld's rejection texts below.
var (
	testTxid   = chainhash.Hash{0xaa}
	testParent = chainhash.Hash{0xbb}
	testOutput = wire.OutPoint{Hash: testParent, Index: 1}
)

// pearldPeerReject returns the reject message a pearld peer sends for a transaction its mempool refused, as
// handleTxMsg in node/netsync/manager.go builds it.
func pearldPeerReject(code wire.RejectCode, reason string) *wire.MsgReject {
	msg := wire.NewMsgReject(wire.CmdTx, code, reason)
	msg.Hash = testTxid
	return msg
}

// TestMapSPVError checks that each pushtx verdict maps to its outcome, keeping the verdict's reason and the
// *pushtx.BroadcastError, and that any other verdict or error comes back as the very same error.
func TestMapSPVError(t *testing.T) {
	t.Parallel()

	const peer = "10.0.0.1:44108"
	parse := func(code wire.RejectCode, reason string) *pushtx.BroadcastError {
		return pushtx.ParseBroadcastError(pearldPeerReject(code, reason), peer)
	}

	tests := []struct {
		name     string
		err      error
		wantCode pushtx.BroadcastErrorCode
		wantErr  error
	}{
		{
			name: "not relayed",
			err: &pushtx.BroadcastError{
				Code: pushtx.NotRelayed, Reason: fmt.Sprintf("none of 3 connected peers requested transaction %v",
					testTxid),
			},
			wantCode: pushtx.NotRelayed,
			wantErr:  ErrTxNotRelayed,
		},
		{
			name:     "in mempool",
			err:      parse(wire.RejectDuplicate, fmt.Sprintf("already have transaction in mempool %v", testTxid)),
			wantCode: pushtx.Mempool,
			wantErr:  ErrTxAlreadyInMempool,
		},
		{
			name:     "already confirmed",
			err:      parse(wire.RejectDuplicate, "transaction already exists in blockchain"),
			wantCode: pushtx.Confirmed,
			wantErr:  ErrTxAlreadyConfirmed,
		},
		{
			name:     "in mempool, bitcoind wording",
			err:      parse(wire.RejectDuplicate, "txn-already-in-mempool"),
			wantCode: pushtx.Mempool,
			wantErr:  ErrTxAlreadyInMempool,
		},
		{
			name:     "already confirmed, bitcoind wording",
			err:      parse(wire.RejectDuplicate, "txn-already-known"),
			wantCode: pushtx.Confirmed,
			wantErr:  ErrTxAlreadyConfirmed,
		},
		{
			name: "double spend",
			err: parse(wire.RejectDuplicate, fmt.Sprintf("output already spent in mempool: output=%v, tx=%v",
				testOutput, testParent)),
			wantCode: pushtx.Invalid,
		},
		{
			// A peer sends any error that is not a rule error as RejectInvalid with "rejected: " in front.
			name: "database assertion",
			err: parse(wire.RejectInvalid, fmt.Sprintf("rejected: assertion failed: database contains entry for "+
				"spent tx output %v", testOutput)),
			wantCode: pushtx.Invalid,
		},
		{
			name:     "non-standard",
			err:      parse(wire.RejectNonstandard, "transaction has no witness data"),
			wantCode: pushtx.Invalid,
		},
		{
			name: "fee",
			err: parse(wire.RejectInsufficientFee, fmt.Sprintf("transaction %v has 100 fees which is under the "+
				"required amount of 200", testTxid)),
			wantCode: pushtx.InsufficientFee,
		},
		{
			// pushtx gives a duplicate reject it does not recognise the Unknown code.
			name: "unknown",
			err: parse(wire.RejectDuplicate, fmt.Sprintf("orphan transaction %v references outputs of unknown or "+
				"fully-spent transaction %v", testTxid, testParent)),
			wantCode: pushtx.Unknown,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			var verdict *pushtx.BroadcastError
			require.ErrorAs(t, tt.err, &verdict)
			require.Equal(t, tt.wantCode, verdict.Code, "pushtx parsed the reject differently")

			err := mapSPVError(tt.err)
			if tt.wantErr == nil {
				require.Same(t, tt.err, err)
				for _, outcome := range []error{ErrTxAlreadyInMempool, ErrTxAlreadyConfirmed, ErrTxNotRelayed} {
					require.NotErrorIs(t, err, outcome)
				}
				return
			}

			require.ErrorIs(t, err, tt.wantErr)
			require.Equal(t, tt.wantErr.Error()+": "+tt.err.Error(), err.Error())
			var mapped *pushtx.BroadcastError
			require.ErrorAs(t, err, &mapped)
			require.Same(t, verdict, mapped)
		})
	}

	t.Run("not a broadcast error", func(t *testing.T) {
		t.Parallel()

		for _, err := range []error{errors.New("transaction already exists in blockchain"), nil} {
			require.Equal(t, err, mapSPVError(err))
		}
	})
}
