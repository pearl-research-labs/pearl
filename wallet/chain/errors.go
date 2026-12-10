package chain

import (
	"errors"
	"fmt"
	"strings"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/spv/pushtx"
)

// The broadcast outcomes the wallet branches on. SendRawTransaction returns an error that wraps one of them together
// with the backend's own error, so errors.Is finds the outcome and the error text keeps the backend's message. Any
// other failure comes back exactly as the backend returned it.
var (
	// ErrTxAlreadyInMempool means the node or a peer already holds the transaction in its mempool.
	ErrTxAlreadyInMempool = errors.New("transaction already in mempool")

	// ErrTxAlreadyConfirmed means the node or a peer already has the transaction in its best chain.
	ErrTxAlreadyConfirmed = errors.New("transaction already confirmed")

	// ErrTxNotRelayed indicates that no peer requested a transaction, or a new send failed its zero-peer preflight.
	ErrTxNotRelayed = errors.New("transaction not relayed to any peer")
)

// The texts pearld uses for the two duplicate rejections. pearld's sendrawtransaction returns them in a
// *btcjson.RPCError whose message is "TX rejected: " followed by the text. Only the second has a code of its own,
// ErrRPCTxAlreadyInChain; the first shares ErrRPCTxRejected with most other rejections. Both are matched by text,
// the one rule that identifies either.
const (
	// pearldInMempoolText is from checkMempoolAcceptance in node/mempool/mempool.go: "already have transaction in
	// mempool <txid>".
	pearldInMempoolText = "already have transaction in mempool"

	// pearldConfirmedText is from checkMempoolAcceptance in node/mempool/mempool.go, for a transaction with an
	// unspent output in the chain's UTXO set.
	pearldConfirmedText = "transaction already exists in blockchain"
)

// mapPearldError maps an error from pearld's sendrawtransaction to the outcome it reports. It matches pearld's exact
// text, case-sensitively, in the message of the *btcjson.RPCError: any other error is not a verdict on the
// transaction. A matched error wraps both the outcome and err; any other error is returned unchanged.
func mapPearldError(err error) error {
	var rpcErr *btcjson.RPCError
	if !errors.As(err, &rpcErr) {
		return err
	}

	switch {
	case strings.Contains(rpcErr.Message, pearldInMempoolText):
		return fmt.Errorf("%w: %w", ErrTxAlreadyInMempool, err)

	case strings.Contains(rpcErr.Message, pearldConfirmedText):
		return fmt.Errorf("%w: %w", ErrTxAlreadyConfirmed, err)
	}

	return err
}

// mapSPVError maps an error from the SPV chain service's SendTransaction to the outcome it reports, using the verdict
// pushtx parsed from the peers' reject messages. A matched error wraps both the outcome and err; any other error is
// returned unchanged.
func mapSPVError(err error) error {
	var broadcastErr *pushtx.BroadcastError
	if !errors.As(err, &broadcastErr) {
		return err
	}

	switch broadcastErr.Code {
	case pushtx.NotRelayed:
		return fmt.Errorf("%w: %w", ErrTxNotRelayed, err)

	case pushtx.Mempool:
		return fmt.Errorf("%w: %w", ErrTxAlreadyInMempool, err)

	case pushtx.Confirmed:
		return fmt.Errorf("%w: %w", ErrTxAlreadyConfirmed, err)
	}

	return err
}
