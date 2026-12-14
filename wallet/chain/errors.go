package chain

import (
	"errors"
	"fmt"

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

// TransactionRequested reports whether any peer requested the signed bytes.
// SPV only counts rejections from requesting peers. Local errors and silence
// do not establish that anyone requested the transaction.
func TransactionRequested(err error) bool {
	var verdict *pushtx.BroadcastError
	return err == nil || (errors.As(err, &verdict) && verdict.Code != pushtx.NotRelayed)
}
