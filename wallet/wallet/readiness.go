package wallet

import (
	"errors"
	"fmt"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

// SyncProgress reconciles peer and header progress with the committed
// wallet checkpoint. A matching cached height alone is insufficient.
func (w *Wallet) SyncProgress() (*btcjson.GetSyncProgressResult, error) {
	c, err := w.requireChainClient()
	if err != nil {
		return nil, err
	}
	return w.progress(c)
}

func (w *Wallet) progress(c chain.Interface) (*btcjson.GetSyncProgressResult, error) {
	p, err := c.SyncProgress()
	if err != nil {
		return nil, fmt.Errorf("unable to check SPV peer connections: %w", err)
	}
	var status *btcjson.GetSyncProgressResult
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		tip, err := waddrmgr.FetchSyncedTo(tx.ReadBucket(waddrmgrNamespaceKey))
		if err != nil {
			return err
		}
		status = syncStatus(p, *tip, w.ChainSynced())
		return nil
	})
	return status, err
}

// Recovery needs a peer-backed tip, even when both local caches agree.
// Relaying transactions is a separate capability required only for sends.
func backendSyncReason(p *chain.SyncProgress) string {
	switch {
	case p.Incompatible:
		return "peer must serve full blocks, witness data and compact filters"
	case p.Connections == 0 && p.BanReason != "":
		return p.BanReason
	case p.Connections == 0:
		return "no connected peers"
	case !p.Current || p.HeaderHeight != p.FilterHeaderHeight:
		return "synchronizing block and filter headers"
	}
	return ""
}

func syncStatus(p *chain.SyncProgress, tip waddrmgr.BlockStamp, recovered bool) *btcjson.GetSyncProgressResult {
	status := &btcjson.GetSyncProgressResult{
		Exclusive: p.Exclusive, BlockHeight: tip.Height, HeaderHeight: p.HeaderHeight,
		FilterHeaderHeight: p.FilterHeaderHeight, BestPeerHeight: p.BestPeerHeight,
		Connections: p.Connections, RelayPeers: p.RelayPeers,
	}
	status.SendUnavailable = backendSyncReason(p)
	if status.SendUnavailable != "" {
		return status
	}
	switch {
	case !recovered || tip.Height != p.HeaderHeight || tip.Hash != p.TipHash:
		status.SendUnavailable = "synchronizing wallet history"
	default:
		status.Synced = true
		if p.RelayPeers == 0 {
			status.SendUnavailable = "no peer at the current tip accepts transaction relay"
		}
	}
	return status
}

// ErrSendUnavailable identifies refusals before signing. After recording,
// uncertain relay is reported separately alongside the transaction ID.
var ErrSendUnavailable = errors.New("sending unavailable")

func (w *Wallet) requireReady() error {
	status, err := w.SyncProgress()
	if err != nil {
		return fmt.Errorf("%w: %w", ErrSendUnavailable, err)
	}
	if status.SendUnavailable != "" {
		return fmt.Errorf("%w: %s", ErrSendUnavailable, status.SendUnavailable)
	}
	return nil
}
