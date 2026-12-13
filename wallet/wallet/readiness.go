package wallet

import (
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

func syncStatus(p *chain.SyncProgress, tip waddrmgr.BlockStamp, recovered bool) *btcjson.GetSyncProgressResult {
	status := &btcjson.GetSyncProgressResult{
		Exclusive: p.Exclusive, BlockHeight: tip.Height, HeaderHeight: p.HeaderHeight,
		FilterHeaderHeight: p.FilterHeaderHeight, BestPeerHeight: p.BestPeerHeight,
		Connections: p.Connections, RelayPeers: p.RelayPeers,
	}
	switch {
	case p.Incompatible:
		status.SendUnavailable = "peer must serve full blocks, witness data and compact filters"
	case p.Connections == 0:
		status.SendUnavailable = "no connected peers"
	case !p.Current || p.HeaderHeight != p.FilterHeaderHeight || p.BestPeerHeight > p.HeaderHeight:
		status.SendUnavailable = "synchronizing block and filter headers"
	case !recovered || tip.Height != p.HeaderHeight || tip.Hash != p.TipHash:
		status.SendUnavailable = "synchronizing wallet history"
	default:
		status.Synced = true
		if p.RelayPeers == 0 {
			status.SendUnavailable = "no connected peer accepts transaction relay"
		}
	}
	return status
}

func (w *Wallet) requireReady(c chain.Interface) error {
	status, err := w.progress(c)
	if err != nil {
		return err
	}
	if status.SendUnavailable != "" {
		return fmt.Errorf("%w: %s", chain.ErrTxNotRelayed, status.SendUnavailable)
	}
	return nil
}

// BalanceSnapshot separates read-only totals from input eligibility.
// Confirmed includes locked coins and excludes reservations. Report only
// confirmed reservations so chained payments never count their inputs twice.
func (w *Wallet) BalanceSnapshot(account *uint32, minconf int32) (*btcjson.GetBalanceSnapshotResult, error) {
	if minconf < 0 {
		return nil, fmt.Errorf("negative spend confirmation depth")
	}
	progress := &chain.SyncProgress{}
	if client, err := w.requireChainClient(); err == nil {
		if current, err := client.SyncProgress(); err == nil {
			progress = current
		}
	}
	locks := w.spendingLocks()
	var v *spendView
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		var err error
		v, err = w.spendView(tx, locks)
		return err
	})
	if err != nil {
		return nil, err
	}
	result := &btcjson.GetBalanceSnapshotResult{BlockHash: v.tip.Hash.String(), Status: *syncStatus(progress, v.tip, w.ChainSynced())}
	for op, out := range v.outputs {
		if account != nil && out.Account != *account {
			continue
		}
		value := int64(out.Amount)
		if len(v.reserved[op]) != 0 {
			if out.Confs > 0 {
				result.Reserved += value
			}
			continue
		}
		if !w.mature(out) {
			result.Immature += value
			continue
		}
		if out.Confs > 0 {
			result.Confirmed += value
			if _, locked := v.locked[op]; locked {
				result.Locked += value
			}
		} else if out.Height == -1 && out.Internal && w.verifyParent(v, op.Hash, 1) != nil {
			result.VerifiedChange += value
		} else {
			result.Pending += value
		}
		if w.eligible(v, out, minconf) {
			result.Available += value
		}
	}
	return result, nil
}
