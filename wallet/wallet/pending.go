package wallet

import (
	"errors"
	"fmt"
	"slices"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// ErrTxConfirmed is returned when an operation that only makes sense for a
// pending transaction is asked of one that is already mined.
var ErrTxConfirmed = errors.New("transaction is already confirmed")

// ErrDependenciesChanged requires a fresh preview before a manual action.
var ErrDependenciesChanged = errors.New("pending dependencies differ from approval, review gettransaction again")

// Pending transactions with independent parents may have more than one
// valid topological order. Compare the exact set and reject duplicates.
func approvedIDs(actual, approved []chainhash.Hash) bool {
	if len(actual) != len(approved) {
		return false
	}
	ids := make(map[chainhash.Hash]bool, len(approved))
	for _, id := range approved {
		ids[id] = true
	}
	for _, id := range actual {
		if !ids[id] {
			return false
		}
		delete(ids, id)
	}
	return true
}

var errSubmitting = errors.New("transaction is still being submitted")

// pendingTxDetails loads txHash and rejects anything that is not a pending transaction of this wallet.
func (w *Wallet) pendingTxDetails(ns walletdb.ReadBucket, txHash chainhash.Hash) (*wtxmgr.TxDetails, error) {
	details, err := w.TxStore.TxDetails(ns, &txHash)
	if err != nil {
		return nil, err
	}
	if details == nil {
		return nil, fmt.Errorf("%w: txid %v", ErrNoTx, txHash)
	}
	if details.Block.Height != -1 {
		return nil, fmt.Errorf("%w: txid %v", ErrTxConfirmed, txHash)
	}

	return details, nil
}

// RemoveTransaction removes txHash and all its pending descendants from
// the local wallet and returns the removed IDs, txHash first. The expected IDs
// must match the exact set of pending descendants. Omitting them approves
// none. On ErrDependenciesChanged, preview the transaction again.
//
// Warn the user before releasing the inputs. Local removal cannot cancel
// a transaction already held by peers, and it may still confirm.
func (w *Wallet) RemoveTransaction(txHash chainhash.Hash, expected ...chainhash.Hash) ([]chainhash.Hash, error) {
	w.pendingMu.Lock()
	defer w.pendingMu.Unlock()
	if w.submitting[txHash] {
		return nil, errSubmitting
	}
	removed := []chainhash.Hash{txHash}
	err := walletdb.Update(w.db, func(dbTx walletdb.ReadWriteTx) error {
		txmgrNs := dbTx.ReadWriteBucket(wtxmgrNamespaceKey)

		details, err := w.pendingTxDetails(txmgrNs, txHash)
		if err != nil {
			return err
		}

		before, err := w.TxStore.UnminedTxHashes(txmgrNs)
		if err != nil {
			return err
		}
		err = w.TxStore.RemoveUnminedTx(txmgrNs, &details.TxRecord)
		if err != nil {
			return err
		}
		after, err := w.TxStore.UnminedTxHashes(txmgrNs)
		if err != nil {
			return err
		}

		kept := make(map[chainhash.Hash]struct{}, len(after))
		for _, hash := range after {
			kept[*hash] = struct{}{}
		}
		for _, hash := range before {
			if _, ok := kept[*hash]; !ok && *hash != txHash {
				// Roll back the removal if it also removed an in-flight child.
				if w.submitting[*hash] {
					return errSubmitting
				}
				removed = append(removed, *hash)
			}
		}
		if !approvedIDs(removed[1:], expected) {
			return ErrDependenciesChanged
		}
		return nil
	})
	if err != nil {
		return nil, err
	}

	return removed, nil
}

// RebroadcastTransaction announces the original signed transactions in
// dependency order, ending with txHash. The expected IDs must match the exact
// set of pending ancestors. Omitting them approves none. On ErrDependenciesChanged,
// preview the transaction again.
//
// The returned IDs include transactions requested by peers, even if a later
// relay failed. A request does not prove acceptance. Peers may already have a
// parent, so lack of a request for that parent alone does not stop the chain.
func (w *Wallet) RebroadcastTransaction(txHash chainhash.Hash, expected ...chainhash.Hash) ([]chainhash.Hash, error) {
	chainClient, err := w.requireChainClient()
	if err != nil {
		return nil, err
	}

	toAnnounce, err := w.paymentsToRelay(txHash, expected)
	if err != nil {
		return nil, err
	}

	defer func() {
		for _, tx := range toAnnounce {
			w.finishSubmission(tx.TxHash())
		}
	}()
	var announced []chainhash.Hash
	for i, tx := range toAnnounce {
		progress, err := chainClient.SyncProgress()
		if err != nil {
			return announced, err
		}
		if progress.Connections == 0 || progress.RelayPeers == 0 {
			return announced, errors.New("no connected relay peer")
		}
		err = relayTransaction(chainClient, tx)
		if chain.TransactionRequested(err) {
			announced = append(announced, tx.TxHash())
		}
		if err != nil && (!errors.Is(err, chain.ErrTxNotRelayed) || i == len(toAnnounce)-1) {
			return announced, err
		}
	}

	return announced, nil
}

// paymentsToRelay reserves only the reviewed payment and its pending ancestors.
func (w *Wallet) paymentsToRelay(id chainhash.Hash, expected []chainhash.Hash) ([]*wire.MsgTx, error) {
	w.pendingMu.Lock()
	defer w.pendingMu.Unlock()
	var txs []*wire.MsgTx
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(wtxmgrNamespaceKey)
		if _, err := w.pendingTxDetails(ns, id); err != nil {
			return err
		}
		var err error
		txs, err = w.TxStore.UnminedTxs(ns)
		return err
	})
	if err != nil {
		return nil, err
	}
	txs = unminedAncestry(id, txs)
	if len(txs) == 0 {
		return nil, ErrNoTx
	}
	var parents []chainhash.Hash
	for _, p := range txs[:len(txs)-1] {
		parents = append(parents, p.TxHash())
	}
	if !approvedIDs(parents, expected) {
		return nil, ErrDependenciesChanged
	}
	for _, tx := range txs {
		if w.submitting[tx.TxHash()] {
			return nil, errSubmitting
		}
	}
	if w.submitting == nil {
		w.submitting = make(map[chainhash.Hash]bool)
	}
	for _, tx := range txs {
		w.submitting[tx.TxHash()] = true
	}
	return txs, nil
}

// unminedAncestry returns the transaction txHash preceded by every transaction in unmined that it spends from, directly
// or through other unmined transactions. unmined must be in dependency order, as TxStore.UnminedTxs guarantees: walked
// backwards, every child comes before its parents.
func unminedAncestry(txHash chainhash.Hash, unmined []*wire.MsgTx) []*wire.MsgTx {
	wanted := map[chainhash.Hash]bool{txHash: true}
	var ancestry []*wire.MsgTx
	for _, tx := range slices.Backward(unmined) {
		if !wanted[tx.TxHash()] {
			continue
		}
		ancestry = append(ancestry, tx)
		for _, txIn := range tx.TxIn {
			wanted[txIn.PreviousOutPoint.Hash] = true
		}
	}
	slices.Reverse(ancestry)

	return ancestry
}

// pendingRelatives reads ancestors and descendants from the same
// dependency-ordered set as the requested transaction.
func pendingRelatives(id chainhash.Hash, txs []*wire.MsgTx) (parents, children []string) {
	for _, tx := range unminedAncestry(id, txs) {
		if tx.TxHash() != id {
			parents = append(parents, tx.TxHash().String())
		}
	}
	spends := map[chainhash.Hash]bool{id: true}
	for _, tx := range txs {
		for _, in := range tx.TxIn {
			if spends[in.PreviousOutPoint.Hash] {
				child := tx.TxHash()
				spends[child] = true
				children = append(children, child.String())
				break
			}
		}
	}
	return parents, children
}
