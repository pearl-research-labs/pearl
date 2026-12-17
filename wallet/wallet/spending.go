// Copyright (c) 2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"cmp"
	"errors"
	"maps"
	"slices"
	"time"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/mempool"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txrules"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

// spendView is local to one read of the store. The reservation index
// proves who spends an output, the signed transaction proves who funds it.
type spendView struct {
	tip      waddrmgr.BlockStamp
	outputs  map[wire.OutPoint]*ownedOutput
	reserved map[wire.OutPoint][]chainhash.Hash
	pending  map[chainhash.Hash]*wire.MsgTx
	children map[chainhash.Hash][]chainhash.Hash
	spendLocks
	// Non-nil only during final recording. Never run signatures in a writer.
	proofs map[chainhash.Hash]chainhash.Hash
	// A nil entry denotes an invalid parent or a cycle.
	verified map[chainhash.Hash][]chainhash.Hash
}

type spendLocks struct {
	submitting map[chainhash.Hash]bool
	locked     map[wire.OutPoint]struct{}
}

// withSpendView opens the database snapshot under the same lock as
// recordTransaction. A reader cannot see new change without its in-flight
// reservation. Release the lock before scanning outputs or checking signatures.
func (w *Wallet) withSpendView(fn func(walletdb.ReadTx, *spendView) error) (err error) {
	w.pendingMu.Lock()
	tx, err := w.db.BeginReadTx()
	locks := spendLocks{maps.Clone(w.submitting), maps.Clone(w.lockedOutpoints)}
	w.pendingMu.Unlock()
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := tx.Rollback(); err == nil {
			err = closeErr
		}
	}()
	v, err := w.spendView(tx, locks)
	if err != nil {
		return err
	}
	return fn(tx, v)
}

func (w *Wallet) spendSnapshot() (*spendView, error) {
	var snapshot *spendView
	err := w.withSpendView(func(_ walletdb.ReadTx, v *spendView) error {
		snapshot = v
		return nil
	})
	return snapshot, err
}

func (w *Wallet) spendView(tx walletdb.ReadTx, locks spendLocks) (*spendView, error) {
	ns := tx.ReadBucket(wtxmgrNamespaceKey)
	addrNS := tx.ReadBucket(waddrmgrNamespaceKey)
	tip, err := waddrmgr.FetchSyncedTo(addrNS)
	if err != nil {
		return nil, err
	}
	credits, reserved, err := w.TxStore.SpendingCredits(ns)
	if err != nil {
		return nil, err
	}
	v := &spendView{
		tip:        *tip,
		outputs:    make(map[wire.OutPoint]*ownedOutput, len(credits)),
		reserved:   reserved,
		spendLocks: locks,
		pending:    make(map[chainhash.Hash]*wire.MsgTx),
		children:   make(map[chainhash.Hash][]chainhash.Hash),
		verified:   make(map[chainhash.Hash][]chainhash.Hash),
	}
	for _, c := range credits {
		out, err := w.ownedCredit(addrNS, c, tip.Height)
		if err != nil {
			return nil, err
		}
		if out != nil {
			v.outputs[c.OutPoint] = out
		}
	}
	pending, err := w.TxStore.UnminedTxs(ns)
	if err != nil {
		return nil, err
	}
	for _, p := range pending {
		id := p.TxHash()
		v.pending[id] = p
		for _, in := range p.TxIn {
			parent := in.PreviousOutPoint.Hash
			v.children[parent] = append(v.children[parent], id)
		}
	}
	return v, nil
}

// descendantsFit counts each known descendant once, including the
// ancestor itself, leaving room for the proposed payment.
func (v *spendView) descendantsFit(id chainhash.Hash) bool {
	queue := []chainhash.Hash{id}
	seen := make(map[chainhash.Hash]bool)
	for len(queue) > 0 {
		id, queue = queue[0], queue[1:]
		if seen[id] {
			continue
		}
		seen[id] = true
		if len(seen) >= mempool.DefaultDescendantCountLimit {
			return false
		}
		queue = append(queue, v.children[id]...)
	}
	return true
}

// verifyParent walks back to confirmed wallet funds. Height locks are
// evaluated for the next block. We cannot prove time locks from the wallet
// checkpoint alone, so never rely on the wall clock for these.
func (w *Wallet) verifyParent(v *spendView, id chainhash.Hash, depth int) []chainhash.Hash {
	if depth >= mempool.DefaultAncestorCountLimit || v.submitting[id] {
		return nil
	}
	if proof, ok := v.verified[id]; ok {
		return proof
	}
	v.verified[id] = nil
	parent := v.pending[id]
	if parent == nil || !v.descendantsFit(id) {
		return nil
	}
	tx := btcutil.NewTx(parent)
	if err := blockchain.CheckTransactionSanity(tx); err != nil {
		return nil
	}
	if err := mempool.CheckTransactionStandard(
		tx, v.tip.Height+1, time.Unix(0, 0), txrules.DefaultRelayFeePerKb, mempool.DefaultMaxTxVersion,
	); err != nil {
		return nil
	}
	var total btcutil.Amount
	prevs := txscript.NewMultiPrevOutFetcher(nil)
	var ids []chainhash.Hash
	for _, in := range parent.TxIn {
		op := in.PreviousOutPoint
		prev := v.outputs[op]
		spenders := v.reserved[op]
		if prev == nil || len(spenders) != 1 || spenders[0] != id || !w.mature(prev) {
			return nil
		}
		if parent.Version >= 2 && in.Sequence&wire.SequenceLockTimeDisabled == 0 {
			relative := int32(in.Sequence & wire.SequenceLockTimeMask)
			if relative > prev.Confs || (relative != 0 && in.Sequence&wire.SequenceLockTimeIsSeconds != 0) {
				return nil
			}
		}
		if prev.Confs == 0 {
			if prev.Height != -1 || !prev.Internal() {
				return nil
			}
			ancestors := w.verifyParent(v, op.Hash, depth+1)
			if ancestors == nil {
				return nil
			}
			ids = mergeParents(ids, ancestors)
			if len(ids)+2 > mempool.DefaultAncestorCountLimit {
				return nil
			}
		}
		if prev.Amount < 0 || prev.Amount > btcutil.MaxGrain-total {
			return nil
		}
		total += prev.Amount
		prevs.AddPrevOut(op, wire.NewTxOut(int64(prev.Amount), prev.PkScript))
	}
	for _, out := range parent.TxOut {
		total -= btcutil.Amount(out.Value)
		if total < 0 {
			return nil
		}
	}
	// Standardness checks dust, not the fee paid by the parent.
	size := blockchain.GetTransactionVsize(tx)
	if total < txrules.FeeForSerializeSize(txrules.DefaultRelayFeePerKb, int(size)) {
		return nil
	}
	if v.proofs != nil {
		// Txids in the signed inputs commit to the exact previous outputs.
		// Only reuse a verification for byte-identical witness data.
		if hash, ok := v.proofs[id]; !ok || hash != parent.WitnessHash() {
			return nil
		}
	} else {
		hashes := txscript.NewTxSigHashes(parent, prevs)
		for i, in := range parent.TxIn {
			out := prevs.FetchPrevOutput(in.PreviousOutPoint)
			vm, err := txscript.NewEngine(
				out.PkScript, parent, i, txscript.StandardVerifyFlags, nil, hashes, out.Value, prevs,
			)
			if err != nil || vm.Execute() != nil {
				return nil
			}
		}
	}
	ids = append(ids, id)
	v.verified[id] = ids
	return ids
}

// Packages are bounded by the node's small ancestor count limit.
func mergeParents(ids, parents []chainhash.Hash) []chainhash.Hash {
	for _, id := range parents {
		if !slices.Contains(ids, id) {
			ids = append(ids, id)
		}
	}
	return ids
}

func (v *spendView) ancestorSize(ids []chainhash.Hash) int64 {
	var size int64
	for _, id := range ids {
		size += blockchain.GetTransactionVsize(btcutil.NewTx(v.pending[id]))
	}
	return size
}

func (v *spendView) fits(ids []chainhash.Hash, childSize int64) bool {
	return len(ids)+1 <= mempool.DefaultAncestorCountLimit &&
		childSize+v.ancestorSize(ids) <= mempool.DefaultAncestorSizeLimit
}

func (w *Wallet) eligible(v *spendView, out *ownedOutput, minconf int32) bool {
	if out == nil || out.signer == nil || !w.mature(out) || len(v.reserved[out.OutPoint]) != 0 || out.Confs < minconf {
		return false
	}
	if _, locked := v.locked[out.OutPoint]; locked || v.submitting[out.Hash] {
		return false
	}
	if out.Confs > 0 {
		return true
	}
	if out.Height != -1 || !out.Internal() {
		return false
	}
	ids := w.verifyParent(v, out.OutPoint.Hash, 1)
	return ids != nil && v.fits(ids, txauthor.MinimumPaymentVSize(out.signer))
}

// candidates lists the eligible coins of one account, or of every account
// when account is nil.
func (w *Wallet) candidates(v *spendView, account *uint32, minconf int32) ([]*ownedOutput, error) {
	if minconf < 0 {
		return nil, errors.New("negative spend confirmation depth")
	}
	var eligible []*ownedOutput
	for _, out := range v.outputs {
		if (account == nil || out.InternalAccount() == *account) && w.eligible(v, out, minconf) {
			eligible = append(eligible, out)
		}
	}
	slices.SortFunc(eligible, func(a, b *ownedOutput) int {
		if a.Height < 0 && b.Height >= 0 {
			return 1
		}
		if b.Height < 0 && a.Height >= 0 {
			return -1
		}
		if a.Amount != b.Amount {
			return cmp.Compare(b.Amount, a.Amount)
		}
		if a.OutPoint.Hash != b.OutPoint.Hash {
			return bytes.Compare(a.OutPoint.Hash[:], b.OutPoint.Hash[:])
		}
		return cmp.Compare(a.Index, b.Index)
	})
	return eligible, nil
}

func (v *spendView) fitsInputs(inputs []*wire.TxIn, childSize int64) bool {
	return v.fits(v.ancestors(inputs), childSize)
}

func (v *spendView) ancestors(inputs []*wire.TxIn) []chainhash.Hash {
	var ids []chainhash.Hash
	for _, in := range inputs {
		ids = mergeParents(ids, v.verified[in.PreviousOutPoint.Hash])
	}
	return ids
}
