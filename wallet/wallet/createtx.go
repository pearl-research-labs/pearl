// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"cmp"
	"iter"
	"maps"
	"slices"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

func inputCandidates(credits []*ownedOutput) iter.Seq[txauthor.Input] {
	return func(yield func(txauthor.Input) bool) {
		for _, credit := range credits {
			if !yield(credit.input()) {
				return
			}
		}
	}
}

func (w *Wallet) txToOutputs(outputs []*wire.TxOut, account uint32, minconf int32,
	feePerKb btcutil.Amount) (*txauthor.AuthoredTx, error) {

	if _, err := w.requireChainClient(); err != nil {
		return nil, err
	}
	// A rejected first submission can still lose its change. Snapshot
	// these parents before opening the database, in pendingMu lock order.
	// The caller serializes new sends through recording the payment.
	w.pendingMu.Lock()
	submitting := maps.Clone(w.submitting)
	w.pendingMu.Unlock()

	w.newAddrMtx.Lock()
	var tx *txauthor.AuthoredTx
	err := walletdb.Update(w.db, func(dbtx walletdb.ReadWriteTx) error {
		eligible, err := w.findEligibleOutputs(dbtx, account, minconf)
		if err != nil {
			return err
		}
		eligible = slices.DeleteFunc(eligible, func(c *ownedOutput) bool { return submitting[c.Hash] })
		slices.SortFunc(eligible, func(a, b *ownedOutput) int { return cmp.Compare(b.Amount, a.Amount) })
		change := changeForAccount(account)
		tx, err = txauthor.NewUnsignedTransaction(outputs, feePerKb, inputCandidates(eligible), change.template)
		if err != nil || tx.ChangeIndex < 0 {
			return err
		}
		return change.setChange(w, dbtx, tx)
	})
	w.newAddrMtx.Unlock()
	if err != nil {
		return nil, err
	}
	// Commit any change derivation before signing. The caller holds lockStateMu
	// through signing and recording, but no database writer is held here.
	if err := tx.Sign(); err != nil {
		return nil, err
	}
	return tx, nil
}

func (w *Wallet) findEligibleOutputs(dbtx walletdb.ReadTx, account uint32, minconf int32) ([]*ownedOutput, error) {
	owned, err := w.ownedUnspent(dbtx)
	if err != nil {
		return nil, err
	}
	eligible := make([]*ownedOutput, 0, len(owned))
	for i := range owned {
		output := &owned[i]
		if output.signer != nil && output.InternalAccount() == account && output.Confs >= minconf && !w.LockedOutpoint(output.OutPoint) {
			eligible = append(eligible, output)
		}
	}
	return eligible, nil
}
