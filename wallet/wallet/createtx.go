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
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// inputCandidates binds each credit to the signer that knows its witness format.
func (w *Wallet) inputCandidates(credits []wtxmgr.Credit) iter.Seq[txauthor.Input] {
	return func(yield func(txauthor.Input) bool) {
		for _, c := range credits {
			input := txauthor.Input{
				OutPoint: c.OutPoint,
				Previous: wire.TxOut{Value: int64(c.Amount), PkScript: c.PkScript},
			}
			if txscript.IsPayToTaproot(c.PkScript) {
				input.Signer = txauthor.TaprootSigner{Params: w.chainParams, Key: w.taprootKey}
			}
			if !yield(input) {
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
		eligible = slices.DeleteFunc(eligible, func(c wtxmgr.Credit) bool { return submitting[c.Hash] })
		slices.SortFunc(eligible, func(a, b wtxmgr.Credit) int { return cmp.Compare(b.Amount, a.Amount) })
		template := [34]byte{txscript.OP_1, txscript.OP_DATA_32}
		change := txauthor.ChangeSource{
			Template: template[:],
			NewScript: func() ([]byte, error) {
				addr, err := w.newChangeAddress(dbtx.ReadWriteBucket(waddrmgrNamespaceKey), account)
				if err != nil {
					return nil, err
				}
				return txscript.PayToAddrScript(addr)
			},
		}
		tx, err = txauthor.NewUnsignedTransaction(outputs, feePerKb, w.inputCandidates(eligible), change)
		return err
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

func (w *Wallet) findEligibleOutputs(dbtx walletdb.ReadTx, account uint32, minconf int32) ([]wtxmgr.Credit, error) {
	owned, err := w.ownedUnspent(dbtx)
	if err != nil {
		return nil, err
	}
	eligible := make([]wtxmgr.Credit, 0, len(owned))
	for _, output := range owned {
		if output.Account == account && output.Confs >= minconf && !w.LockedOutpoint(output.OutPoint) {
			eligible = append(eligible, output.Credit)
		}
	}
	return eligible, nil
}
