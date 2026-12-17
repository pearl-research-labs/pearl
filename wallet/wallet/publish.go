// Copyright (c) 2025-2026 The Pearl Research Labs
// Copyright (c) 2015-2016 The Decred developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"errors"
	"fmt"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// SendOutputs retains the traditional result for independent payments.
func (w *Wallet) SendOutputs(outputs []*wire.TxOut, account uint32, minconf int32,
	rate btcutil.Amount) (*wire.MsgTx, error) {

	tx, _, err := w.SendPayment(outputs, &account, minconf, rate, nil)
	return tx, err
}

// SendPayment records one reviewed payment before its only announcement.
// Once recorded, an uncertain relay is a warning, never a send failure.
// A nil account pays from all accounts.
func (w *Wallet) SendPayment(outputs []*wire.TxOut, account *uint32, minconf int32,
	rate btcutil.Amount, review *PaymentReview) (*wire.MsgTx, string, error) {

	if len(outputs) == 0 {
		return nil, "", txauthor.ErrNoOutputs
	}
	if err := w.requireReady(); err != nil {
		return nil, "", err
	}
	// A legacy whole-wallet send cannot approve pending parents. Let
	// confirmed coins from several accounts fund it when necessary.
	if review == nil && account == nil && minconf == 0 {
		minconf = 1
	}
	var client chain.Interface
	var tx *wire.MsgTx
	var addrs []btcutil.Address
	err := w.withUnlocked(func() error {
		plan, err := w.planPayment(outputs, account, minconf, rate, review != nil && review.Max)
		if err != nil {
			return err
		}
		if err := plan.checkReview(outputs, review); err != nil {
			return err
		}
		if err := w.requireReady(); err != nil {
			return err
		}
		if err := w.finalizePayment(plan); err != nil {
			return err
		}
		if err := plan.authored.Sign(); err != nil {
			return err
		}
		tx = plan.authored.Tx
		if client, err = w.requireChainClient(); err != nil {
			return err
		}
		progress, err := client.SyncProgress()
		if err != nil {
			return err
		}
		addrs, err = w.recordTransaction(plan, progress)
		return err
	})
	if err != nil {
		return nil, "", err
	}
	return tx, w.publishPayment(client, tx, addrs), nil
}

// recordTransaction validates the signed plan and reserves its inputs in
// the same write transaction. A stale proposal cannot evict a pending spend.
func (w *Wallet) recordTransaction(plan *paymentPlan, progress *chain.SyncProgress) ([]btcutil.Address, error) {
	tx := plan.authored.Tx
	rec, err := wtxmgr.NewTxRecordFromMsgTx(tx, time.Now())
	if err != nil {
		return nil, err
	}
	w.pendingMu.Lock()
	defer w.pendingMu.Unlock()
	if w.submitting[rec.Hash] {
		return nil, errSubmitting
	}
	for _, in := range tx.TxIn {
		if w.submitting[in.PreviousOutPoint.Hash] {
			return nil, errSubmitting
		}
	}
	var addrs []btcutil.Address
	err = walletdb.Update(w.db, func(dbtx walletdb.ReadWriteTx) error {
		if err := w.recheckPayment(dbtx, plan, progress); err != nil {
			return err
		}
		var err error
		addrs, err = w.addRelevantTx(dbtx, rec, nil, nil)
		return err
	})
	if err != nil {
		return nil, err
	}
	if w.submitting == nil {
		w.submitting = make(map[chainhash.Hash]bool)
	}
	w.submitting[rec.Hash] = true
	return addrs, nil
}

// relayTransaction normalizes duplicate replies without touching the store.
// Even an "already confirmed" response lacks the block needed to move the
// transaction to mined history and preserve spends of its change.
func relayTransaction(client chain.Interface, tx *wire.MsgTx) error {
	_, err := client.SendRawTransaction(tx)
	if duplicateReply(err) {
		return nil
	}
	return err
}

func duplicateReply(err error) bool {
	return errors.Is(err, chain.ErrTxAlreadyInMempool) || errors.Is(err, chain.ErrTxAlreadyConfirmed)
}

func (w *Wallet) publishPayment(client chain.Interface, tx *wire.MsgTx, addrs []btcutil.Address) string {
	id := tx.TxHash()
	defer w.finishSubmission(id)
	warning := ""
	if err := client.NotifyReceived(addrs); err != nil {
		warning = "Unable to watch payment until the next sync."
		log.Warnf("Unable to watch pending transaction %v: %v", id, err)
	}
	if err := relayTransaction(client, tx); err != nil {
		log.Warnf("Retaining pending transaction %v after broadcast: %q", id, err)
		if errors.Is(err, chain.ErrTxNotRelayed) {
			return "No peer requested this transaction. It remains pending."
		}
		return fmt.Sprintf("Payment remains pending. Relay failed (%v).", err)
	}
	return warning
}

func (w *Wallet) finishSubmission(ids ...chainhash.Hash) {
	w.pendingMu.Lock()
	defer w.pendingMu.Unlock()
	for _, id := range ids {
		delete(w.submitting, id)
	}
}
