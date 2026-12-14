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

	tx, _, err := w.SendPayment(outputs, account, minconf, rate, nil)
	return tx, err
}

// SendPayment records one reviewed payment before its only announcement.
// Once recorded, an uncertain relay is a warning, never a send failure.
func (w *Wallet) SendPayment(outputs []*wire.TxOut, account uint32, minconf int32,
	rate btcutil.Amount, review *PaymentReview) (*wire.MsgTx, string, error) {

	if len(outputs) == 0 {
		return nil, "", txauthor.ErrNoOutputs
	}
	client, err := w.requireChainClient()
	if err != nil {
		return nil, "", err
	}
	if err := w.requireReady(client); err != nil {
		return nil, "", err
	}
	var tx *wire.MsgTx
	var addrs []btcutil.Address
	err = w.withUnlocked(func() error {
		plan, err := w.planPayment(outputs, account, minconf, rate, review != nil && review.Max)
		if err != nil {
			return err
		}
		if err := plan.checkReview(outputs, review); err != nil {
			return err
		}
		if client, err = w.requireChainClient(); err != nil {
			return err
		}
		if err := w.requireReady(client); err != nil {
			return err
		}
		if err := w.signPayment(plan); err != nil {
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
		addrs, err = w.recordTransaction(tx, plan, progress)
		return err
	})
	if err != nil {
		return nil, "", err
	}
	return tx, w.publishPayment(client, tx, addrs), nil
}

// PublishTransaction records and relays a signed transaction supplied by a
// caller. Its bytes may already have been broadcast elsewhere.
func (w *Wallet) PublishTransaction(tx *wire.MsgTx) error {
	client, err := w.requireChainClient()
	if err != nil {
		return err
	}
	addrs, err := w.recordTransaction(tx, nil, nil)
	if err != nil {
		return err
	}
	w.publishPayment(client, tx, addrs)
	return nil
}

// recordTransaction stores a local payment. Unlike a transaction received
// from the backend, a local proposal cannot replace another pending spend.
func (w *Wallet) recordTransaction(tx *wire.MsgTx, plan *paymentPlan,
	progress *chain.SyncProgress) ([]btcutil.Address, error) {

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
		ns := dbtx.ReadBucket(wtxmgrNamespaceKey)
		if plan != nil {
			// Report a stale quote before the store checks for local spend conflicts.
			if err := w.recheckPayment(dbtx, plan, progress); err != nil {
				return err
			}
		} else {
			prior, err := w.TxStore.TxDetails(ns, &rec.Hash)
			if err != nil {
				return err
			}
			if prior != nil {
				if prior.Block.Height != -1 {
					return ErrTxConfirmed
				}
				if prior.MsgTx.WitnessHash() != tx.WitnessHash() {
					return errors.New("signed bytes differ from the stored payment")
				}
			}
		}
		if err := w.TxStore.CheckLocalSpend(ns, rec, plan != nil); err != nil {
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
