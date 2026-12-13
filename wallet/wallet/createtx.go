// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"errors"
	"iter"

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
				input.Signer = txauthor.TaprootSigner{Params: w.chainParams, Key: w.TaprootKey}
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
	submitting := w.submissions()
	var authored *txauthor.AuthoredTx
	template := [34]byte{txscript.OP_1, txscript.OP_DATA_32}
	err := walletdb.View(w.db, func(dbtx walletdb.ReadTx) error {
		view, err := w.spendView(dbtx, submitting)
		if err != nil {
			return err
		}
		eligible, err := w.candidates(view, account, minconf)
		if err != nil {
			return err
		}
		change := txauthor.ChangeSource{Template: template[:], NewScript: func() ([]byte, error) { return template[:], nil }}
		authored, err = txauthor.NewUnsignedTransaction(outputs, feePerKb, w.inputCandidates(eligible), change)
		if err != nil {
			return err
		}
		if !view.fits(view.ancestors(authored.Tx), authored.VSize) {
			return errors.New("payment exceeds pending transaction limits")
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if authored.ChangeIndex >= 0 {
		w.newAddrMtx.Lock()
		err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			addr, err := w.newChangeAddress(tx.ReadWriteBucket(waddrmgrNamespaceKey), account)
			if err != nil {
				return err
			}
			script, err := txscript.PayToAddrScript(addr)
			if err != nil {
				return err
			}
			if len(script) != len(template) || txscript.GetScriptClass(script) != txscript.GetScriptClass(template[:]) {
				return errors.New("change script does not match fee estimate")
			}
			authored.Tx.TxOut[authored.ChangeIndex].PkScript = script
			return nil
		})
		w.newAddrMtx.Unlock()
		if err != nil {
			return nil, err
		}
	}
	if err := authored.Sign(); err != nil {
		return nil, err
	}
	return authored, nil
}
