// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"errors"
	"fmt"
	"iter"
	"slices"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txrules"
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

// PaymentQuote reports the cost of a proposed payment in grains. Quoting
// never derives a change address, unlocks keys or reserves any inputs.
type PaymentQuote struct {
	Amount, Fee, Change btcutil.Amount
	InputCount          int
	VSize               int64
	Tip                 waddrmgr.BlockStamp
	Ancestors           []chainhash.Hash
}

type paymentPlan struct {
	PaymentQuote
	authored *txauthor.AuthoredTx
	account  uint32
	minconf  int32
	inputs   []wtxmgr.Credit
	proofs   map[chainhash.Hash]chainhash.Hash
}

// QuotePayment accepts one output. For Max only its script is used.
func (w *Wallet) QuotePayment(output *wire.TxOut, account uint32, minconf int32, rate btcutil.Amount, maximum bool) (*PaymentQuote, error) {
	plan, err := w.planPayment([]*wire.TxOut{output}, account, minconf, rate, maximum)
	if err != nil {
		return nil, err
	}
	return &plan.PaymentQuote, nil
}

func (w *Wallet) planPayment(outputs []*wire.TxOut, account uint32, minconf int32, rate btcutil.Amount, maximum bool) (*paymentPlan, error) {
	if len(outputs) == 0 {
		return nil, txauthor.ErrNoOutputs
	}
	if maximum && len(outputs) != 1 {
		return nil, errors.New("Max requires exactly one recipient")
	}
	if rate < txrules.DefaultRelayFeePerKb {
		return nil, errors.New("fee rate below the minimum relay rate")
	}
	if !maximum {
		for _, out := range outputs {
			if err := txrules.CheckOutput(out, txrules.DefaultRelayFeePerKb); err != nil {
				return nil, err
			}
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
	eligible, err := w.candidates(v, account, minconf)
	if err != nil {
		return nil, err
	}
	var a *txauthor.AuthoredTx
	if maximum {
		a, err = w.maxPayment(outputs[0].PkScript, rate, v, eligible)
	} else {
		template := [34]byte{txscript.OP_1, txscript.OP_DATA_32}
		a, err = txauthor.NewUnsignedTransaction(outputs, rate, w.inputCandidates(eligible), txauthor.ChangeSource{Template: template[:]})
	}
	if err != nil {
		return nil, err
	}
	ancestors := v.ancestors(a.Tx)
	if !v.fits(ancestors, a.VSize) {
		return nil, errors.New("payment exceeds pending transaction limits")
	}
	var change btcutil.Amount
	if a.ChangeIndex >= 0 {
		change = btcutil.Amount(a.Tx.TxOut[a.ChangeIndex].Value)
	}
	quote := PaymentQuote{Amount: a.TotalInput - a.Fee - change, Fee: a.Fee, Change: change,
		InputCount: len(a.Tx.TxIn), VSize: a.VSize, Tip: v.tip, Ancestors: ancestors}
	plan := &paymentPlan{PaymentQuote: quote, authored: a, account: account, minconf: minconf, proofs: make(map[chainhash.Hash]chainhash.Hash)}
	for _, in := range a.Tx.TxIn {
		plan.inputs = append(plan.inputs, v.outputs[in.PreviousOutPoint].Credit)
	}
	for _, id := range ancestors {
		plan.proofs[id] = v.pending[id].WitnessHash()
	}
	return plan, nil
}

// Max normally fits in one transaction. At the package limit find the
// largest prefix (confirmed coins first) that leaves room for the child.
func (w *Wallet) maxPayment(script []byte, rate btcutil.Amount, v *spendView, credits []wtxmgr.Credit) (*txauthor.AuthoredTx, error) {
	selectMax := func(n int) (*txauthor.AuthoredTx, error) {
		return txauthor.NewMaxTransaction(script, rate, w.inputCandidates(credits[:n]))
	}
	a, err := selectMax(len(credits))
	if err != nil || v.fits(v.ancestors(a.Tx), a.VSize) {
		return a, err
	}
	lo, hi := 0, len(credits)
	for lo+1 < hi {
		mid := (lo + hi) / 2
		a, err = selectMax(mid)
		if errors.Is(err, txauthor.ErrInsufficientFunds) {
			lo = mid
			continue
		}
		if err != nil {
			return nil, err
		}
		if v.fits(v.ancestors(a.Tx), a.VSize) {
			lo = mid
		} else {
			hi = mid
		}
	}
	return selectMax(lo)
}

// PaymentReview is the user's approval for this submission only.
type PaymentReview struct {
	Max       bool
	FeeLimit  btcutil.Amount
	Ancestors []chainhash.Hash
}

var ErrReviewRequired = errors.New("payment changed, review a new quote before sending")

func (p *paymentPlan) checkReview(outputs []*wire.TxOut, review *PaymentReview) error {
	if review == nil {
		if len(p.Ancestors) != 0 {
			return fmt.Errorf("%w: pending parents may be missing from peers and will not be sent automatically", ErrReviewRequired)
		}
		return nil
	}
	if p.Fee > review.FeeLimit || !slices.Equal(p.Ancestors, review.Ancestors) || (review.Max && p.Amount != btcutil.Amount(outputs[0].Value)) {
		return ErrReviewRequired
	}
	return nil
}

// Revalidate after signing against the write transaction that reserves
// the inputs. Never silently substitute a different input or ancestor.
func (w *Wallet) recheckPayment(tx walletdb.ReadTx, p *paymentPlan, progress *chain.SyncProgress) error {
	v, err := w.spendView(tx, spendLocks{w.submitting, w.lockedOutpoints})
	if err != nil {
		return err
	}
	if reason := syncStatus(progress, v.tip, w.ChainSynced()).SendUnavailable; reason != "" {
		// The transaction was signed but never recorded. Reserve the
		// preflight error for failures before signing.
		return fmt.Errorf("%w: %s", ErrReviewRequired, reason)
	}
	v.proofs = p.proofs
	for _, input := range p.inputs {
		current := v.outputs[input.OutPoint]
		if !w.eligible(v, current, p.minconf) || current.Account != p.account || current.Amount != input.Amount || !bytes.Equal(current.PkScript, input.PkScript) {
			return fmt.Errorf("%w: input %v is no longer available", ErrReviewRequired, input.OutPoint)
		}
	}
	if !slices.Equal(v.ancestors(p.authored.Tx), p.Ancestors) || !v.fits(p.Ancestors, p.VSize) {
		return ErrReviewRequired
	}
	return nil
}

func (w *Wallet) signPayment(plan *paymentPlan, account uint32) error {
	a := plan.authored
	if a.ChangeIndex >= 0 {
		w.newAddrMtx.Lock()
		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			addr, err := w.newChangeAddress(tx.ReadWriteBucket(waddrmgrNamespaceKey), account)
			if err != nil {
				return err
			}
			script, err := txscript.PayToAddrScript(addr)
			if err != nil {
				return err
			}
			return a.SetChange(script)
		})
		w.newAddrMtx.Unlock()
		if err != nil {
			return err
		}
	}
	return a.Sign()
}
