// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"cmp"
	"errors"
	"fmt"
	"iter"
	"maps"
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
)

// inputCandidates binds each credit to the signer that knows its witness format.
func (v *spendView) inputCandidates(credits []*ownedOutput) iter.Seq[txauthor.Input] {
	return func(yield func(txauthor.Input) bool) {
		var pending bool
		for _, c := range credits {
			input := txauthor.Input{
				OutPoint: c.OutPoint,
				Previous: wire.TxOut{Value: int64(c.Amount), PkScript: c.PkScript},
			}
			if tr, ok := c.ManagedAddress.(waddrmgr.ManagedTaprootAddress); ok {
				input.Signer = txauthor.TaprootSigner{Key: tr.PrivKey, Root: tr.TapscriptRoot()}
			}
			pending = pending || c.Height < 0
			if pending {
				input.Fits = v.fitsInputs
			}
			if !yield(input) {
				return
			}
		}
	}
}

func retryableFundingError(err error) bool {
	return errors.Is(err, txauthor.ErrInsufficientFunds) || errors.Is(err, txauthor.ErrTxTooLarge)
}

// authorPayment tries confirmed funds first. With pending change, try
// bounded alternatives for package and fee constraints. These attempts
// only build unsigned transactions, never retry signing or publication.
func (v *spendView) authorPayment(coins []*ownedOutput, outputs []*wire.TxOut,
	rate btcutil.Amount, maximum bool) (*txauthor.AuthoredTx, error) {

	author := func(pool []*ownedOutput) (*txauthor.AuthoredTx, error) {
		inputs := v.inputCandidates(pool)
		if maximum {
			return txauthor.NewMaxTransaction(outputs[0].PkScript, rate, inputs)
		}
		template := [34]byte{txscript.OP_1, txscript.OP_DATA_32}
		return txauthor.NewUnsignedTransaction(outputs, rate, inputs, template[:])
	}
	best, err := author(coins)
	if len(coins) < 2 ||
		coins[len(coins)-1].Height >= 0 ||
		(err == nil && !maximum) ||
		(err != nil && !retryableFundingError(err)) {
		return best, err
	}
	for pool := range v.fundingAlternatives(coins) {
		next, nextErr := author(pool)
		if nextErr != nil {
			if retryableFundingError(nextErr) {
				continue
			}
			return nil, nextErr
		}
		if !maximum {
			return next, nil
		}
		if best == nil || next.TotalInput-next.Fee > best.TotalInput-best.Fee {
			best, err = next, nil
		}
	}
	return best, err
}

// fundingAlternatives preserves candidate order within each subset.
// Larger wallets use a bounded number of passes instead of a subset search.
func (v *spendView) fundingAlternatives(coins []*ownedOutput) iter.Seq[[]*ownedOutput] {
	return func(yield func([]*ownedOutput) bool) {
		// At most 254 alternatives. The full set has already been tried.
		if len(coins) <= 8 {
			pool := make([]*ownedOutput, 0, len(coins))
			for mask := (1 << len(coins)) - 2; mask > 0; mask-- {
				pool = pool[:0]
				for i, coin := range coins {
					if mask&(1<<i) != 0 {
						pool = append(pool, coin)
					}
				}
				if !yield(pool) {
					return
				}
			}
			return
		}

		// Try the most valuable coins at each depth before preferring
		// smaller packages. Either count or size can be the binding limit.
		sizes := make(map[chainhash.Hash]int64)
		for id, ids := range v.verified {
			sizes[id] = v.ancestorSize(ids)
		}
		byCount := func(a, b *ownedOutput) int {
			return cmp.Compare(len(v.verified[a.Hash]), len(v.verified[b.Hash]))
		}
		byPackage := func(a, b *ownedOutput) int {
			return cmp.Or(byCount(a, b), cmp.Compare(sizes[a.Hash], sizes[b.Hash]))
		}
		byValue := func(a, b *ownedOutput) int { return cmp.Compare(b.Amount, a.Amount) }
		// A small shallow payment and a large deep one can each displace
		// two more valuable inputs. Try value per package slot as well.
		valuePerSlot := func(out *ownedOutput) btcutil.Amount {
			return out.Amount / btcutil.Amount(1+len(v.verified[out.Hash]))
		}
		bySlot := func(a, b *ownedOutput) int { return cmp.Compare(valuePerSlot(b), valuePerSlot(a)) }
		for _, order := range []func(a, b *ownedOutput) int{byCount, byPackage, byValue, bySlot} {
			if slices.IsSortedFunc(coins, order) {
				continue
			}
			slices.SortStableFunc(coins, order)
			if !yield(coins) {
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
	// Inputs lists the planned inputs in transaction order. A review must
	// repeat them, so it approves one payment from these inputs only.
	Inputs []wire.OutPoint
}

type paymentPlan struct {
	PaymentQuote
	authored *txauthor.AuthoredTx
	account  *uint32 // nil pays from all accounts
	minconf  int32
	proofs   map[chainhash.Hash]chainhash.Hash
}

// QuotePayment accepts one output. For Max only its script is used. It pays
// from all accounts, as SendPayment does with a nil account.
func (w *Wallet) QuotePayment(output *wire.TxOut, minconf int32,
	rate btcutil.Amount, maximum bool) (*PaymentQuote, error) {

	plan, err := w.planPayment([]*wire.TxOut{output}, nil, minconf, rate, maximum)
	if err != nil {
		return nil, err
	}
	return &plan.PaymentQuote, nil
}

// ErrFeeRateTooLow is returned for rates below the local relay floor.
var ErrFeeRateTooLow = errors.New("fee rate below the minimum relay rate")

func (w *Wallet) planPayment(outputs []*wire.TxOut, account *uint32, minconf int32,
	rate btcutil.Amount, maximum bool) (*paymentPlan, error) {

	if len(outputs) == 0 {
		return nil, txauthor.ErrNoOutputs
	}
	if maximum && len(outputs) != 1 {
		return nil, errors.New("Max requires exactly one recipient")
	}
	if rate < txrules.DefaultRelayFeePerKb {
		return nil, ErrFeeRateTooLow
	}
	if !maximum {
		for _, out := range outputs {
			if err := txrules.CheckOutput(out, txrules.DefaultRelayFeePerKb); err != nil {
				return nil, err
			}
		}
	}
	v, err := w.spendSnapshot()
	if err != nil {
		return nil, err
	}
	a, err := w.selectPayment(v, outputs, account, minconf, rate, maximum)
	if err != nil {
		return nil, err
	}
	ancestors := v.ancestors(a.Tx.TxIn)
	if !v.fits(ancestors, a.VSize) {
		return nil, errors.New("payment exceeds pending transaction limits")
	}
	var change btcutil.Amount
	if a.ChangeIndex >= 0 {
		change = btcutil.Amount(a.Tx.TxOut[a.ChangeIndex].Value)
	}
	inputs := make([]wire.OutPoint, len(a.Tx.TxIn))
	for i, in := range a.Tx.TxIn {
		inputs[i] = in.PreviousOutPoint
	}
	plan := &paymentPlan{
		PaymentQuote: PaymentQuote{
			Amount:     a.TotalInput - a.Fee - change,
			Fee:        a.Fee,
			Change:     change,
			InputCount: len(a.Tx.TxIn),
			VSize:      a.VSize,
			Tip:        v.tip,
			Ancestors:  ancestors,
			Inputs:     inputs,
		},
		authored: a,
		account:  account,
		minconf:  minconf,
		proofs:   make(map[chainhash.Hash]chainhash.Hash, len(ancestors)),
	}
	for _, id := range ancestors {
		plan.proofs[id] = v.pending[id].WitnessHash()
	}
	return plan, nil
}

// singleAccountChoices tries confirmed funds across all accounts before
// considering pending change. Within each pass the lowest account wins.
func singleAccountChoices(eligible []*ownedOutput) [][]*ownedOutput {
	byAccount := make(map[uint32][]*ownedOutput)
	for _, out := range eligible {
		id := out.InternalAccount()
		byAccount[id] = append(byAccount[id], out)
	}
	if len(byAccount) < 2 {
		return nil // The whole-wallet attempt already covers this case.
	}

	var confirmed, withChange [][]*ownedOutput
	for _, id := range slices.Sorted(maps.Keys(byAccount)) {
		coins := byAccount[id]
		// candidates orders confirmed outputs before pending change.
		if i := slices.IndexFunc(coins, func(out *ownedOutput) bool { return out.Height < 0 }); i >= 0 {
			withChange = append(withChange, coins)
			coins = coins[:i]
		}
		if len(coins) > 0 {
			confirmed = append(confirmed, coins)
		}
	}
	return append(confirmed, withChange...)
}

// Whole-wallet payments link accounts on chain only when no single account
// can pay. Max considers all eligible coins together.
func (w *Wallet) selectPayment(v *spendView, outputs []*wire.TxOut, account *uint32, minconf int32,
	rate btcutil.Amount, maximum bool) (*txauthor.AuthoredTx, error) {

	eligible, err := w.candidates(v, account, minconf)
	if err != nil {
		return nil, err
	}
	if account == nil && !maximum {
		for _, coins := range singleAccountChoices(eligible) {
			a, err := v.authorPayment(coins, outputs, rate, false)
			if !retryableFundingError(err) {
				return a, err
			}
		}
	}
	return v.authorPayment(eligible, outputs, rate, maximum)
}

// PaymentReview is the user's approval for this submission only.
type PaymentReview struct {
	Max       bool
	FeeLimit  btcutil.Amount
	Ancestors []chainhash.Hash
	// Inputs repeats the quoted inputs. Once a payment from them is
	// recorded they are reserved, so the same review cannot pay again.
	Inputs []wire.OutPoint
}

var ErrReviewRequired = errors.New("payment changed, review a new quote before sending")

func (p *paymentPlan) checkReview(outputs []*wire.TxOut, review *PaymentReview) error {
	if review == nil {
		if len(p.Ancestors) != 0 {
			return fmt.Errorf("%w: pending parents may be missing from peers and will not be sent automatically",
				ErrReviewRequired)
		}
		return nil
	}
	if p.Fee > review.FeeLimit ||
		!slices.Equal(p.Ancestors, review.Ancestors) ||
		!slices.Equal(p.Inputs, review.Inputs) ||
		(review.Max && p.Amount != btcutil.Amount(outputs[0].Value)) {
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
	for op, previous := range p.authored.PreviousOutputs {
		current := v.outputs[op]
		if !w.eligible(v, current, p.minconf) ||
			(p.account != nil && current.InternalAccount() != *p.account) ||
			int64(current.Amount) != previous.Value ||
			!bytes.Equal(current.PkScript, previous.PkScript) {
			return fmt.Errorf("%w: input %v is no longer available", ErrReviewRequired, op)
		}
	}
	if !slices.Equal(v.ancestors(p.authored.Tx.TxIn), p.Ancestors) || !v.fits(p.Ancestors, p.VSize) {
		return ErrReviewRequired
	}
	return nil
}

func (w *Wallet) signPayment(plan *paymentPlan) error {
	a := plan.authored
	if a.ChangeIndex >= 0 {
		account := uint32(waddrmgr.DefaultAccountNum)
		if plan.account != nil {
			account = *plan.account
		}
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
