// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

// Package txauthor provides transaction creation code for wallets.
package txauthor

import (
	"crypto/rand"
	"errors"
	"fmt"
	"iter"
	"math/big"
	"slices"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/mempool"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txrules"
)

// ErrNoOutputs rejects requests that would pay only change and a fee.
var ErrNoOutputs = errors.New("at least one recipient is required")

// ErrOutputValueOverflow is returned when the TxOut values sum to more than btcutil.MaxGrain.
var ErrOutputValueOverflow = errors.New("sum of transaction output amounts exceeds maximum value")

// SumOutputValues sums TxOut values. A total above btcutil.MaxGrain is refused, as consensus rejects such a
// transaction.
func SumOutputValues(outputs []*wire.TxOut) (btcutil.Amount, error) {
	var totalOutput btcutil.Amount
	for _, txOut := range outputs {
		v := btcutil.Amount(txOut.Value)
		if v < 0 {
			return 0, txrules.ErrAmountNegative
		}
		if v > btcutil.MaxGrain-totalOutput {
			return 0, ErrOutputValueOverflow
		}
		totalOutput += v
	}
	return totalOutput, nil
}

var (
	ErrInsufficientFunds = errors.New("insufficient funds available to construct transaction")
	ErrTxTooLarge        = errors.New("payment exceeds maximum standard transaction size")
)

// MinimumPaymentVSize estimates a single native witness input paying one
// 32-byte witness program without change. Selection checks the full payment.
func MinimumPaymentVSize(signer InputSigner) int64 {
	const stripped = 10 + 41 + 43 // transaction overhead, input, output
	return blockchain.CalcVsize(stripped, 2+signer.WitnessSize())
}

// Input keeps the outpoint, previous output and its spending rules together.
type Input struct {
	OutPoint wire.OutPoint
	Previous wire.TxOut
	Signer   InputSigner
	// Fits optionally checks package limits for the proposed inputs,
	// including this candidate, at the estimated signed size.
	Fits func(inputs []*wire.TxIn, vsize int64) bool
}

// InputSigner describes a native witness spend. Sizing must not consume signing
// state. SignInput is called only after the inputs, outputs and ordering are final.
type InputSigner interface {
	WitnessSize() int // serialized stack including item count and lengths
	SignInput(tx *wire.MsgTx, hashes *txscript.TxSigHashes, index int, prev *wire.TxOut) (wire.TxWitness, error)
}

type AuthoredTx struct {
	Tx          *wire.MsgTx
	TotalInput  btcutil.Amount
	Fee         btcutil.Amount
	VSize       int64
	ChangeIndex int // -1 when no change is needed
	inputs      []Input
	needsChange bool
}

// PreviousOutputs iterates over the exact outpoints, values and scripts
// used to sign. Callers must treat the scripts as read-only.
func (a *AuthoredTx) PreviousOutputs(yield func(wire.OutPoint, wire.TxOut) bool) {
	for _, input := range a.inputs {
		if !yield(input.OutPoint, input.Previous) {
			return
		}
	}
}

// NewUnsignedTransaction selects inputs in the caller's order. Stop as soon
// as a payment fits, even if its remainder cannot fund a change output.
// The template sizes change. Call SetChange before signing if ChangeIndex >= 0.
func NewUnsignedTransaction(outputs []*wire.TxOut, rate btcutil.Amount, candidates iter.Seq[Input],
	changeTemplate []byte) (*AuthoredTx, error) {

	if len(changeTemplate) == 0 {
		return nil, errors.New("missing change template")
	}
	return selectInputs(outputs, rate, candidates, changeTemplate)
}

// NewMaxTransaction pays one recipient the net value of economic inputs.
// The caller's output is never modified.
func NewMaxTransaction(script []byte, rate btcutil.Amount, candidates iter.Seq[Input]) (*AuthoredTx, error) {
	return selectInputs([]*wire.TxOut{wire.NewTxOut(0, script)}, rate, candidates, nil)
}

// A nil change template means to maximize the single recipient output.
func selectInputs(outputs []*wire.TxOut,
	rate btcutil.Amount, candidates iter.Seq[Input], change []byte) (*AuthoredTx, error) {

	if len(outputs) == 0 {
		return nil, ErrNoOutputs
	}
	amount, err := SumOutputValues(outputs)
	if err != nil {
		return nil, err
	}
	tx := &wire.MsgTx{Version: wire.TxVersion, TxOut: outputs}
	a := &AuthoredTx{Tx: tx, ChangeIndex: -1}

	// Track the stripped size incrementally, excluding the input count.
	base := tx.SerializeSizeStripped() - wire.VarIntSerializeSize(0)
	witness := 2 // witness marker and flag
	// Round the combined witness once. A borderline input may only pay
	// for itself together with the next input. Keep the best funded
	// prefix for Max so a trailing input can never reduce the payment.
	var total btcutil.Amount
	var bestCount int
	for input := range candidates {
		if input.Signer == nil {
			return nil, fmt.Errorf("unsupported input script for %v", input.OutPoint)
		}
		if input.Previous.Value < 0 || btcutil.Amount(input.Previous.Value) > btcutil.MaxGrain-total {
			return nil, errors.New("input value out of range")
		}
		in := wire.NewTxIn(&input.OutPoint, nil, nil)
		witnessSize := input.Signer.WitnessSize()
		// This lower bound excludes any extra vbyte due to rounding.
		minSize := in.SerializeSize() + witnessSize/blockchain.WitnessScaleFactor
		if btcutil.Amount(input.Previous.Value) <= txrules.FeeForSerializeSize(rate, minSize) {
			continue
		}
		nextBase := base + in.SerializeSize()
		nextWitness := witness + witnessSize
		stripped := nextBase + wire.VarIntSerializeSize(uint64(len(tx.TxIn)+1))
		vsize := blockchain.CalcVsize(stripped, nextWitness)
		if vsize > mempool.MaxStandardTxVsize {
			if change == nil {
				break
			}
			return nil, ErrTxTooLarge
		}
		fee := txrules.FeeForSerializeSize(rate, int(vsize))
		nextTotal := total + btcutil.Amount(input.Previous.Value)
		remaining := nextTotal - amount
		funded := change != nil && remaining >= fee
		var changeOut *wire.TxOut
		if funded {
			out := wire.NewTxOut(0, change)
			n := uint64(len(outputs))
			withChange := stripped + out.SerializeSize() + wire.VarIntSerializeSize(n+1) - wire.VarIntSerializeSize(n)
			changeSize := blockchain.CalcVsize(withChange, nextWitness)
			changeFee := txrules.FeeForSerializeSize(rate, int(changeSize))
			out.Value = int64(remaining - changeFee)
			if out.Value <= 0 || txrules.IsDustOutput(out, txrules.DefaultRelayFeePerKb) {
				fee = remaining
			} else {
				changeOut, fee, vsize = out, changeFee, changeSize
			}
		}

		inputs := append(tx.TxIn, in)
		if input.Fits != nil && !input.Fits(inputs, vsize) {
			continue
		}
		if vsize > mempool.MaxStandardTxVsize {
			return nil, ErrTxTooLarge
		}
		tx.TxIn = inputs
		base, witness, total = nextBase, nextWitness, nextTotal
		input.Fits = nil // Selection is complete for this input. Release the spend view.
		a.inputs = append(a.inputs, input)
		if funded || total-fee > a.TotalInput-a.Fee {
			a.TotalInput, a.VSize, a.Fee = total, vsize, fee
			bestCount = len(a.inputs)
		}
		if !funded {
			continue
		}
		if changeOut != nil {
			a.ChangeIndex = len(outputs)
			tx.TxOut = append(slices.Clip(outputs), changeOut)
			a.needsChange = true
		}
		return a, nil
	}
	if change == nil && bestCount > 0 {
		tx.TxIn = tx.TxIn[:bestCount]
		a.inputs = a.inputs[:bestCount]
		tx.TxOut[0].Value = int64(a.TotalInput - a.Fee)
		if !txrules.IsDustOutput(tx.TxOut[0], txrules.DefaultRelayFeePerKb) {
			return a, nil
		}
	}
	return nil, ErrInsufficientFunds
}

// SetChange replaces the sizing template only after the wallet has
// approved a real payment. A quote does not need a key or randomness.
func (a *AuthoredTx) SetChange(script []byte) error {
	i := a.ChangeIndex
	if !a.needsChange || i < 0 || i >= len(a.Tx.TxOut) {
		return errors.New("no change output to replace")
	}
	out := a.Tx.TxOut[i]
	if len(script) != len(out.PkScript) || txscript.GetScriptClass(script) != txscript.GetScriptClass(out.PkScript) {
		return errors.New("change script does not match fee estimate")
	}
	position, err := rand.Int(rand.Reader, big.NewInt(int64(len(a.Tx.TxOut))))
	if err != nil {
		return err
	}
	out.PkScript = script
	a.needsChange = false
	a.ChangeIndex = int(position.Int64())
	a.Tx.TxOut[i], a.Tx.TxOut[a.ChangeIndex] = a.Tx.TxOut[a.ChangeIndex], out
	return nil
}

// Sign builds and verifies all witnesses against the same previous outputs.
func (a *AuthoredTx) Sign() error {
	if a.needsChange {
		return errors.New("set the change script before signing")
	}
	tx := a.Tx
	if len(a.inputs) != len(tx.TxIn) {
		return errors.New("transaction input count changed after selection")
	}
	fetcher := txscript.NewMultiPrevOutFetcher(nil)
	for i := range a.inputs {
		input := &a.inputs[i]
		if input.OutPoint != tx.TxIn[i].PreviousOutPoint {
			return errors.New("transaction inputs changed after selection")
		}
		fetcher.AddPrevOut(input.OutPoint, &input.Previous)
	}
	hashes := txscript.NewTxSigHashes(tx, fetcher)
	for i, input := range a.inputs {
		prev := &input.Previous
		witness, err := input.Signer.SignInput(tx, hashes, i, prev)
		if err != nil {
			return fmt.Errorf("sign input %d: %w", i, err)
		}
		if witness.SerializeSize() > input.Signer.WitnessSize() {
			return fmt.Errorf("input %d exceeds estimated witness size", i)
		}
		tx.TxIn[i].SetWitness(witness)
		vm, err := txscript.NewEngine(prev.PkScript, tx, i, txscript.StandardVerifyFlags, nil,
			hashes, prev.Value, fetcher)
		if err != nil {
			return fmt.Errorf("cannot create script engine: %w", err)
		}
		if err := vm.Execute(); err != nil {
			return fmt.Errorf("cannot validate transaction input %d: %w", i, err)
		}
	}
	actual := btcutil.NewTx(tx)
	if err := blockchain.CheckTransactionSanity(actual); err != nil {
		return err
	}
	if blockchain.GetTransactionVsize(actual) != a.VSize {
		return errors.New("signed transaction size differs from estimate")
	}
	outputs, err := SumOutputValues(tx.TxOut)
	if err != nil {
		return err
	}
	if a.Fee < 0 || a.TotalInput-outputs != a.Fee {
		return errors.New("signed transaction fee differs from estimate")
	}
	return nil
}
