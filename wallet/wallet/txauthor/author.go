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

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcutil"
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

var ErrInsufficientFunds = errors.New("insufficient funds available to construct transaction")

// Input keeps the outpoint, previous output and its spending rules together.
type Input struct {
	OutPoint wire.OutPoint
	Previous wire.TxOut
	Signer   InputSigner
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
	VSize       int64
	ChangeIndex int // -1 when no change is needed
	inputs      []Input
}

// ChangeSource uses a representative script for sizing and dust policy. Only
// call NewScript when a real change output will be included.
type ChangeSource struct {
	Template  []byte
	NewScript func() ([]byte, error)
}

// NewUnsignedTransaction selects inputs in the caller's order. Stop as soon
// as a payment fits, even if its remainder cannot fund a change output.
func NewUnsignedTransaction(outputs []*wire.TxOut, rate btcutil.Amount, candidates iter.Seq[Input],
	change ChangeSource) (*AuthoredTx, error) {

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
	for input := range candidates {
		if input.Signer == nil {
			return nil, fmt.Errorf("unsupported input script for %v", input.OutPoint)
		}
		if input.Previous.Value < 0 || btcutil.Amount(input.Previous.Value) > btcutil.MaxGrain-a.TotalInput {
			return nil, errors.New("input value out of range")
		}
		a.inputs = append(a.inputs, input)
		a.TotalInput += btcutil.Amount(input.Previous.Value)
		in := wire.NewTxIn(&input.OutPoint, nil, nil)
		tx.AddTxIn(in)
		base += in.SerializeSize()
		witness += input.Signer.WitnessSize()
		stripped := base + wire.VarIntSerializeSize(uint64(len(tx.TxIn)))
		a.VSize = blockchain.CalcVsize(stripped, witness)
		fee := txrules.FeeForSerializeSize(rate, int(a.VSize))
		remaining := a.TotalInput - amount
		if remaining < fee {
			continue
		}

		out := wire.NewTxOut(0, change.Template)
		n := uint64(len(outputs))
		withChange := stripped + out.SerializeSize() + wire.VarIntSerializeSize(n+1) - wire.VarIntSerializeSize(n)
		fee = txrules.FeeForSerializeSize(rate, int(blockchain.CalcVsize(withChange, witness)))
		out.Value = int64(remaining - fee)
		if out.Value <= 0 || txrules.IsDustOutput(out, txrules.DefaultRelayFeePerKb) {
			return a, nil
		}
		a.VSize = blockchain.CalcVsize(withChange, witness)
		out.PkScript, err = change.NewScript()
		if err != nil {
			return nil, err
		}
		if len(out.PkScript) != len(change.Template) || txscript.GetScriptClass(out.PkScript) != txscript.GetScriptClass(change.Template) {
			return nil, errors.New("change script does not match fee estimate")
		}
		i := len(outputs)
		tx.TxOut = append(outputs[:i:i], out)
		position, err := rand.Int(rand.Reader, big.NewInt(int64(i+1)))
		if err != nil {
			return nil, err
		}
		a.ChangeIndex = int(position.Int64())
		tx.TxOut[i], tx.TxOut[a.ChangeIndex] = tx.TxOut[a.ChangeIndex], out
		return a, nil
	}
	return nil, ErrInsufficientFunds
}

// Sign builds and verifies all witnesses against the same previous outputs.
func (a *AuthoredTx) Sign() error {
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
	return nil
}
