// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package txauthor

import (
	"math"
	"slices"
	"testing"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txrules"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func p2trOutputs(amounts ...btcutil.Amount) []*wire.TxOut {
	v := make([]*wire.TxOut, 0, len(amounts))
	for _, a := range amounts {
		// Create a proper P2TR script: OP_1 + 32-byte pubkey
		outScript := make([]byte, 34)
		outScript[0] = 0x51 // OP_1 (witness version 1)
		outScript[1] = 0x20 // Push 32 bytes
		// Rest of the bytes remain zero (dummy pubkey for testing)
		v = append(v, wire.NewTxOut(int64(a), outScript))
	}
	return v
}

func TestSumOutputValues(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		outputs []*wire.TxOut
		want    btcutil.Amount
		wantErr error
	}{
		{name: "sums values", outputs: p2trOutputs(1e8, 2e8), want: 3e8},
		{name: "accepts a zero value", outputs: p2trOutputs(0, 1e8), want: 1e8},
		{name: "accepts a total of MaxGrain", outputs: p2trOutputs(btcutil.MaxGrain-1, 1), want: btcutil.MaxGrain},
		{
			name:    "rejects a total above MaxGrain",
			outputs: p2trOutputs(btcutil.MaxGrain, 1),
			wantErr: ErrOutputValueOverflow,
		},
		{
			name:    "rejects a total that does not fit int64",
			outputs: p2trOutputs(math.MaxInt64, 1),
			wantErr: ErrOutputValueOverflow,
		},
		{name: "rejects a negative value", outputs: p2trOutputs(1e8, -1), wantErr: txrules.ErrAmountNegative},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := SumOutputValues(tt.outputs)
			require.ErrorIs(t, err, tt.wantErr)
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestInputSelection(t *testing.T) {
	input := Input{Previous: *p2trOutputs(100_000)[0], Signer: TaprootSigner{}}
	change := input.Previous.PkScript
	for _, test := range []struct {
		name    string
		outputs []*wire.TxOut
		rate    btcutil.Amount
		want    error
	}{
		{"empty", nil, 1000, ErrNoOutputs},
		{"negative", p2trOutputs(-1), 1000, txrules.ErrAmountNegative},
		{"overflow", p2trOutputs(math.MaxInt64, 1), 1000, ErrOutputValueOverflow},
		{"large fee", p2trOutputs(1), math.MaxInt64, ErrInsufficientFunds},
		{"insufficient", p2trOutputs(99_890), 1000, ErrInsufficientFunds},
		{"exact", p2trOutputs(99_889), 1000, nil},
		{"dust", p2trOutputs(99_600), 1000, nil},
		{"no fee", p2trOutputs(100_000), 0, nil},
	} {
		t.Run(test.name, func(t *testing.T) {
			tx, err := NewUnsignedTransaction(test.outputs, test.rate, slices.Values([]Input{input}), change)
			require.ErrorIs(t, err, test.want)
			if err == nil {
				require.Equal(t, -1, tx.ChangeIndex)
			}
		})
	}
}

func TestOrdinaryPaymentSkipsUneconomicInput(t *testing.T) {
	script := p2trOutputs(0)[0].PkScript
	inputs := []Input{
		{Previous: *p2trOutputs(400)[0], Signer: TaprootSigner{}},
		{Previous: *p2trOutputs(100_000)[0], OutPoint: wire.OutPoint{Index: 1}, Signer: TaprootSigner{}},
	}
	maximum, err := NewMaxTransaction(script, 10_000, slices.Values(inputs))
	require.NoError(t, err)
	require.EqualValues(t, 98_890, maximum.Tx.TxOut[0].Value)
	ordinary, err := NewUnsignedTransaction(p2trOutputs(98_800), 10_000, slices.Values(inputs), script)
	require.NoError(t, err)
	require.Len(t, ordinary.Tx.TxIn, 1)
	require.Equal(t, inputs[1].OutPoint, ordinary.Tx.TxIn[0].PreviousOutPoint)
}

func TestSelectionRoundsWitnessSizeAcrossInputs(t *testing.T) {
	script := p2trOutputs(0)[0].PkScript
	var inputs []Input
	for i, value := range []btcutil.Amount{100_000, 578, 578} {
		inputs = append(inputs, Input{
			Previous: *p2trOutputs(value)[0],
			OutPoint: wire.OutPoint{Index: uint32(i)},
			Signer:   TaprootSigner{},
		})
	}
	// The second input costs 580 grains on its own. The second and
	// third together cost 1,150 grains, less than their combined value.
	for n, want := range map[int]int64{1: 98_890, 2: 98_890, 3: 98_896} {
		maximum, err := NewMaxTransaction(script, 10_000, slices.Values(inputs[:n]))
		require.NoError(t, err)
		require.Equal(t, want, maximum.Tx.TxOut[0].Value)
	}
	ordinary, err := NewUnsignedTransaction(p2trOutputs(98_895), 10_000, slices.Values(inputs), script)
	require.NoError(t, err)
	require.Len(t, ordinary.Tx.TxIn, 3)
	require.EqualValues(t, 2261, ordinary.Fee)
}

func TestMaxPricesEachWitness(t *testing.T) {
	large := largeWitness{make([]byte, 301)}
	inputs := []Input{
		{Previous: *p2trOutputs(100_000)[0], Signer: TaprootSigner{}},
		{OutPoint: wire.OutPoint{Index: 1}, Previous: *p2trOutputs(50_000)[0], Signer: large},
	}
	maximum, err := NewMaxTransaction(inputs[0].Previous.PkScript, 1000, slices.Values(inputs))
	require.NoError(t, err)
	require.Len(t, maximum.Tx.TxIn, 2)
	require.False(t, maximum.Tx.HasWitness())
	maximum.Tx.TxIn[0].SetWitness(wire.TxWitness{make([]byte, 64)})
	maximum.Tx.TxIn[1].SetWitness(wire.TxWitness(large))
	size := blockchain.GetTransactionVsize(btcutil.NewTx(maximum.Tx))
	require.Equal(t, size, maximum.VSize)
	require.EqualValues(t, size, maximum.Fee)
	require.Equal(t, 150_000-size, maximum.Tx.TxOut[0].Value)
}

func TestSigningRequiresFinalChange(t *testing.T) {
	key, err := btcec.NewPrivateKey()
	require.NoError(t, err)
	defer key.Zero()
	script, err := txscript.PayToTaprootScript(txscript.ComputeTaprootKeyNoScript(key.PubKey()))
	require.NoError(t, err)
	calls := 0
	input := Input{
		Previous: *wire.NewTxOut(100_000, script),
		Signer: TaprootSigner{Key: func() (*btcec.PrivateKey, error) {
			calls++
			return key, nil
		}},
	}
	outputs := p2trOutputs(50_000)
	tx, err := NewUnsignedTransaction(outputs, 1000, slices.Values([]Input{input}), outputs[0].PkScript)
	require.NoError(t, err)
	require.ErrorContains(t, tx.Sign(), "change script")
	require.Error(t, tx.SetChange([]byte{0}))
	otherVersion := slices.Clone(script)
	otherVersion[0] = txscript.OP_2
	require.Error(t, tx.SetChange(otherVersion))
	require.ErrorContains(t, tx.Sign(), "change script")
	require.NoError(t, tx.SetChange(script))
	require.Error(t, tx.SetChange(script))
	require.Zero(t, calls)
	require.False(t, tx.Tx.HasWitness())
	require.NoError(t, tx.Sign())
	require.Equal(t, 1, calls)
	require.True(t, tx.Tx.HasWitness())
}

// A synthetic stack with a three-byte item length, used only for sizing.
type largeWitness wire.TxWitness

func (w largeWitness) WitnessSize() int { return wire.TxWitness(w).SerializeSize() }

func (largeWitness) SignInput(*wire.MsgTx, *txscript.TxSigHashes, int, *wire.TxOut) (wire.TxWitness, error) {
	panic("unexpected signature during input selection")
}

// The change output and last selected input can each widen a compact-size count.
func TestFeeAtCompactSizeBoundary(t *testing.T) {
	for _, n := range []int{1, 2, 252, 253} {
		inputs := make([]Input, n)
		outputs := make([]*wire.TxOut, 252)
		script := p2trOutputs(0)[0].PkScript
		large := largeWitness{make([]byte, 301)}
		for i := range inputs {
			inputs[i] = Input{
				OutPoint: wire.OutPoint{Index: uint32(i)},
				Previous: wire.TxOut{Value: 100_000, PkScript: script},
				Signer:   TaprootSigner{},
			}
			if i%2 == 1 {
				inputs[i].Signer = large
			}
		}
		for i := range outputs {
			outputs[i] = wire.NewTxOut(0, script)
		}
		outputs[0].Value = int64(n*100_000 - 50_000)
		tx, err := NewUnsignedTransaction(outputs, 1000, slices.Values(inputs), script)
		require.NoError(t, err)
		require.Len(t, tx.Tx.TxIn, n)
		require.Len(t, tx.Tx.TxOut, 253)
		require.False(t, tx.Tx.HasWitness())
		for i, in := range tx.Tx.TxIn {
			witness := wire.TxWitness{make([]byte, 64)}
			if i%2 == 1 {
				witness = wire.TxWitness(large)
			}
			in.SetWitness(witness)
		}
		sum, err := SumOutputValues(tx.Tx.TxOut)
		require.NoError(t, err)
		require.Equal(t, blockchain.GetTransactionVsize(btcutil.NewTx(tx.Tx)), int64(tx.TotalInput-sum))
	}
}
