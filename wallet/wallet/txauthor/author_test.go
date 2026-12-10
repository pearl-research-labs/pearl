// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package txauthor

import (
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txrules"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txsizes"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func p2trOutputs(amounts ...btcutil.Amount) []*wire.TxOut {
	v := make([]*wire.TxOut, 0, len(amounts))
	for _, a := range amounts {
		// Create a proper P2TR script: OP_1 + 32-byte pubkey
		outScript := make([]byte, txsizes.P2TRPkScriptSize)
		outScript[0] = 0x51 // OP_1 (witness version 1)
		outScript[1] = 0x20 // Push 32 bytes
		// Rest of the bytes remain zero (dummy pubkey for testing)
		v = append(v, wire.NewTxOut(int64(a), outScript))
	}
	return v
}

func makeInputSource(unspents []*wire.TxOut) InputSource {
	// Return outputs in order.
	currentTotal := btcutil.Amount(0)
	currentInputs := make([]*wire.TxIn, 0, len(unspents))
	currentInputValues := make([]btcutil.Amount, 0, len(unspents))
	currentScripts := make([][]byte, 0, len(unspents))
	f := func(target btcutil.Amount) (btcutil.Amount, []*wire.TxIn, []btcutil.Amount, [][]byte, error) {
		for currentTotal < target && len(unspents) != 0 {
			u := unspents[0]
			unspents = unspents[1:]
			nextInput := wire.NewTxIn(&wire.OutPoint{}, nil, nil)
			currentTotal += btcutil.Amount(u.Value)
			currentInputs = append(currentInputs, nextInput)
			currentInputValues = append(currentInputValues, btcutil.Amount(u.Value))
			currentScripts = append(currentScripts, u.PkScript)
		}
		return currentTotal, currentInputs, currentInputValues, currentScripts, nil
	}
	return InputSource(f)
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

func TestNewUnsignedTransactionRejectsInvalidOutputValues(t *testing.T) {
	t.Parallel()

	changeSource := &ChangeSource{
		NewScript:  func() ([]byte, error) { return make([]byte, txsizes.P2TRPkScriptSize), nil },
		ScriptSize: txsizes.P2TRPkScriptSize,
	}

	_, err := NewUnsignedTransaction(p2trOutputs(math.MaxInt64, 1), 1e3, makeInputSource(nil), changeSource)
	assert.ErrorIs(t, err, ErrOutputValueOverflow)

	_, err = NewUnsignedTransaction(p2trOutputs(1e8, -1), 1e3, makeInputSource(nil), changeSource)
	assert.ErrorIs(t, err, txrules.ErrAmountNegative)
}

func TestNewUnsignedTransaction(t *testing.T) {
	t.Parallel()

	tests := []struct {
		UnspentOutputs   []*wire.TxOut
		Outputs          []*wire.TxOut
		RelayFee         btcutil.Amount
		ChangeAmount     btcutil.Amount
		InputSourceError bool
		InputCount       int
	}{
		0: {
			UnspentOutputs:   p2trOutputs(1e8),
			Outputs:          p2trOutputs(1e8),
			RelayFee:         1e3,
			InputSourceError: true,
		},
		1: {
			UnspentOutputs: p2trOutputs(1e8),
			Outputs:        p2trOutputs(1e6),
			RelayFee:       1e3,
			ChangeAmount: 1e8 - 1e6 - txrules.FeeForSerializeSize(1e3,
				txsizes.EstimateVirtualSize(0, 1, 0, 0, p2trOutputs(1e6), txsizes.P2TRPkScriptSize)),
			InputCount: 1,
		},
		2: {
			UnspentOutputs: p2trOutputs(1e8),
			Outputs:        p2trOutputs(1e6),
			RelayFee:       1e4,
			ChangeAmount: 1e8 - 1e6 - txrules.FeeForSerializeSize(1e4,
				txsizes.EstimateVirtualSize(0, 1, 0, 0, p2trOutputs(1e6), txsizes.P2TRPkScriptSize)),
			InputCount: 1,
		},
		3: {
			UnspentOutputs: p2trOutputs(1e8),
			Outputs:        p2trOutputs(1e6, 1e6, 1e6),
			RelayFee:       1e4,
			ChangeAmount: 1e8 - 3e6 - txrules.FeeForSerializeSize(1e4,
				txsizes.EstimateVirtualSize(0, 1, 0, 0, p2trOutputs(1e6, 1e6, 1e6), txsizes.P2TRPkScriptSize)),
			InputCount: 1,
		},
		4: {
			UnspentOutputs: p2trOutputs(1e8),
			Outputs:        p2trOutputs(1e6, 1e6, 1e6),
			RelayFee:       2.55e3,
			ChangeAmount: 1e8 - 3e6 - txrules.FeeForSerializeSize(2.55e3,
				txsizes.EstimateVirtualSize(0, 1, 0, 0, p2trOutputs(1e6, 1e6, 1e6), txsizes.P2TRPkScriptSize)),
			InputCount: 1,
		},

		// Test dust thresholds (546 for a 1e3 relay fee).
		5: {
			UnspentOutputs: p2trOutputs(1e8),
			Outputs: p2trOutputs(1e8 - 545 - txrules.FeeForSerializeSize(1e3,
				txsizes.EstimateVirtualSize(0, 1, 0, 0, p2trOutputs(0), txsizes.P2TRPkScriptSize))),
			RelayFee:     1e3,
			ChangeAmount: 0, // Taproot's lower fees make this dust, so no change output
			InputCount:   1,
		},
		6: {
			UnspentOutputs: p2trOutputs(1e8),
			Outputs: p2trOutputs(1e8 - 546 - txrules.FeeForSerializeSize(1e3,
				txsizes.EstimateVirtualSize(0, 1, 0, 0, p2trOutputs(0), txsizes.P2TRPkScriptSize))),
			RelayFee:     1e3,
			ChangeAmount: 0, // Taproot's lower fees make this dust, so no change output
			InputCount:   1,
		},

		// Test dust thresholds (1392.3 for a 2.55e3 relay fee).
		7: {
			UnspentOutputs: p2trOutputs(1e8),
			Outputs: p2trOutputs(1e8 - 1392 - txrules.FeeForSerializeSize(2.55e3,
				txsizes.EstimateVirtualSize(0, 1, 0, 0, p2trOutputs(0), txsizes.P2TRPkScriptSize))),
			RelayFee:     2.55e3,
			ChangeAmount: 1392,
			InputCount:   1,
		},
		8: {
			UnspentOutputs: p2trOutputs(1e8),
			Outputs: p2trOutputs(1e8 - 1393 - txrules.FeeForSerializeSize(2.55e3,
				txsizes.EstimateVirtualSize(0, 1, 0, 0, p2trOutputs(0), txsizes.P2TRPkScriptSize))),
			RelayFee:     2.55e3,
			ChangeAmount: 1393,
			InputCount:   1,
		},

		// Test two unspent outputs available but only one needed
		// (tested fee only includes one input rather than using a
		// serialize size for each).
		9: {
			UnspentOutputs: p2trOutputs(1e8, 1e8),
			Outputs: p2trOutputs(1e8 - 546 - txrules.FeeForSerializeSize(1e3,
				txsizes.EstimateVirtualSize(0, 1, 0, 0, p2trOutputs(0), txsizes.P2TRPkScriptSize))),
			RelayFee:     1e3,
			ChangeAmount: 0, // Taproot's lower fees make this dust, so no change output
			InputCount:   1,
		},

		// Test that second output is not included to make the change
		// output not dust and be included in the transaction.
		//
		// It's debatable whether or not this is a good idea, but it's
		// how the function was written, so test it anyways.
		10: {
			UnspentOutputs: p2trOutputs(1e8, 1e8),
			Outputs: p2trOutputs(1e8 - 545 - txrules.FeeForSerializeSize(1e3,
				txsizes.EstimateVirtualSize(0, 1, 0, 0, p2trOutputs(0), txsizes.P2TRPkScriptSize))),
			RelayFee:     1e3,
			ChangeAmount: 0, // Taproot's lower fees make this dust, so no change output
			InputCount:   1,
		},

		// Test two unspent outputs available where both are needed.
		11: {
			UnspentOutputs: p2trOutputs(1e8, 1e8),
			Outputs:        p2trOutputs(1e8),
			RelayFee:       1e3,
			ChangeAmount: 1e8 - txrules.FeeForSerializeSize(1e3,
				txsizes.EstimateVirtualSize(0, 2, 0, 0, p2trOutputs(1e8), txsizes.P2TRPkScriptSize)),
			InputCount: 2,
		},

		// Test that zero change outputs are not included
		// (ChangeAmount=0 means don't include any change output).
		12: {
			UnspentOutputs: p2trOutputs(1e8),
			Outputs:        p2trOutputs(1e8),
			RelayFee:       0,
			ChangeAmount:   0,
			InputCount:     1,
		},
	}

	changeSource := &ChangeSource{
		NewScript: func() ([]byte, error) {
			// Only length matters for these tests.
			return make([]byte, txsizes.P2TRPkScriptSize), nil
		},
		ScriptSize: txsizes.P2TRPkScriptSize,
	}

	for i, test := range tests {
		t.Run(fmt.Sprint(i), func(t *testing.T) {
			tx, err := NewUnsignedTransaction(test.Outputs, test.RelayFee, makeInputSource(test.UnspentOutputs),
				changeSource)
			if test.InputSourceError {
				var inputSourceErr InputSourceError
				require.ErrorAs(t, err, &inputSourceErr)
				return
			}
			require.NoError(t, err)
			if test.ChangeAmount == 0 {
				assert.Negative(t, tx.ChangeIndex, "change output added")
			} else {
				require.GreaterOrEqual(t, tx.ChangeIndex, 0, "no change output added")
				assert.Equal(t, test.ChangeAmount, btcutil.Amount(tx.Tx.TxOut[tx.ChangeIndex].Value))
			}
			assert.Len(t, tx.Tx.TxIn, test.InputCount)
		})
	}
}

// TestNewUnsignedTransactionAmountLimits checks that input selection ends for every request: outputs whose total
// exceeds the money supply are refused before any input is selected, a target that the fee lifts above the money
// supply is answered with insufficient funds before any input is selected, and an input source that stops adding
// value ends the selection. The input source fails the test after a few calls, so a selection that does not end
// cannot hang it.
func TestNewUnsignedTransactionAmountLimits(t *testing.T) {
	t.Parallel()

	const maxCalls = 100
	quarter := btcutil.Amount(btcutil.MaxGrain / 4)

	tests := []struct {
		name    string
		outputs []*wire.TxOut
		feeRate btcutil.Amount
		// total is the value of the one input the input source returns on every call.
		total btcutil.Amount
		// wantErr is the error expected; nil expects insufficient funds after calls calls of the input source.
		wantErr error
		calls   int
	}{
		{
			name:    "outputs totalling more than MaxGrain",
			outputs: p2trOutputs(btcutil.MaxGrain, 1),
			feeRate: 1e3,
			wantErr: ErrOutputValueOverflow,
		},
		{
			name:    "outputs totalling MaxGrain",
			outputs: p2trOutputs(quarter, quarter, quarter, quarter),
			feeRate: 1e3,
		},
		{
			name:    "an output of MaxGrain at the largest fee rate",
			outputs: p2trOutputs(btcutil.MaxGrain),
			feeRate: math.MaxInt64,
		},
		{
			name:    "a small output at the largest fee rate",
			outputs: p2trOutputs(1e6),
			feeRate: math.MaxInt64,
			total:   1e8,
			calls:   1,
		},
		{
			// The total meets the first target but not the fee of the inputs it brings.
			name:    "an input source that keeps returning the same total",
			outputs: p2trOutputs(1e6),
			feeRate: 1e5,
			total: 1e6 + txrules.FeeForSerializeSize(1e5,
				txsizes.EstimateVirtualSize(0, 0, 1, 0, p2trOutputs(1e6), txsizes.P2TRPkScriptSize)),
			calls: 2,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			calls := 0
			source := func(btcutil.Amount) (btcutil.Amount, []*wire.TxIn, []btcutil.Amount, [][]byte, error) {
				calls++
				if calls > maxCalls {
					return 0, nil, nil, nil, errors.New("input selection does not end")
				}
				inputs := []*wire.TxIn{wire.NewTxIn(&wire.OutPoint{}, nil, nil)}
				return tt.total, inputs, []btcutil.Amount{tt.total}, [][]byte{p2trOutputs(0)[0].PkScript}, nil
			}
			changeSource := &ChangeSource{
				NewScript:  func() ([]byte, error) { return make([]byte, txsizes.P2TRPkScriptSize), nil },
				ScriptSize: txsizes.P2TRPkScriptSize,
			}

			tx, err := NewUnsignedTransaction(tt.outputs, tt.feeRate, source, changeSource)
			require.Nil(t, tx)
			if tt.wantErr != nil {
				require.ErrorIs(t, err, tt.wantErr)
				require.Zero(t, calls, "inputs were selected for outputs that exceed the money supply")
				return
			}
			var sourceErr InputSourceError
			require.ErrorAs(t, err, &sourceErr)
			require.Equal(t, tt.calls, calls)
		})
	}
}
