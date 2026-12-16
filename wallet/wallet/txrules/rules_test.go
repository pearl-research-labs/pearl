// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package txrules

import (
	"math"
	"math/big"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/stretchr/testify/require"
)

// TestFeeForSerializeSize checks the fee against rate*size/1000 computed without a size limit, clamped to MaxGrain,
// for fee rates whose product with the size does not fit int64.
func TestFeeForSerializeSize(t *testing.T) {
	t.Parallel()

	// wrapsRate is the smallest rate whose product with a size of 1000 does not fit uint64.
	const wrapsRate = btcutil.Amount(18446744073709552)

	tests := []struct {
		name string
		rate btcutil.Amount
		size int
		want btcutil.Amount
	}{
		{name: "relay fee", rate: DefaultRelayFeePerKb, size: 250, want: 250},
		{name: "a fee below one grain pays the rate", rate: 1, size: 250, want: 1},
		{name: "a product that fits", rate: 1e8, size: 300, want: 3e7},
		{name: "a product that wraps to a small fee", rate: wrapsRate, size: 1001, want: exactFee(wrapsRate, 1001)},
		{name: "a product that wraps negative", rate: math.MaxInt64 / 2, size: 3, want: exactFee(math.MaxInt64/2, 3)},
		{name: "the largest rate", rate: math.MaxInt64, size: 250, want: btcutil.MaxGrain},
		{name: "a fee of MaxGrain", rate: btcutil.MaxGrain, size: 1000, want: btcutil.MaxGrain},
		{name: "a fee above MaxGrain", rate: btcutil.MaxGrain, size: 1001, want: btcutil.MaxGrain},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			require.Equal(t, tt.want, FeeForSerializeSize(tt.rate, tt.size))
		})
	}
}

// exactFee is rate*size/1000 computed without overflow, clamped to MaxGrain.
func exactFee(rate btcutil.Amount, size int) btcutil.Amount {
	fee := new(big.Int).Mul(big.NewInt(int64(rate)), big.NewInt(int64(size)))
	fee.Quo(fee, big.NewInt(1000))
	if fee.Cmp(big.NewInt(btcutil.MaxGrain)) > 0 {
		return btcutil.MaxGrain
	}
	return btcutil.Amount(fee.Int64())
}
