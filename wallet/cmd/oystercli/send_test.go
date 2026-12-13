// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParseFeeRateEmptyUsesRelayFloor(t *testing.T) {
	rate, _, err := parseFeeRate("")
	require.NoError(t, err)
	assert.Equal(t, minRelayFeeRate, rate)

	rate, _, err = parseFeeRate(" 0.0002 ")
	require.NoError(t, err)
	assert.EqualValues(t, 20_000, rate)
	assert.Error(t, validateFeeRate("0.000010005"))
}

func TestValidateRecipient(t *testing.T) {
	const (
		mainnetAddr = "prl1paardr2nczq0rx5rqpfwnvpzm497zvux64y0f7wjgcs7xuuuh2nnqksluzv"
		testnetAddr = "tprl1paardr2nczq0rx5rqpfwnvpzm497zvux64y0f7wjgcs7xuuuh2nnqalmzae"
	)

	c := &client{cfg: &config{activeNet: mainNetForTest()}}

	tests := []struct {
		name    string
		address string
		wantErr string
	}{
		{"mainnet address", mainnetAddr, ""},
		{"testnet address", testnetAddr, "not a valid address"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validateRecipient(c, tt.address)
			if tt.wantErr == "" {
				require.NoError(t, err)

				return
			}

			require.EqualError(t, err, tt.wantErr)
		})
	}
}

func TestValidateFeeRate(t *testing.T) {
	assert.NoError(t, validateFeeRate(""))
	assert.NoError(t, validateFeeRate("0.00001"))
	assert.Error(t, validateFeeRate("0"), "zero fee can never relay")
	assert.Error(t, validateFeeRate("0.000009"), "below relay floor")
}
