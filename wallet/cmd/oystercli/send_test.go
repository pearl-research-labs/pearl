// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"strings"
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

// TestSendWholeWallet checks that Send offers no account choice: it reads the wallet's spendable balance, refuses an
// amount above it, and quotes and sends from the whole wallet with the address as the first argument.
func TestSendWholeWallet(t *testing.T) {
	const txid = "aa11bc0de2331fd6bb381f5bdc37a20c1c92cd6b71dc7f7f7ea9c1f0b4a1c2d3"
	tests := []struct {
		name   string
		amount string
		want   []string
	}{
		{"amount", "1", []string{
			"getbalancesnapshot[1]",
			"getpaymentquote[" + mainAddr + " 100000000 1000 1 false]",
			"sendpayment[" + mainAddr + " 100000000 1000 1 map[ancestors:[] fee_limit:154 inputs:[] max:false]]",
		}},
		{"Max", "max", []string{
			"getbalancesnapshot[1]",
			"getpaymentquote[" + mainAddr + " 0 1000 1 true]",
			"sendpayment[" + mainAddr + " 100000000 1000 1 map[ancestors:[] fee_limit:154 inputs:[] max:true]]",
		}},
		// The first amount exceeds the spendable balance and is asked again.
		{"above the spendable balance", "2.5\n1", []string{
			"getbalancesnapshot[1]",
			"getpaymentquote[" + mainAddr + " 100000000 1000 1 false]",
			"sendpayment[" + mainAddr + " 100000000 1000 1 map[ancestors:[] fee_limit:154 inputs:[] max:false]]",
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wallet := newFakeWallet(map[string]float64{"default": 0.5, "savings": 0.75})
			c, _ := fakeRPCClient(t, func(req rpcRequest) any {
				switch req.Method {
				case "getbalancesnapshot":
					wallet.respond(req)
					return map[string]any{"available": 200000000}
				case "getpaymentquote":
					wallet.respond(req)
					return map[string]any{"amount": 100000000, "fee": 154, "ancestors": []string{},
						"inputs": []any{}}
				case "sendpayment":
					wallet.respond(req)
					return map[string]any{"txid": txid}
				}
				return wallet.respond(req)
			})
			printed := endOfInput(t, mainAddr+"\n"+tt.amount+"\n\ny\n")

			err := sendScreen(c)
			out := printed()

			require.NoError(t, err)
			var calls []string
			for _, call := range wallet.called() {
				if !strings.HasPrefix(call, "walletislocked") {
					calls = append(calls, call)
				}
			}
			assert.Equal(t, tt.want, calls)
			assert.Equal(t, strings.Contains(tt.amount, "2.5"),
				strings.Contains(out, "exceeds spendable balance (2.00 PRL)"))
			assert.NotContains(t, out, "account")
		})
	}
}
