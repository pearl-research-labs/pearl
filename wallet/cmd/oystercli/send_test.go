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

// TestSendAccountPicker checks the Send from picker: one account is offered alone, and with several accounts "All
// accounts" comes first, is preselected and quotes and sends with "*", while each account can still be picked.
func TestSendAccountPicker(t *testing.T) {
	const txid = "aa11bc0de2331fd6bb381f5bdc37a20c1c92cd6b71dc7f7f7ea9c1f0b4a1c2d3"
	tests := []struct {
		name     string
		accounts map[string]float64
		pick     string
		want     string
		allShown bool
	}{
		{"one account", map[string]float64{"default": 5}, "1", "default", false},
		{"one account, Enter", map[string]float64{"default": 5}, "", "default", false},
		{"several accounts, first choice", map[string]float64{"default": 0.5, "savings": 0.75}, "1", "*", true},
		{"several accounts, Enter", map[string]float64{"default": 0.5, "savings": 0.75}, "", "*", true},
		{"several accounts, one picked", map[string]float64{"default": 5, "savings": 2}, "3", "savings", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wallet := newFakeWallet(tt.accounts)
			c, _ := fakeRPCClient(t, func(req rpcRequest) any {
				switch req.Method {
				case "getpaymentquote":
					wallet.respond(req)
					return map[string]any{"amount": 100000000, "fee": 154}
				case "sendpayment":
					wallet.respond(req)
					return map[string]any{"txid": txid}
				}
				return wallet.respond(req)
			})
			printed := endOfInput(t, tt.pick+"\n"+mainAddr+"\n1\n\ny\n")

			err := sendScreen(c)
			out := printed()

			require.NoError(t, err)
			var account []string
			for _, call := range wallet.called() {
				method, params, _ := strings.Cut(call, "[")
				if method == "getpaymentquote" || method == "sendpayment" {
					account = append(account, method+" "+strings.Fields(params)[0])
				}
			}
			assert.Equal(t, []string{"getpaymentquote " + tt.want, "sendpayment " + tt.want}, account)
			assert.Equal(t, tt.allShown, strings.Contains(out, "All accounts"))
		})
	}
}
