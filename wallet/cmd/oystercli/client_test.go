// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestIsRPCErrorCode(t *testing.T) {
	unlock := &btcjson.RPCError{Code: btcjson.ErrRPCWalletUnlockNeeded, Message: "locked"}

	// The send flow relies on this: a locked-wallet error (-13) is what
	// triggers withAutoUnlock's passphrase prompt.
	assert.True(t, isRPCErrorCode(unlock, btcjson.ErrRPCWalletUnlockNeeded))
	assert.True(t, isRPCErrorCode(fmt.Errorf("wrap: %w", unlock), btcjson.ErrRPCWalletUnlockNeeded))

	assert.False(t, isRPCErrorCode(unlock, btcjson.ErrRPCWalletPassphraseIncorrect))
	assert.False(t, isRPCErrorCode(errors.New("plain"), btcjson.ErrRPCWalletUnlockNeeded))
	assert.False(t, isRPCErrorCode(nil, btcjson.ErrRPCWalletUnlockNeeded))
}

// rpcRequest is what fakeRPCClient recorded about the last call it served.
type rpcRequest struct {
	Method string `json:"method"`
	Params []any  `json:"params"`
}

// fakeRPCClient dials a client against an in-process JSON-RPC server that
// answers every call with respond(request) and records the last request. A
// *btcjson.RPCError from respond is sent as the call's error.
func fakeRPCClient(t *testing.T, respond func(rpcRequest) any) (*client, *rpcRequest) {
	t.Helper()

	var last rpcRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			rpcRequest
			ID any `json:"id"`
		}
		dec := json.NewDecoder(r.Body)
		dec.UseNumber()
		if !assert.NoError(t, dec.Decode(&req)) {
			http.Error(w, "invalid request", http.StatusBadRequest)
			return
		}
		last = req.rpcRequest
		var result, rpcErr any = respond(req.rpcRequest), nil
		if e, ok := result.(*btcjson.RPCError); ok {
			result, rpcErr = nil, e
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"jsonrpc": "1.0", "id": req.ID, "result": result, "error": rpcErr,
		})
	}))
	t.Cleanup(srv.Close)

	cfg := &config{Connect: strings.TrimPrefix(srv.URL, "http://"), RPCUser: "u", RPCPass: "p", NoTLS: true}
	cfg.activeNet = mainNetForTest()
	c, err := dialClient(cfg)
	require.NoError(t, err)
	t.Cleanup(c.shutdown)
	return c, &last
}

// Both manual actions send the txid and the exact set of approved dependencies.
func TestPendingTxCalls(t *testing.T) {
	txid := "aa11bc0de2331fd6bb381f5bdc37a20c1c92cd6b71dc7f7f7ea9c1f0b4a1c2d3"
	parent := "bb11bc0de2331fd6bb381f5bdc37a20c1c92cd6b71dc7f7f7ea9c1f0b4a1c2d3"

	c, last := fakeRPCClient(t, func(req rpcRequest) any {
		switch req.Method {
		case "removetransaction":
			return map[string][]string{"removed": {txid}}
		case "rebroadcasttransaction":
			return map[string][]string{"announced": {parent, txid}}
		}
		return nil
	})

	removed, err := c.removeTransaction(txid, []string{})
	require.NoError(t, err)
	assert.Equal(t, rpcRequest{"removetransaction", []any{txid, []any{}}}, *last)
	assert.Equal(t, []string{txid}, removed)

	announced, err := c.rebroadcastTransaction(txid, []string{parent})
	require.NoError(t, err)
	assert.Equal(t, rpcRequest{"rebroadcasttransaction", []any{txid, []any{parent}}}, *last)
	assert.Equal(t, []string{parent, txid}, announced.Announced)
}

func TestQuoteRequiresRequestedAmount(t *testing.T) {
	c, _ := fakeRPCClient(t, func(rpcRequest) any { return btcjson.GetPaymentQuoteResult{Amount: 10001} })
	_, err := c.quote("recipient", 10000, 1000, false)
	require.ErrorContains(t, err, "unexpected payment amount")
}

func TestQuoteRejectsUnconfirmedParents(t *testing.T) {
	c, last := fakeRPCClient(t, func(rpcRequest) any {
		return btcjson.GetPaymentQuoteResult{Amount: 100000, Ancestors: []string{strings.Repeat("a", 64)}}
	})
	q, err := c.quote("recipient", 100000, 1000, false)
	require.Error(t, err)
	require.Nil(t, q)
	require.Equal(t, "getpaymentquote", last.Method)
	require.Equal(t, []any{"recipient", json.Number("100000"), json.Number("1000"), json.Number("1"), false},
		last.Params)
}

func TestMissingRemovalReply(t *testing.T) {
	id := strings.Repeat("b", 64)
	for _, tt := range []struct {
		name  string
		reply any
		want  string
	}{
		{"absent", &btcjson.RPCError{Code: btcjson.ErrRPCNoTxInfo, Message: "absent"}, "absent locally"},
		{"pending", btcjson.GetTransactionResult{TxID: id}, "still pending"},
		{"mined", btcjson.GetTransactionResult{TxID: id, Confirmations: 1}, "confirmed"},
		{"above checkpoint", btcjson.GetTransactionResult{TxID: id, BlockHash: strings.Repeat("a", 64)}, "block"},
		{"unknown", nil, "unknown"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var calls []string
			c, _ := fakeRPCClient(t, func(req rpcRequest) any {
				calls = append(calls, req.Method)
				if req.Method == "gettransaction" {
					return tt.reply
				}
				return nil
			})
			_, err := c.removeTransaction(id, nil)
			require.ErrorContains(t, err, tt.want)
			require.Equal(t, []string{"removetransaction", "gettransaction"}, calls)
		})
	}
}

func TestSendMissingID(t *testing.T) {
	c, _ := fakeRPCClient(t, func(rpcRequest) any { return nil })
	_, err := c.send("recipient", 1000, false, &btcjson.GetPaymentQuoteResult{Amount: 100000000})
	require.ErrorContains(t, err, "missing payment ID")
}

func TestSendUsesIntegerGrains(t *testing.T) {
	txid := "aa11bc0de2331fd6bb381f5bdc37a20c1c92cd6b71dc7f7f7ea9c1f0b4a1c2d3"
	c, last := fakeRPCClient(t, func(rpcRequest) any { return btcjson.ReviewedSendResult{TxID: txid} })

	addr := "prl1ptt05u0gzvrhtzxjygk0tnzy29pmgylr6nccsl349verhcs5hzqqs26rg9s"
	// The first odd integer above 2^53 changes if it passes through float64.
	const amount = 1<<53 + 1
	const parent = "bb11bc0de2331fd6bb381f5bdc37a20c1c92cd6b71dc7f7f7ea9c1f0b4a1c2d3"
	inputs := []btcjson.TransactionInput{{Txid: parent, Vout: 2}, {Txid: txid, Vout: 0}}
	wantInputs := []any{
		map[string]any{"txid": parent, "vout": json.Number("2")},
		map[string]any{"txid": txid, "vout": json.Number("0")},
	}
	for _, tc := range []struct {
		name      string
		maximum   bool
		ancestors []string
		want      []any
	}{
		{"regular payment", false, []string{}, []any{}},
		{"maximum with pending change", true, []string{parent}, []any{parent}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			quote := &btcjson.GetPaymentQuoteResult{Amount: amount, Fee: 154, Ancestors: tc.ancestors, Inputs: inputs}
			result, err := c.send(addr, 1000, tc.maximum, quote)
			require.NoError(t, err)
			assert.Equal(t, txid, result.TxID)
			assert.Equal(t, "sendpayment", last.Method)
			require.Len(t, last.Params, 5)
			assert.Equal(t, []any{
				addr, json.Number("9007199254740993"), json.Number("1000"), json.Number("1"),
				map[string]any{
					"fee_limit": json.Number("154"), "max": tc.maximum, "ancestors": tc.want, "inputs": wantInputs,
				},
			}, last.Params)
		})
	}
}
