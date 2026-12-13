// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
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
	Method string        `json:"method"`
	Params []interface{} `json:"params"`
}

// fakeRPCClient dials a client against an in-process JSON-RPC server that
// answers every call with respond(request) and records the last request. A
// *btcjson.RPCError from respond is sent as the call's error.
func fakeRPCClient(t *testing.T, respond func(rpcRequest) interface{}) (*client, *rpcRequest) {
	t.Helper()

	var last rpcRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			rpcRequest
			ID interface{} `json:"id"`
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &req)
		last = req.rpcRequest
		var result, rpcErr interface{} = respond(req.rpcRequest), nil
		if e, ok := result.(*btcjson.RPCError); ok {
			result, rpcErr = nil, e
		}
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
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

// TestPendingTxCalls checks the two pending-transaction commands go out with
// the txid as their single positional parameter and decode their results.
func TestPendingTxCalls(t *testing.T) {
	txid := "aa11bc0de2331fd6bb381f5bdc37a20c1c92cd6b71dc7f7f7ea9c1f0b4a1c2d3"
	parent := "bb11bc0de2331fd6bb381f5bdc37a20c1c92cd6b71dc7f7f7ea9c1f0b4a1c2d3"

	c, last := fakeRPCClient(t, func(req rpcRequest) interface{} {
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
	assert.Equal(t, rpcRequest{"removetransaction", []interface{}{txid, []interface{}{}}}, *last)
	assert.Equal(t, []string{txid}, removed)

	announced, err := c.rebroadcastTransaction(txid, []string{parent})
	require.NoError(t, err)
	assert.Equal(t, rpcRequest{"rebroadcasttransaction", []interface{}{txid, []interface{}{parent}}}, *last)
	assert.Equal(t, []string{parent, txid}, announced.Announced)
}

func TestQuoteRequiresExactSendValues(t *testing.T) {
	const inexact = 1<<52 + 1
	amount := int64(inexact)
	c, _ := fakeRPCClient(t, func(rpcRequest) interface{} { return btcjson.GetPaymentQuoteResult{Amount: amount} })
	_, err := c.quote("default", "recipient", 0, 1000, true)
	require.ErrorContains(t, err, "represented exactly")
	amount = 298221
	_, err = c.quote("default", "recipient", 0, inexact, true)
	require.ErrorContains(t, err, "represented exactly")
	_, err = c.quote("default", "recipient", 0, 1000, true)
	require.NoError(t, err)
}

func TestSendMissingID(t *testing.T) {
	c, _ := fakeRPCClient(t, func(rpcRequest) interface{} { return nil })
	_, err := c.send("default", "recipient", 1000, false, &btcjson.GetPaymentQuoteResult{Amount: 100000000})
	require.ErrorContains(t, err, "missing payment ID")
}

func TestSendUsesSendmany(t *testing.T) {
	txid := "aa11bc0de2331fd6bb381f5bdc37a20c1c92cd6b71dc7f7f7ea9c1f0b4a1c2d3"
	c, last := fakeRPCClient(t, func(rpcRequest) interface{} { return btcjson.ReviewedSendResult{TxID: txid} })

	addr := "prl1ptt05u0gzvrhtzxjygk0tnzy29pmgylr6nccsl349verhcs5hzqqs26rg9s"
	hash, err := c.send("default", addr, 1000, false, &btcjson.GetPaymentQuoteResult{Amount: 100000000, Fee: 154})
	require.NoError(t, err)
	assert.Equal(t, "sendmany", last.Method)
	assert.Equal(t, txid, hash.TxID)
}
