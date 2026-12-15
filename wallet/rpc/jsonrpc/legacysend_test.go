// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package jsonrpc

import (
	"bytes"
	"encoding/json"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/btcsuite/btclog"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/spv/pushtx"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// testLogSink receives the package log for the whole test binary. The level stays off unless a test captures it,
// so tests read the log without replacing the package logger while other goroutines may be using it.
var (
	testLogSink = &switchWriter{}
	testLogger  = btclog.NewBackend(testLogSink).Logger("RPCS")
)

func init() {
	testLogger.SetLevel(btclog.LevelOff)
	log = testLogger
}

// switchWriter forwards writes to the current capture buffer, if any.
type switchWriter struct {
	mu     sync.Mutex
	target *syncBuffer
}

func (s *switchWriter) Write(p []byte) (int, error) {
	s.mu.Lock()
	target := s.target
	s.mu.Unlock()
	if target != nil {
		return target.Write(p)
	}
	return len(p), nil
}

// syncBuffer is a bytes.Buffer safe for concurrent use.
type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// captureWarnings collects the package log at warning level until the test ends. The logger is shared, so a test
// that calls it must not run in parallel with another that does.
func captureWarnings(t *testing.T) *syncBuffer {
	t.Helper()

	buf := &syncBuffer{}
	testLogSink.mu.Lock()
	testLogSink.target = buf
	testLogSink.mu.Unlock()
	testLogger.SetLevel(btclog.LevelWarn)

	t.Cleanup(func() {
		testLogger.SetLevel(btclog.LevelOff)
		testLogSink.mu.Lock()
		testLogSink.target = nil
		testLogSink.mu.Unlock()
	})

	return buf
}

// pendingTxIDs returns the IDs of the wallet's unconfirmed transactions.
func pendingTxIDs(t *testing.T, w *wallet.Wallet) map[string]bool {
	t.Helper()

	var entries []btcjson.ListTransactionsResult
	require.NoError(t, json.Unmarshal([]byte(answer(t, w, "listtransactions", "*", 1000, 0)), &entries))
	pending := make(map[string]bool)
	for _, entry := range entries {
		if entry.Confirmations == 0 {
			pending[entry.TxID] = true
		}
	}
	return pending
}

// TestLegacySendRelayWarning checks that sendtoaddress, sendmany and sendfrom record and announce a payment once
// whatever the peers answer, answer the txid string unless verbose asks for the object sendpayment answers, and log
// any relay warning with the txid whether or not the caller asked for it.
func TestLegacySendRelayWarning(t *testing.T) {
	// Each method's required parameters, and how many optional parameters come before verbose.
	methods := []struct {
		method     string
		params     []any
		skipBefore int
	}{
		{"sendtoaddress", []any{v115SecondAddr, 1.5, 0.0001}, 2},
		{"sendmany", []any{"default", map[string]float64{v115SecondAddr: 1.5}, 0.0001}, 2},
		{"sendfrom", []any{"default", v115SecondAddr, 1.5, 0.0001}, 3},
	}
	relays := []struct {
		name    string
		reply   error
		warning string
	}{
		{"clean", nil, ""},
		{
			name:    "rejected",
			reply:   &pushtx.BroadcastError{Code: pushtx.InsufficientFee, Reason: "low fee"},
			warning: "Payment remains pending. Relay failed (",
		},
		{"not requested", chain.ErrTxNotRelayed, "No peer requested this transaction. It remains pending."},
	}
	// verbose is the value given for the parameter, and omit leaves it out.
	modes := []struct {
		name    string
		omit    bool
		verbose any
		object  bool
	}{
		{name: "plain", omit: true},
		{name: "null", verbose: nil},
		{name: "false", verbose: false},
		{name: "verbose", verbose: true, object: true},
	}

	for _, m := range methods {
		for _, relay := range relays {
			for _, mode := range modes {
				t.Run(m.method+"/"+relay.name+"/"+mode.name, func(t *testing.T) {
					w := openV115Wallet(t)
					service := &sendingChainService{reply: relay.reply}
					w.Synchronize(sendingClient{&chain.NeutrinoClient{CS: service}})
					w.SetChainSynced(true)
					require.NoError(t, w.Unlock([]byte("t-pass"), time.Minute))
					before := pendingTxIDs(t, w)

					params := append([]any{}, m.params...)
					if !mode.omit {
						for range m.skipBefore {
							params = append(params, nil)
						}
						params = append(params, mode.verbose)
					}
					logged := captureWarnings(t)
					resp, rpcErr := callHandler(t, w, m.method, params...)
					require.Nil(t, rpcErr, "a relay outcome must never be an error")

					// The payment was announced once and recorded once.
					require.Len(t, service.sent, 1)
					txid := service.sent[0].String()
					after := pendingTxIDs(t, w)
					for id := range before {
						delete(after, id)
					}
					require.Equal(t, map[string]bool{txid: true}, after)

					if mode.object {
						result, ok := resp.(*btcjson.ReviewedSendResult)
						require.True(t, ok, "%s answers %T", m.method, resp)
						assert.Equal(t, txid, result.TxID)
						if relay.warning == "" {
							assert.Empty(t, result.Warning)
						} else {
							assert.True(t, strings.HasPrefix(result.Warning, relay.warning), result.Warning)
						}
					} else {
						assert.Equal(t, txid, resp)
					}

					if relay.warning == "" {
						assert.NotContains(t, logged.String(), "[WRN]")
						return
					}
					line := "Recorded pending transaction " + txid + " from a legacy send with warning: "
					assert.Contains(t, logged.String(), "[WRN]")
					assert.Contains(t, logged.String(), line+relay.warning)
				})
			}
		}
	}
}
