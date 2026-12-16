// Copyright (c) 2025-2026 The Pearl Research Labs
//
// Permission to use, copy, modify, and distribute this software for any
// purpose with or without fee is hereby granted, provided that the above
// copyright notice and this permission notice appear in all copies.
//
// THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
// WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
// MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
// ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
// WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
// ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
// OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

package jsonrpc

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/rpcclient"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/internal/rpchelp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// wantHelp returns the help the help handler is expected to answer with: the texts keyed by method and the usages.
func wantHelp(t *testing.T) (map[string]string, string) {
	t.Helper()
	texts, usages, err := rpchelp.Generate()
	require.NoError(t, err)
	return texts, usages
}

// noHelpFor is the error help answers for a method the wallet has no help for.
func noHelpFor(method string) *btcjson.RPCError {
	return &btcjson.RPCError{
		Code:    btcjson.ErrRPCInvalidParameter,
		Message: fmt.Sprintf("No help for method '%s'", method),
	}
}

// TestHelpTable takes over from the generator the check that every method has help: help for every method in
// rpchelp.Methods and every handler builds without a missing description, and the usages list one line per method,
// in the order of rpchelp.Methods.
func TestHelpTable(t *testing.T) {
	texts, usages, err := rpchelp.Generate()
	require.NoError(t, err)

	methods := make([]string, len(rpchelp.Methods))
	for i, m := range rpchelp.Methods {
		methods[i] = m.Method
	}

	t.Run("a text per method", func(t *testing.T) {
		for _, method := range methods {
			require.NotEmpty(t, texts[method], method)
		}
		require.Equal(t, len(methods), len(texts), "texts for methods not in rpchelp.Methods")
	})

	t.Run("a usage line per method in order", func(t *testing.T) {
		lines := strings.Split(usages, "\n")
		require.Equal(t, len(methods), len(lines), "usage lines")
		for i, line := range lines {
			usage, err := btcjson.MethodUsageText(methods[i])
			require.NoError(t, err)
			require.Equal(t, usage, line, methods[i])
			require.Equal(t, methods[i], strings.Fields(line)[0])
		}
	})

	t.Run("every handler has help", func(t *testing.T) {
		handlers := make([]string, 0, len(rpcHandlers))
		for method := range rpcHandlers {
			handlers = append(handlers, method)
		}
		require.ElementsMatch(t, handlers, methods)
	})
}

// chainObserver counts what reaches a fake pearld: TCP connections accepted and HTTP requests of any kind.
type chainObserver struct {
	conns    atomic.Int64
	requests atomic.Int64
}

// observedRPCClient returns a pearld chain client, the observer of its server and the server's host. The server is a
// local fake that answers any JSON-RPC request with a result, so a request that reaches it would succeed. The client
// never connects its websocket, yet pearldClient takes it as connected, so the server sees only what a handler sends.
func observedRPCClient(t *testing.T) (*chain.RPCClient, *chainObserver, string) {
	t.Helper()

	obs := &chainObserver{}
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		obs.requests.Add(1)
		var req struct {
			ID json.RawMessage `json:"id"`
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &req)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"result":"pearld help","error":null,"id":%s}`, req.ID)
	}))
	server.Config.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateNew {
			obs.conns.Add(1)
		}
	}
	server.Start()
	t.Cleanup(server.Close)

	host := strings.TrimPrefix(server.URL, "http://")
	client, err := chain.NewRPCClient(&chaincfg.SimNetParams, host, "user", "pass", nil, true, 0)
	require.NoError(t, err)
	t.Cleanup(client.Stop)
	return client, obs, host
}

// TestHelpOnEveryBackend pins that help answers from the wallet's own help, with the same text and the same errors,
// whatever the chain backend.
func TestHelpOnEveryBackend(t *testing.T) {
	texts, usages := wantHelp(t)

	backends := []struct {
		name        string
		chainClient func(t *testing.T) chain.Interface
	}{
		{"no chain client", func(*testing.T) chain.Interface { return nil }},
		{"spv", func(*testing.T) chain.Interface { return &chain.NeutrinoClient{} }},
		{"chain rpc unreachable", func(t *testing.T) chain.Interface { return unconnectedRPCClient(t) }},
		{"chain rpc answering", func(t *testing.T) chain.Interface {
			client, _, _ := observedRPCClient(t)
			return client
		}},
	}

	tests := []struct {
		name    string
		params  []interface{}
		want    interface{}
		wantErr *btcjson.RPCError
	}{
		{"usages", nil, usages, nil},
		{"empty command", []interface{}{""}, usages, nil},
		{"help", []interface{}{"help"}, texts["help"], nil},
		{"getinfo", []interface{}{"getinfo"}, texts["getinfo"], nil},
		{"sendfrom", []interface{}{"sendfrom"}, texts["sendfrom"], nil},
		{"listsinceblock", []interface{}{"listsinceblock"}, texts["listsinceblock"], nil},
		{"walletpassphrase", []interface{}{"walletpassphrase"}, texts["walletpassphrase"], nil},
		{"pearld method", []interface{}{"getblock"}, nil, noHelpFor("getblock")},
		{"forwarded method", []interface{}{"sendrawtransaction"}, nil, noHelpFor("sendrawtransaction")},
		{"unknown method", []interface{}{"nosuchmethod"}, nil, noHelpFor("nosuchmethod")},
	}

	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			w := newChainTestWallet(t, &chaincfg.SimNetParams, backend.chainClient(t))
			for _, test := range tests {
				t.Run(test.name, func(t *testing.T) {
					resp, rpcErr := callHandler(t, w, "help", test.params...)
					require.Equal(t, test.wantErr, rpcErr)
					require.Equal(t, test.want, resp)
				})
			}
		})
	}
}

// TestHelpSendsNothingToChain pins that help never reaches pearld: each request used to build a new HTTP POST client
// whose goroutines lived until a Shutdown that never came, one leak per help request.
func TestHelpSendsNothingToChain(t *testing.T) {
	client, obs, _ := observedRPCClient(t)
	w := newChainTestWallet(t, &chaincfg.SimNetParams, client)

	for _, params := range [][]interface{}{nil, {""}, {"getinfo"}, {"getblock"}, {"nosuchmethod"}} {
		t.Run(fmt.Sprint(params), func(t *testing.T) {
			requests, conns := obs.requests.Load(), obs.conns.Load()
			_, _ = callHandler(t, w, "help", params...)
			require.Equal(t, requests, obs.requests.Load(), "requests to pearld")
			require.Equal(t, conns, obs.conns.Load(), "connections to pearld")
		})
	}

	// A control: the fake does see and answer an HTTP POST client like the one help used to build.
	t.Run("fake sees a POST client", func(t *testing.T) {
		_, obs, host := observedRPCClient(t)
		post, err := rpcclient.New(&rpcclient.ConnConfig{
			Host: host, User: "user", Pass: "pass", HTTPPostMode: true, DisableTLS: true,
		}, nil)
		require.NoError(t, err)
		t.Cleanup(post.Shutdown)

		resp, err := post.RawRequest("help", nil)
		require.NoError(t, err)
		require.JSONEq(t, `"pearld help"`, string(resp))
		require.Equal(t, int64(1), obs.requests.Load())
		require.Equal(t, int64(1), obs.conns.Load())
	})
}

// TestHelpConcurrent runs help requests in parallel, the way the server does, for the race detector to check that the
// help is built once and shared safely.
func TestHelpConcurrent(t *testing.T) {
	texts, usages := wantHelp(t)
	w := newChainTestWallet(t, &chaincfg.SimNetParams, nil)

	const workers = 16
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			method := rpchelp.Methods[i%len(rpchelp.Methods)].Method
			params := []interface{}{method}
			want := interface{}(texts[method])
			if i%2 == 0 {
				params, want = nil, usages
			}
			request, err := btcjson.NewRequest(btcjson.RpcVersion1, i, "help", params)
			// assert, not require: require cannot stop the test from another goroutine.
			if !assert.NoError(t, err) {
				return
			}
			resp, rpcErr := lazyApplyHandler(request, w, nil)()
			assert.Nil(t, rpcErr, params)
			assert.Equal(t, want, resp, params)
		}()
	}
	wg.Wait()
}
