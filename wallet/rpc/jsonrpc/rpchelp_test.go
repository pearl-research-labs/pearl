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
	"fmt"

	"strings"
	"sync"

	"testing"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/chaincfg"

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
			resp, rpcErr := lazyApplyHandler(request, w)()
			assert.Nil(t, rpcErr, params)
			assert.Equal(t, want, resp, params)
		}()
	}
	wg.Wait()
}
