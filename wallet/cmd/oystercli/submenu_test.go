// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"regexp"
	"sync"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

var ansiEscape = regexp.MustCompile("\x1b\\[[0-9;:?]*[A-Za-z]")

func stripANSI(s string) string {
	return ansiEscape.ReplaceAllString(s, "")
}

// fakeWallet answers the account and security calls the submenus make, and records every call with its parameters.
type fakeWallet struct {
	mu       sync.Mutex
	calls    []string
	accounts map[string]float64
	// fail makes the nth call (counting from 1) of a method answer with errFakeRPC.
	fail   map[string]int
	count  map[string]int
	locked bool
}

// Mainnet addresses, the network fakeRPCClient dials.
const (
	mainAddr  = "prl1ptt05u0gzvrhtzxjygk0tnzy29pmgylr6nccsl349verhcs5hzqqs26rg9s"
	mainAddr2 = "prl1paardr2nczq0rx5rqpfwnvpzm497zvux64y0f7wjgcs7xuuuh2nnqksluzv"
)

var errFakeRPC = &btcjson.RPCError{Code: btcjson.ErrRPCInternal.Code, Message: "fake failure"}

func (w *fakeWallet) respond(req rpcRequest) interface{} {
	w.mu.Lock()
	defer w.mu.Unlock()
	call := req.Method
	if len(req.Params) > 0 {
		call += fmt.Sprint(req.Params)
	}
	w.calls = append(w.calls, call)
	w.count[req.Method]++
	if w.fail[req.Method] == w.count[req.Method] {
		return errFakeRPC
	}
	switch req.Method {
	case "listaccounts":
		return w.accounts
	case "createnewaccount":
		w.accounts[req.Params[0].(string)] = 0
	case "renameaccount":
		old, name := req.Params[0].(string), req.Params[1].(string)
		w.accounts[name] = w.accounts[old]
		delete(w.accounts, old)
	case "getaddressesbyaccount":
		return []string{mainAddr, mainAddr2}
	case "walletislocked":
		return w.locked
	case "walletlock":
		w.locked = true
	case "getaccountaddress", "getnewaddress":
		return mainAddr
	}
	return nil
}

func (w *fakeWallet) called() []string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return append([]string(nil), w.calls...)
}

func newFakeWallet(accounts map[string]float64) *fakeWallet {
	return &fakeWallet{accounts: accounts, count: map[string]int{}}
}

// Drive the same line reader used by piped CLI sessions. Assert the RPC
// effects and important output independently of prompt layout and styling.
func runScreen(t *testing.T, wallet *fakeWallet, input string, screen func(*client) error) (string, error) {
	t.Helper()
	guard := newRunaway(50)
	c, _ := fakeRPCClient(t, guard.counting(wallet.respond))
	printed := endOfInput(t, input)
	err := finish(t, guard, func() error { return screen(c) })
	return printed(), err
}

func TestAccountsScreen(t *testing.T) {
	wallet := newFakeWallet(map[string]float64{"default": 1.5, "savings": 20})
	// Create spare, show savings addresses, then rename the new account.
	out, err := runScreen(t, wallet, "1\n  spare  \n3\n2\n2\n3\nvault\n4\n", accountsScreen)
	require.NoError(t, err)
	assert.Equal(t, []string{
		"listaccounts[0]", "createnewaccount[spare]",
		"listaccounts[0]", "getaddressesbyaccount[savings]",
		"listaccounts[0]", "renameaccount[spare vault]", "listaccounts[0]",
	}, wallet.called())
	assert.Contains(t, out, mainAddr)
	assert.Contains(t, out, mainAddr2)
	assert.Contains(t, out, "20.00 PRL")
	assert.Contains(t, out, "vault")
}

func TestFailedAccountActionReturnsToMenu(t *testing.T) {
	wallet := newFakeWallet(map[string]float64{"default": 1})
	wallet.fail = map[string]int{"createnewaccount": 1}
	out, err := runScreen(t, wallet, "1\nspare\n3\n1\n4\n", accountsScreen)
	require.NoError(t, err)
	assert.Contains(t, out, errFakeRPC.Message)
	assert.Contains(t, out, mainAddr)
	assert.Equal(t, 1, callsOf(wallet.called(), "createnewaccount"))
	assert.Contains(t, wallet.called(), "getaddressesbyaccount[default]")
}

func TestAccountRefreshFailure(t *testing.T) {
	wallet := newFakeWallet(map[string]float64{"default": 1})
	wallet.fail = map[string]int{"listaccounts": 2}
	_, err := runScreen(t, wallet, "1\nspare\n", accountsScreen)
	require.True(t, isRPCErrorCode(err, errFakeRPC.Code), "%v", err)
	assert.Equal(t, 1, callsOf(wallet.called(), "createnewaccount"))
}

func TestSecurityScreen(t *testing.T) {
	wallet := newFakeWallet(nil)
	wallet.fail = map[string]int{"walletislocked": 1, "walletlock": 2}
	out, err := runScreen(t, wallet, "2\n2\n7\n", securityScreen)
	require.NoError(t, err)
	assert.Contains(t, out, "unknown")
	assert.Contains(t, out, "currently locked")
	assert.Contains(t, out, errFakeRPC.Message)
	assert.Equal(t, []string{"walletislocked", "walletlock", "walletislocked", "walletlock", "walletislocked"}, wallet.called())
}

func TestTroubleshootScreen(t *testing.T) {
	wallet := newFakeWallet(nil)
	// Visit logs and return through both menus.
	_, err := runScreen(t, wallet, "3\n1\n5\n4\n", troubleshootScreen)
	require.NoError(t, err)
	assert.Empty(t, wallet.called())
}

func TestReceiveScreenRPCFailure(t *testing.T) {
	for _, tc := range []struct {
		method, input, account string
	}{
		{"getaccountaddress", "2\n2\n", "savings"},
		{"getnewaddress", "1\n1\n", "default"},
	} {
		t.Run(tc.method, func(t *testing.T) {
			wallet := newFakeWallet(map[string]float64{"default": 1.5, "savings": 20})
			wallet.fail = map[string]int{tc.method: 1}
			_, err := runScreen(t, wallet, tc.input, receiveScreen)
			require.True(t, isRPCErrorCode(err, errFakeRPC.Code), "%v", err)
			// A failed reuse must not silently allocate another address.
			assert.Equal(t, []string{"listaccounts[0]", tc.method + "[" + tc.account + "]"}, wallet.called())
		})
	}
}
