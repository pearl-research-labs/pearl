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

func (w *fakeWallet) respond(req rpcRequest) any {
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
	case "getaddressesbyaccount":
		return []string{mainAddr, mainAddr2}
	case "walletislocked":
		return w.locked
	case "walletlock":
		w.locked = true
	case "getnewaddress":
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
	c, _ := fakeRPCClient(t, wallet.respond)
	printed := endOfInput(t, input)
	err := screen(c)
	return printed(), err
}

func TestAccountsScreen(t *testing.T) {
	wallet := newFakeWallet(map[string]float64{"default": 1.5, "savings": 20, "renamed": 3})
	// Show the addresses of savings, then go back. The screen lists accounts, renamed ones included, and offers no way
	// to create or rename one.
	out, err := runScreen(t, wallet, "1\n3\n2\n", accountsScreen)
	require.NoError(t, err)
	assert.Equal(t, []string{
		"listaccounts[0]", "getaddressesbyaccount[savings]", "listaccounts[0]",
	}, wallet.called())
	assert.NotContains(t, out, "Create")
	assert.NotContains(t, out, "Rename")
	assert.Contains(t, out, mainAddr)
	assert.Contains(t, out, mainAddr2)
	assert.Contains(t, out, "20.00 PRL")
	assert.Contains(t, out, "renamed")
}

// A wallet with only the default account lists it, and a failed address listing returns to the menu.
func TestFailedAccountActionReturnsToMenu(t *testing.T) {
	wallet := newFakeWallet(map[string]float64{"default": 1})
	wallet.fail = map[string]int{"getaddressesbyaccount": 1}
	out, err := runScreen(t, wallet, "1\n1\n1\n1\n2\n", accountsScreen)
	require.NoError(t, err)
	assert.Contains(t, out, "default")
	assert.Contains(t, out, errFakeRPC.Message)
	assert.Contains(t, out, mainAddr)
	assert.Equal(t, 2, callsOf(wallet.called(), "getaddressesbyaccount"))
}

func TestAccountRefreshFailure(t *testing.T) {
	wallet := newFakeWallet(map[string]float64{"default": 1})
	wallet.fail = map[string]int{"listaccounts": 2}
	_, err := runScreen(t, wallet, "1\n1\n", accountsScreen)
	require.True(t, isRPCErrorCode(err, errFakeRPC.Code), "%v", err)
	assert.Equal(t, 1, callsOf(wallet.called(), "getaddressesbyaccount"))
}

func TestSecurityScreen(t *testing.T) {
	wallet := newFakeWallet(nil)
	wallet.fail = map[string]int{"walletislocked": 1, "walletlock": 2}
	out, err := runScreen(t, wallet, "2\n2\n7\n", securityScreen)
	require.NoError(t, err)
	assert.Contains(t, out, "unknown")
	assert.Contains(t, out, "currently locked")
	assert.Contains(t, out, errFakeRPC.Message)
	assert.Equal(t, []string{
		"walletislocked", "walletlock", "walletislocked", "walletlock", "walletislocked",
	}, wallet.called())
}

func TestTroubleshootScreen(t *testing.T) {
	wallet := newFakeWallet(nil)
	// Visit logs and return through both menus.
	_, err := runScreen(t, wallet, "3\n1\n5\n4\n", troubleshootScreen)
	require.NoError(t, err)
	assert.Empty(t, wallet.called())
}

// TestReceiveScreen checks that Receive asks only for the account and always issues a fresh address with
// getnewaddress. It never reuses an address through getaccountaddress, which Oyster no longer serves.
func TestReceiveScreen(t *testing.T) {
	tests := []struct {
		input, account string
	}{
		{"1\n", "default"},
		{"2\n", "savings"},
	}
	for _, tt := range tests {
		t.Run(tt.account, func(t *testing.T) {
			wallet := newFakeWallet(map[string]float64{"default": 1.5, "savings": 20})
			out, err := runScreen(t, wallet, tt.input, receiveScreen)
			require.NoError(t, err)
			assert.Equal(t, []string{"listaccounts[0]", "getnewaddress[" + tt.account + "]"}, wallet.called())
			assert.Zero(t, callsOf(wallet.called(), "getaccountaddress"))
			assert.Contains(t, out, "Receive to "+tt.account)
			assert.Contains(t, out, mainAddr)
			assert.NotContains(t, out, "Reuse")
		})
	}
}

func TestReceiveScreenRPCFailure(t *testing.T) {
	wallet := newFakeWallet(map[string]float64{"default": 1.5, "savings": 20})
	wallet.fail = map[string]int{"getnewaddress": 1}
	_, err := runScreen(t, wallet, "2\n", receiveScreen)
	require.True(t, isRPCErrorCode(err, errFakeRPC.Code), "%v", err)
	// A failed request is not retried and allocates no other address.
	assert.Equal(t, []string{"listaccounts[0]", "getnewaddress[savings]"}, wallet.called())
}
