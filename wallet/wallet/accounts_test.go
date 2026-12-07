// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/stretchr/testify/require"
)

// notifyRecordingChainClient records the addresses passed to NotifyReceived.
type notifyRecordingChainClient struct {
	mockChainClient
	notified []btcutil.Address
}

func (c *notifyRecordingChainClient) NotifyReceived(addrs []btcutil.Address) error {
	c.notified = append(c.notified, addrs...)
	return nil
}

// requireManagerError checks that err is a waddrmgr.ManagerError with the given code and message.
func requireManagerError(t *testing.T, err error, code waddrmgr.ErrorCode, msg string) {
	t.Helper()

	require.True(t, waddrmgr.IsError(err, code), "want %v, got %v", code, err)
	require.EqualError(t, err, msg)
}

// TestV115SimnetAccountMethods runs the account and address methods of the wallet on a copy of the v1.1.5 simnet
// wallet, which has three accounts with history, and checks their results and their errors for unknown accounts,
// reserved and duplicate names, and a locked wallet. It does not run in parallel, since it sets the package-level key
// scopes.
func TestV115SimnetAccountMethods(t *testing.T) {
	useSimnetKeyScopes(t)
	scope := waddrmgr.KeyScopeBIP0086

	dir := copyV115Wallet(t)
	loader := NewLoader(&chaincfg.SimNetParams, dir, true, defaultDBTimeout, 250)
	w, err := loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
	require.NoError(t, err)
	client := &notifyRecordingChainClient{}
	w.chainClient = client

	// Balances of the unspent outputs, by required confirmations. The wallet is synced to height 114.
	balances := func(names [3]string, amounts [3]btcutil.Amount) []AccountBalanceResult {
		var results []AccountBalanceResult
		for i := range names {
			results = append(results, AccountBalanceResult{
				AccountNumber: uint32(i), AccountName: names[i], AccountBalance: amounts[i],
			})
		}
		return results
	}
	names := [3]string{"default", "second", "renamed"}
	for _, test := range []struct {
		minConf int32
		want    [3]btcutil.Amount
	}{
		{0, [3]btcutil.Amount{4844057698065, 199997870, 99998450}},
		{1, [3]btcutil.Amount{4844057698065, 199997870, 99998450}},
		{5, [3]btcutil.Amount{2906587803703, 0, 0}},
		{114, [3]btcutil.Amount{0, 0, 0}},
	} {
		got, err := w.AccountBalances(test.minConf)
		require.NoError(t, err)
		require.Equal(t, balances(names, test.want), got, "minconf %d", test.minConf)
	}

	// Totals received, with the confirmations of the last receipt, by required confirmations.
	received := func(amounts [3]btcutil.Amount, confs [3]int32) []AccountTotalReceivedResult {
		var results []AccountTotalReceivedResult
		for i := range names {
			results = append(results, AccountTotalReceivedResult{
				AccountNumber: uint32(i), AccountName: names[i], TotalReceived: amounts[i],
				LastConfirmation: confs[i],
			})
		}
		return results
	}
	for _, test := range []struct {
		minConf int32
		amounts [3]btcutil.Amount
		confs   [3]int32
	}{
		{0, [3]btcutil.Amount{38748983884588, 599997870, 299998450}, [3]int32{1, 2, 2}},
		{1, [3]btcutil.Amount{38748983884588, 599997870, 299998450}, [3]int32{1, 2, 2}},
		{2, [3]btcutil.Amount{38426131974299, 599997870, 299998450}, [3]int32{2, 2, 2}},
		{5, [3]btcutil.Amount{35520100378825, 0, 0}, [3]int32{5, 0, 0}},
		{114, [3]btcutil.Amount{322964134063, 0, 0}, [3]int32{114, 0, 0}},
		{115, [3]btcutil.Amount{0, 0, 0}, [3]int32{0, 0, 0}},
	} {
		got, err := w.TotalReceivedForAccounts(test.minConf)
		require.NoError(t, err)
		require.Equal(t, received(test.amounts, test.confs), got, "minconf %d", test.minConf)
	}

	// The current address of each account is its last external address, which is unused, so asking again returns
	// it again and nothing is handed to the chain client.
	for _, current := range []struct {
		account, index uint32
	}{{0, 3}, {1, 1}, {2, 0}} {
		want := deriveV115Addr(t, scope, current.account, waddrmgr.ExternalBranch, current.index).String()
		for range 2 {
			addr, err := w.CurrentAddress(current.account)
			require.NoError(t, err)
			require.Equal(t, want, addr.String(), "account %d", current.account)
		}
	}
	require.Empty(t, client.notified)

	// Unknown accounts.
	_, err = w.AccountNumber("nosuch")
	requireManagerError(t, err, waddrmgr.ErrAccountNotFound, "account name 'nosuch' not found")
	_, err = w.AccountName(9)
	requireManagerError(t, err, waddrmgr.ErrAccountNotFound, "account 9 not found")
	_, err = w.CurrentAddress(9)
	requireManagerError(t, err, waddrmgr.ErrAccountNotFound, "account 9 not found")
	_, err = w.NewAddress(9)
	requireManagerError(t, err, waddrmgr.ErrAccountNotFound, "account 9 not found")
	_, err = w.NewChangeAddress(9)
	requireManagerError(t, err, waddrmgr.ErrAccountNotFound, "account 9 not found")

	// A new account needs the unlocked wallet.
	_, err = w.NextAccount("fourth")
	requireManagerError(t, err, waddrmgr.ErrLocked, "address manager is locked")
	require.NoError(t, w.Unlock([]byte(v115PrivPassphrase), time.Minute))

	account, err := w.NextAccount("fourth")
	require.NoError(t, err)
	require.Equal(t, uint32(3), account)
	_, err = w.NextAccount("fourth")
	requireManagerError(t, err, waddrmgr.ErrDuplicateAccount, "account with the same name already exists")
	_, err = w.NextAccount(waddrmgr.ImportedAddrAccountName)
	requireManagerError(t, err, waddrmgr.ErrInvalidAccount, "reserved account name")
	_, err = w.NextAccount("")
	requireManagerError(t, err, waddrmgr.ErrInvalidAccount, "accounts may not be named the empty string")
	gotName, err := w.AccountName(3)
	require.NoError(t, err)
	require.Equal(t, "fourth", gotName)

	// The new account has no addresses: its current address is its first external address, which the chain client
	// is asked to watch once.
	first := deriveV115Addr(t, scope, 3, waddrmgr.ExternalBranch, 0).String()
	for range 2 {
		addr, err := w.CurrentAddress(3)
		require.NoError(t, err)
		require.Equal(t, first, addr.String())
	}
	require.Equal(t, []string{first}, encodeAddrs(client.notified))
	balances3, err := w.AccountBalances(0)
	require.NoError(t, err)
	require.Len(t, balances3, 4)
	require.Equal(t, AccountBalanceResult{AccountNumber: 3, AccountName: "fourth"}, balances3[3])
	received3, err := w.TotalReceivedForAccounts(0)
	require.NoError(t, err)
	require.Len(t, received3, 4)
	require.Equal(t, AccountTotalReceivedResult{AccountNumber: 3, AccountName: "fourth"}, received3[3])

	// New external and change addresses follow the last ones of the account's branches.
	client.notified = nil
	ext, err := w.NewAddress(2)
	require.NoError(t, err)
	require.Equal(t, deriveV115Addr(t, scope, 2, waddrmgr.ExternalBranch, 1).String(), ext.String())
	change, err := w.NewChangeAddress(2)
	require.NoError(t, err)
	require.Equal(t, deriveV115Addr(t, scope, 2, waddrmgr.InternalBranch, 1).String(), change.String())
	require.ElementsMatch(t, []string{ext.String(), change.String()}, encodeAddrs(client.notified))
	for addr, internal := range map[btcutil.Address]bool{ext: false, change: true} {
		info, err := w.AddressInfo(addr)
		require.NoError(t, err)
		require.Equal(t, uint32(2), info.InternalAccount())
		require.Equal(t, internal, info.Internal())
	}

	// Renames.
	require.NoError(t, w.RenameAccount(2, "renamed again"))
	gotName, err = w.AccountName(2)
	require.NoError(t, err)
	require.Equal(t, "renamed again", gotName)
	account, err = w.AccountNumber("renamed again")
	require.NoError(t, err)
	require.Equal(t, uint32(2), account)
	_, err = w.AccountNumber("renamed")
	requireManagerError(t, err, waddrmgr.ErrAccountNotFound, "account name 'renamed' not found")
	balances2, err := w.AccountBalances(1)
	require.NoError(t, err)
	require.Equal(t, AccountBalanceResult{AccountNumber: 2, AccountName: "renamed again", AccountBalance: 99998450},
		balances2[2])

	err = w.RenameAccount(1, "default")
	requireManagerError(t, err, waddrmgr.ErrDuplicateAccount, "account with the same name already exists")
	// The reserved name is the name of the stored imported account, so it is refused as a duplicate.
	err = w.RenameAccount(1, waddrmgr.ImportedAddrAccountName)
	requireManagerError(t, err, waddrmgr.ErrDuplicateAccount, "account with the same name already exists")
	err = w.RenameAccount(1, "")
	requireManagerError(t, err, waddrmgr.ErrInvalidAccount, "accounts may not be named the empty string")
	err = w.RenameAccount(waddrmgr.ImportedAddrAccount, "imports")
	requireManagerError(t, err, waddrmgr.ErrInvalidAccount, "reserved account cannot be renamed")
	err = w.RenameAccount(9, "ninth")
	requireManagerError(t, err, waddrmgr.ErrAccountNotFound, "account 9 not found")
	gotName, err = w.AccountName(1)
	require.NoError(t, err)
	require.Equal(t, "second", gotName)

	// The default account can be renamed.
	require.NoError(t, w.RenameAccount(0, "main"))
	account, err = w.AccountNumber("main")
	require.NoError(t, err)
	require.Equal(t, uint32(0), account)

	// Renames and the new account are stored.
	w.Lock()
	require.NoError(t, loader.UnloadWallet())
	loader = NewLoader(&chaincfg.SimNetParams, dir, true, defaultDBTimeout, 250)
	w, err = loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })
	for number, name := range []string{"main", "second", "renamed again", "fourth"} {
		gotName, err := w.AccountName(uint32(number))
		require.NoError(t, err)
		require.Equal(t, name, gotName)
	}
}
