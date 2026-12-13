// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"errors"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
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
// reserved and duplicate names, and a locked wallet.
func TestV115SimnetAccountMethods(t *testing.T) {
	scope := waddrmgr.TaprootScope(&chaincfg.SimNetParams)

	dir := copyV115Wallet(t)
	loader := NewLoader(&chaincfg.SimNetParams, dir, defaultDBTimeout)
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

	// Each last external address has a used legacy commitment. Advance
	// once, watch the new address, and return it again while unused.
	var watched []string
	for _, current := range []struct {
		account, index uint32
	}{{0, 4}, {1, 2}, {2, 1}} {
		want := deriveV115Addr(t, scope, current.account, waddrmgr.ExternalBranch, current.index).String()
		watched = append(watched, want)
		for range 2 {
			addr, err := w.CurrentAddress(current.account)
			require.NoError(t, err)
			require.Equal(t, want, addr.String(), "account %d", current.account)
		}
	}
	require.Equal(t, watched, encodeAddrs(client.notified))
	client.notified = nil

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

	// New external and change addresses follow the last ones of the account's branches.
	client.notified = nil
	ext, err := w.NewAddress(2)
	require.NoError(t, err)
	require.Equal(t, deriveV115Addr(t, scope, 2, waddrmgr.ExternalBranch, 2).String(), ext.String())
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
	err = w.RenameAccount(1, waddrmgr.ImportedAddrAccountName)
	requireManagerError(t, err, waddrmgr.ErrInvalidAccount, "reserved account name")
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
	loader = NewLoader(&chaincfg.SimNetParams, dir, defaultDBTimeout)
	w, err = loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })
	for number, name := range []string{"main", "second", "renamed again", "fourth"} {
		gotName, err := w.AccountName(uint32(number))
		require.NoError(t, err)
		require.Equal(t, name, gotName)
	}
}

// TestCurrentAddressAfterUseAndReopen tests that CurrentAddress creates the first external address of an account,
// returns it again while it is unused, creates the next one once it is used, and returns the same address after the
// wallet is reopened.
func TestCurrentAddressAfterUseAndReopen(t *testing.T) {
	t.Parallel()
	t.Cleanup(useFastScrypt())

	dir := t.TempDir()
	open := func(create bool) (*Wallet, *Loader, *notifyRecordingChainClient) {
		t.Helper()
		loader := NewLoader(&chaincfg.TestNetParams, dir, defaultDBTimeout)
		var (
			w   *Wallet
			err error
		)
		if create {
			w, err = loader.CreateNewWallet([]byte(InsecurePubPassphrase), passphrase, make([]byte, 32), time.Now())
		} else {
			w, err = loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
		}
		require.NoError(t, err)
		client := &notifyRecordingChainClient{}
		w.chainClient = client
		return w, loader, client
	}

	// current checks that CurrentAddress returns the external address at the given index of the default account.
	current := func(w *Wallet, index uint32) btcutil.Address {
		t.Helper()
		addr, err := w.CurrentAddress(waddrmgr.DefaultAccountNum)
		require.NoError(t, err)
		info, err := w.AddressInfo(addr)
		require.NoError(t, err)
		require.False(t, info.Internal())
		_, path := info.DerivationInfo()
		require.Equal(t, [3]uint32{waddrmgr.DefaultAccountNum, waddrmgr.ExternalBranch, index},
			[3]uint32{path.InternalAccount, path.Branch, path.Index})
		return addr
	}

	w, loader, client := open(true)
	first := current(w, 0)
	require.Equal(t, []string{first.String()}, encodeAddrs(client.notified))
	require.Equal(t, first.String(), current(w, 0).String())
	require.Len(t, client.notified, 1)

	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.Manager.MarkUsed(tx.ReadWriteBucket(waddrmgrNamespaceKey), first)
	})
	require.NoError(t, err)
	second := current(w, 1)
	require.NotEqual(t, first.String(), second.String())
	require.ElementsMatch(t, []string{first.String(), second.String()}, encodeAddrs(client.notified))
	require.Equal(t, second.String(), current(w, 1).String())

	require.NoError(t, loader.UnloadWallet())
	w, loader, client = open(false)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })
	require.Equal(t, second.String(), current(w, 1).String())
	require.Empty(t, client.notified)
}

func TestRetryReceiveWatch(t *testing.T) {
	w := testWallet(t)
	var first btcutil.Address
	var calls int
	w.chainClient = &scriptedChainClient{notify: func(addrs []btcutil.Address) error {
		calls++
		if calls == 1 {
			first = addrs[0]
			return errors.New("watch unavailable")
		}
		require.Equal(t, first, addrs[0])
		return nil
	}}
	_, err := w.CurrentAddress(0)
	require.Error(t, err)
	for range 2 {
		a, err := w.CurrentAddress(0)
		require.NoError(t, err)
		require.Equal(t, first.String(), a.String())
	}
	require.Equal(t, 2, calls)
}
