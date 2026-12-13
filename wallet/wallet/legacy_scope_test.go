// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/btcsuite/btclog"
	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// testdata/v1.1.5_simnet/wallet.db was written by the oyster v1.1.5 release on simnet. That release created a
// purpose-222 key scope next to the BIP0086 scope and asked for addresses committing to keys of that scope, which it
// stored in the BIP0086 scope; the purpose-222 scope holds four account rows and no address rows. The wallet has the
// accounts "default", "second" (1) and "renamed" (2, created as "third"), and was last synced at height 114. Its public
// passphrase is the default one and its private passphrase "t-pass".
const (
	v115Seed           = "0f0e0d0c0b0a09080706050403020100ffeeddccbbaa99887766554433221100"
	v115PrivPassphrase = "t-pass"
	v115DefaultAddr    = "rprl1p3kz7makwkzuugwtrzsv2g3ky8q6h0hxr9mm3aelg9n3wcx7f4ussxywqx5"
	v115SecondAddr     = "rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3"
	v115SyncedHeight   = 114
)

// v115PQAddrs are the addresses v1.1.5 returned when asked for addresses committing to purpose-222 keys, with the
// account each was created in.
var v115PQAddrs = map[string]uint32{
	"rprl1prwmv5557c7cmgq8yr2l2pe4y2z3mc6dktqzhd6032c8ad8ave50s5hzg4l": 0,
	"rprl1pqfvxwrchf67excvtfgma0wspc54gh7d6l5h4uqlg805x08zm3frss6jewt": 0,
	"rprl1pk0pe7meewv48nhs4khwm3l3jt0m7q3ru69n0kaj4a4un7562tppqt633v2": 0,
	"rprl1pq8v9rs887js4yakdkxfwcn5effcks7lpfm0lsd2y4t6m7n5gj5tsfrjg27": 0,
	"rprl1pwt5z8tv7a9upurwvs4dqfl0sr3mrk7q7jcclc42sdafcrjceea0q8es89s": 1,
	"rprl1pq37p9k96uy407hmtnaqd66zruc62z9w49pyraf2cyq6pee6chfdsg6j0zt": 2,
}

// v115LegacyScope is the purpose-222 key scope of the v1.1.5 wallet.
var v115LegacyScope = waddrmgr.KeyScope{Purpose: 222, Coin: chaincfg.SimNetParams.HDCoinType}

// useSimnetKeyScopes sets the package-level key scopes of the address manager to the simnet coin type, as the wallet
// does at startup, until the test ends. Tests that call it must not run in parallel.
func useSimnetKeyScopes(t *testing.T) {
	t.Helper()

	savedScope := waddrmgr.KeyScopeBIP0086
	waddrmgr.InitKeyScopes(chaincfg.SimNetParams.HDCoinType)
	t.Cleanup(func() { waddrmgr.KeyScopeBIP0086 = savedScope })
}

// captureAddrMgrWarnings points the address manager's logger at a buffer until the test ends, and returns a function
// that returns the warning lines logged so far. Tests that call it must not run in parallel.
func captureAddrMgrWarnings(t *testing.T) func() []string {
	t.Helper()

	var buf bytes.Buffer
	logger := btclog.NewBackend(&buf).Logger("AMGR")
	logger.SetLevel(btclog.LevelWarn)
	waddrmgr.UseLogger(logger)
	t.Cleanup(func() { waddrmgr.UseLogger(btclog.Disabled) })

	return func() []string {
		var lines []string
		for _, line := range strings.Split(strings.TrimSpace(buf.String()), "\n") {
			if line != "" {
				lines = append(lines, line)
			}
		}
		return lines
	}
}

// copyV115Wallet copies testdata/v1.1.5_simnet/wallet.db to a new directory and returns that directory.
func copyV115Wallet(t *testing.T) string {
	t.Helper()

	db, err := os.ReadFile(filepath.Join("testdata", "v1.1.5_simnet", WalletDBName))
	require.NoError(t, err)
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, WalletDBName), db, 0o600))
	return dir
}

// dumpKeyScope returns everything the address manager namespace of db stores for the passed scope: its entry in the
// root scope-schema bucket, and every bucket, key and value under its key in the root scope bucket. Buckets are
// recorded too, so that an empty bucket that is removed or added shows up.
func dumpKeyScope(t *testing.T, db walletdb.DB, scope waddrmgr.KeyScope) map[string][]byte {
	t.Helper()

	var scopeKey [8]byte
	binary.LittleEndian.PutUint32(scopeKey[:4], scope.Purpose)
	binary.LittleEndian.PutUint32(scopeKey[4:], scope.Coin)

	rows := make(map[string][]byte)
	var walk func(b walletdb.ReadBucket, path string) error
	walk = func(b walletdb.ReadBucket, path string) error {
		rows["bucket "+path] = []byte{}
		return b.ForEach(func(k, v []byte) error {
			if v == nil {
				return walk(b.NestedReadBucket(k), path+"/"+hex.EncodeToString(k))
			}
			rows["value "+path+"/"+hex.EncodeToString(k)] = bytes.Clone(v)
			return nil
		})
	}
	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		if v := ns.NestedReadBucket([]byte("scope-schema")).Get(scopeKey[:]); v != nil {
			rows["schema"] = bytes.Clone(v)
		}
		b := ns.NestedReadBucket([]byte("scope")).NestedReadBucket(scopeKey[:])
		require.NotNil(t, b, "scope %v", scope)
		return walk(b, "scope")
	})
	require.NoError(t, err)

	return rows
}

// dumpWalletFileScope returns dumpKeyScope of the wallet database file in dir, opened without the wallet.
func dumpWalletFileScope(t *testing.T, dir string, scope waddrmgr.KeyScope) map[string][]byte {
	t.Helper()

	db, err := walletdb.Open("bdb", filepath.Join(dir, WalletDBName), true, defaultDBTimeout, false)
	require.NoError(t, err)
	defer func() { require.NoError(t, db.Close()) }()

	return dumpKeyScope(t, db, scope)
}

// deriveV115Key returns the extended key m/purpose'/coin'/account'/branch/index of the v1.1.5 wallet's seed, derived
// the way the address manager derives its keys.
func deriveV115Key(t *testing.T, scope waddrmgr.KeyScope, account, branch, index uint32) *hdkeychain.ExtendedKey {
	t.Helper()

	seed, err := hex.DecodeString(v115Seed)
	require.NoError(t, err)
	key, err := hdkeychain.NewMaster(seed, &chaincfg.SimNetParams)
	require.NoError(t, err)
	path := []uint32{
		scope.Purpose + hdkeychain.HardenedKeyStart,
		scope.Coin + hdkeychain.HardenedKeyStart,
		account + hdkeychain.HardenedKeyStart,
		branch,
		index,
	}
	for _, child := range path {
		key, err = key.DeriveNonStandard(child) // nolint:staticcheck
		require.NoError(t, err)
	}
	return key
}

// deriveV115Addr returns the taproot address of the key m/purpose'/coin'/account'/branch/index of the v1.1.5 wallet's
// seed, derived the way the address manager derives its addresses.
func deriveV115Addr(t *testing.T, scope waddrmgr.KeyScope, account, branch, index uint32) *btcutil.AddressTaproot {
	t.Helper()

	pubKey, err := deriveV115Key(t, scope, account, branch, index).ECPubKey()
	require.NoError(t, err)
	tapKey := txscript.ComputeTaprootKeyNoScript(pubKey)
	addr, err := btcutil.NewAddressTaproot(schnorr.SerializePubKey(tapKey), &chaincfg.SimNetParams)
	require.NoError(t, err)

	return addr
}

// TestV115SimnetWallet opens a copy of a wallet that oyster v1.1.5 wrote, with a purpose-222 scope that holds account
// rows and no address rows, and checks that it opens without warnings, that its accounts and addresses are known with
// their accounts, that it unlocks with its passphrase only, that it derives new addresses in each account, and that
// the purpose-222 scope stays as the file stored it. It does not run in parallel, since it sets the package-level key
// scopes and the address manager's logger.
func TestV115SimnetWallet(t *testing.T) {
	useSimnetKeyScopes(t)
	warnings := captureAddrMgrWarnings(t)
	scope := waddrmgr.KeyScopeBIP0086

	pristine := dumpWalletFileScope(t, copyV115Wallet(t), v115LegacyScope)

	dir := copyV115Wallet(t)
	loader := NewLoader(&chaincfg.SimNetParams, dir, defaultDBTimeout)
	w, err := loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
	require.NoError(t, err)
	w.chainClient = &mockChainClient{}
	require.Empty(t, warnings())
	require.Equal(t, int32(v115SyncedHeight), w.Manager.SyncedTo().Height)

	// The derivation the tests use gives the wallet's first address.
	require.Equal(t, v115DefaultAddr, deriveV115Addr(t, scope, 0, waddrmgr.ExternalBranch, 0).String())

	// Accounts.
	accounts := map[string]uint32{"default": 0, "second": 1, "renamed": 2}
	for name, number := range accounts {
		got, err := w.AccountNumber(name)
		require.NoError(t, err)
		require.Equal(t, number, got)
		gotName, err := w.AccountName(number)
		require.NoError(t, err)
		require.Equal(t, name, gotName)
	}
	for _, name := range []string{"third", waddrmgr.ImportedAddrAccountName} {
		_, err := w.AccountNumber(name)
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAccountNotFound), "AccountNumber %s: %v", name, err)
	}
	_, err = w.AccountName(3)
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAccountNotFound), "AccountName 3: %v", err)
	require.Equal(t, scope, w.Manager.ScopedKeyManager().Scope())

	// Addresses, including the ones created as committing to purpose-222 keys, which v1.1.5 stored in the BIP0086
	// scope.
	wantAccounts := map[string]uint32{v115DefaultAddr: 0, v115SecondAddr: 1}
	for s, account := range v115PQAddrs {
		wantAccounts[s] = account
	}
	for s, account := range wantAccounts {
		addr, err := btcutil.DecodeAddress(s, w.chainParams)
		require.NoError(t, err)
		got, err := w.AccountOfAddress(addr)
		require.NoError(t, err, s)
		require.Equal(t, account, got, s)
		ma, err := w.AddressInfo(addr)
		require.NoError(t, err, s)
		require.Equal(t, account, ma.InternalAccount(), s)
	}

	// Balances with one confirmation, as listaccounts gives them.
	balances, err := w.AccountBalances(1)
	require.NoError(t, err)
	gotBalances := make(map[string]float64)
	for _, b := range balances {
		gotBalances[b.AccountName] = b.AccountBalance.ToPRL()
	}
	require.Equal(t, map[string]float64{"default": 48440.57698065, "second": 1.9999787, "renamed": 0.9999845},
		gotBalances)

	// Unlock.
	require.Error(t, w.Unlock([]byte("wrong"), time.Minute))
	require.NoError(t, w.Unlock([]byte(v115PrivPassphrase), time.Minute))

	// New addresses in each account.
	for _, account := range accounts {
		addr, err := w.NewAddress(account)
		require.NoError(t, err)
		got, err := w.AccountOfAddress(addr)
		require.NoError(t, err)
		require.Equal(t, account, got)
		change, err := w.NewChangeAddress(account)
		require.NoError(t, err)
		got, err = w.AccountOfAddress(change)
		require.NoError(t, err)
		require.Equal(t, account, got)
	}

	w.Lock()
	require.NoError(t, loader.UnloadWallet())

	require.Equal(t, pristine, dumpWalletFileScope(t, dir, v115LegacyScope))
	require.Empty(t, warnings())
}

// TestRecoveryIgnoresLeftoverScope runs recovery on copies of the v1.1.5 wallet, as it is and with address rows added
// to its purpose-222 scope, and checks that recovery finds a BIP0086 address, never asks the chain client about an
// address derived from the purpose-222 scope, and leaves that scope as it was. It does not run in parallel, since it
// sets the package-level key scopes and the address manager's logger.
func TestRecoveryIgnoresLeftoverScope(t *testing.T) {
	useSimnetKeyScopes(t)
	warnings := captureAddrMgrWarnings(t)

	const numLegacyRows = 3
	tests := []struct {
		name         string
		addLegacyRow bool
	}{
		{name: "as written by v1.1.5"},
		{name: "with address rows", addLegacyRow: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			dir := copyV115Wallet(t)
			if test.addLegacyRow {
				addV115LegacyAddrRows(t, dir, numLegacyRows)
			}
			before := dumpWalletFileScope(t, dir, v115LegacyScope)
			numWarnings := len(warnings())

			loader := NewLoader(&chaincfg.SimNetParams, dir, defaultDBTimeout)
			w, err := loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
			require.NoError(t, err)
			w.chainClient = &mockChainClient{}
			got := warnings()[numWarnings:]
			if test.addLegacyRow {
				require.Len(t, got, 1)
				require.Contains(t, got[0], "Ignoring key scope m/222'/1': it holds 3 address row(s)")
			} else {
				require.Empty(t, got)
			}
			require.NoError(t, w.Unlock([]byte(v115PrivPassphrase), time.Minute))

			scopedMgr := w.Manager.ScopedKeyManager()
			var props *waddrmgr.AccountProperties
			err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
				var err error
				props, err = scopedMgr.AccountProperties(tx.ReadBucket(waddrmgrNamespaceKey), 0)
				return err
			})
			require.NoError(t, err)

			// The addresses of the purpose-222 scope, well past the recovery window.
			legacyAddrs := make(map[string]struct{})
			for account := uint32(0); account < 3; account++ {
				for branch := uint32(0); branch < 2; branch++ {
					for i := uint32(0); i < props.ExternalKeyCount+props.InternalKeyCount+300; i++ {
						a := deriveV115Addr(t, v115LegacyScope, account, branch, i)
						legacyAddrs[a.EncodeAddress()] = struct{}{}
					}
				}
			}

			// The first block pays to an external address past the stored ones.
			foundIndex := props.ExternalKeyCount + 2
			foundAddr := deriveV115Addr(t, waddrmgr.KeyScopeBIP0086, 0, waddrmgr.ExternalBranch, foundIndex)
			start := w.Manager.SyncedTo().Height
			client := &filterScriptChainClient{prev: w.SyncedTo().Hash, tip: start + 2}
			var requests int
			client.filter = func(call int, req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
				requests++
				require.NotEmpty(t, req.ExternalAddrs)
				require.NotEmpty(t, req.InternalAddrs)
				for index, addr := range req.ExternalAddrs {
					_, ok := legacyAddrs[addr.EncodeAddress()]
					require.False(t, ok, "external address %d is in the purpose-222 scope", index)
					want := deriveV115Addr(t, waddrmgr.KeyScopeBIP0086, 0, waddrmgr.ExternalBranch, index)
					require.Equal(t, want.EncodeAddress(), addr.EncodeAddress())
				}
				for index, addr := range req.InternalAddrs {
					_, ok := legacyAddrs[addr.EncodeAddress()]
					require.False(t, ok, "internal address %d is in the purpose-222 scope", index)
					want := deriveV115Addr(t, waddrmgr.KeyScopeBIP0086, 0, waddrmgr.InternalBranch, index)
					require.Equal(t, want.EncodeAddress(), addr.EncodeAddress())
				}
				if call > 0 {
					return nil, nil
				}
				require.Equal(t, foundAddr.EncodeAddress(), req.ExternalAddrs[foundIndex].EncodeAddress())
				return &chain.FilterBlocksResponse{
					BlockMeta:          req.Blocks[0],
					FoundExternalAddrs: map[uint32]struct{}{foundIndex: {}},
				}, nil
			}
			birthday := &waddrmgr.BlockStamp{Height: start + 1, Hash: client.hash(start + 1)}
			require.NoError(t, w.recovery(client, birthday))
			require.Equal(t, 2, requests)

			// The found address is stored in the default account and marked used.
			account, err := w.AccountOfAddress(foundAddr)
			require.NoError(t, err)
			require.Equal(t, uint32(0), account)
			err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
				ns := tx.ReadBucket(waddrmgrNamespaceKey)
				ma, err := w.Manager.Address(ns, foundAddr)
				if err != nil {
					return err
				}
				require.True(t, ma.Used(ns))
				props, err := scopedMgr.AccountProperties(ns, 0)
				require.Equal(t, foundIndex+1, props.ExternalKeyCount)
				return err
			})
			require.NoError(t, err)

			w.Lock()
			require.NoError(t, loader.UnloadWallet())
			require.Equal(t, before, dumpWalletFileScope(t, dir, v115LegacyScope))
		})
	}
}

// addV115LegacyAddrRows stores address rows for the first n external keys of the default account of the purpose-222
// scope of the wallet database in dir, as a release that stored addresses in that scope would have: each row is the
// stored row of the BIP0086 address with the same account, branch and index, keyed by the hash of the purpose-222
// address's output key. Only the address bucket is written.
func addV115LegacyAddrRows(t *testing.T, dir string, n uint32) {
	t.Helper()

	db, err := walletdb.Open("bdb", filepath.Join(dir, WalletDBName), true, defaultDBTimeout, false)
	require.NoError(t, err)
	defer func() { require.NoError(t, db.Close()) }()

	addrBucket := func(ns walletdb.ReadWriteBucket, scope waddrmgr.KeyScope) walletdb.ReadWriteBucket {
		var scopeKey [8]byte
		binary.LittleEndian.PutUint32(scopeKey[:4], scope.Purpose)
		binary.LittleEndian.PutUint32(scopeKey[4:], scope.Coin)
		return ns.NestedReadWriteBucket([]byte("scope")).NestedReadWriteBucket(scopeKey[:]).
			NestedReadWriteBucket([]byte("addr"))
	}
	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		// The stored chained rows of the default account's external branch, by index. A row is <addrType><account>
		// <addTime><syncStatus><rawDataLen><branch><index>...
		rows := make(map[uint32][]byte)
		err := addrBucket(ns, waddrmgr.KeyScopeBIP0086).ForEach(func(_, v []byte) error {
			if len(v) >= 26 && v[0] == 0 && binary.LittleEndian.Uint32(v[1:5]) == 0 &&
				binary.LittleEndian.Uint32(v[18:22]) == waddrmgr.ExternalBranch {

				rows[binary.LittleEndian.Uint32(v[22:26])] = bytes.Clone(v)
			}
			return nil
		})
		if err != nil {
			return err
		}
		for i := uint32(0); i < n; i++ {
			row := rows[i]
			require.NotNil(t, row, "address %d", i)

			legacy := deriveV115Addr(t, v115LegacyScope, 0, waddrmgr.ExternalBranch, i)
			legacyHash := sha256.Sum256(legacy.ScriptAddress())
			if err := addrBucket(ns, v115LegacyScope).Put(legacyHash[:], bytes.Clone(row)); err != nil {
				return err
			}
		}
		return nil
	})
	require.NoError(t, err)
}
