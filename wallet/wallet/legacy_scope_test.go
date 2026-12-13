// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// Oyster v1.1.5 created a purpose-222 account bucket even for wallets
// using ordinary addresses. This simnet fixture also has stored Taproot
// commitments, all recorded under purpose 86.
const (
	v115Seed           = "0f0e0d0c0b0a09080706050403020100ffeeddccbbaa99887766554433221100"
	v115PrivPassphrase = "t-pass"
	v115DefaultAddr    = "rprl1p3kz7makwkzuugwtrzsv2g3ky8q6h0hxr9mm3aelg9n3wcx7f4ussxywqx5"
	v115SecondAddr     = "rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3"
	v115SyncedHeight   = 114
)

// v115LegacyScope is the purpose-222 key scope of the v1.1.5 wallet.
var v115LegacyScope = waddrmgr.KeyScope{Purpose: 222, Coin: chaincfg.SimNetParams.HDCoinType}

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

// Check an in-place upgrade on a copy of the old database. Seed discovery
// only extends the standard receive and change branches of each account.
func TestV115SimnetWallet(t *testing.T) {
	scope := waddrmgr.TaprootScope(&chaincfg.SimNetParams)
	dir := copyV115Wallet(t)
	pristine := dumpWalletFileScope(t, dir, v115LegacyScope)
	loader := NewLoader(&chaincfg.SimNetParams, dir, defaultDBTimeout)
	w, err := loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
	require.NoError(t, err)
	w.chainClient = &mockChainClient{}
	require.Equal(t, int32(v115SyncedHeight), w.Manager.SyncedTo().Height)

	// The derivation the tests use gives the wallet's first address.
	require.Equal(t, v115DefaultAddr, deriveV115Addr(t, scope, 0, waddrmgr.ExternalBranch, 0).String())

	// Expect one new receive and change address per BIP86 account.
	w.recoveryWindow = 1
	scan, err := w.newRecoveryScan()
	require.NoError(t, err)
	known := len(scan.request.Scripts)
	require.NoError(t, scan.expand(w))
	const accounts = 3
	require.Len(t, scan.request.Scripts, known+2*accounts)

	// The latest receive index has a script commitment. Its BIP86
	// counterpart was never issued and must not be returned for reuse.
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		_, err := w.Manager.ScopedKeyManager().LastExternalAddress(tx.ReadBucket(waddrmgrNamespaceKey), 0)
		return err
	})
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound), "%v", err)

	require.NoError(t, w.Unlock([]byte(v115PrivPassphrase), time.Minute))
	// The fixture has three 2-PRL outputs with legacy Taproot commitments.
	// Spend all three together and execute every signed input locally.
	for _, credit := range eligibleOutputs(t, w, 0, 1) {
		_, addrs, _, err := txscript.ExtractPkScriptAddrs(credit.PkScript, w.chainParams)
		require.NoError(t, err)
		require.Len(t, addrs, 1)
		ma, err := w.taprootAddress(addrs[0])
		require.NoError(t, err)
		if len(ma.TapscriptRoot()) == 0 {
			w.LockOutpoint(credit.OutPoint)
			continue
		}
		require.Contains(t, scan.request.Scripts, string(credit.PkScript))
	}
	tx, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 500_000_000)}, 0, 1, 1000, nil)
	require.NoError(t, err)
	require.Len(t, tx.Tx.TxIn, 3)
	require.Equal(t, btcutil.Amount(600_000_000), tx.TotalInput)
	w.ResetLockedOutpoints()

	// The next receive address must match the scan's BIP86 lookahead.
	addr, err := w.CurrentAddress(0)
	require.NoError(t, err)
	require.Equal(t, deriveV115Addr(t, scope, 0, waddrmgr.ExternalBranch, 4).String(), addr.String())
	script, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)
	require.Contains(t, scan.request.Scripts, string(script))

	require.NoError(t, loader.UnloadWallet())
	require.Equal(t, pristine, dumpWalletFileScope(t, dir, v115LegacyScope))
}
