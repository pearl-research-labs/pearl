// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"encoding/hex"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// deriveV115WIF returns the WIF of the private key m/purpose'/coin'/account'/branch/index of the v1.1.5 wallet's seed.
func deriveV115WIF(t *testing.T, scope waddrmgr.KeyScope, account, branch, index uint32) string {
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
	privKey, err := key.ECPrivKey()
	require.NoError(t, err)
	wif, err := btcutil.NewWIF(privKey, &chaincfg.SimNetParams, true)
	require.NoError(t, err)

	return wif.String()
}

// TestV115SimnetWalletCryptoKeys opens a copy of the wallet oyster v1.1.5 wrote and checks that the crypto keys it
// stored still work: a wrong public or private passphrase gives ErrWrongPassphrase, the private passphrase unlocks it
// and the private keys of its addresses decrypt to the keys its seed derives, the private keys are unavailable once it
// is locked, and after the private passphrase is changed and the wallet reopened, only the new passphrase unlocks it
// and the same private keys decrypt. It does not run in parallel, since it sets the package-level key scopes.
func TestV115SimnetWalletCryptoKeys(t *testing.T) {
	useSimnetKeyScopes(t)
	scope := waddrmgr.KeyScopeBIP0086
	const newPassphrase = "a new private passphrase"

	wantWIFs := map[string]string{
		v115DefaultAddr: deriveV115WIF(t, scope, 0, waddrmgr.ExternalBranch, 0),
		v115SecondAddr:  deriveV115WIF(t, scope, 1, waddrmgr.ExternalBranch, 0),
	}
	require.Equal(t, v115SecondAddr, deriveV115Addr(t, scope, 1, waddrmgr.ExternalBranch, 0).String())

	dir := copyV115Wallet(t)
	loader := NewLoader(&chaincfg.SimNetParams, dir, true, defaultDBTimeout, 250)

	open := func() *Wallet {
		t.Helper()
		w, err := loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
		require.NoError(t, err)
		w.chainClient = &mockChainClient{}
		return w
	}
	requireWIFs := func(w *Wallet) {
		t.Helper()
		for s, want := range wantWIFs {
			addr, err := btcutil.DecodeAddress(s, w.chainParams)
			require.NoError(t, err)
			got, err := w.DumpWIFPrivateKey(addr)
			require.NoError(t, err, s)
			require.Equal(t, want, got, s)
		}
	}
	requireLocked := func(w *Wallet) {
		t.Helper()
		require.True(t, w.Locked())
		for s := range wantWIFs {
			addr, err := btcutil.DecodeAddress(s, w.chainParams)
			require.NoError(t, err)
			_, err = w.DumpWIFPrivateKey(addr)
			require.True(t, waddrmgr.IsError(err, waddrmgr.ErrLocked), "%s: %v", s, err)
		}
	}
	requireWrongPassphrase := func(w *Wallet, passphrase string) {
		t.Helper()
		err := w.Unlock([]byte(passphrase), time.Minute)
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrWrongPassphrase), "unlock with %q: %v", passphrase, err)
		requireLocked(w)
	}

	_, err := loader.OpenExistingWallet([]byte("wrong public passphrase"))
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrWrongPassphrase), "open: %v", err)

	w := open()
	requireLocked(w)
	requireWrongPassphrase(w, "wrong")
	require.NoError(t, w.Unlock([]byte(v115PrivPassphrase), 0))
	requireWIFs(w)
	w.Lock()
	requireLocked(w)

	// Change the private passphrase with the fast scrypt options, as Wallet.ChangePrivatePassphrase would with the
	// default ones.
	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		return w.Manager.ChangePassphrase(ns, []byte(v115PrivPassphrase), []byte(newPassphrase),
			&waddrmgr.FastScryptOptions)
	})
	require.NoError(t, err)
	require.NoError(t, loader.UnloadWallet())

	w = open()
	requireWrongPassphrase(w, v115PrivPassphrase)
	require.NoError(t, w.Unlock([]byte(newPassphrase), 0))
	requireWIFs(w)
	w.Lock()
	requireLocked(w)
	require.NoError(t, loader.UnloadWallet())
}
