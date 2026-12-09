// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// getKey calls GetKey of the wallet's secretSource for addr in a read transaction of its own.
func getKey(t *testing.T, w *Wallet, addr btcutil.Address) (*btcec.PrivateKey, bool, error) {
	t.Helper()

	var (
		privKey    *btcec.PrivateKey
		compressed bool
		keyErr     error
	)
	require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		source := secretSource{w.Manager, tx.ReadBucket(waddrmgrNamespaceKey)}
		privKey, compressed, keyErr = source.GetKey(addr)
		return nil
	}))
	return privKey, compressed, keyErr
}

// TestAddressPrivateKeys tests that secretSource.GetKey, PrivKeyForAddress and DumpWIFPrivateKey return the private
// key of a wallet address, for a compressed public key, and fail for an address that is not the wallet's and while
// the wallet is locked.
func TestAddressPrivateKeys(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	external, err := w.NewAddress(waddrmgr.DefaultAccountNum)
	require.NoError(t, err)
	change, err := w.NewChangeAddress(waddrmgr.DefaultAccountNum)
	require.NoError(t, err)

	foreignKey, err := btcec.NewPrivateKey()
	require.NoError(t, err)
	foreign, err := btcutil.NewAddressTaproot(
		schnorr.SerializePubKey(txscript.ComputeTaprootKeyNoScript(foreignKey.PubKey())), &chaincfg.TestNetParams)
	require.NoError(t, err)

	for name, addr := range map[string]btcutil.Address{"external": external, "change": change} {
		t.Run(name, func(t *testing.T) {
			ma, err := w.AddressInfo(addr)
			require.NoError(t, err)
			pubKey := ma.PubKey()

			privKey, compressed, err := getKey(t, w, addr)
			require.NoError(t, err)
			require.True(t, compressed)
			require.True(t, privKey.PubKey().IsEqual(pubKey))

			// The private key is the one behind the address.
			tapKey := txscript.ComputeTaprootKeyNoScript(privKey.PubKey())
			require.Equal(t, schnorr.SerializePubKey(tapKey), addr.ScriptAddress())

			got, err := w.PrivKeyForAddress(addr)
			require.NoError(t, err)
			require.Equal(t, privKey.Serialize(), got.Serialize())

			wifStr, err := w.DumpWIFPrivateKey(addr)
			require.NoError(t, err)
			wif, err := btcutil.DecodeWIF(wifStr)
			require.NoError(t, err)
			require.True(t, wif.CompressPubKey)
			require.True(t, wif.IsForNet(&chaincfg.TestNetParams))
			require.Equal(t, privKey.Serialize(), wif.PrivKey.Serialize())
			exported, err := ma.ExportPrivKey()
			require.NoError(t, err)
			require.Equal(t, exported.String(), wifStr)
		})
	}

	// The lookup of an address that is not the wallet's fails before any key is read.
	t.Run("foreign", func(t *testing.T) {
		privKey, compressed, err := getKey(t, w, foreign)
		requireAddrNotFound(t, err, foreign)
		require.Nil(t, privKey)
		require.False(t, compressed)

		got, err := w.PrivKeyForAddress(foreign)
		requireAddrNotFound(t, err, foreign)
		require.Nil(t, got)

		wifStr, err := w.DumpWIFPrivateKey(foreign)
		requireAddrNotFound(t, err, foreign)
		require.Empty(t, wifStr)
	})

	t.Run("locked", func(t *testing.T) {
		w.Lock()
		for _, addr := range []btcutil.Address{external, change} {
			privKey, compressed, err := getKey(t, w, addr)
			requireLocked(t, err)
			require.Nil(t, privKey)
			require.False(t, compressed)

			got, err := w.PrivKeyForAddress(addr)
			requireLocked(t, err)
			require.Nil(t, got)

			wifStr, err := w.DumpWIFPrivateKey(addr)
			requireLocked(t, err)
			require.Empty(t, wifStr)
		}
	})
}

// requireAddrNotFound checks that err is the error the address manager returns for addr, which it does not know.
func requireAddrNotFound(t *testing.T, err error, addr btcutil.Address) {
	t.Helper()
	require.Equal(t, waddrmgr.ManagerError{
		ErrorCode:   waddrmgr.ErrAddressNotFound,
		Description: "unable to find key for addr " + addr.String(),
	}, err)
}

// requireLocked checks that err is the error the address manager returns for a private key while it is locked.
func requireLocked(t *testing.T, err error) {
	t.Helper()
	require.Equal(t, waddrmgr.ManagerError{ErrorCode: waddrmgr.ErrLocked, Description: "address manager is locked"},
		err)
}
