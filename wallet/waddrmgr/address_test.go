// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"encoding/hex"
	"fmt"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// ManagedAddress carries the key methods of every address the manager returns.
var _ interface {
	ManagedAddress
	PubKey() *btcec.PublicKey
	ExportPubKey() string
	PrivKey() (*btcec.PrivateKey, error)
	ExportPrivKey() (*btcutil.WIF, error)
	DerivationInfo() (KeyScope, DerivationPath)
} = ManagedAddress(nil)

// requireAddrKeys checks the address hash and the keys of ma, the address of the account at the given branch and
// index, against values derived from the root key without the manager. The private key and its WIF are checked when
// unlocked is set, and must fail with ErrLocked otherwise.
func requireAddrKeys(t *testing.T, ma ManagedAddress, account, branch, index uint32, unlocked bool) {
	t.Helper()

	requireSameAddr(t, ma, account, branch, index)
	require.Implements(t, (*ManagedAddress)(nil), ma)

	// The address hash is the 32-byte witness program of the taproot address, which is also its script address.
	wantAddr := wantAcctAddr(t, account, branch, index).(*btcutil.AddressTaproot)
	require.Len(t, ma.AddrHash(), 32)
	require.Equal(t, wantAddr.WitnessProgram(), ma.AddrHash())
	require.Equal(t, ma.Address().ScriptAddress(), ma.AddrHash())

	// The exported public key is the 33-byte compressed key in hex.
	wantPubKey := wantAcctPubKey(t, account, branch, index)
	require.True(t, wantPubKey.IsEqual(ma.PubKey()))
	require.Equal(t, hex.EncodeToString(wantPubKey.SerializeCompressed()), ma.ExportPubKey())
	require.Equal(t, hex.EncodeToString(ma.PubKey().SerializeCompressed()), ma.ExportPubKey())
	require.Len(t, ma.ExportPubKey(), 2*btcec.PubKeyBytesLenCompressed)

	privKey, err := ma.PrivKey()
	wif, wifErr := ma.ExportPrivKey()
	if !unlocked {
		require.True(t, IsError(err, ErrLocked), "PrivKey: %v", err)
		require.Nil(t, privKey)
		require.True(t, IsError(wifErr, ErrLocked), "ExportPrivKey: %v", wifErr)
		require.Nil(t, wif)
		return
	}
	require.NoError(t, err)
	require.NoError(t, wifErr)
	require.True(t, privKey.PubKey().IsEqual(wantPubKey))

	// The WIF is for a compressed public key on the manager's network, holds the address's private key, and
	// round-trips through its string form.
	require.True(t, wif.CompressPubKey)
	require.True(t, wif.IsForNet(&chaincfg.MainNetParams))
	require.Equal(t, privKey.Serialize(), wif.PrivKey.Serialize())
	require.True(t, wif.PrivKey.PubKey().IsEqual(ma.PubKey()))
	require.Equal(t, ma.PubKey().SerializeCompressed(), wif.SerializePubKey())
	decoded, err := btcutil.DecodeWIF(wif.String())
	require.NoError(t, err)
	require.True(t, decoded.CompressPubKey)
	require.True(t, decoded.IsForNet(&chaincfg.MainNetParams))
	require.Equal(t, privKey.Serialize(), decoded.PrivKey.Serialize())
	require.Equal(t, wif.String(), decoded.String())
}

// TestManagedAddressKeys tests the address hash, the keys and the used flag of the external and internal addresses of
// the default account and of a second one, as created and after the manager is reopened, locked and unlocked.
func TestManagedAddressKeys(t *testing.T) {
	t.Parallel()

	e := newBranchTestEnv(t, true)
	var second uint32
	created := make(map[[3]uint32]ManagedAddress)
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		var err error
		second, err = e.sm.NewAccount(ns, "second")
		if err != nil {
			return err
		}
		for _, account := range []uint32{DefaultAccountNum, second} {
			ext, err := e.sm.NextExternalAddresses(ns, account, 2)
			if err != nil {
				return err
			}
			in, err := e.sm.NextInternalAddresses(ns, account, 2)
			if err != nil {
				return err
			}
			for i := uint32(0); i < 2; i++ {
				created[[3]uint32{account, ExternalBranch, i}] = ext[i]
				created[[3]uint32{account, InternalBranch, i}] = in[i]
			}
		}
		return nil
	}))
	require.Equal(t, uint32(1), second)
	require.Len(t, created, 8)

	// requireAll checks every created address, as returned when it was created when held is set, and as looked up
	// now, with its used flag.
	requireAll := func(t *testing.T, held, unlocked, used bool) {
		t.Helper()
		require.NoError(t, walletdb.View(e.db, func(tx walletdb.ReadTx) error {
			ns := tx.ReadBucket(waddrmgrNamespaceKey)
			for k, ma := range created {
				name := fmt.Sprintf("account %d branch %d index %d", k[0], k[1], k[2])
				looked, err := e.sm.Address(ns, wantAcctAddr(t, k[0], k[1], k[2]))
				require.NoError(t, err, name)
				requireAddrKeys(t, looked, k[0], k[1], k[2], unlocked)
				require.Equal(t, used, looked.Used(ns), name)
				if held {
					requireAddrKeys(t, ma, k[0], k[1], k[2], unlocked)
					require.Equal(t, used, ma.Used(ns), name)
				}
			}
			return nil
		}))
	}

	lock := func() { require.NoError(t, e.mgr.Lock()) }
	unlock := func() {
		require.NoError(t, walletdb.View(e.db, func(tx walletdb.ReadTx) error {
			return e.mgr.Unlock(tx.ReadBucket(waddrmgrNamespaceKey), privPassphrase)
		}))
	}

	t.Run("fresh unlocked", func(t *testing.T) { requireAll(t, true, true, false) })
	t.Run("fresh locked", func(t *testing.T) {
		lock()
		requireAll(t, true, false, false)
		unlock()
	})
	t.Run("reopened unlocked", func(t *testing.T) {
		e.reopen()
		requireAll(t, false, true, false)
	})
	t.Run("reopened locked", func(t *testing.T) {
		e.reopen()
		lock()
		requireAll(t, false, false, false)
		unlock()
	})

	// Used reads the flag MarkUsed stores under the address hash.
	t.Run("used", func(t *testing.T) {
		for k := range created {
			e.markUsed(wantAcctAddr(t, k[0], k[1], k[2]))
		}
		requireAll(t, false, true, true)
		e.reopen()
		requireAll(t, false, true, true)
	})
}
