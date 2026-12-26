// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"crypto/sha512"
	"testing"

	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// TestLockClearsKeyMaterial tests that Lock drops the private key of every cached account and zeroes the passphrase
// hash, which Unlock sets. The hash is a fast hash of the passphrase, so it must not outlive the unlock.
func TestLockClearsKeyMaterial(t *testing.T) {
	t.Parallel()

	e := newBranchTestEnv(t, true)
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		_, err := e.sm.NewAccount(ns, "second")
		return err
	}))
	for _, account := range []uint32{DefaultAccountNum, 1} {
		require.NoError(t, walletdb.View(e.db, func(tx walletdb.ReadTx) error {
			_, err := e.sm.AccountProperties(tx.ReadBucket(waddrmgrNamespaceKey), account)
			return err
		}))
	}

	privKeys := func() int {
		e.sm.mtx.RLock()
		defer e.sm.mtx.RUnlock()

		n := 0
		for _, acctInfo := range e.sm.acctInfo {
			if acctInfo.acctKeyPriv != nil {
				n++
			}
		}
		return n
	}
	require.Equal(t, 2, privKeys())
	require.NotEqual(t, [sha512.Size]byte{}, e.mgr.hashedPrivPassphrase)

	require.NoError(t, e.mgr.Lock())
	require.Zero(t, privKeys(), "account private keys left after Lock")
	require.Equal(t, [sha512.Size]byte{}, e.mgr.hashedPrivPassphrase, "passphrase hash left after Lock")
}

// TestFailedUnlockClearsMasterKey tests that an Unlock with a wrong passphrase leaves the manager locked with the
// master private key zeroed, not holding the key derived from the wrong passphrase.
func TestFailedUnlockClearsMasterKey(t *testing.T) {
	t.Parallel()

	e := newBranchTestEnv(t, false)
	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		return e.mgr.Unlock(tx.ReadBucket(waddrmgrNamespaceKey), []byte("wrong"))
	})
	require.True(t, IsError(err, ErrWrongPassphrase), "Unlock: %v", err)
	require.True(t, e.mgr.IsLocked())
	requireZeroCryptoKey(t, e.mgr.masterKeyPriv)
}
