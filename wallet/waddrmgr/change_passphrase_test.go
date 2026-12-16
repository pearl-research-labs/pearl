// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"fmt"
	"testing"

	"github.com/pearl-research-labs/pearl/wallet/snacl"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// privPassphrase3 is a third private passphrase, for tests that change the passphrase twice.
var privPassphrase3 = []byte("a third private passphrase")

// changePassphrase changes the private passphrase from old to new in a transaction of its own, which commits if commit
// is set and rolls back otherwise, and returns the error of ChangePassphrase.
func (e *branchTestEnv) changePassphrase(oldPass, newPass []byte, commit bool) error {
	e.t.Helper()

	var changeErr error
	err := e.update(func(ns walletdb.ReadWriteBucket) error {
		changeErr = e.mgr.ChangePassphrase(ns, oldPass, newPass, fastScrypt)
		if !commit {
			return errTestRollback
		}
		return nil
	})
	if commit {
		require.NoError(e.t, err)
	} else {
		require.ErrorIs(e.t, err, errTestRollback)
	}
	return changeErr
}

// unlock calls Unlock with the passphrase in a read transaction of its own.
func (e *branchTestEnv) unlock(passphrase []byte) error {
	e.t.Helper()

	var unlockErr error
	e.view(func(ns walletdb.ReadBucket) {
		unlockErr = e.mgr.Unlock(ns, passphrase)
	})
	return unlockErr
}

// requireUnlockedWorks checks that the unlocked manager under test gives the private key of the first external
// address of the default account, and decrypts the cointype key to create an account, in a transaction that rolls
// back.
func (e *branchTestEnv) requireUnlockedWorks() {
	e.t.Helper()

	require.False(e.t, e.mgr.IsLocked())
	e.view(func(ns walletdb.ReadBucket) {
		ma, err := e.sm.Address(ns, e.wantAddr(ExternalBranch, 0))
		require.NoError(e.t, err)
		privKey, err := ma.(ManagedTaprootAddress).PrivKey()
		require.NoError(e.t, err)
		require.True(e.t, wantAcctPubKey(e.t, DefaultAccountNum, ExternalBranch, 0).IsEqual(privKey.PubKey()))
	})
	err := e.update(func(ns walletdb.ReadWriteBucket) error {
		_, err := e.sm.NewAccount(ns, "unlocked check")
		require.NoError(e.t, err)
		return errTestRollback
	})
	require.ErrorIs(e.t, err, errTestRollback)
}

// requirePassphrase checks that the manager under test accepts the private passphrase want and refuses each of
// refused, and leaves it locked or unlocked as it was. An unlocked manager must keep working, and Unlock with want
// must succeed while it is unlocked. Once unlocked from the locked state with want, the master private key must
// decrypt the script crypto key.
func (e *branchTestEnv) requirePassphrase(want []byte, refused ...[]byte) {
	e.t.Helper()

	wasUnlocked := !e.mgr.IsLocked()
	if wasUnlocked {
		e.requireUnlockedWorks()
		require.NoError(e.t, e.unlock(want), "Unlock while unlocked")
		e.requireUnlockedWorks()
	}

	// A refused passphrase locks the manager, if it was unlocked.
	for _, passphrase := range refused {
		err := e.unlock(passphrase)
		require.True(e.t, IsError(err, ErrWrongPassphrase), "Unlock(%q): %v", passphrase, err)
		require.True(e.t, e.mgr.IsLocked())
	}

	if !e.mgr.IsLocked() {
		require.NoError(e.t, e.mgr.Lock())
	}
	require.NoError(e.t, e.unlock(want), "Unlock while locked")
	e.requireUnlockedWorks()
	e.mgr.mtx.RLock()
	scriptKey, err := e.mgr.masterKeyPriv.Decrypt(e.mgr.cryptoKeyScriptEncrypted)
	e.mgr.mtx.RUnlock()
	require.NoError(e.t, err)
	require.Len(e.t, scriptKey, snacl.KeySize)

	if !wasUnlocked {
		require.NoError(e.t, e.mgr.Lock())
	}
}

// reopenLocked closes the manager under test and opens it again from the database, locked.
func (e *branchTestEnv) reopenLocked() {
	e.t.Helper()

	e.unlocked = false
	e.reopen()
	require.True(e.t, e.mgr.IsLocked())
}

// TestChangePassphrase tests that the private passphrase the manager accepts is the one stored in the database after
// ChangePassphrase, whether its transaction commits or rolls back and whether the manager is locked or unlocked, in
// memory and after a reopen.
func TestChangePassphrase(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		run  func(e *branchTestEnv)

		// want is the passphrase the manager must accept afterwards, and refused the ones it must refuse.
		want    []byte
		refused [][]byte
	}{
		{
			name: "committed",
			run: func(e *branchTestEnv) {
				require.NoError(e.t, e.changePassphrase(privPassphrase, privPassphrase2, true))
			},
			want:    privPassphrase2,
			refused: [][]byte{privPassphrase},
		},
		{
			name: "rolled back",
			run: func(e *branchTestEnv) {
				require.NoError(e.t, e.changePassphrase(privPassphrase, privPassphrase2, false))
			},
			want:    privPassphrase,
			refused: [][]byte{privPassphrase2},
		},
		{
			name: "wrong old passphrase",
			run: func(e *branchTestEnv) {
				err := e.changePassphrase([]byte("bogus"), privPassphrase2, true)
				require.True(e.t, IsError(err, ErrWrongPassphrase), "%v", err)
			},
			want:    privPassphrase,
			refused: [][]byte{privPassphrase2},
		},
		{
			name: "two changes",
			run: func(e *branchTestEnv) {
				require.NoError(e.t, e.changePassphrase(privPassphrase, privPassphrase2, true))
				require.NoError(e.t, e.changePassphrase(privPassphrase2, privPassphrase3, true))
			},
			want:    privPassphrase3,
			refused: [][]byte{privPassphrase, privPassphrase2},
		},
		{
			name: "rolled back then committed",
			run: func(e *branchTestEnv) {
				require.NoError(e.t, e.changePassphrase(privPassphrase, privPassphrase2, false))
				err := e.changePassphrase(privPassphrase2, privPassphrase3, true)
				require.True(e.t, IsError(err, ErrWrongPassphrase), "%v", err)
				require.NoError(e.t, e.changePassphrase(privPassphrase, privPassphrase3, true))
			},
			want:    privPassphrase3,
			refused: [][]byte{privPassphrase, privPassphrase2},
		},
	}

	for _, test := range tests {
		for _, unlocked := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s unlocked=%v", test.name, unlocked), func(t *testing.T) {
				t.Parallel()

				e := newMarkUsedEnv(t, unlocked, 1)
				test.run(e)
				require.Equal(t, !unlocked, e.mgr.IsLocked())
				e.requirePassphrase(test.want, test.refused...)
				require.Equal(t, !unlocked, e.mgr.IsLocked())

				e.reopenLocked()
				e.requirePassphrase(test.want, test.refused...)
			})
		}
	}
}
