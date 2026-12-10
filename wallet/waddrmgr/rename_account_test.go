// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"testing"

	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// view runs fn in a read transaction of its own on the manager's namespace.
func (e *branchTestEnv) view(fn func(ns walletdb.ReadBucket)) {
	e.t.Helper()

	require.NoError(e.t, walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		fn(tx.ReadBucket(waddrmgrNamespaceKey))
		return nil
	}))
}

// requireAccountNameIn checks, within the transaction of ns, that AccountProperties, AccountName and LookupAccount
// agree that the account is named name, and that LookupAccount finds none of the names in gone.
func (e *branchTestEnv) requireAccountNameIn(ns walletdb.ReadBucket, account uint32, name string, gone ...string) {
	e.t.Helper()

	props, err := e.sm.AccountProperties(ns, account)
	require.NoError(e.t, err)
	require.Equal(e.t, name, props.AccountName, "AccountProperties(%d)", account)
	got, err := e.sm.AccountName(ns, account)
	require.NoError(e.t, err)
	require.Equal(e.t, name, got, "AccountName(%d)", account)
	num, err := e.sm.LookupAccount(ns, name)
	require.NoError(e.t, err, "LookupAccount(%q)", name)
	require.Equal(e.t, account, num, "LookupAccount(%q)", name)
	for _, old := range gone {
		_, err := e.sm.LookupAccount(ns, old)
		require.True(e.t, IsError(err, ErrAccountNotFound), "LookupAccount(%q): %v", old, err)
	}
}

// requireAccountName is requireAccountNameIn in a read transaction of its own.
func (e *branchTestEnv) requireAccountName(account uint32, name string, gone ...string) {
	e.t.Helper()

	e.view(func(ns walletdb.ReadBucket) {
		e.requireAccountNameIn(ns, account, name, gone...)
	})
}

// rename renames the account in a transaction of its own, which commits if commit is set and rolls back otherwise.
// Within the transaction it checks that the account already goes by the new name.
func (e *branchTestEnv) rename(account uint32, oldName, newName string, commit bool) {
	e.t.Helper()

	err := e.update(func(ns walletdb.ReadWriteBucket) error {
		require.NoError(e.t, e.sm.RenameAccount(ns, account, newName))
		e.requireAccountNameIn(ns, account, newName, oldName)
		if !commit {
			return errTestRollback
		}
		return nil
	})
	if !commit {
		require.ErrorIs(e.t, err, errTestRollback)
		return
	}
	require.NoError(e.t, err)
}

// newRenameTestEnv returns a manager whose default account and a second account named "second", created in a
// transaction that committed, are both cached.
func newRenameTestEnv(t *testing.T) *branchTestEnv {
	t.Helper()

	e := newBranchTestEnv(t, true)
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		account, err := e.sm.NewAccount(ns, "second")
		require.Equal(t, uint32(1), account)
		return err
	}))
	e.requireAccountName(DefaultAccountNum, defaultAccountName)
	e.requireAccountName(1, "second")

	e.sm.mtx.RLock()
	defer e.sm.mtx.RUnlock()
	require.Len(t, e.sm.acctInfo, 2)

	return e
}

// TestRenameAccount tests that every way of reading an account's name agrees with the database after RenameAccount,
// whether its transaction commits or rolls back, in memory and after a reopen.
func TestRenameAccount(t *testing.T) {
	t.Parallel()

	t.Run("committed", func(t *testing.T) {
		t.Parallel()

		e := newRenameTestEnv(t)
		e.rename(DefaultAccountNum, defaultAccountName, "renamed", true)
		e.requireAccountName(DefaultAccountNum, "renamed", defaultAccountName)
		e.requireAccountName(1, "second")
		e.reopen()
		e.requireAccountName(DefaultAccountNum, "renamed", defaultAccountName)
		e.requireAccountName(1, "second")
	})

	t.Run("rolled back", func(t *testing.T) {
		t.Parallel()

		e := newRenameTestEnv(t)
		e.rename(DefaultAccountNum, defaultAccountName, "renamed", false)
		e.requireAccountName(DefaultAccountNum, defaultAccountName, "renamed")
		e.reopen()
		e.requireAccountName(DefaultAccountNum, defaultAccountName, "renamed")
	})

	t.Run("rename and rename back", func(t *testing.T) {
		t.Parallel()

		e := newRenameTestEnv(t)
		e.rename(1, "second", "renamed", true)
		e.rename(1, "renamed", "second", true)
		e.requireAccountName(1, "second", "renamed")

		// Two renames in one transaction that commits, then one in a transaction that rolls back.
		require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
			require.NoError(t, e.sm.RenameAccount(ns, 1, "a"))
			e.requireAccountNameIn(ns, 1, "a", "second")
			require.NoError(t, e.sm.RenameAccount(ns, 1, "b"))
			e.requireAccountNameIn(ns, 1, "b", "second", "a")
			return nil
		}))
		e.requireAccountName(1, "b", "second", "a")
		e.rename(1, "b", "c", false)
		e.requireAccountName(1, "b", "second", "a", "c")
		e.requireAccountName(DefaultAccountNum, defaultAccountName)
		e.reopen()
		e.requireAccountName(1, "b", "second", "a", "c")
	})

	t.Run("never loaded", func(t *testing.T) {
		t.Parallel()

		e := newRenameTestEnv(t)
		for _, commit := range []bool{false, true} {
			e.reopen()
			e.sm.mtx.RLock()
			require.Empty(t, e.sm.acctInfo)
			e.sm.mtx.RUnlock()

			e.rename(1, "second", "renamed", commit)
			if commit {
				e.requireAccountName(1, "renamed", "second")
			} else {
				e.requireAccountName(1, "second", "renamed")
			}
		}
		e.reopen()
		e.requireAccountName(1, "renamed", "second")
	})

	t.Run("duplicate and invalid names", func(t *testing.T) {
		t.Parallel()

		e := newRenameTestEnv(t)
		require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
			err := e.sm.RenameAccount(ns, DefaultAccountNum, "second")
			require.True(t, IsError(err, ErrDuplicateAccount), "duplicate: %v", err)
			err = e.sm.RenameAccount(ns, DefaultAccountNum, "")
			require.True(t, IsError(err, ErrInvalidAccount), "empty: %v", err)
			// The reserved imported account has a row, so its name is taken.
			err = e.sm.RenameAccount(ns, DefaultAccountNum, ImportedAddrAccountName)
			require.True(t, IsError(err, ErrDuplicateAccount), "reserved name: %v", err)
			err = e.sm.RenameAccount(ns, ImportedAddrAccount, "renamed")
			require.True(t, IsError(err, ErrInvalidAccount), "reserved account: %v", err)
			e.requireAccountNameIn(ns, DefaultAccountNum, defaultAccountName, "renamed")
			e.requireAccountNameIn(ns, 1, "second")
			return nil
		}))
		e.requireAccountName(DefaultAccountNum, defaultAccountName, "renamed")
		e.requireAccountName(1, "second")
		e.reopen()
		e.requireAccountName(DefaultAccountNum, defaultAccountName, "renamed")
		e.requireAccountName(1, "second")
	})
}
