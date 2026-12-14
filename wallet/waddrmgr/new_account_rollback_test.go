// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"fmt"
	"math/rand"
	"sync"
	"testing"

	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// neverAccount and neverAccountName are an account number and an account name that no test creates.
const (
	neverAccount     = 1000
	neverAccountName = "never created"
)

// errCode returns the error code of err, which must be a ManagerError.
func errCode(t *testing.T, err error) ErrorCode {
	t.Helper()

	var mErr ManagerError
	require.ErrorAs(t, err, &mErr)
	return mErr.ErrorCode
}

// accounts returns the account numbers ForEachAccount visits within the transaction of ns.
func (e *branchTestEnv) accounts(ns walletdb.ReadBucket) []uint32 {
	e.t.Helper()

	var accounts []uint32
	require.NoError(e.t, e.sm.ForEachAccount(ns, func(account uint32) error {
		accounts = append(accounts, account)
		return nil
	}))
	return accounts
}

// requireNoAccountIn checks, within the transaction of ns, that the manager answers every lookup of the account
// number and the name with the error it gives for a number and a name that were never created, that the last account
// is lastAccount, and that ForEachAccount does not visit the account.
func (e *branchTestEnv) requireNoAccountIn(ns walletdb.ReadBucket, account uint32, name string, lastAccount uint32) {
	e.t.Helper()

	_, wantErr := e.sm.AccountProperties(ns, neverAccount)
	_, err := e.sm.AccountProperties(ns, account)
	require.Equal(e.t, errCode(e.t, wantErr), errCode(e.t, err), "AccountProperties(%d): %v", account, err)

	_, wantErr = e.sm.AccountName(ns, neverAccount)
	_, err = e.sm.AccountName(ns, account)
	require.Equal(e.t, errCode(e.t, wantErr), errCode(e.t, err), "AccountName(%d): %v", account, err)

	_, wantErr = e.sm.LookupAccount(ns, neverAccountName)
	_, err = e.sm.LookupAccount(ns, name)
	require.Equal(e.t, errCode(e.t, wantErr), errCode(e.t, err), "LookupAccount(%q): %v", name, err)

	_, wantErr = e.sm.LastExternalAddress(ns, neverAccount)
	_, err = e.sm.LastExternalAddress(ns, account)
	require.Equal(e.t, errCode(e.t, wantErr), errCode(e.t, err), "LastExternalAddress(%d): %v", account, err)

	last, err := e.sm.LastAccount(ns)
	require.NoError(e.t, err)
	require.Equal(e.t, lastAccount, last)
	require.NotContains(e.t, e.accounts(ns), account)
}

// requireNoAccount is requireNoAccountIn in a read transaction of its own, followed by a read-write transaction, rolled
// back, in which NextExternalAddresses and NextInternalAddresses for the account fail as they do for a number that
// was never created.
func (e *branchTestEnv) requireNoAccount(account uint32, name string, lastAccount uint32) {
	e.t.Helper()

	e.view(func(ns walletdb.ReadBucket) {
		e.requireNoAccountIn(ns, account, name, lastAccount)
	})
	err := e.update(func(ns walletdb.ReadWriteBucket) error {
		for _, internal := range []bool{false, true} {
			next := e.sm.NextExternalAddresses
			if internal {
				next = e.sm.NextInternalAddresses
			}
			_, wantErr := next(ns, neverAccount, 1)
			_, err := next(ns, account, 1)
			require.Equal(e.t, errCode(e.t, wantErr), errCode(e.t, err), "%s addresses of account %d: %v",
				branchName(internal), account, err)
		}
		e.requireNoAccountIn(ns, account, name, lastAccount)
		return errTestRollback
	})
	require.ErrorIs(e.t, err, errTestRollback)
}

// requireAccountIn checks, within the transaction of ns, that the account exists under the name with the given next
// indexes, as AccountProperties, AccountName, LookupAccount, LastExternalAddress and ForEachAccount report it.
func (e *branchTestEnv) requireAccountIn(ns walletdb.ReadBucket, account uint32, name string, ext, in uint32) {
	e.t.Helper()

	props, err := e.sm.AccountProperties(ns, account)
	require.NoError(e.t, err)
	require.Equal(e.t, &AccountProperties{
		AccountNumber:    account,
		AccountName:      name,
		ExternalKeyCount: ext,
		InternalKeyCount: in,
		KeyScope:         mainNetScope,
	}, props)
	e.requireAccountNameIn(ns, account, name)
	e.requireLastExternalIn(ns, account, int(ext)-1)
	require.Contains(e.t, e.accounts(ns), account)
}

// requireAccount is requireAccountIn in a read transaction of its own.
func (e *branchTestEnv) requireAccount(account uint32, name string, ext, in uint32) {
	e.t.Helper()

	e.view(func(ns walletdb.ReadBucket) {
		e.requireAccountIn(ns, account, name, ext, in)
	})
}

// isAccountCached returns whether the scoped manager under test holds the account in its account cache.
func (e *branchTestEnv) isAccountCached(account uint32) bool {
	e.sm.mtx.RLock()
	defer e.sm.mtx.RUnlock()
	_, ok := e.sm.acctInfo[account]
	return ok
}

// requireAccountCacheMatchesDB checks that every account in the account cache of the manager under test whose row
// exists matches the row: the same encrypted private key, the same public key and the same next indexes. An entry
// whose account has no row is left by a creation that rolled back; the manager must answer every lookup of such an
// account as it does for an account that was never created, which requireNoAccount checks.
func (e *branchTestEnv) requireAccountCacheMatchesDB() {
	e.t.Helper()

	e.sm.mtx.RLock()
	defer e.sm.mtx.RUnlock()

	e.view(func(ns walletdb.ReadBucket) {
		for account, acctInfo := range e.sm.acctInfo {
			row, err := fetchAccountInfo(ns, &mainNetScope, account)
			if IsError(err, ErrAccountNotFound) {
				continue
			}
			require.NoError(e.t, err)
			require.True(e.t, bytes.Equal(row.privKeyEncrypted, acctInfo.acctKeyEncrypted),
				"account %d: cached encrypted private key differs from the row", account)
			pub, err := e.mgr.CryptoKeyPub().Decrypt(row.pubKeyEncrypted)
			require.NoError(e.t, err)
			require.Equal(e.t, string(pub), acctInfo.acctKeyPub.String(), "account %d", account)
			require.Equal(e.t, [2]uint32{row.nextExternalIndex, row.nextInternalIndex},
				[2]uint32{acctInfo.nextExternalIndex, acctInfo.nextInternalIndex}, "account %d next indexes", account)
		}
	})
}

// createAccount creates an account named name in the transaction of ns, checks that it gets the number want, and
// gives it ext external and in internal addresses, which it looks up. It checks the account within the transaction,
// which loads it into the cache.
func (e *branchTestEnv) createAccount(ns walletdb.ReadWriteBucket, name string, want, ext, in uint32) {
	e.t.Helper()

	account, err := e.sm.NewAccount(ns, name)
	require.NoError(e.t, err)
	require.Equal(e.t, want, account)
	e.requireAccountIn(ns, account, name, 0, 0)

	for branch, n := range map[uint32]uint32{ExternalBranch: ext, InternalBranch: in} {
		if n == 0 {
			continue
		}
		next := e.sm.NextExternalAddresses
		if branch == InternalBranch {
			next = e.sm.NextInternalAddresses
		}
		addrs, err := next(ns, account, n)
		require.NoError(e.t, err)
		for i, ma := range addrs {
			requireSameAddr(e.t, ma, account, branch, uint32(i))
		}
		for i := uint32(0); i < n; i++ {
			e.lookupTimes(ns, account, branch, i)
		}
	}

	// The writer sees its own rows. LastExternalAddress still describes
	// the committed cache until the commit callback runs.
	props, err := e.sm.AccountProperties(ns, account)
	require.NoError(e.t, err)
	require.Equal(e.t, ext, props.ExternalKeyCount)
	require.Equal(e.t, in, props.InternalKeyCount)
	e.requireLastExternalIn(ns, account, -1)
}

// requireAccountAddrs checks that the manager under test finds the first ext external and in internal addresses of
// the account, and none of the next few.
func (e *branchTestEnv) requireAccountAddrs(account, ext, in uint32) {
	e.t.Helper()

	for branch, n := range map[uint32]uint32{ExternalBranch: ext, InternalBranch: in} {
		for i := uint32(0); i < n; i++ {
			e.requireKnown(account, branch, i)
		}
		for i := n; i < n+3; i++ {
			e.requireUnknown(wantAcctAddr(e.t, account, branch, i))
		}
	}
}

// TestNewAccountRolledBack tests that an account whose creation rolls back is unknown afterwards, however much of it
// the transaction used, and that the number is then created again under another name with the right keys,
// addresses and next indexes.
func TestNewAccountRolledBack(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string

		// load is whether the transaction loads the account, and ext and in are the numbers of external and
		// internal addresses it gives the account.
		load    bool
		ext, in uint32
	}{
		{name: "alone"},
		{name: "loaded", load: true},
		{name: "with addresses", load: true, ext: 2, in: 1},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			e := newBranchTestEnv(t, true)
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				if test.load {
					e.createAccount(ns, "second", 1, test.ext, test.in)
				} else {
					account, err := e.sm.NewAccount(ns, "second")
					require.NoError(t, err)
					require.Equal(t, uint32(1), account)
				}
				return errTestRollback
			})
			require.ErrorIs(t, err, errTestRollback)

			e.requireNoAccount(1, "second", DefaultAccountNum)
			for branch, n := range map[uint32]uint32{ExternalBranch: test.ext, InternalBranch: test.in} {
				for i := uint32(0); i < n; i++ {
					e.requireUnknown(wantAcctAddr(t, 1, branch, i))
				}
			}
			require.Zero(t, e.cachedAddrs())
			e.requireAccountCacheMatchesDB()
			e.requireAccount(DefaultAccountNum, defaultAccountName, 0, 0)

			// The number is created again, under another name, in a transaction that commits.
			require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
				e.createAccount(ns, "other", 1, 3, 2)
				return nil
			}))
			check := func() {
				t.Helper()
				e.requireAccount(1, "other", 3, 2)
				e.requireNoAccount(2, "second", 1)
				e.requireAccountAddrs(1, 3, 2)
				e.requireAccountCacheMatchesDB()
				e.requireCacheHasRows()
			}
			check()
			require.True(t, e.isAccountCached(1))
			e.reopen()
			check()

			// A wallet that never saw the rolled back creation derives the same addresses for the account.
			fresh := newBranchTestEnv(t, true)
			require.NoError(t, fresh.update(func(ns walletdb.ReadWriteBucket) error {
				fresh.createAccount(ns, "fresh", 1, 3, 2)
				return nil
			}))
			fresh.view(func(freshNS walletdb.ReadBucket) {
				e.view(func(ns walletdb.ReadBucket) {
					for _, branch := range []uint32{ExternalBranch, InternalBranch} {
						for i := uint32(0); i < 3; i++ {
							path := DerivationPath{InternalAccount: 1, Branch: branch, Index: i}
							want, err := fresh.sm.DeriveFromKeyPath(freshNS, path)
							require.NoError(t, err)
							got, err := e.sm.DeriveFromKeyPath(ns, path)
							require.NoError(t, err)
							require.Equal(t, want.Address().String(), got.Address().String())
						}
					}
				})
			})
		})
	}
}

// TestNewAccountCommitted tests that an account created and loaded in a transaction that commits is cached and
// matches its row, and that two accounts created in one transaction are both unknown after a rollback and both
// known once created in a transaction that commits.
func TestNewAccountCommitted(t *testing.T) {
	t.Parallel()

	t.Run("one account", func(t *testing.T) {
		t.Parallel()

		e := newBranchTestEnv(t, true)
		require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
			e.createAccount(ns, "second", 1, 2, 1)
			return nil
		}))
		require.True(t, e.isAccountCached(1))
		e.requireAccount(1, "second", 2, 1)
		e.requireAccountAddrs(1, 2, 1)
		e.requireAccountCacheMatchesDB()
		e.reopen()
		e.requireAccount(1, "second", 2, 1)
		e.requireAccountAddrs(1, 2, 1)
	})

	t.Run("two accounts in one transaction", func(t *testing.T) {
		t.Parallel()

		e := newBranchTestEnv(t, true)
		create := func(ns walletdb.ReadWriteBucket) {
			e.createAccount(ns, "second", 1, 2, 0)
			e.createAccount(ns, "third", 2, 1, 1)
			last, err := e.sm.LastAccount(ns)
			require.NoError(t, err)
			require.Equal(t, uint32(2), last)
		}

		err := e.update(func(ns walletdb.ReadWriteBucket) error {
			create(ns)
			return errTestRollback
		})
		require.ErrorIs(t, err, errTestRollback)
		e.requireNoAccount(1, "second", DefaultAccountNum)
		e.requireNoAccount(2, "third", DefaultAccountNum)
		e.requireAccountCacheMatchesDB()

		require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
			create(ns)
			return nil
		}))
		for _, reopen := range []bool{false, true} {
			if reopen {
				e.reopen()
			}
			e.requireAccount(1, "second", 2, 0)
			e.requireAccount(2, "third", 1, 1)
			e.requireAccountAddrs(1, 2, 0)
			e.requireAccountAddrs(2, 1, 1)
			e.requireAccountCacheMatchesDB()
			e.view(func(ns walletdb.ReadBucket) {
				require.Equal(t, []uint32{DefaultAccountNum, 1, 2}, e.accounts(ns))
			})
		}
	})
}

// growDB writes a large value to the database and deletes it again, so that the database file is large enough for
// the next transactions to commit without remapping it, which would wait for every open read transaction.
func (e *branchTestEnv) growDB() {
	e.t.Helper()

	bucket := []byte("test padding")
	require.NoError(e.t, walletdb.Update(e.db, func(tx walletdb.ReadWriteTx) error {
		b, err := tx.CreateTopLevelBucket(bucket)
		if err != nil {
			return err
		}
		return b.Put([]byte("padding"), make([]byte, 8<<20))
	}))
	require.NoError(e.t, walletdb.Update(e.db, func(tx walletdb.ReadWriteTx) error {
		return tx.DeleteTopLevelBucket(bucket)
	}))
}

// beginRead begins a read transaction that the test closes, and returns its manager namespace.
func (e *branchTestEnv) beginRead() (walletdb.ReadTx, walletdb.ReadBucket) {
	e.t.Helper()

	tx, err := e.db.BeginReadTx()
	require.NoError(e.t, err)
	return tx, tx.ReadBucket(waddrmgrNamespaceKey)
}

// TestNewAccountOlderSnapshot tests a cached account seen by read transactions that began before the account was
// created or before its last addresses were stored. A reader that began before the creation committed must not
// remove the account from the cache: the committed transactions update the cached account once they commit, and an
// account loaded again from an older snapshot would hold lower next indexes than the database.
func TestNewAccountOlderSnapshot(t *testing.T) {
	t.Parallel()

	t.Run("creation still committing", func(t *testing.T) {
		t.Parallel()

		e := newBranchTestEnv(t, true)
		e.growDB()

		// before began before the account was created.
		beforeTx, before := e.beginRead()
		defer func() { _ = beforeTx.Rollback() }()

		// The commit callbacks of the creating transaction are held back until release is closed.
		inCallback, release := make(chan struct{}), make(chan struct{})
		created := make(chan error, 1)
		go func() {
			created <- walletdb.Update(e.db, func(tx walletdb.ReadWriteTx) error {
				tx.OnCommit(func() {
					close(inCallback)
					<-release
				})
				e.createAccount(tx.ReadWriteBucket(waddrmgrNamespaceKey), "second", 1, 2, 0)
				return nil
			})
		}()
		<-inCallback

		// between began after the account was created with two external addresses, and before the next three.
		betweenTx, between := e.beginRead()
		defer func() { _ = betweenTx.Rollback() }()

		require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
			addrs, err := e.sm.NextExternalAddresses(ns, 1, 3)
			require.NoError(t, err)
			for i, ma := range addrs {
				requireSameAddr(t, ma, 1, ExternalBranch, 2+uint32(i))
			}
			return nil
		}))

		// The account does not exist in the snapshot of before.
		e.requireNoAccountIn(before, 1, "second", DefaultAccountNum)

		// The cached account holds the next index of the last transaction that committed.
		e.requireLastExternalIn(between, 1, 4)
		require.NoError(t, beforeTx.Rollback())
		require.NoError(t, betweenTx.Rollback())

		close(release)
		require.NoError(t, <-created)
		e.requireAccount(1, "second", 5, 0)
		e.requireAccountAddrs(1, 5, 0)
		e.requireAccountCacheMatchesDB()
	})

	t.Run("creation committed", func(t *testing.T) {
		t.Parallel()

		e := newBranchTestEnv(t, true)
		e.growDB()

		beforeTx, before := e.beginRead()
		defer func() { _ = beforeTx.Rollback() }()

		require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
			e.createAccount(ns, "second", 1, 2, 0)
			return nil
		}))

		// Once its creation has committed, the account is served from the cache like any committed account,
		// without reading the database: LastExternalAddress answers from the cache even for a reader whose snapshot
		// predates the account.
		e.requireLastExternalIn(before, 1, 1)

		// The name is always read from the database, and the snapshot of this reader holds no account 1.
		_, err := e.sm.AccountProperties(before, 1)
		require.True(t, IsError(err, ErrAccountNotFound), "got %v", err)
		require.NoError(t, beforeTx.Rollback())
		e.requireAccount(1, "second", 2, 0)
	})
}

// TestNewAccountConcurrent runs transactions that create accounts, load them and give them addresses, committing or
// rolling back at random and rolling back the last one of each writer, while readers look the accounts up. Afterwards
// the manager must answer for every account number as the database holds it, in memory and after a reopen. Run it
// with -race.
func TestNewAccountConcurrent(t *testing.T) {
	t.Parallel()

	const writers, txsPerWriter, readers = 3, 12, 3
	e := newBranchTestEnv(t, true)

	var wg sync.WaitGroup
	for w := 0; w < writers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(int64(500 + w)))
			for i := 0; i < txsPerWriter; i++ {
				rollback := i == txsPerWriter-1 || rng.Intn(2) == 0
				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					account, err := e.sm.NewAccount(ns, fmt.Sprintf("writer %d account %d", w, i))
					if err != nil {
						return err
					}
					if _, err := e.sm.AccountProperties(ns, account); err != nil {
						return err
					}
					addrs, err := e.sm.NextExternalAddresses(ns, account, uint32(rng.Intn(3)))
					if err != nil {
						return err
					}
					for _, ma := range addrs {
						if _, err := e.sm.Address(ns, ma.Address()); err != nil {
							return err
						}
					}
					if _, err := e.sm.LastExternalAddress(ns, account); !IsError(err, ErrAddressNotFound) {
						return fmt.Errorf("LastExternalAddress of uncommitted account %d: %v", account, err)
					}
					if rollback {
						return errTestRollback
					}
					return nil
				})
				if rollback {
					assert.ErrorIs(t, err, errTestRollback)
				} else {
					assert.NoError(t, err)
				}
			}
		}(w)
	}

	const span = writers*txsPerWriter + 2
	done := make(chan struct{})
	var readerWG sync.WaitGroup
	for r := 0; r < readers; r++ {
		readerWG.Add(1)
		go func(r uint32) {
			defer readerWG.Done()
			for i := r; ; i++ {
				select {
				case <-done:
					return
				default:
				}
				err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
					ns := tx.ReadBucket(waddrmgrNamespaceKey)
					account := i % span
					props, err := e.sm.AccountProperties(ns, account)
					switch {
					case IsError(err, ErrAccountNotFound):
					case err != nil:
						return err
					default:
						name, err := e.sm.AccountName(ns, account)
						if err != nil {
							return err
						}
						if name != props.AccountName {
							return fmt.Errorf("account %d: AccountName %q, AccountProperties %q", account, name,
								props.AccountName)
						}
					}
					_, err = e.sm.LastExternalAddress(ns, account)
					if err != nil && !IsError(err, ErrAccountNotFound) && !IsError(err, ErrAddressNotFound) {
						return err
					}
					return nil
				})
				assert.NoError(t, err)
			}
		}(uint32(r))
	}

	wg.Wait()
	close(done)
	readerWG.Wait()

	check := func() {
		t.Helper()
		var last uint32
		e.view(func(ns walletdb.ReadBucket) {
			var err error
			last, err = e.sm.LastAccount(ns)
			require.NoError(t, err)
		})
		for account := uint32(0); account < span; account++ {
			var row *dbDefaultAccountRow
			e.view(func(ns walletdb.ReadBucket) {
				var err error
				row, err = fetchAccountInfo(ns, &mainNetScope, account)
				if IsError(err, ErrAccountNotFound) {
					row = nil
					return
				}
				require.NoError(t, err)
			})
			if row == nil {
				require.Greater(t, account, last)
				e.requireNoAccount(account, fmt.Sprintf("account %d", account), last)
				continue
			}
			e.requireAccount(account, row.name, row.nextExternalIndex, row.nextInternalIndex)
			e.requireAccountAddrs(account, row.nextExternalIndex, row.nextInternalIndex)
		}
		e.requireAccountCacheMatchesDB()
		e.requireCacheHasRows()
	}
	check()
	e.reopen()
	check()
}
