// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"math/rand"
	"sync"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// wantAcctAddr returns the address at the given branch and index of an account of the BIP0086 scope, derived from
// the root key without the manager.
func wantAcctAddr(t *testing.T, account, branch, index uint32) btcutil.Address {
	t.Helper()

	tapKey := txscript.ComputeTaprootKeyNoScript(wantAcctPubKey(t, account, branch, index))
	addr, err := btcutil.NewAddressTaproot(schnorr.SerializePubKey(tapKey), &chaincfg.MainNetParams)
	require.NoError(t, err)
	return addr
}

// requireSameAddr checks that ma is the address of the account at the given branch and index, with its derivation
// path and public key.
func requireSameAddr(t *testing.T, ma ManagedAddress, account, branch, index uint32) {
	t.Helper()

	require.NotNil(t, ma)
	require.Equal(t, wantAcctAddr(t, account, branch, index).String(), ma.Address().String())
	require.Equal(t, branch == InternalBranch, ma.Internal())
	require.Equal(t, account, ma.InternalAccount())
	require.True(t, wantAcctPubKey(t, account, branch, index).IsEqual(ma.(ManagedTaprootAddress).PubKey()))
	scope, path := ma.DerivationInfo()
	require.Equal(t, mainNetScope, scope)
	require.Equal(t, DerivationPath{
		InternalAccount: account, Account: hdkeychain.HardenedKeyStart + account,
		Branch: branch, Index: index,
	}, path)
}

// requireUnknown checks, in a read transaction of its own, that neither Address nor AddrAccount finds addr.
func (e *branchTestEnv) requireUnknown(addr btcutil.Address) {
	e.t.Helper()

	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		_, err := e.sm.Address(ns, addr)
		require.True(e.t, IsError(err, ErrAddressNotFound), "Address(%v): %v", addr, err)
		_, err = e.sm.AddrAccount(ns, addr)
		require.True(e.t, IsError(err, ErrAddressNotFound), "AddrAccount(%v): %v", addr, err)
		return nil
	})
	require.NoError(e.t, err)
}

// requireKnown checks, in a read transaction of its own, that Address and AddrAccount find the address of the account
// at the given branch and index.
func (e *branchTestEnv) requireKnown(account, branch, index uint32) {
	e.t.Helper()

	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		addr := wantAcctAddr(e.t, account, branch, index)
		ma, err := e.sm.Address(ns, addr)
		require.NoError(e.t, err)
		requireSameAddr(e.t, ma, account, branch, index)
		acct, err := e.sm.AddrAccount(ns, addr)
		require.NoError(e.t, err)
		require.Equal(e.t, account, acct)
		return nil
	})
	require.NoError(e.t, err)
}

// requireCacheHasRows checks that every address in the address cache of the manager under test has a row in the
// database.
func (e *branchTestEnv) requireCacheHasRows() {
	e.t.Helper()

	e.sm.mtx.RLock()
	cached := make([]ManagedAddress, 0, len(e.sm.addrs))
	for _, ma := range e.sm.addrs {
		cached = append(cached, ma)
	}
	e.sm.mtx.RUnlock()

	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		for _, ma := range cached {
			_, err := fetchAddress(ns, &mainNetScope, ma.Address().ScriptAddress())
			require.NoError(e.t, err, "cached address %v has no row", ma.Address())
		}
		return nil
	})
	require.NoError(e.t, err)
}

// lookupTimes calls Address for addr several times within the transaction of ns, checks that each call returns the
// address of the account at the given branch and index, and that the address is not cached.
func (e *branchTestEnv) lookupTimes(ns walletdb.ReadBucket, account, branch, index uint32) {
	e.t.Helper()

	addr := wantAcctAddr(e.t, account, branch, index)
	for i := 0; i < 3; i++ {
		ma, err := e.sm.Address(ns, addr)
		require.NoError(e.t, err, "lookup %d of branch %d index %d", i, branch, index)
		requireSameAddr(e.t, ma, account, branch, index)
		require.False(e.t, e.isCached(addr), "uncommitted branch %d index %d cached by lookup %d", branch, index, i)
	}
}

// newCacheTestEnv returns a manager, reopened so that nothing is cached, whose default account has two external
// addresses and one internal one. The branches differ in length so that a check against the wrong one shows.
func newCacheTestEnv(t *testing.T, unlocked bool) *branchTestEnv {
	t.Helper()

	e := newBranchTestEnv(t, unlocked)
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		if _, err := e.next(ns, false, 2); err != nil {
			return err
		}
		_, err := e.next(ns, true, 1)
		return err
	}))
	e.reopen()
	require.Zero(t, e.cachedAddrs())
	return e
}

// TestAddressCacheUncommitted tests that an address created in a read-write transaction and looked up in it is found
// there but is cached only once the transaction commits, so that it is unknown after a rollback.
func TestAddressCacheUncommitted(t *testing.T) {
	t.Parallel()

	ops := []struct {
		name     string
		internal bool
		create   func(e *branchTestEnv, ns walletdb.ReadWriteBucket) []ManagedAddress
	}{
		{"next external", false, func(e *branchTestEnv, ns walletdb.ReadWriteBucket) []ManagedAddress {
			addrs, err := e.next(ns, false, 2)
			require.NoError(e.t, err)
			return addrs
		}},
		{"next internal", true, func(e *branchTestEnv, ns walletdb.ReadWriteBucket) []ManagedAddress {
			addrs, err := e.next(ns, true, 2)
			require.NoError(e.t, err)
			return addrs
		}},
		{"extend external", false, func(e *branchTestEnv, ns walletdb.ReadWriteBucket) []ManagedAddress {
			require.NoError(e.t, e.extend(ns, false, 3))
			return nil
		}},
		{"extend internal", true, func(e *branchTestEnv, ns walletdb.ReadWriteBucket) []ManagedAddress {
			require.NoError(e.t, e.extend(ns, true, 2))
			return nil
		}},
	}

	for _, op := range ops {
		t.Run(op.name, func(t *testing.T) {
			t.Parallel()

			e := newCacheTestEnv(t, false)
			branch := branchOf(op.internal)

			// The first new index of the branch, and the next index once the operation commits.
			first, wantExt, wantIn := uint32(2), uint32(4), uint32(1)
			if op.internal {
				first, wantExt, wantIn = 1, 2, 3
			}

			// One committed address of each branch is cached before the transaction.
			e.requireKnown(DefaultAccountNum, ExternalBranch, 0)
			e.requireKnown(DefaultAccountNum, InternalBranch, 0)
			require.Equal(t, 2, e.cachedAddrs())

			for _, commit := range []bool{false, true} {
				cached := e.cachedAddrs()
				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					addrs := op.create(e, ns)
					for i, ma := range addrs {
						requireSameAddr(t, ma, DefaultAccountNum, branch, first+uint32(i))
					}
					for index := first; index < first+2; index++ {
						e.lookupTimes(ns, DefaultAccountNum, branch, index)
						acct, err := e.sm.AddrAccount(ns, e.wantAddr(branch, index))
						require.NoError(t, err)
						require.Equal(t, uint32(DefaultAccountNum), acct)
					}
					require.Equal(t, cached, e.cachedAddrs())
					if !commit {
						return errTestRollback
					}
					return nil
				})
				if !commit {
					require.ErrorIs(t, err, errTestRollback)
					require.Equal(t, cached, e.cachedAddrs())
					for index := first; index < first+2; index++ {
						require.False(t, e.isCached(e.wantAddr(branch, index)), "index %d", index)
						e.requireUnknown(e.wantAddr(branch, index))
					}
					ext, in := e.dbNextIndexes()
					require.Equal(t, [2]uint32{2, 1}, [2]uint32{ext, in}, "stored next indexes")
					e.requireLookups(2, 1)
					e.requireCacheHasRows()
					continue
				}

				require.NoError(t, err)
				for index := first; index < first+2; index++ {
					require.True(t, e.isCached(e.wantAddr(branch, index)), "index %d after commit", index)
					e.requireKnown(DefaultAccountNum, branch, index)
				}
				e.requireConsistent(wantExt, wantIn)
				e.requireLookups(wantExt, wantIn)
				e.requireCacheHasRows()
			}

			e.reopen()
			e.requireLookups(wantExt, wantIn)
		})
	}
}

// TestAddressCacheCommittedRow tests that the first lookup of a committed address that is not cached caches it, in
// a read transaction and in read-write transactions, including one that creates newer addresses and rolls back.
func TestAddressCacheCommittedRow(t *testing.T) {
	t.Parallel()

	lookups := []struct {
		name   string
		lookup func(e *branchTestEnv, addrs []btcutil.Address)
	}{
		{"read transaction", func(e *branchTestEnv, addrs []btcutil.Address) {
			require.NoError(e.t, walletdb.View(e.db, func(tx walletdb.ReadTx) error {
				for _, addr := range addrs {
					if _, err := e.sm.Address(tx.ReadBucket(waddrmgrNamespaceKey), addr); err != nil {
						return err
					}
				}
				return nil
			}))
		}},
		{"read-write transaction", func(e *branchTestEnv, addrs []btcutil.Address) {
			require.NoError(e.t, e.update(func(ns walletdb.ReadWriteBucket) error {
				for _, addr := range addrs {
					if _, err := e.sm.Address(ns, addr); err != nil {
						return err
					}
				}
				return nil
			}))
		}},
		{"read-write transaction creating addresses", func(e *branchTestEnv, addrs []btcutil.Address) {
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				_, err := e.next(ns, false, 2)
				require.NoError(e.t, err)
				_, err = e.next(ns, true, 2)
				require.NoError(e.t, err)
				for _, addr := range addrs {
					_, err := e.sm.Address(ns, addr)
					require.NoError(e.t, err)
					require.True(e.t, e.isCached(addr), "%v within the transaction", addr)
				}
				return errTestRollback
			})
			require.ErrorIs(e.t, err, errTestRollback)
		}},
	}

	for _, l := range lookups {
		t.Run(l.name, func(t *testing.T) {
			t.Parallel()

			e := newCacheTestEnv(t, false)
			addrs := []btcutil.Address{
				e.wantAddr(ExternalBranch, 0), e.wantAddr(ExternalBranch, 1), e.wantAddr(InternalBranch, 0),
			}
			l.lookup(e, addrs)
			for _, addr := range addrs {
				require.True(t, e.isCached(addr), "%v", addr)
			}
			require.Equal(t, len(addrs), e.cachedAddrs())
			e.requireKnown(DefaultAccountNum, ExternalBranch, 1)
			e.requireKnown(DefaultAccountNum, InternalBranch, 0)
			e.requireLookups(2, 1)
			e.requireCacheHasRows()
		})
	}
}

// TestAddressCacheSecondAccount tests the address cache for an account created by NewAccount in an earlier
// transaction: an uncommitted address is not cached, and a committed one is cached on its first lookup.
func TestAddressCacheSecondAccount(t *testing.T) {
	t.Parallel()

	e := newBranchTestEnv(t, true)
	var second uint32
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		var err error
		second, err = e.sm.NewAccount(ns, "second")
		return err
	}))
	require.Equal(t, uint32(1), second)

	create := func(ns walletdb.ReadWriteBucket, first uint32) {
		t.Helper()
		addrs, err := e.sm.NextExternalAddresses(ns, second, 2)
		require.NoError(t, err)
		for i, ma := range addrs {
			requireSameAddr(t, ma, second, ExternalBranch, first+uint32(i))
		}
		require.NoError(t, e.sm.ExtendInternalAddresses(ns, second, first))
		for i := first; i < first+2; i++ {
			e.lookupTimes(ns, second, ExternalBranch, i)
		}
		e.lookupTimes(ns, second, InternalBranch, first)
	}

	// First with the account cached by the transaction that created it, then from a cold cache.
	for _, cold := range []bool{false, true} {
		if cold {
			e.reopen()
		}
		first := map[bool]uint32{false: 0, true: 2}[cold]

		err := e.update(func(ns walletdb.ReadWriteBucket) error {
			create(ns, first)
			return errTestRollback
		})
		require.ErrorIs(t, err, errTestRollback)
		for i := first; i < first+2; i++ {
			require.False(t, e.isCached(wantAcctAddr(t, second, ExternalBranch, i)))
			e.requireUnknown(wantAcctAddr(t, second, ExternalBranch, i))
		}
		e.requireUnknown(wantAcctAddr(t, second, InternalBranch, first))
		e.requireCacheHasRows()

		require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
			create(ns, first)
			return nil
		}))
		for i := first; i < first+2; i++ {
			require.True(t, e.isCached(wantAcctAddr(t, second, ExternalBranch, i)))
			e.requireKnown(second, ExternalBranch, i)
		}
		require.True(t, e.isCached(wantAcctAddr(t, second, InternalBranch, first)))
		e.requireKnown(second, InternalBranch, first)
		e.requireUnknown(wantAcctAddr(t, second, ExternalBranch, first+2))
		e.requireCacheHasRows()
	}

	// A committed address of the account that is not cached is cached by its first lookup.
	e.reopen()
	for i := uint32(0); i < 4; i++ {
		e.requireKnown(second, ExternalBranch, i)
		require.True(t, e.isCached(wantAcctAddr(t, second, ExternalBranch, i)))
	}
}

// TestAddressCacheNewAccountRolledBack creates an account, gives it addresses and looks them up in one transaction,
// which rolls back. The addresses must not be cached or found; once the account and its addresses are created again
// in a transaction that commits, they are.
func TestAddressCacheNewAccountRolledBack(t *testing.T) {
	t.Parallel()

	e := newBranchTestEnv(t, true)
	create := func(ns walletdb.ReadWriteBucket) {
		t.Helper()
		account, err := e.sm.NewAccount(ns, "second")
		require.NoError(t, err)
		require.Equal(t, uint32(1), account)
		addrs, err := e.sm.NextExternalAddresses(ns, account, 2)
		require.NoError(t, err)
		for i, ma := range addrs {
			requireSameAddr(t, ma, account, ExternalBranch, uint32(i))
		}
		for i := uint32(0); i < 2; i++ {
			e.lookupTimes(ns, account, ExternalBranch, i)
		}
	}

	err := e.update(func(ns walletdb.ReadWriteBucket) error {
		create(ns)
		return errTestRollback
	})
	require.ErrorIs(t, err, errTestRollback)
	require.Zero(t, e.cachedAddrs())
	for i := uint32(0); i < 2; i++ {
		e.requireUnknown(wantAcctAddr(t, 1, ExternalBranch, i))
	}

	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		create(ns)
		return nil
	}))
	for i := uint32(0); i < 2; i++ {
		require.True(t, e.isCached(wantAcctAddr(t, 1, ExternalBranch, i)))
		e.requireKnown(1, ExternalBranch, i)
	}
	e.requireUnknown(wantAcctAddr(t, 1, ExternalBranch, 2))
	e.requireCacheHasRows()
}

// TestAddressCacheConcurrent runs transactions that create addresses and look them up, committing or rolling back
// at random and rolling back the last one of each writer, while readers look the addresses up in read transactions.
// Afterwards every stored address must resolve, and every cached address must have a row. Run it with -race.
func TestAddressCacheConcurrent(t *testing.T) {
	t.Parallel()

	const writers, txsPerWriter, readers, span = 3, 15, 3, 128
	e := newCacheTestEnv(t, true)

	var wg sync.WaitGroup
	for w := 0; w < writers; w++ {
		wg.Add(1)
		go func(seed int64) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(seed))
			for i := 0; i < txsPerWriter; i++ {
				rollback := i == txsPerWriter-1 || rng.Intn(3) == 0
				internal := rng.Intn(2) == 0
				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					addrs, err := e.next(ns, internal, uint32(1+rng.Intn(2)))
					if err != nil {
						return err
					}
					for _, ma := range addrs {
						if _, err := e.sm.Address(ns, ma.Address()); err != nil {
							return err
						}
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
		}(int64(300 + w))
	}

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
					for _, branch := range []uint32{ExternalBranch, InternalBranch} {
						_, err := e.sm.Address(ns, e.wantAddr(branch, i%span))
						if err != nil && !IsError(err, ErrAddressNotFound) {
							return err
						}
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

	ext, in := e.dbNextIndexes()
	require.Less(t, ext, uint32(span))
	require.Less(t, in, uint32(span))
	e.requireCacheHasRows()
	e.requireConsistent(ext, in)
	e.requireLookups(ext, in)
	e.requireCacheHasRows()
}
