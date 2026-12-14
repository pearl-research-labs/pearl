// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math/rand"
	"sync"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// errTestRollback is returned from a walletdb.Update closure to roll its transaction back.
var errTestRollback = errors.New("test rollback")

// branchTestEnv is an address manager on a database of its own, together with the account public key of its default
// account derived independently of the manager, to check the addresses it creates.
type branchTestEnv struct {
	t        *testing.T
	db       walletdb.DB
	mgr      *Manager
	sm       *ScopedKeyManager
	unlocked bool

	// acctKeyPub is the public key of account 0 of the BIP0086 scope, derived from the root key with hdkeychain.
	acctKeyPub *hdkeychain.ExtendedKey

	// wantAddrs memoizes wantAddr.
	wantAddrsMu sync.Mutex
	wantAddrs   map[[2]uint32]btcutil.Address
}

// newBranchTestEnv creates an address manager from the test seed, unlocked if unlocked is set.
func newBranchTestEnv(t *testing.T, unlocked bool) *branchTestEnv {
	t.Helper()

	db := createManagerDB(t)

	key := rootKey
	var err error
	for _, child := range []uint32{mainNetScope.Purpose, mainNetScope.Coin, DefaultAccountNum} {
		key, err = key.Derive(child + hdkeychain.HardenedKeyStart)
		require.NoError(t, err)
	}
	acctKeyPub, err := key.Neuter()
	require.NoError(t, err)

	e := &branchTestEnv{
		t: t, db: db, unlocked: unlocked, acctKeyPub: acctKeyPub, wantAddrs: make(map[[2]uint32]btcutil.Address),
	}
	e.open()
	t.Cleanup(func() { e.mgr.Close() })

	return e
}

// open opens the manager from the database, with empty caches, and unlocks it if the environment is unlocked.
func (e *branchTestEnv) open() {
	e.t.Helper()

	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		mgr, err := Open(ns, pubPassphrase, &chaincfg.MainNetParams)
		if err != nil {
			return err
		}
		e.mgr = mgr
		if e.unlocked {
			return mgr.Unlock(ns, privPassphrase)
		}
		return nil
	})
	require.NoError(e.t, err)

	e.sm = e.mgr.ScopedKeyManager()
}

// reopen closes the manager and opens it again from the database.
func (e *branchTestEnv) reopen() {
	e.t.Helper()
	e.mgr.Close()
	e.open()
}

// update runs fn in a read-write transaction on the manager's namespace.
func (e *branchTestEnv) update(fn func(ns walletdb.ReadWriteBucket) error) error {
	return walletdb.Update(e.db, func(tx walletdb.ReadWriteTx) error {
		return fn(tx.ReadWriteBucket(waddrmgrNamespaceKey))
	})
}

// wantAddr returns the address at the given branch and index of the default account, derived from the account
// public key without the manager.
func (e *branchTestEnv) wantAddr(branch, index uint32) btcutil.Address {
	e.t.Helper()

	e.wantAddrsMu.Lock()
	defer e.wantAddrsMu.Unlock()
	if addr, ok := e.wantAddrs[[2]uint32{branch, index}]; ok {
		return addr
	}

	branchKey, err := e.acctKeyPub.Derive(branch)
	require.NoError(e.t, err)
	key, err := branchKey.Derive(index)
	require.NoError(e.t, err)
	pubKey, err := key.ECPubKey()
	require.NoError(e.t, err)

	tapKey := txscript.ComputeTaprootKeyNoScript(pubKey)
	addr, err := btcutil.NewAddressTaproot(schnorr.SerializePubKey(tapKey), &chaincfg.MainNetParams)
	require.NoError(e.t, err)
	e.wantAddrs[[2]uint32{branch, index}] = addr

	return addr
}

// branchState is what a scoped manager holds in memory about the branches of the default account, with the last
// external address as LastExternalAddress returns it.
type branchState struct {
	nextExternal, nextInternal uint32
	lastExternal               string
}

// state returns the branch state of the given scoped manager, loading the account if it is not cached.
func (e *branchTestEnv) state(sm *ScopedKeyManager) branchState {
	e.t.Helper()

	var st branchState
	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		err := func() error {
			sm.mtx.Lock()
			defer sm.mtx.Unlock()

			acctInfo, err := sm.loadAccountInfo(ns, DefaultAccountNum)
			if err != nil {
				return err
			}
			st.nextExternal = acctInfo.nextExternalIndex
			st.nextInternal = acctInfo.nextInternalIndex
			return nil
		}()
		if err != nil {
			return err
		}

		last, err := sm.LastExternalAddress(ns, DefaultAccountNum)
		switch {
		case IsError(err, ErrAddressNotFound):
			return nil
		case err != nil:
			return err
		}
		st.lastExternal = last.Address().String()
		return nil
	})
	require.NoError(e.t, err)

	return st
}

// wantState returns the branch state the manager must hold when the branches have the given next indexes.
func (e *branchTestEnv) wantState(nextExternal, nextInternal uint32) branchState {
	st := branchState{nextExternal: nextExternal, nextInternal: nextInternal}
	if nextExternal > 0 {
		st.lastExternal = e.wantAddr(ExternalBranch, nextExternal-1).String()
	}
	return st
}

// freshState returns the branch state of a manager opened from the database alongside the one under test.
func (e *branchTestEnv) freshState() branchState {
	e.t.Helper()

	var mgr *Manager
	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		var err error
		mgr, err = Open(tx.ReadBucket(waddrmgrNamespaceKey), pubPassphrase, &chaincfg.MainNetParams)
		return err
	})
	require.NoError(e.t, err)
	defer mgr.Close()

	return e.state(mgr.ScopedKeyManager())
}

// storedNextIndex returns the next index of a branch of the default account as stored in its account row.
func storedNextIndex(ns walletdb.ReadBucket, internal bool) (uint32, error) {
	row, err := fetchAccountInfo(ns, &mainNetScope, DefaultAccountNum)
	if err != nil {
		return 0, err
	}
	if internal {
		return row.nextInternalIndex, nil
	}
	return row.nextExternalIndex, nil
}

// dbNextIndexes returns the next indexes of the default account's branches as stored in its account row.
func (e *branchTestEnv) dbNextIndexes() (uint32, uint32) {
	e.t.Helper()

	var ext, in uint32
	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		row, err := fetchAccountInfo(tx.ReadBucket(waddrmgrNamespaceKey), &mainNetScope, DefaultAccountNum)
		if err != nil {
			return err
		}
		ext, in = row.nextExternalIndex, row.nextInternalIndex
		return nil
	})
	require.NoError(e.t, err)

	return ext, in
}

// requireRows checks that the stored chained addresses of the default account are exactly the addresses at indexes
// 0 through next-1 of each branch, as derived independently, and that the account row holds the same next indexes.
func (e *branchTestEnv) requireRows(nextExternal, nextInternal uint32) {
	e.t.Helper()

	want := make(map[[32]byte][2]uint32)
	for branch, next := range map[uint32]uint32{ExternalBranch: nextExternal, InternalBranch: nextInternal} {
		for i := uint32(0); i < next; i++ {
			want[sha256.Sum256(e.wantAddr(branch, i).ScriptAddress())] = [2]uint32{branch, i}
		}
	}

	got := make(map[[32]byte][2]uint32)
	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		scoped, err := fetchReadScopeBucket(tx.ReadBucket(waddrmgrNamespaceKey), &mainNetScope)
		if err != nil {
			return err
		}
		return scoped.NestedReadBucket(addrBucketName).ForEach(func(k, v []byte) error {
			row, err := deserializeAddressRow(v)
			if err != nil {
				return err
			}
			if row.account != DefaultAccountNum || row.addrType != adtChain {
				return nil
			}
			chained, err := deserializeChainedAddress(row)
			if err != nil {
				return err
			}
			var hash [32]byte
			copy(hash[:], k)
			got[hash] = [2]uint32{chained.branch, chained.index}
			return nil
		})
	})
	require.NoError(e.t, err)
	require.Equal(e.t, want, got, "stored address rows")

	ext, in := e.dbNextIndexes()
	require.Equal(e.t, nextExternal, ext, "next external index in the account row")
	require.Equal(e.t, nextInternal, in, "next internal index in the account row")
}

// requireConsistent checks that the manager under test, a manager opened fresh from the database and the database
// itself all agree that the branches have the given next indexes, and that the stored rows are the expected ones.
func (e *branchTestEnv) requireConsistent(nextExternal, nextInternal uint32) {
	e.t.Helper()

	want := e.wantState(nextExternal, nextInternal)
	require.Equal(e.t, want, e.state(e.sm), "state of the manager under test")
	require.Equal(e.t, want, e.freshState(), "state of a freshly opened manager")
	e.requireRows(nextExternal, nextInternal)
}

// TestExtendAfterRolledBackExtend extends a branch in a transaction that rolls back, then extends it to the same
// index again in one that commits, as a recovery batch retried after a failure does. The second extend must write
// the addresses the first one lost.
func TestExtendAfterRolledBackExtend(t *testing.T) {
	t.Parallel()

	for _, internal := range []bool{false, true} {
		t.Run(map[bool]string{false: "external", true: "internal"}[internal], func(t *testing.T) {
			t.Parallel()

			e := newBranchTestEnv(t, false)
			extend := func(ns walletdb.ReadWriteBucket, lastIndex uint32) error {
				if internal {
					return e.sm.ExtendInternalAddresses(ns, DefaultAccountNum, lastIndex)
				}
				return e.sm.ExtendExternalAddresses(ns, DefaultAccountNum, lastIndex)
			}
			branch, wantNext := ExternalBranch, func(n uint32) [2]uint32 { return [2]uint32{n, 0} }
			if internal {
				branch, wantNext = InternalBranch, func(n uint32) [2]uint32 { return [2]uint32{0, n} }
			}

			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				require.NoError(t, extend(ns, 4))
				return errTestRollback
			})
			require.ErrorIs(t, err, errTestRollback)

			// Nothing of the rolled back extend may remain, in memory or on disk. The in-memory check does not stop
			// the test, so that a failure also shows what the retry below does.
			assert.Equal(t, e.wantState(0, 0), e.state(e.sm), "state of the manager under test after the rollback")
			e.requireRows(0, 0)

			err = e.update(func(ns walletdb.ReadWriteBucket) error {
				return extend(ns, 4)
			})
			require.NoError(t, err)
			e.requireConsistent(wantNext(5)[0], wantNext(5)[1])

			// Every address is known to the manager under test, its account is found from the database, and it can
			// be marked used.
			err = e.update(func(ns walletdb.ReadWriteBucket) error {
				for i := uint32(0); i < 5; i++ {
					addr := e.wantAddr(branch, i)
					if err := e.sm.MarkUsed(ns, addr); err != nil {
						return err
					}
					ma, err := e.sm.Address(ns, addr)
					if err != nil {
						return err
					}
					require.True(t, ma.Used(ns))
					acct, err := e.sm.AddrAccount(ns, addr)
					if err != nil {
						return err
					}
					require.Equal(t, uint32(DefaultAccountNum), acct)
				}
				return nil
			})
			require.NoError(t, err)

			e.reopen()
			e.requireConsistent(wantNext(5)[0], wantNext(5)[1])
			err = e.update(func(ns walletdb.ReadWriteBucket) error {
				for i := uint32(0); i < 5; i++ {
					ma, err := e.sm.Address(ns, e.wantAddr(branch, i))
					if err != nil {
						return err
					}
					require.True(t, ma.Used(ns))
				}
				return nil
			})
			require.NoError(t, err)
		})
	}
}

// branchName names a branch in subtest names.
func branchName(internal bool) string {
	if internal {
		return "internal"
	}
	return "external"
}

// branchOf returns the branch number of the internal or external branch.
func branchOf(internal bool) uint32 {
	if internal {
		return InternalBranch
	}
	return ExternalBranch
}

// next calls NextInternalAddresses or NextExternalAddresses for the default account.
func (e *branchTestEnv) next(ns walletdb.ReadWriteBucket, internal bool, n uint32) ([]ManagedAddress, error) {
	if internal {
		return e.sm.NextInternalAddresses(ns, DefaultAccountNum, n)
	}
	return e.sm.NextExternalAddresses(ns, DefaultAccountNum, n)
}

// extend calls ExtendInternalAddresses or ExtendExternalAddresses for the default account.
func (e *branchTestEnv) extend(ns walletdb.ReadWriteBucket, internal bool, lastIndex uint32) error {
	if internal {
		return e.sm.ExtendInternalAddresses(ns, DefaultAccountNum, lastIndex)
	}
	return e.sm.ExtendExternalAddresses(ns, DefaultAccountNum, lastIndex)
}

// requireNextAddrs checks that addrs are the addresses of the branch at indexes first, first+1, and so on.
func (e *branchTestEnv) requireNextAddrs(addrs []ManagedAddress, internal bool, first uint32) {
	e.t.Helper()

	for i, ma := range addrs {
		index := first + uint32(i)
		require.Equal(e.t, e.wantAddr(branchOf(internal), index).String(), ma.Address().String(), "index %d", index)
		require.Equal(e.t, internal, ma.Internal())
		_, path := ma.DerivationInfo()
		require.Equal(e.t, DerivationPath{
			InternalAccount: DefaultAccountNum,
			Account:         hdkeychain.HardenedKeyStart + DefaultAccountNum,
			Branch:          branchOf(internal),
			Index:           index,
		}, path)
	}
}

// cachedAddrs returns how many addresses the scoped manager under test holds in its address cache.
func (e *branchTestEnv) cachedAddrs() int {
	e.sm.mtx.RLock()
	defer e.sm.mtx.RUnlock()
	return len(e.sm.addrs)
}

// requireLookups checks that the manager under test finds every address of the branches below the given next
// indexes, and none of the few after them.
func (e *branchTestEnv) requireLookups(nextExternal, nextInternal uint32) {
	e.t.Helper()

	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		for branch, next := range map[uint32]uint32{ExternalBranch: nextExternal, InternalBranch: nextInternal} {
			for i := uint32(0); i < next+3; i++ {
				ma, err := e.sm.Address(ns, e.wantAddr(branch, i))
				if i >= next {
					require.True(e.t, IsError(err, ErrAddressNotFound), "branch %d index %d: %v", branch, i, err)
					continue
				}
				require.NoError(e.t, err, "branch %d index %d", branch, i)
				_, path := ma.DerivationInfo()
				require.Equal(e.t, [2]uint32{branch, i}, [2]uint32{path.Branch, path.Index})
			}
		}
		return nil
	})
	require.NoError(e.t, err)
}

// TestNextAddressesZero tests that asking for no addresses returns none and changes nothing.
func TestNextAddressesZero(t *testing.T) {
	t.Parallel()

	for _, internal := range []bool{false, true} {
		t.Run(branchName(internal), func(t *testing.T) {
			t.Parallel()

			e := newBranchTestEnv(t, false)
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				addrs, err := e.next(ns, internal, 0)
				require.NoError(t, err)
				require.NotNil(t, addrs)
				require.Empty(t, addrs)
				return nil
			})
			require.NoError(t, err)
			e.requireConsistent(0, 0)

			// The same once the branch has addresses.
			err = e.update(func(ns walletdb.ReadWriteBucket) error {
				if _, err := e.next(ns, internal, 2); err != nil {
					return err
				}
				addrs, err := e.next(ns, internal, 0)
				require.NoError(t, err)
				require.Empty(t, addrs)
				return nil
			})
			require.NoError(t, err)
			if internal {
				e.requireConsistent(0, 2)
			} else {
				e.requireConsistent(2, 0)
			}
		})
	}
}

// TestSeveralExtendsInOneTransaction extends both branches several times in one transaction, as a recovery batch
// does, and checks that each call continues where the one before stopped.
func TestSeveralExtendsInOneTransaction(t *testing.T) {
	t.Parallel()

	e := newBranchTestEnv(t, true)
	err := e.update(func(ns walletdb.ReadWriteBucket) error {
		steps := []struct {
			internal     bool
			lastIndex    uint32
			wantExternal uint32
			wantInternal uint32
		}{
			{false, 3, 4, 0},
			{false, 7, 8, 0},
			{true, 2, 8, 3},
			{false, 5, 8, 3},
			{false, 7, 8, 3},
			{true, 0, 8, 3},
			{false, 9, 10, 3},
			{true, 4, 10, 5},
		}
		for _, step := range steps {
			require.NoError(t, e.extend(ns, step.internal, step.lastIndex))
			ext, err := storedNextIndex(ns, false)
			require.NoError(t, err)
			in, err := storedNextIndex(ns, true)
			require.NoError(t, err)
			require.Equal(t, [2]uint32{step.wantExternal, step.wantInternal}, [2]uint32{ext, in})
		}

		// The new addresses are found within the transaction.
		for branch, next := range map[uint32]uint32{ExternalBranch: 10, InternalBranch: 5} {
			for i := uint32(0); i < next; i++ {
				if _, err := e.sm.Address(ns, e.wantAddr(branch, i)); err != nil {
					return err
				}
			}
		}

		// The cache moves when the transaction commits.
		e.sm.mtx.RLock()
		acctInfo := e.sm.acctInfo[DefaultAccountNum]
		cached := [2]uint32{acctInfo.nextExternalIndex, acctInfo.nextInternalIndex}
		e.sm.mtx.RUnlock()
		require.Equal(t, [2]uint32{0, 0}, cached)

		// A Next call after the extends continues after them.
		addrs, err := e.next(ns, false, 2)
		require.NoError(t, err)
		e.requireNextAddrs(addrs, false, 10)
		return nil
	})
	require.NoError(t, err)

	e.requireConsistent(12, 5)
	e.requireLookups(12, 5)
	e.reopen()
	e.requireConsistent(12, 5)
	e.requireLookups(12, 5)
}

// TestRolledBackAddressesAreRecreated rolls back transactions that create addresses, and checks that the manager
// keeps the state the database has and that the next call creates the discarded addresses again.
func TestRolledBackAddressesAreRecreated(t *testing.T) {
	t.Parallel()

	ops := []struct {
		name string
		do   func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error

		// wantExternal and wantInternal are the next indexes once the operation commits, from 2 and 1.
		wantExternal, wantInternal uint32
	}{
		{"next external", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			addrs, err := e.next(ns, false, 3)
			e.requireNextAddrs(addrs, false, 2)
			return err
		}, 5, 1},
		{"next internal", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			addrs, err := e.next(ns, true, 3)
			e.requireNextAddrs(addrs, true, 1)
			return err
		}, 2, 4},
		{"extend external", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			return e.extend(ns, false, 6)
		}, 7, 1},
		{"extend internal", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			return e.extend(ns, true, 6)
		}, 2, 7},
		{"several", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			if err := e.extend(ns, false, 4); err != nil {
				return err
			}
			addrs, err := e.next(ns, false, 2)
			if err != nil {
				return err
			}
			e.requireNextAddrs(addrs, false, 5)
			if err := e.extend(ns, true, 3); err != nil {
				return err
			}
			addrs, err = e.next(ns, true, 1)
			e.requireNextAddrs(addrs, true, 4)
			return err
		}, 7, 5},
	}

	for _, op := range ops {
		for _, unlocked := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s unlocked=%v", op.name, unlocked), func(t *testing.T) {
				t.Parallel()

				e := newBranchTestEnv(t, unlocked)
				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					if _, err := e.next(ns, false, 2); err != nil {
						return err
					}
					_, err := e.next(ns, true, 1)
					return err
				})
				require.NoError(t, err)
				e.requireConsistent(2, 1)
				cached := e.cachedAddrs()

				for i := 0; i < 2; i++ {
					err = e.update(func(ns walletdb.ReadWriteBucket) error {
						require.NoError(t, op.do(e, ns))
						return errTestRollback
					})
					require.ErrorIs(t, err, errTestRollback)
					e.requireConsistent(2, 1)
					e.requireLookups(2, 1)
					require.Equal(t, cached, e.cachedAddrs(), "addresses cached by the rolled back transaction")
				}

				err = e.update(func(ns walletdb.ReadWriteBucket) error {
					return op.do(e, ns)
				})
				require.NoError(t, err)
				e.requireConsistent(op.wantExternal, op.wantInternal)
				e.requireLookups(op.wantExternal, op.wantInternal)
				e.reopen()
				e.requireConsistent(op.wantExternal, op.wantInternal)
			})
		}
	}
}

// TestExtendToCoveredIndex tests that extending a branch to an index it already has writes nothing, and that Next and
// Extend calls continue from each other, in one transaction and in separate ones.
func TestExtendToCoveredIndex(t *testing.T) {
	t.Parallel()

	for _, internal := range []bool{false, true} {
		t.Run(branchName(internal), func(t *testing.T) {
			t.Parallel()

			e := newBranchTestEnv(t, false)
			branchNext := func(n uint32) (uint32, uint32) {
				if internal {
					return 0, n
				}
				return n, 0
			}
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				addrs, err := e.next(ns, internal, 5)
				e.requireNextAddrs(addrs, internal, 0)
				return err
			})
			require.NoError(t, err)

			before := dumpNamespace(t, e.db)
			for _, lastIndex := range []uint32{0, 2, 4} {
				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					return e.extend(ns, internal, lastIndex)
				})
				require.NoError(t, err)
				require.Equal(t, before, dumpNamespace(t, e.db), "extend to %d", lastIndex)
				e.requireConsistent(branchNext(5))
			}

			// In one transaction: Next, Extend through an index the Next created, Extend past it, Next again.
			err = e.update(func(ns walletdb.ReadWriteBucket) error {
				addrs, err := e.next(ns, internal, 2)
				require.NoError(t, err)
				e.requireNextAddrs(addrs, internal, 5)
				require.NoError(t, e.extend(ns, internal, 6))
				require.NoError(t, e.extend(ns, internal, 9))
				addrs, err = e.next(ns, internal, 1)
				require.NoError(t, err)
				e.requireNextAddrs(addrs, internal, 10)
				return nil
			})
			require.NoError(t, err)
			e.requireConsistent(branchNext(11))

			// In separate transactions.
			err = e.update(func(ns walletdb.ReadWriteBucket) error {
				return e.extend(ns, internal, 12)
			})
			require.NoError(t, err)
			err = e.update(func(ns walletdb.ReadWriteBucket) error {
				addrs, err := e.next(ns, internal, 1)
				e.requireNextAddrs(addrs, internal, 13)
				return err
			})
			require.NoError(t, err)
			err = e.update(func(ns walletdb.ReadWriteBucket) error {
				return e.extend(ns, internal, 13)
			})
			require.NoError(t, err)
			e.requireConsistent(branchNext(14))
			e.requireLookups(branchNext(14))
		})
	}
}

// TestBranchAddressesRandom runs random sequences of Next and Extend calls on both branches, one or several per
// transaction, rolling some transactions back and reopening the manager now and then. After every transaction the
// manager under test, a freshly opened manager and the database must agree with a model of the branches.
func TestBranchAddressesRandom(t *testing.T) {
	t.Parallel()

	for _, seed := range []int64{11, 12, 13, 14} {
		t.Run(fmt.Sprintf("seed=%d", seed), func(t *testing.T) {
			t.Parallel()
			t.Logf("seed %d", seed)

			rng := rand.New(rand.NewSource(seed))
			e := newBranchTestEnv(t, seed%2 == 0)

			// next holds the next index of each branch as committed.
			var next [2]uint32
			for txNum := 0; txNum < 40; txNum++ {
				rollback := rng.Intn(4) == 0
				pending := next
				var ops []string
				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					for i := 1 + rng.Intn(4); i > 0; i-- {
						internal := rng.Intn(2) == 0
						branch := branchOf(internal)
						if rng.Intn(2) == 0 {
							n := uint32(rng.Intn(4))
							ops = append(ops, fmt.Sprintf("next(%s, %d)", branchName(internal), n))
							addrs, err := e.next(ns, internal, n)
							require.NoError(t, err)
							require.Len(t, addrs, int(n))
							e.requireNextAddrs(addrs, internal, pending[branch])
							pending[branch] += n
							continue
						}

						lastIndex := uint32(rng.Intn(int(pending[branch]) + 6))
						ops = append(ops, fmt.Sprintf("extend(%s, %d)", branchName(internal), lastIndex))
						require.NoError(t, e.extend(ns, internal, lastIndex))
						pending[branch] = max(pending[branch], lastIndex+1)
					}
					if rollback {
						return errTestRollback
					}
					return nil
				})
				if rollback {
					require.ErrorIs(t, err, errTestRollback)
				} else {
					require.NoError(t, err)
					next = pending
				}
				if rng.Intn(8) == 0 {
					e.reopen()
					ops = append(ops, "reopen")
				}

				t.Logf("tx %d rollback=%v: %v -> next %v", txNum, rollback, ops, next)
				e.requireConsistent(next[ExternalBranch], next[InternalBranch])
				e.requireLookups(next[ExternalBranch], next[InternalBranch])
			}
		})
	}
}

// setBranchNextIndexes overwrites the next indexes in the default account's row, without storing any address.
func (e *branchTestEnv) setBranchNextIndexes(nextExternal, nextInternal uint32) {
	e.t.Helper()

	err := e.update(func(ns walletdb.ReadWriteBucket) error {
		arow, err := fetchAccountInfo(ns, &mainNetScope, DefaultAccountNum)
		if err != nil {
			return err
		}
		arow.rawData = serializeDefaultAccountRow(
			arow.pubKeyEncrypted, arow.privKeyEncrypted, nextExternal, nextInternal, arow.name,
		)
		return putAccountRow(ns, &mainNetScope, DefaultAccountNum, &arow.dbAccountRow)
	})
	require.NoError(e.t, err)
	e.reopen()
}

// TestBranchAddressLimit tests the limit on the number of addresses of a branch, starting the branch close to it.
func TestBranchAddressLimit(t *testing.T) {
	t.Parallel()

	const limit = MaxAddressesPerAccount
	tooManyNext := func(n uint32) string {
		return fmt.Sprintf("%d new addresses would exceed the maximum allowed number of addresses per account of %d",
			n, limit)
	}
	tooManyExtend := func(lastIndex uint32) string {
		return fmt.Sprintf("last index %d would exceed the maximum allowed number of addresses per account of %d",
			lastIndex, limit)
	}
	requireTooMany := func(t *testing.T, err error, desc string) {
		t.Helper()
		var merr ManagerError
		require.ErrorAs(t, err, &merr)
		require.Equal(t, ErrTooManyAddresses, merr.ErrorCode)
		require.Equal(t, desc, merr.Description)
	}

	for _, internal := range []bool{false, true} {
		for _, unlocked := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s unlocked=%v", branchName(internal), unlocked), func(t *testing.T) {
				t.Parallel()

				e := newBranchTestEnv(t, unlocked)
				branchNext := func(n uint32) (uint32, uint32) {
					if internal {
						return 0, n
					}
					return n, 0
				}
				requireNext := func(want uint32) {
					t.Helper()
					ext, in := e.dbNextIndexes()
					wantExt, wantIn := branchNext(want)
					require.Equal(t, [2]uint32{wantExt, wantIn}, [2]uint32{ext, in})
					require.Equal(t, e.wantState(wantExt, wantIn), e.state(e.sm))
					require.Equal(t, e.wantState(wantExt, wantIn), e.freshState())
				}

				e.setBranchNextIndexes(branchNext(limit - 4))
				require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
					_, err := e.next(ns, internal, 1)
					return err
				}))
				requireNext(limit - 3)

				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					_, err := e.next(ns, internal, 4)
					return err
				})
				requireTooMany(t, err, tooManyNext(4))

				err = e.update(func(ns walletdb.ReadWriteBucket) error {
					addrs, err := e.next(ns, internal, 2)
					e.requireNextAddrs(addrs, internal, limit-3)
					return err
				})
				require.NoError(t, err)
				requireNext(limit - 1)
				err = e.update(func(ns walletdb.ReadWriteBucket) error {
					addrs, err := e.next(ns, internal, 1)
					e.requireNextAddrs(addrs, internal, limit-1)
					return err
				})
				require.NoError(t, err)
				requireNext(limit)

				// Next creates addresses up to index limit-1 only. Extend creates the one at index limit.
				err = e.update(func(ns walletdb.ReadWriteBucket) error {
					_, err := e.next(ns, internal, 1)
					return err
				})
				requireTooMany(t, err, tooManyNext(1))
				err = e.update(func(ns walletdb.ReadWriteBucket) error {
					return e.extend(ns, internal, limit)
				})
				require.NoError(t, err)
				requireNext(limit + 1)

				// Index limit is the last one: extending to it again is a no-op, past it is refused.
				err = e.update(func(ns walletdb.ReadWriteBucket) error {
					return e.extend(ns, internal, limit)
				})
				require.NoError(t, err)
				err = e.update(func(ns walletdb.ReadWriteBucket) error {
					return e.extend(ns, internal, limit+1)
				})
				requireTooMany(t, err, tooManyExtend(limit+1))
				err = e.update(func(ns walletdb.ReadWriteBucket) error {
					_, err := e.next(ns, internal, 0)
					return err
				})
				requireTooMany(t, err, tooManyNext(0))
				requireNext(limit + 1)

				// A request for more addresses than any branch may have fails on an empty branch too. This comes last
				// since without the check the calls would try to derive two billion addresses.
				e = newBranchTestEnv(t, unlocked)
				err = e.update(func(ns walletdb.ReadWriteBucket) error {
					_, err := e.next(ns, internal, limit+1)
					return err
				})
				requireTooMany(t, err, tooManyNext(limit+1))
				err = e.update(func(ns walletdb.ReadWriteBucket) error {
					return e.extend(ns, internal, limit+1)
				})
				requireTooMany(t, err, tooManyExtend(limit+1))
				requireNext(0)
			})
		}
	}
}

// TestBranchAddressesAccountErrors tests Next and Extend calls for accounts that do not exist or cannot exist.
func TestBranchAddressesAccountErrors(t *testing.T) {
	t.Parallel()

	e := newBranchTestEnv(t, false)
	calls := map[string]func(ns walletdb.ReadWriteBucket, account uint32) error{
		"NextExternalAddresses": func(ns walletdb.ReadWriteBucket, account uint32) error {
			_, err := e.sm.NextExternalAddresses(ns, account, 1)
			return err
		},
		"NextInternalAddresses": func(ns walletdb.ReadWriteBucket, account uint32) error {
			_, err := e.sm.NextInternalAddresses(ns, account, 1)
			return err
		},
		"ExtendExternalAddresses": func(ns walletdb.ReadWriteBucket, account uint32) error {
			return e.sm.ExtendExternalAddresses(ns, account, 1)
		},
		"ExtendInternalAddresses": func(ns walletdb.ReadWriteBucket, account uint32) error {
			return e.sm.ExtendInternalAddresses(ns, account, 1)
		},
	}
	for name, call := range calls {
		for account, code := range map[uint32]ErrorCode{
			1:                   ErrAccountNotFound,
			MaxAccountNum:       ErrAccountNotFound,
			ImportedAddrAccount: ErrAccountNumTooHigh,
			MaxAccountNum + 2:   ErrAccountNumTooHigh,
		} {
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				return call(ns, account)
			})
			require.True(t, IsError(err, code), "%s account %d: got %v, want %v", name, account, err, code)
		}
	}
	e.requireConsistent(0, 0)
}

// TestBranchAddressesPrivKeys tests that addresses created while the manager is unlocked yield the private keys
// derived from the root key, and that those created while it is locked yield them once it is unlocked.
func TestBranchAddressesPrivKeys(t *testing.T) {
	t.Parallel()

	for _, unlocked := range []bool{false, true} {
		t.Run(fmt.Sprintf("unlocked=%v", unlocked), func(t *testing.T) {
			t.Parallel()

			e := newBranchTestEnv(t, unlocked)
			var addrs []ManagedAddress
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				if err := e.extend(ns, false, 2); err != nil {
					return err
				}
				if err := e.extend(ns, true, 2); err != nil {
					return err
				}
				ext, err := e.next(ns, false, 2)
				if err != nil {
					return err
				}
				in, err := e.next(ns, true, 2)
				if err != nil {
					return err
				}
				addrs = append(ext, in...)
				for _, want := range expectedAddrs {
					ma, err := e.sm.Address(ns, e.wantAddr(want.derivationInfo.Branch, want.derivationInfo.Index))
					if err != nil {
						return err
					}
					addrs = append(addrs, ma)
				}
				return nil
			})
			require.NoError(t, err)

			if !unlocked {
				for _, ma := range addrs {
					_, err := ma.(ManagedTaprootAddress).PrivKey()
					require.True(t, IsError(err, ErrLocked), "%v", err)
				}
				err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
					return e.mgr.Unlock(tx.ReadBucket(waddrmgrNamespaceKey), privPassphrase)
				})
				require.NoError(t, err)
			}

			byAddr := make(map[string]expectedAddr)
			for _, want := range expectedAddrs {
				byAddr[want.address] = want
			}
			require.Len(t, addrs, 14)
			for _, ma := range addrs {
				want, ok := byAddr[ma.Address().String()]
				require.True(t, ok, "unexpected address %v", ma.Address())
				privKey, err := ma.(ManagedTaprootAddress).PrivKey()
				require.NoError(t, err)
				require.Equal(t, want.privKey, privKey.Serialize())
			}
		})
	}
}

// corruptingBucket is a read-write bucket that changes the index stored in every chained address row written
// through it, or through any bucket nested in it, to the next index, as a faulty disk write would.
type corruptingBucket struct {
	walletdb.ReadWriteBucket
}

func (b corruptingBucket) NestedReadWriteBucket(key []byte) walletdb.ReadWriteBucket {
	nested := b.ReadWriteBucket.NestedReadWriteBucket(key)
	if nested == nil {
		return nil
	}
	return corruptingBucket{nested}
}

func (b corruptingBucket) Put(key, value []byte) error {
	// A chained address row is keyed by a 32-byte hash and is 26 bytes long, with the index in its last four.
	if len(key) == 32 && len(value) == 26 && addressType(value[0]) == adtChain {
		value = bytes.Clone(value)
		binary.LittleEndian.PutUint32(value[22:], binary.LittleEndian.Uint32(value[22:])+1)
	}
	return b.ReadWriteBucket.Put(key, value)
}

// TestBranchAddressesReadBack tests that an address whose stored row does not give it back is refused.
func TestBranchAddressesReadBack(t *testing.T) {
	t.Parallel()

	for _, internal := range []bool{false, true} {
		t.Run(branchName(internal), func(t *testing.T) {
			t.Parallel()

			e := newBranchTestEnv(t, false)
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				_, err := e.next(ns, internal, 1)
				return err
			})
			require.NoError(t, err)

			err = e.update(func(ns walletdb.ReadWriteBucket) error {
				_, err := e.next(corruptingBucket{ns}, internal, 1)
				return err
			})
			require.ErrorIs(t, err, ErrAddrMismatch)

			err = e.update(func(ns walletdb.ReadWriteBucket) error {
				return e.extend(corruptingBucket{ns}, internal, 3)
			})
			require.ErrorIs(t, err, ErrAddrMismatch)

			if internal {
				e.requireConsistent(0, 1)
			} else {
				e.requireConsistent(1, 0)
			}
		})
	}
}

// TestBranchAddressesConcurrent runs transactions that create addresses, some rolled back, from several goroutines,
// while others read the manager, then checks that the manager and the database agree. Run it with -race.
func TestBranchAddressesConcurrent(t *testing.T) {
	t.Parallel()

	e := newBranchTestEnv(t, true)

	const writers, readers, txsPerWriter = 4, 2, 15
	var wg sync.WaitGroup
	done := make(chan struct{})
	for w := 0; w < writers; w++ {
		wg.Add(1)
		go func(seed int64) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(seed))
			for i := 0; i < txsPerWriter; i++ {
				rollback := rng.Intn(4) == 0
				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					for j := 1 + rng.Intn(3); j > 0; j-- {
						internal := rng.Intn(2) == 0
						var err error
						if rng.Intn(2) == 0 {
							_, err = e.next(ns, internal, uint32(1+rng.Intn(3)))
						} else {
							var next uint32
							next, err = storedNextIndex(ns, internal)
							if err == nil {
								err = e.extend(ns, internal, next+uint32(rng.Intn(4)))
							}
						}
						if err != nil {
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
		}(int64(100 + w))
	}

	var readerWG sync.WaitGroup
	for r := 0; r < readers; r++ {
		readerWG.Add(1)
		go func() {
			defer readerWG.Done()
			for i := uint32(0); ; i++ {
				select {
				case <-done:
					return
				default:
				}
				err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
					ns := tx.ReadBucket(waddrmgrNamespaceKey)
					last, err := e.sm.LastExternalAddress(ns, DefaultAccountNum)
					switch {
					case IsError(err, ErrAddressNotFound):
					case err != nil:
						return err
					default:
						if _, err := e.sm.Address(ns, last.Address()); err != nil {
							return err
						}
					}
					if _, err := e.sm.AccountProperties(ns, DefaultAccountNum); err != nil {
						return err
					}
					_, err = e.sm.Address(ns, e.wantAddr(InternalBranch, i%8))
					if err != nil && !IsError(err, ErrAddressNotFound) {
						return err
					}
					return nil
				})
				assert.NoError(t, err)
			}
		}()
	}

	wg.Wait()
	close(done)
	readerWG.Wait()

	ext, in := e.dbNextIndexes()
	require.NotZero(t, ext)
	require.NotZero(t, in)
	e.requireConsistent(ext, in)
	e.requireLookups(ext, in)
}

// TestCommitCallbacksOutOfOrder runs the commit callbacks of a transaction that created an address after a later
// transaction has created the next one and run its own, as can happen because the database lets the next
// transaction start before it runs the callbacks of the last one. The manager must keep the later state.
func TestCommitCallbacksOutOfOrder(t *testing.T) {
	t.Parallel()

	for _, internal := range []bool{false, true} {
		t.Run(branchName(internal), func(t *testing.T) {
			t.Parallel()

			e := newBranchTestEnv(t, false)
			inCallback, release := make(chan struct{}), make(chan struct{})
			firstDone := make(chan error, 1)
			go func() {
				firstDone <- walletdb.Update(e.db, func(tx walletdb.ReadWriteTx) error {
					// Callbacks run in the order they are registered, so this one holds back the manager's.
					tx.OnCommit(func() {
						close(inCallback)
						<-release
					})
					_, err := e.next(tx.ReadWriteBucket(waddrmgrNamespaceKey), internal, 1)
					return err
				})
			}()

			<-inCallback
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				addrs, err := e.next(ns, internal, 1)
				e.requireNextAddrs(addrs, internal, 1)
				return err
			})
			require.NoError(t, err)
			close(release)
			require.NoError(t, <-firstDone)

			if internal {
				e.requireConsistent(0, 2)
			} else {
				e.requireConsistent(2, 0)
			}
		})
	}
}

// wantAcctPubKey returns the public key at the given branch and index of an account of the BIP0086 scope, derived
// from the root key with hdkeychain, without the manager.
func wantAcctPubKey(t *testing.T, account, branch, index uint32) *btcec.PublicKey {
	t.Helper()

	key := rootKey
	var err error
	for _, child := range []uint32{mainNetScope.Purpose, mainNetScope.Coin, account} {
		key, err = key.Derive(child + hdkeychain.HardenedKeyStart)
		require.NoError(t, err)
	}
	for _, child := range []uint32{branch, index} {
		key, err = key.Derive(child)
		require.NoError(t, err)
	}
	pubKey, err := key.ECPubKey()
	require.NoError(t, err)

	return pubKey
}

// requireExternalAddr checks every part of ma against the external address at the given index of the account.
func requireExternalAddr(t *testing.T, ma ManagedAddress, account, index uint32) {
	t.Helper()

	pubKey := wantAcctPubKey(t, account, ExternalBranch, index)
	tapKey := txscript.ComputeTaprootKeyNoScript(pubKey)
	addr, err := btcutil.NewAddressTaproot(schnorr.SerializePubKey(tapKey), &chaincfg.MainNetParams)
	require.NoError(t, err)

	require.NotNil(t, ma)
	require.Equal(t, addr.String(), ma.Address().String(), "account %d index %d", account, index)
	require.False(t, ma.Internal())
	require.Equal(t, account, ma.InternalAccount())
	require.True(t, pubKey.IsEqual(ma.(ManagedTaprootAddress).PubKey()), "public key of account %d index %d", account, index)
	scope, path := ma.DerivationInfo()
	require.Equal(t, mainNetScope, scope)
	require.Equal(t, DerivationPath{
		InternalAccount: account,
		Account:         hdkeychain.HardenedKeyStart + account,
		Branch:          ExternalBranch,
		Index:           index,
	}, path)
}

// requireLastExternal calls LastExternalAddress for the account in a read transaction of its own, and checks that the
// address it returns is the unused external address at wantIndex. A negative wantIndex means the account has no
// external address yet, so the call must fail with ErrAddressNotFound.
func (e *branchTestEnv) requireLastExternal(account uint32, wantIndex int) {
	e.t.Helper()

	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		e.requireLastExternalIn(tx.ReadBucket(waddrmgrNamespaceKey), account, wantIndex)
		return nil
	})
	require.NoError(e.t, err)
}

// requireLastExternalIn is requireLastExternal within the transaction of ns, and returns the address.
func (e *branchTestEnv) requireLastExternalIn(ns walletdb.ReadBucket, account uint32, wantIndex int) ManagedAddress {
	e.t.Helper()

	ma, err := e.sm.LastExternalAddress(ns, account)
	if wantIndex < 0 {
		require.True(e.t, IsError(err, ErrAddressNotFound), "account %d: %v", account, err)
		require.Nil(e.t, ma)
		return nil
	}
	require.NoError(e.t, err, "account %d", account)
	requireExternalAddr(e.t, ma, account, uint32(wantIndex))
	require.False(e.t, ma.Used(ns))
	return ma
}

// TestLastExternalAddress tests that LastExternalAddress returns the external address at the cached next index of
// the account's external branch minus one, in every state of the account and the manager.
func TestLastExternalAddress(t *testing.T) {
	t.Parallel()

	t.Run("none yet", func(t *testing.T) {
		t.Parallel()

		e := newBranchTestEnv(t, false)
		e.requireLastExternal(DefaultAccountNum, -1)
		e.reopen()
		e.requireLastExternal(DefaultAccountNum, -1)
	})

	for _, unlocked := range []bool{false, true} {
		for _, n := range []uint32{1, 3} {
			t.Run(fmt.Sprintf("next %d unlocked=%v", n, unlocked), func(t *testing.T) {
				t.Parallel()

				e := newBranchTestEnv(t, unlocked)
				var addrs []ManagedAddress
				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					var err error
					addrs, err = e.next(ns, false, n)
					return err
				})
				require.NoError(t, err)
				require.Len(t, addrs, int(n))
				e.requireNextAddrs(addrs, false, 0)

				// The address is the last one NextExternalAddresses returned, and the one DeriveFromKeyPath and
				// Address return for its index.
				requireSame := func() {
					t.Helper()
					err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
						ns := tx.ReadBucket(waddrmgrNamespaceKey)
						last := e.requireLastExternalIn(ns, DefaultAccountNum, int(n-1))
						derived, err := e.sm.DeriveFromKeyPath(ns, DerivationPath{
							InternalAccount: DefaultAccountNum,
							Account:         hdkeychain.HardenedKeyStart + DefaultAccountNum,
							Branch:          ExternalBranch,
							Index:           n - 1,
						})
						require.NoError(t, err)
						looked, err := e.sm.Address(ns, last.Address())
						require.NoError(t, err)
						for _, ma := range []ManagedAddress{addrs[n-1], derived, looked} {
							requireExternalAddr(t, ma, DefaultAccountNum, n-1)
							require.Equal(t, last.Address().String(), ma.Address().String())
						}
						return nil
					})
					require.NoError(t, err)
				}
				requireSame()

				// The private key of the address is derived on demand, and only while the manager is unlocked.
				requirePrivKey := func(unlocked bool) {
					t.Helper()
					err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
						last, err := e.sm.LastExternalAddress(tx.ReadBucket(waddrmgrNamespaceKey), DefaultAccountNum)
						require.NoError(t, err)
						privKey, err := last.(ManagedTaprootAddress).PrivKey()
						if !unlocked {
							require.True(t, IsError(err, ErrLocked), "%v", err)
							return nil
						}
						require.NoError(t, err)
						require.True(t, privKey.PubKey().IsEqual(last.(ManagedTaprootAddress).PubKey()))
						return nil
					})
					require.NoError(t, err)
				}
				requirePrivKey(unlocked)

				// The same address from a cold cache, and with the manager locked.
				e.reopen()
				requireSame()
				requirePrivKey(unlocked)
				if unlocked {
					require.NoError(t, e.mgr.Lock())
					requireSame()
					requirePrivKey(false)
				}
			})
		}
	}

	// Inside the transaction that creates addresses, the manager still returns the last address committed before it:
	// the cache moves only when the transaction commits, so a rollback leaves it as it was.
	for _, before := range []uint32{0, 2} {
		t.Run(fmt.Sprintf("in transaction after %d", before), func(t *testing.T) {
			t.Parallel()

			e := newBranchTestEnv(t, true)
			if before > 0 {
				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					_, err := e.next(ns, false, before)
					return err
				})
				require.NoError(t, err)
			}
			wantBefore := int(before) - 1

			for _, commit := range []bool{false, true} {
				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					e.requireLastExternalIn(ns, DefaultAccountNum, wantBefore)
					addrs, err := e.next(ns, false, 3)
					require.NoError(t, err)
					e.requireNextAddrs(addrs, false, before)
					e.requireLastExternalIn(ns, DefaultAccountNum, wantBefore)
					if !commit {
						return errTestRollback
					}
					return nil
				})
				if !commit {
					require.ErrorIs(t, err, errTestRollback)
					e.requireLastExternal(DefaultAccountNum, wantBefore)
					continue
				}
				require.NoError(t, err)
				e.requireLastExternal(DefaultAccountNum, int(before)+2)
			}
			e.reopen()
			e.requireLastExternal(DefaultAccountNum, int(before)+2)
		})
	}

	t.Run("extend", func(t *testing.T) {
		t.Parallel()

		e := newBranchTestEnv(t, false)
		for _, step := range []struct {
			lastIndex uint32
			want      int
		}{{6, 6}, {3, 6}, {6, 6}, {9, 9}} {
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				return e.extend(ns, false, step.lastIndex)
			})
			require.NoError(t, err)
			e.requireLastExternal(DefaultAccountNum, step.want)
		}
		err := e.update(func(ns walletdb.ReadWriteBucket) error {
			_, err := e.next(ns, false, 1)
			return err
		})
		require.NoError(t, err)
		e.requireLastExternal(DefaultAccountNum, 10)
		e.reopen()
		e.requireLastExternal(DefaultAccountNum, 10)
	})

	t.Run("internal addresses", func(t *testing.T) {
		t.Parallel()

		e := newBranchTestEnv(t, false)
		createInternal := func() {
			t.Helper()
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				if _, err := e.next(ns, true, 2); err != nil {
					return err
				}
				in, err := storedNextIndex(ns, true)
				if err != nil {
					return err
				}
				return e.extend(ns, true, in+4)
			})
			require.NoError(t, err)
		}

		createInternal()
		e.requireLastExternal(DefaultAccountNum, -1)
		err := e.update(func(ns walletdb.ReadWriteBucket) error {
			_, err := e.next(ns, false, 2)
			return err
		})
		require.NoError(t, err)
		createInternal()
		e.requireLastExternal(DefaultAccountNum, 1)
		e.reopen()
		e.requireLastExternal(DefaultAccountNum, 1)
		e.requireConsistent(2, 14)
	})

	t.Run("second account", func(t *testing.T) {
		t.Parallel()

		e := newBranchTestEnv(t, true)
		var second uint32
		err := e.update(func(ns walletdb.ReadWriteBucket) error {
			var err error
			second, err = e.sm.NewAccount(ns, "second")
			return err
		})
		require.NoError(t, err)
		require.Equal(t, uint32(1), second)

		nextFor := func(account, n uint32) {
			t.Helper()
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				_, err := e.sm.NextExternalAddresses(ns, account, n)
				return err
			})
			require.NoError(t, err)
		}

		nextFor(DefaultAccountNum, 2)
		e.requireLastExternal(DefaultAccountNum, 1)
		e.requireLastExternal(second, -1)
		nextFor(second, 3)
		e.requireLastExternal(DefaultAccountNum, 1)
		e.requireLastExternal(second, 2)
		nextFor(DefaultAccountNum, 4)
		e.requireLastExternal(DefaultAccountNum, 5)
		e.requireLastExternal(second, 2)
		e.reopen()
		e.requireLastExternal(second, 2)
		e.requireLastExternal(DefaultAccountNum, 5)
	})

	t.Run("used", func(t *testing.T) {
		t.Parallel()

		e := newBranchTestEnv(t, false)
		var last ManagedAddress
		err := e.update(func(ns walletdb.ReadWriteBucket) error {
			_, err := e.next(ns, false, 2)
			return err
		})
		require.NoError(t, err)
		err = walletdb.View(e.db, func(tx walletdb.ReadTx) error {
			last = e.requireLastExternalIn(tx.ReadBucket(waddrmgrNamespaceKey), DefaultAccountNum, 1)
			return nil
		})
		require.NoError(t, err)

		err = e.update(func(ns walletdb.ReadWriteBucket) error {
			return e.sm.MarkUsed(ns, last.Address())
		})
		require.NoError(t, err)

		requireUsed := func() {
			t.Helper()
			err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
				ns := tx.ReadBucket(waddrmgrNamespaceKey)
				require.True(t, last.Used(ns))
				again, err := e.sm.LastExternalAddress(ns, DefaultAccountNum)
				require.NoError(t, err)
				requireExternalAddr(t, again, DefaultAccountNum, 1)
				require.True(t, again.Used(ns))
				return nil
			})
			require.NoError(t, err)
		}
		requireUsed()
		e.reopen()
		requireUsed()
	})

	t.Run("errors", func(t *testing.T) {
		t.Parallel()

		e := newBranchTestEnv(t, false)
		err := e.update(func(ns walletdb.ReadWriteBucket) error {
			_, err := e.next(ns, false, 1)
			return err
		})
		require.NoError(t, err)

		for _, tc := range []struct {
			name    string
			account uint32
			code    ErrorCode
		}{
			{"unknown account", 1, ErrAccountNotFound},
			{"highest account number", MaxAccountNum, ErrAccountNotFound},
			{"imported account", ImportedAddrAccount, ErrAccountNumTooHigh},
			{"above the imported account", ImportedAddrAccount + 1, ErrAccountNumTooHigh},
		} {
			t.Run(tc.name, func(t *testing.T) {
				err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
					ma, err := e.sm.LastExternalAddress(tx.ReadBucket(waddrmgrNamespaceKey), tc.account)
					require.Nil(t, ma)
					return err
				})
				require.True(t, IsError(err, tc.code), "account %d: got %v, want %v", tc.account, err, tc.code)
			})
		}
		e.requireLastExternal(DefaultAccountNum, 0)
	})
}

func TestRecoveryBranchCountsUseReaderSnapshot(t *testing.T) {
	e := newBranchTestEnv(t, true)
	e.growDB()
	tx, before := e.beginRead()
	defer tx.Rollback()
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		if _, err := e.next(ns, false, 1); err != nil {
			return err
		}
		_, err := e.next(ns, true, 2)
		return err
	}))
	// Neither branch had stored scripts when this recovery reader opened.
	// Its lookahead must still include index zero on each branch.
	props, err := e.sm.AccountProperties(before, DefaultAccountNum)
	require.NoError(t, err)
	require.Zero(t, props.ExternalKeyCount)
	require.Zero(t, props.InternalKeyCount)
}
