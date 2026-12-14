// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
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

// view runs fn in a read transaction of its own on the manager's namespace.
func (e *branchTestEnv) view(fn func(ns walletdb.ReadBucket)) {
	e.t.Helper()

	require.NoError(e.t, walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		fn(tx.ReadBucket(waddrmgrNamespaceKey))
		return nil
	}))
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
func (e *branchTestEnv) dbNextIndexes() (ext, in uint32) {
	e.t.Helper()
	e.view(func(ns walletdb.ReadBucket) {
		row, err := fetchAccountInfo(ns, &mainNetScope, DefaultAccountNum)
		require.NoError(e.t, err)
		ext, in = row.nextExternalIndex, row.nextInternalIndex
	})
	return ext, in
}

// Check both counters after commit callbacks have finished, including when
// callbacks completed out of order. AccountProperties alone reads the DB.
func (e *branchTestEnv) requireConsistent(external, internal uint32) {
	e.t.Helper()
	want := [2]uint32{external, internal}
	ext, in := e.dbNextIndexes()
	require.Equal(e.t, want, [2]uint32{ext, in}, "stored counters")
	e.view(func(ns walletdb.ReadBucket) {
		e.sm.mtx.Lock()
		defer e.sm.mtx.Unlock()
		account, err := e.sm.loadAccountInfo(ns, DefaultAccountNum)
		require.NoError(e.t, err)
		require.Equal(e.t, want, [2]uint32{account.nextExternalIndex, account.nextInternalIndex}, "cached counters")
	})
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

// Recovery can extend a branch several times in a batch. If it rolls
// back, retrying must recreate every address without advancing twice.
func TestRetryAddressBatch(t *testing.T) {
	t.Parallel()
	e := newBranchTestEnv(t, false)
	batch := func(ns walletdb.ReadWriteBucket) error {
		for _, internal := range []bool{false, true} {
			empty, err := e.next(ns, internal, 0)
			require.NoError(t, err)
			require.Empty(t, empty)

			require.NoError(t, e.extend(ns, internal, 1))
			require.NoError(t, e.extend(ns, internal, 4))
			require.NoError(t, e.extend(ns, internal, 2)) // already covered
			addrs, err := e.next(ns, internal, 2)
			require.NoError(t, err)
			require.Len(t, addrs, 2)
			e.requireNextAddrs(addrs, internal, 5)
			require.NoError(t, e.sm.MarkUsed(ns, e.wantAddr(branchOf(internal), 4)))
		}
		return nil
	}
	err := e.update(func(ns walletdb.ReadWriteBucket) error {
		require.NoError(t, batch(ns))
		return errTestRollback
	})
	require.ErrorIs(t, err, errTestRollback)
	e.requireConsistent(0, 0)
	for _, branch := range []uint32{ExternalBranch, InternalBranch} {
		e.requireUnknown(e.wantAddr(branch, 4))
	}
	require.NoError(t, e.update(batch))
	e.requireConsistent(7, 7)
	e.reopen()
	e.view(func(ns walletdb.ReadBucket) {
		var got, want []string
		require.NoError(t, e.sm.ForEachActiveAddress(ns, func(addr btcutil.Address) error {
			got = append(got, addr.String())
			return nil
		}))
		for _, branch := range []uint32{ExternalBranch, InternalBranch} {
			for i := uint32(0); i < 7; i++ {
				want = append(want, e.wantAddr(branch, i).String())
			}
			addr, err := e.sm.Address(ns, e.wantAddr(branch, 4))
			require.NoError(t, err)
			require.True(t, addr.Used(ns))
		}
		require.ElementsMatch(t, want, got)
	})
}

// Compare the committed counters and address lookups with a running count
// across mixed batches, rollbacks and occasional restarts.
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

func TestBranchAddressLimit(t *testing.T) {
	t.Parallel()
	const limit = MaxAddressesPerAccount
	e := newBranchTestEnv(t, false)
	e.setBranchNextIndexes(limit-2, limit-2)
	for _, internal := range []bool{false, true} {
		next := func(n uint32) error {
			return e.update(func(ns walletdb.ReadWriteBucket) error {
				addrs, err := e.next(ns, internal, n)
				if err == nil {
					require.Len(t, addrs, int(n))
					e.requireNextAddrs(addrs, internal, limit-2)
				}
				return err
			})
		}
		require.Equal(t, ErrTooManyAddresses, errCode(t, next(3)))
		require.NoError(t, next(2))
		require.Equal(t, ErrTooManyAddresses, errCode(t, next(1)))
		err := e.update(func(ns walletdb.ReadWriteBucket) error {
			return e.extend(ns, internal, limit+1)
		})
		require.Equal(t, ErrTooManyAddresses, errCode(t, err))
	}
	e.requireConsistent(limit, limit)
}

func TestBranchAddressesAccountErrors(t *testing.T) {
	t.Parallel()
	e := newBranchTestEnv(t, false)
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		for account, code := range map[uint32]ErrorCode{
			1:                   ErrAccountNotFound,
			MaxAccountNum:       ErrAccountNotFound,
			ImportedAddrAccount: ErrAccountNumTooHigh,
		} {
			_, err := e.sm.NextExternalAddresses(ns, account, 1)
			require.Equal(t, code, errCode(t, err))
			_, err = e.sm.NextInternalAddresses(ns, account, 1)
			require.Equal(t, code, errCode(t, err))
			require.Equal(t, code, errCode(t, e.sm.ExtendInternalAddresses(ns, account, 1)))
			require.Equal(t, code, errCode(t, e.sm.ExtendExternalAddresses(ns, account, 1)))
			_, err = e.sm.LastExternalAddress(ns, account)
			require.Equal(t, code, errCode(t, err))
		}
		return nil
	}))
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

// A negative index means no external address has been issued yet.
func (e *branchTestEnv) requireLastExternalIn(ns walletdb.ReadBucket, account uint32, wantIndex int) ManagedAddress {
	e.t.Helper()

	ma, err := e.sm.LastExternalAddress(ns, account)
	if wantIndex < 0 {
		require.True(e.t, IsError(err, ErrAddressNotFound), "account %d: %v", account, err)
		require.Nil(e.t, ma)
		return nil
	}
	require.NoError(e.t, err, "account %d", account)
	requireSameAddr(e.t, ma, account, ExternalBranch, uint32(wantIndex))
	require.False(e.t, ma.Used(ns))
	return ma
}

func TestLastExternalAddress(t *testing.T) {
	t.Parallel()
	e := newBranchTestEnv(t, true)
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		_, err := e.sm.NewAccount(ns, "second")
		require.NoError(t, err)
		_, err = e.next(ns, false, 2)
		require.NoError(t, err)
		e.requireLastExternalIn(ns, DefaultAccountNum, -1)
		return nil
	}))
	// Only committed addresses are offered for reuse. A change
	// address or another account's receiving address must not replace it.
	err := e.update(func(ns walletdb.ReadWriteBucket) error {
		require.NoError(t, e.extend(ns, false, 5))
		e.requireLastExternalIn(ns, DefaultAccountNum, 1)
		return errTestRollback
	})
	require.ErrorIs(t, err, errTestRollback)
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		require.NoError(t, e.extend(ns, true, 5))
		_, err := e.sm.NextExternalAddresses(ns, 1, 3)
		return err
	}))
	var last ManagedAddress
	e.view(func(ns walletdb.ReadBucket) {
		e.requireLastExternalIn(ns, 1, 2)
		last = e.requireLastExternalIn(ns, DefaultAccountNum, 1)
	})
	e.markUsed(last.Address())
	e.reopen()
	e.view(func(ns walletdb.ReadBucket) {
		e.requireLastExternalIn(ns, 1, 2)
		addr, err := e.sm.LastExternalAddress(ns, DefaultAccountNum)
		require.NoError(t, err)
		require.Equal(t, last.Address().String(), addr.Address().String())
		require.True(t, addr.Used(ns))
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
