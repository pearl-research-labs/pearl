// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"math/rand"
	"sync"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// isCached reports whether the scoped manager under test holds addr in its address cache.
func (e *branchTestEnv) isCached(addr btcutil.Address) bool {
	e.sm.mtx.RLock()
	defer e.sm.mtx.RUnlock()
	_, ok := e.sm.addrs[addrKey(addr.ScriptAddress())]
	return ok
}

// storedUsedFlag returns the value the database holds in the used address bucket for addr, or nil if it holds none.
func (e *branchTestEnv) storedUsedFlag(addr btcutil.Address) []byte {
	e.t.Helper()
	addrHash := sha256.Sum256(addr.ScriptAddress())
	return e.storedValue(usedAddrBucketName, addrHash[:])
}

// requireExternalUsed checks, in a read transaction of its own, that the external address of the default account at
// index resolves to that address with its derivation path and public key, and, when the manager is unlocked, a private
// key that belongs to it. The address must be used exactly when want is set, read through the address fetched now and
// through each of held, fetched before.
func (e *branchTestEnv) requireExternalUsed(index uint32, want bool, held ...ManagedAddress) {
	e.t.Helper()

	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		ma, err := e.sm.Address(ns, e.wantAddr(ExternalBranch, index))
		require.NoError(e.t, err, "index %d", index)
		requireExternalAddr(e.t, ma, DefaultAccountNum, index)
		require.Equal(e.t, want, ma.Used(ns), "used flag of index %d, fetched now", index)
		if e.unlocked {
			privKey, err := ma.(ManagedPubKeyAddress).PrivKey()
			require.NoError(e.t, err, "index %d", index)
			require.True(e.t, privKey.PubKey().IsEqual(ma.(ManagedPubKeyAddress).PubKey()), "index %d", index)
		}
		for _, h := range held {
			requireExternalAddr(e.t, h, DefaultAccountNum, index)
			require.Equal(e.t, want, h.Used(ns), "used flag of index %d, fetched before", index)
		}
		return nil
	})
	require.NoError(e.t, err)
}

// markUsed calls MarkUsed for each of addrs in a transaction of its own, which commits.
func (e *branchTestEnv) markUsed(addrs ...btcutil.Address) {
	e.t.Helper()
	require.NoError(e.t, e.update(func(ns walletdb.ReadWriteBucket) error {
		for _, addr := range addrs {
			if err := e.sm.MarkUsed(ns, addr); err != nil {
				return err
			}
		}
		return nil
	}))
}

// newMarkUsedEnv returns a manager, reopened so that nothing is cached, whose default account has the external
// addresses at indexes 0 to n-1.
func newMarkUsedEnv(t *testing.T, unlocked bool, n uint32) *branchTestEnv {
	t.Helper()

	e := newBranchTestEnv(t, unlocked)
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		_, err := e.next(ns, false, n)
		return err
	}))
	e.reopen()
	require.Zero(t, e.cachedAddrs())
	return e
}

// TestMarkUsed tests that MarkUsed sets the used flag of an address in the database, and that the address resolves to
// the same address, derivation path and keys afterwards, whether or not it was cached.
func TestMarkUsed(t *testing.T) {
	t.Parallel()

	for _, unlocked := range []bool{false, true} {
		t.Run(fmt.Sprintf("cached and not cached unlocked=%v", unlocked), func(t *testing.T) {
			t.Parallel()

			e := newMarkUsedEnv(t, unlocked, 3)

			// Address caches index 0, and ForEachAccountAddress returns index 1 without caching it.
			var held0, held1 ManagedAddress
			err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
				ns := tx.ReadBucket(waddrmgrNamespaceKey)
				var err error
				held0, err = e.sm.Address(ns, e.wantAddr(ExternalBranch, 0))
				require.NoError(t, err)
				return e.sm.ForEachAccountAddress(ns, DefaultAccountNum, func(ma ManagedAddress) error {
					if _, path := ma.(ManagedPubKeyAddress).DerivationInfo(); path.Index == 1 {
						held1 = ma
					}
					require.False(t, ma.Used(ns))
					return nil
				})
			})
			require.NoError(t, err)
			require.NotNil(t, held1)
			require.True(t, e.isCached(e.wantAddr(ExternalBranch, 0)))
			require.False(t, e.isCached(e.wantAddr(ExternalBranch, 1)))

			// MarkUsed changes neither which address is cached nor what it resolves to.
			e.markUsed(e.wantAddr(ExternalBranch, 0), e.wantAddr(ExternalBranch, 1))
			require.True(t, e.isCached(e.wantAddr(ExternalBranch, 0)))
			require.False(t, e.isCached(e.wantAddr(ExternalBranch, 1)))

			e.requireExternalUsed(0, true, held0)
			e.requireExternalUsed(1, true, held1)
			e.requireExternalUsed(2, false)
			for i := uint32(0); i < 3; i++ {
				want := []byte(nil)
				if i < 2 {
					want = []byte{0}
				}
				require.Equal(t, want, e.storedUsedFlag(e.wantAddr(ExternalBranch, i)), "index %d", i)
			}

			e.reopen()
			e.requireExternalUsed(0, true)
			e.requireExternalUsed(1, true)
			e.requireExternalUsed(2, false)
		})
	}

	t.Run("rolled back", func(t *testing.T) {
		t.Parallel()

		e := newMarkUsedEnv(t, true, 2)
		e.requireExternalUsed(0, false)
		require.True(t, e.isCached(e.wantAddr(ExternalBranch, 0)))
		require.False(t, e.isCached(e.wantAddr(ExternalBranch, 1)))

		err := e.update(func(ns walletdb.ReadWriteBucket) error {
			for i := uint32(0); i < 2; i++ {
				addr := e.wantAddr(ExternalBranch, i)
				require.NoError(t, e.sm.MarkUsed(ns, addr))
				ma, err := e.sm.Address(ns, addr)
				require.NoError(t, err)
				require.True(t, ma.Used(ns), "index %d within the transaction", i)
			}
			return errTestRollback
		})
		require.ErrorIs(t, err, errTestRollback)

		e.requireExternalUsed(0, false)
		e.requireExternalUsed(1, false)
		require.Nil(t, e.storedUsedFlag(e.wantAddr(ExternalBranch, 0)))
		e.reopen()
		e.requireExternalUsed(0, false)
		e.requireExternalUsed(1, false)
	})

	// An address created in a transaction that rolls back must not resolve afterwards, also when the transaction
	// looked it up, which loads it from the uncommitted row, and then marked it used.
	t.Run("created, looked up and marked in a rolled back transaction", func(t *testing.T) {
		t.Parallel()

		e := newMarkUsedEnv(t, false, 1)
		cached := e.cachedAddrs()
		addr := e.wantAddr(ExternalBranch, 1)
		err := e.update(func(ns walletdb.ReadWriteBucket) error {
			addrs, err := e.next(ns, false, 1)
			require.NoError(t, err)
			e.requireNextAddrs(addrs, false, 1)
			_, err = e.sm.Address(ns, addr)
			require.NoError(t, err)
			require.NoError(t, e.sm.MarkUsed(ns, addr))
			return errTestRollback
		})
		require.ErrorIs(t, err, errTestRollback)

		require.Equal(t, cached, e.cachedAddrs())
		e.requireLookups(1, 0)
		require.Nil(t, e.storedUsedFlag(addr))
	})

	t.Run("twice", func(t *testing.T) {
		t.Parallel()

		e := newMarkUsedEnv(t, true, 2)
		addr := e.wantAddr(ExternalBranch, 0)
		e.markUsed(addr, addr)
		e.requireExternalUsed(0, true)
		e.markUsed(addr)
		e.requireExternalUsed(0, true)
		e.requireExternalUsed(1, false)
		require.Equal(t, []byte{0}, e.storedUsedFlag(addr))
		e.reopen()
		e.requireExternalUsed(0, true)
		e.requireExternalUsed(1, false)
	})

	// The scoped manager writes the used flag of an address it does not own and returns no error. The manager
	// refuses the address and writes nothing.
	t.Run("not owned", func(t *testing.T) {
		t.Parallel()

		e := newMarkUsedEnv(t, false, 2)
		e.requireExternalUsed(0, false)
		cached := e.cachedAddrs()
		foreign, err := btcutil.NewAddressTaproot(bytes.Repeat([]byte{0x33}, 32), &chaincfg.MainNetParams)
		require.NoError(t, err)

		err = e.update(func(ns walletdb.ReadWriteBucket) error {
			return e.mgr.MarkUsed(ns, foreign)
		})
		requireManagerError(t, &ManagerError{
			ErrorCode: ErrAddressNotFound, Description: fmt.Sprintf("unable to find key for addr %v", foreign),
		}, err)
		require.Nil(t, e.storedUsedFlag(foreign))

		e.markUsed(foreign)
		require.Equal(t, []byte{0}, e.storedUsedFlag(foreign))

		require.Equal(t, cached, e.cachedAddrs())
		require.False(t, e.isCached(foreign))
		err = walletdb.View(e.db, func(tx walletdb.ReadTx) error {
			_, err := e.sm.Address(tx.ReadBucket(waddrmgrNamespaceKey), foreign)
			requireManagerError(t, &ManagerError{ErrorCode: ErrAddressNotFound, Description: "address not found"}, err)
			return nil
		})
		require.NoError(t, err)
		e.requireExternalUsed(0, false)
		e.requireExternalUsed(1, false)
		e.requireLookups(2, 0)
	})

	t.Run("in the transaction that creates the address", func(t *testing.T) {
		t.Parallel()

		e := newBranchTestEnv(t, true)
		var created ManagedAddress
		err := e.update(func(ns walletdb.ReadWriteBucket) error {
			addrs, err := e.next(ns, false, 2)
			require.NoError(t, err)
			created = addrs[0]
			require.False(t, created.Used(ns))
			require.NoError(t, e.sm.MarkUsed(ns, created.Address()))
			require.True(t, created.Used(ns))
			ma, err := e.sm.Address(ns, created.Address())
			require.NoError(t, err)
			require.True(t, ma.Used(ns))
			return nil
		})
		require.NoError(t, err)

		e.requireExternalUsed(0, true, created)
		e.requireExternalUsed(1, false)
		e.reopen()
		e.requireExternalUsed(0, true)
		e.requireExternalUsed(1, false)
	})
}

// TestMarkUsedConcurrent runs MarkUsed in read-write transactions, some of which roll back, while other goroutines
// create addresses and look addresses up, for the race detector, and then checks that exactly the addresses marked in
// committed transactions are used.
func TestMarkUsedConcurrent(t *testing.T) {
	t.Parallel()

	const initial, markers, txsPerMarker, readers = 8, 3, 20, 2
	e := newMarkUsedEnv(t, true, initial)

	var markedMu sync.Mutex
	marked := make(map[uint32]bool)

	var wg sync.WaitGroup
	for m := 0; m < markers; m++ {
		wg.Add(1)
		go func(seed int64) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(seed))
			for i := 0; i < txsPerMarker; i++ {
				index := uint32(rng.Intn(initial))
				rollback := rng.Intn(3) == 0
				err := e.update(func(ns walletdb.ReadWriteBucket) error {
					if err := e.sm.MarkUsed(ns, e.wantAddr(ExternalBranch, index)); err != nil {
						return err
					}
					if rollback {
						return errTestRollback
					}
					return nil
				})
				if rollback {
					assert.ErrorIs(t, err, errTestRollback)
					continue
				}
				if assert.NoError(t, err) {
					markedMu.Lock()
					marked[index] = true
					markedMu.Unlock()
				}
			}
		}(int64(200 + m))
	}

	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 10; i++ {
			assert.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
				_, err := e.sm.NextExternalAddresses(ns, DefaultAccountNum, 1)
				return err
			}))
		}
	}()

	done := make(chan struct{})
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
					ma, err := e.sm.Address(ns, e.wantAddr(ExternalBranch, i%initial))
					if err != nil {
						return err
					}
					ma.Used(ns)
					return e.sm.ForEachAccountAddress(ns, DefaultAccountNum, func(ma ManagedAddress) error {
						ma.Used(ns)
						return nil
					})
				})
				assert.NoError(t, err)
			}
		}()
	}

	wg.Wait()
	close(done)
	readerWG.Wait()

	require.NotEmpty(t, marked)
	for i := uint32(0); i < initial; i++ {
		e.requireExternalUsed(i, marked[i])
	}
	e.requireLookups(initial+10, 0)
}
