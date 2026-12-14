// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"crypto/sha256"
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
	_, ok := e.sm.addrs[addr.EncodeAddress()]
	return ok
}

// storedUsedFlag returns the value the database holds in the used address bucket for addr, or nil if it holds none.
func (e *branchTestEnv) storedUsedFlag(addr btcutil.Address) []byte {
	e.t.Helper()
	addrHash := sha256.Sum256(addr.ScriptAddress())
	return e.storedValue(usedAddrBucketName, addrHash[:])
}

func (e *branchTestEnv) requireExternalUsed(index uint32, want bool) {
	e.t.Helper()
	e.view(func(ns walletdb.ReadBucket) {
		ma, err := e.sm.Address(ns, e.wantAddr(ExternalBranch, index))
		require.NoError(e.t, err)
		require.Equal(e.t, want, ma.Used(ns), "used flag of index %d", index)
	})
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

func TestMarkUsed(t *testing.T) {
	t.Parallel()
	e := newMarkUsedEnv(t, true, 2)
	var held ManagedAddress
	e.view(func(ns walletdb.ReadBucket) {
		var err error
		held, err = e.sm.Address(ns, e.wantAddr(ExternalBranch, 0))
		require.NoError(t, err)
	})
	err := e.update(func(ns walletdb.ReadWriteBucket) error {
		require.NoError(t, e.sm.MarkUsed(ns, held.Address()))
		require.True(t, held.Used(ns))
		return errTestRollback
	})
	require.ErrorIs(t, err, errTestRollback)
	e.view(func(ns walletdb.ReadBucket) { require.False(t, held.Used(ns)) })
	e.markUsed(held.Address(), held.Address())
	e.view(func(ns walletdb.ReadBucket) { require.True(t, held.Used(ns)) })
	require.Equal(t, []byte{0}, e.storedUsedFlag(held.Address()))
	e.reopen()
	e.requireExternalUsed(0, true)
	e.requireExternalUsed(1, false)
}

func TestMarkUsedRequiresOwnedScript(t *testing.T) {
	t.Parallel()
	e := newMarkUsedEnv(t, false, 2)
	foreign, err := btcutil.NewAddressTaproot(bytes.Repeat([]byte{0x33}, 32), &chaincfg.MainNetParams)
	require.NoError(t, err)
	owned := e.wantAddr(ExternalBranch, 0)
	mr, err := btcutil.NewAddressMerkleRoot(owned.ScriptAddress(), &chaincfg.MainNetParams)
	require.NoError(t, err)
	for _, addr := range []btcutil.Address{foreign, mr} {
		require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
			require.True(t, IsError(e.mgr.MarkUsed(ns, addr), ErrAddressNotFound))
			require.True(t, IsError(e.sm.MarkUsed(ns, addr), ErrAddressNotFound))
			return nil
		}))
		require.Nil(t, e.storedUsedFlag(addr))
	}
	e.requireExternalUsed(0, false)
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
