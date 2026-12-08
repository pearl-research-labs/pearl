// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	// shortTimeout is the unlock timeout used where a test waits for the relock.
	shortTimeout = 100 * time.Millisecond

	// quietPeriod is how long a test watches for something that must not happen. It is several times shortTimeout,
	// so that a relock that should have been cancelled would have fired well within it.
	quietPeriod = 400 * time.Millisecond

	// eventualWait bounds the wait for something that must happen, with a wide margin for slow test machines.
	eventualWait = 5 * time.Second

	tick = 5 * time.Millisecond
)

var passphrase = []byte("world")

// relockPending reports whether a relock timeout is pending.
func relockPending(w *Wallet) bool {
	w.lockStateMu.Lock()
	defer w.lockStateMu.Unlock()
	return w.relockTimer != nil
}

// currentRelockGen returns the generation of the pending relock timeout.
func currentRelockGen(w *Wallet) uint64 {
	w.lockStateMu.Lock()
	defer w.lockStateMu.Unlock()
	return w.relockGen
}

// stopWallet stops w and waits for its goroutines to exit.
func stopWallet(w *Wallet) {
	w.Stop()
	w.WaitForShutdown()
}

// returnsWithin runs f and reports whether it returned within d.
func returnsWithin(d time.Duration, f func()) bool {
	done := make(chan struct{})
	go func() {
		defer close(done)
		f()
	}()
	select {
	case <-done:
		return true
	case <-time.After(d):
		return false
	}
}

func TestUnlockTimeout(t *testing.T) {
	t.Parallel()

	t.Run("timed unlock relocks", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, shortTimeout))
		require.False(t, w.Locked())
		require.Eventually(t, w.Locked, eventualWait, tick)
		require.False(t, relockPending(w))
	})

	t.Run("untimed unlock stays unlocked", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, 0))
		require.False(t, relockPending(w))
		require.Never(t, w.Locked, quietPeriod, tick)
	})

	t.Run("negative timeout is refused", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, shortTimeout))
		gen := currentRelockGen(w)

		require.ErrorIs(t, w.Unlock(passphrase, -time.Second), errNegativeUnlockTimeout)
		require.False(t, w.Locked())
		require.Equal(t, gen, currentRelockGen(w), "a refused unlock must leave the pending timeout")
		require.Eventually(t, w.Locked, eventualWait, tick)

		require.ErrorIs(t, w.Unlock(passphrase, -time.Second), errNegativeUnlockTimeout)
		require.True(t, w.Locked())
	})
}

func TestUnlockReplacesTimeout(t *testing.T) {
	t.Parallel()

	t.Run("short then long", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, shortTimeout))
		require.NoError(t, w.Unlock(passphrase, 10*time.Minute))
		require.Never(t, w.Locked, quietPeriod, tick)
	})

	t.Run("timed then untimed", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, shortTimeout))
		require.NoError(t, w.Unlock(passphrase, 0))
		require.Never(t, w.Locked, quietPeriod, tick)
	})

	t.Run("untimed then timed", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, 0))
		require.NoError(t, w.Unlock(passphrase, shortTimeout))
		require.Eventually(t, w.Locked, eventualWait, tick)
	})

	t.Run("long then short", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, 10*time.Minute))
		require.NoError(t, w.Unlock(passphrase, shortTimeout))
		require.Eventually(t, w.Locked, eventualWait, tick)
	})

	// A replaced timer can still fire if its callback started before the replacement stopped it. Calling the
	// callback directly stands in for that.
	t.Run("replaced timer callback does nothing", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, 10*time.Minute))
		staleGen := currentRelockGen(w)
		require.NoError(t, w.Unlock(passphrase, 0))
		w.relockAfterTimeout(staleGen)
		require.False(t, w.Locked())
	})
}

// TestFailedUnlockKeepsTimeout checks that an unlock with a wrong passphrase leaves the pending timeout running. The
// address manager locks itself on a wrong passphrase, so the timer's run is seen through the pending relock.
func TestFailedUnlockKeepsTimeout(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	require.NoError(t, w.Unlock(passphrase, 2*shortTimeout))
	gen := currentRelockGen(w)

	err := w.Unlock([]byte("wrong"), 0)
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrWrongPassphrase), "unlock: %v", err)
	require.True(t, w.Locked())
	require.True(t, relockPending(w))
	require.Equal(t, gen, currentRelockGen(w))

	require.Eventually(t, func() bool { return !relockPending(w) }, eventualWait, tick)
	require.True(t, w.Locked())
}

func TestLockCancelsTimeout(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	require.NoError(t, w.Unlock(passphrase, shortTimeout))
	w.Lock()
	require.True(t, w.Locked())
	require.False(t, relockPending(w))

	require.NoError(t, w.Unlock(passphrase, 0))
	require.Never(t, w.Locked, quietPeriod, tick)
}

// TestExpiredTimeoutWaitsForTxCreation checks that a timeout that expires during a transaction creation locks the
// wallet only once the creation has finished, and then at once. The test holds lockStateMu itself, as createTx does
// for a whole creation.
func TestExpiredTimeoutWaitsForTxCreation(t *testing.T) {
	t.Parallel()

	t.Run("relock waits", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, shortTimeout/2))

		w.lockStateMu.Lock()
		require.Never(t, w.Locked, quietPeriod, tick, "the wallet locked during a transaction creation")
		w.lockStateMu.Unlock()

		require.Eventually(t, w.Locked, time.Second, time.Millisecond)
	})

	// A creation that was waiting for the mutex when the timeout expired must not run before the relock, whichever
	// of the two takes the mutex first.
	t.Run("waiting creation fails", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		fundWallet(t, w, 100_000)
		require.NoError(t, w.Unlock(passphrase, shortTimeout/2))

		w.lockStateMu.Lock()
		result := make(chan error, 1)
		go func() {
			_, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000, nil)
			result <- err
		}()
		<-time.After(shortTimeout)
		w.lockStateMu.Unlock()

		err := <-result
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrLocked), "createTx: %v", err)
		require.True(t, w.Locked())
	})
}

func TestCreateTxLockedWallet(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	fundWallet(t, w, 100_000)
	w.Lock()

	tx, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000, nil)
	require.Nil(t, tx)
	require.Equal(t, waddrmgr.ManagerError{ErrorCode: waddrmgr.ErrLocked, Description: "address manager is locked"}, err)
}

// TestLockStateWaitsForTxCreation checks that creations are serialized and that Lock, Unlock,
// ChangePrivatePassphrase and Stop wait for a creation in progress, while Locked answers at once. The test holds
// lockStateMu itself, as createTx does for a whole creation.
func TestLockStateWaitsForTxCreation(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	fundWallet(t, w, 100_000)
	require.NoError(t, w.Unlock(passphrase, 0))

	w.lockStateMu.Lock()
	var (
		wg   sync.WaitGroup
		mu   sync.Mutex
		done []string
	)
	run := func(name string, f func()) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			f()
			mu.Lock()
			done = append(done, name)
			mu.Unlock()
		}()
	}
	run("createTx", func() {
		_, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000, nil)
		assert.NoError(t, err)
	})
	run("Unlock", func() { assert.NoError(t, w.Unlock(passphrase, 0)) })
	run("ChangePrivatePassphrase", func() { assert.NoError(t, w.ChangePrivatePassphrase(passphrase, passphrase)) })

	require.Never(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(done) > 0
	}, quietPeriod/2, tick, "a call did not wait for the transaction creation")
	require.True(t, returnsWithin(time.Second, func() { assert.False(t, w.Locked()) }),
		"Locked waited for the transaction creation")
	w.lockStateMu.Unlock()
	wg.Wait()
	require.False(t, w.Locked())

	// Lock and Stop wait too, and lock the wallet once the creation has finished.
	for _, lock := range []func(){w.Lock, w.Stop} {
		require.NoError(t, w.Unlock(passphrase, 0))
		w.lockStateMu.Lock()
		locked := make(chan struct{})
		go func() {
			defer close(locked)
			lock()
		}()
		require.False(t, returnsWithin(quietPeriod/2, func() { <-locked }), "lock did not wait for the creation")
		require.False(t, w.Locked())
		w.lockStateMu.Unlock()
		<-locked
		require.True(t, w.Locked())
	}
	w.WaitForShutdown()
}

// TestLockStateConcurrency runs transaction creations together with every lock state change, for the race detector.
func TestLockStateConcurrency(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	for range 4 {
		fundWallet(t, w, 100_000)
	}

	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 10 {
				_, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 10_000)}, 0, 1, 1000, nil)
				if err != nil && !waddrmgr.IsError(err, waddrmgr.ErrLocked) {
					t.Errorf("createTx: %v", err)
				}
			}
		}()
	}
	changes := []func(i int){
		func(int) { w.Lock() },
		func(i int) {
			if err := w.Unlock(passphrase, time.Duration(i%3)*time.Millisecond); err != nil {
				t.Errorf("Unlock: %v", err)
			}
		},
		func(int) { w.Locked() },
		func(int) {
			if err := w.ChangePrivatePassphrase(passphrase, passphrase); err != nil {
				t.Errorf("ChangePrivatePassphrase: %v", err)
			}
		},
	}
	for _, change := range changes {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range 20 {
				change(i)
			}
		}()
	}
	wg.Wait()
}

func TestStopLocksWallet(t *testing.T) {
	t.Parallel()

	for _, timeout := range []time.Duration{0, 2 * shortTimeout, 10 * time.Minute} {
		t.Run(timeout.String(), func(t *testing.T) {
			t.Parallel()
			w, _ := testWallet(t)
			require.NoError(t, w.Unlock(passphrase, timeout))
			staleGen := currentRelockGen(w)

			stopWallet(w)
			require.True(t, w.Locked())
			require.False(t, relockPending(w))

			// No unlock between Stop and the next Start.
			require.ErrorIs(t, w.Unlock(passphrase, 0), ErrWalletShuttingDown)
			require.True(t, w.Locked())

			// A second Stop is harmless.
			stopWallet(w)
			require.True(t, w.Locked())

			w.Start()
			t.Cleanup(func() { stopWallet(w) })
			require.True(t, w.Locked())

			// A timer set before the Stop does not lock an unlock made after the next Start.
			require.NoError(t, w.Unlock(passphrase, 0))
			w.relockAfterTimeout(staleGen)
			require.Never(t, w.Locked, quietPeriod, tick)
		})
	}
}

// TestUnlockRacingStop checks that the wallet is locked once Stop has returned and a concurrent Unlock has finished,
// whichever of the two takes the mutex first.
func TestUnlockRacingStop(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	for range 20 {
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			err := w.Unlock(passphrase, 0)
			if err != nil && !errors.Is(err, ErrWalletShuttingDown) {
				t.Errorf("Unlock: %v", err)
			}
		}()
		go func() {
			defer wg.Done()
			w.Stop()
		}()
		wg.Wait()
		require.True(t, w.Locked())

		w.WaitForShutdown()
		w.Start()
	}
	stopWallet(w)
}

// TestLockStateOnStoppedWallet checks that the lock state calls and createTx return on a stopped wallet instead of
// waiting for the next Start.
func TestLockStateOnStoppedWallet(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	fundWallet(t, w, 100_000)
	stopWallet(w)

	require.True(t, returnsWithin(eventualWait, func() {
		assert.ErrorIs(t, w.Unlock(passphrase, 0), ErrWalletShuttingDown)
		assert.True(t, w.Locked())
		assert.NoError(t, w.ChangePrivatePassphrase(passphrase, []byte("new")))
		assert.True(t, w.Locked())
		w.Lock()
		_, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000, nil)
		assert.True(t, waddrmgr.IsError(err, waddrmgr.ErrLocked), "createTx: %v", err)
	}))
}

// newLoaderWallet creates a started wallet through a loader, so that the test can unload it.
func newLoaderWallet(t *testing.T) (*Wallet, *Loader) {
	t.Helper()
	t.Cleanup(useFastScrypt())

	loader := NewLoader(&chaincfg.TestNetParams, t.TempDir(), true, defaultDBTimeout, 250)
	w, err := loader.CreateNewWallet([]byte("hello"), passphrase, make([]byte, 32), time.Now())
	require.NoError(t, err)
	w.chainClient = &mockChainClient{}
	return w, loader
}

// TestLockStateAfterClose checks what the lock state calls do once the database or the address manager has been
// closed, as the shutdown paths do.
func TestLockStateAfterClose(t *testing.T) {
	t.Parallel()

	t.Run("unloaded wallet", func(t *testing.T) {
		t.Parallel()
		w, loader := newLoaderWallet(t)
		require.NoError(t, w.Unlock(passphrase, shortTimeout))
		require.NoError(t, loader.UnloadWallet())
		require.True(t, w.Locked())
		require.False(t, relockPending(w))

		require.ErrorIs(t, w.Unlock(passphrase, 0), ErrWalletShuttingDown)
		require.ErrorIs(t, w.ChangePrivatePassphrase(passphrase, []byte("new")), walletdb.ErrDbNotOpen)
		w.Lock()
		require.True(t, w.Locked())
		_, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000, nil)
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrLocked), "createTx: %v", err)
	})

	// Closing the address manager without stopping the wallet, as wallet creation from the command line does,
	// leaves a timer that fires on the closed manager.
	t.Run("closed manager", func(t *testing.T) {
		t.Parallel()
		w, loader := newLoaderWallet(t)
		t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })
		require.NoError(t, w.Unlock(passphrase, shortTimeout))
		w.Manager.Close()
		require.True(t, w.Locked())
		require.Eventually(t, func() bool { return !relockPending(w) }, eventualWait, tick)
		w.Lock()
		require.True(t, w.Locked())
	})
}

func TestChangePrivatePassphraseKeepsLockState(t *testing.T) {
	t.Parallel()

	t.Run("unlocked", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, 0))
		require.NoError(t, w.ChangePrivatePassphrase(passphrase, []byte("new")))
		require.False(t, w.Locked())

		// The old passphrase no longer unlocks, and a wrong passphrase locks the wallet.
		require.Error(t, w.Unlock(passphrase, 0))
		require.True(t, w.Locked())
		require.NoError(t, w.Unlock([]byte("new"), 0))
		require.False(t, w.Locked())
	})

	t.Run("locked", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		w.Lock()
		require.NoError(t, w.ChangePrivatePassphrase(passphrase, []byte("new")))
		require.True(t, w.Locked())
		require.NoError(t, w.Unlock([]byte("new"), 0))
	})

	t.Run("wrong old passphrase", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, 0))
		err := w.ChangePrivatePassphrase([]byte("wrong"), []byte("new"))
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrWrongPassphrase), "change: %v", err)
		require.False(t, w.Locked())
		require.NoError(t, w.Unlock(passphrase, 0))
	})

	t.Run("pending timeout survives", func(t *testing.T) {
		t.Parallel()
		w, _ := testWallet(t)
		require.NoError(t, w.Unlock(passphrase, 2*shortTimeout))
		require.NoError(t, w.ChangePrivatePassphrase(passphrase, []byte("new")))
		require.Eventually(t, w.Locked, eventualWait, tick)
	})
}

// TestCreateTxCountsFromTipAfterWaiting checks that a creation that waits for another one counts confirmations from
// the wallet's sync height once its turn has come, whether or not it had started waiting when the height advanced.
// The chain backend's tip is left behind the wallet. The test holds lockStateMu itself, as createTx does for a whole
// creation.
func TestCreateTxCountsFromTipAfterWaiting(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	const synced = 1000
	w.chainClient = &chainReadClient{tip: synced}
	setSyncedTip(t, w, synced)
	funding := addCredit(t, w, synced, false, 100_000)

	output := externalTaprootOutput(t, 50_000)
	w.lockStateMu.Lock()
	created := make(chan error, 1)
	var tx *txauthor.AuthoredTx
	go func() {
		var err error
		tx, err = w.createTx([]*wire.TxOut{output}, 0, 2, 1000, nil)
		created <- err
	}()
	setSyncedTip(t, w, synced+1)
	w.lockStateMu.Unlock()

	require.NoError(t, <-created)
	require.Len(t, tx.Tx.TxIn, 1)
	require.Equal(t, funding, tx.Tx.TxIn[0].PreviousOutPoint)
}
