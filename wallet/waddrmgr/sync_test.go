// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// requireStamp checks that got is the block stamp want, comparing the timestamps as instants.
func requireStamp(t *testing.T, want, got BlockStamp, msgAndArgs ...interface{}) {
	t.Helper()

	require.Equal(t, want.Height, got.Height, msgAndArgs...)
	require.Equal(t, want.Hash, got.Hash, msgAndArgs...)
	require.True(t, want.Timestamp.Equal(got.Timestamp), "timestamp: want %v, got %v", want.Timestamp, got.Timestamp)
}

// storedSyncState returns the synced-to and start block stamps the database holds.
func storedSyncState(t *testing.T, db walletdb.DB) (syncedTo, startBlock BlockStamp) {
	t.Helper()

	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		bs, err := FetchSyncedTo(ns)
		if err != nil {
			return err
		}
		syncedTo = *bs
		bs, err = FetchStartBlock(ns)
		if err != nil {
			return err
		}
		startBlock = *bs
		return nil
	})
	require.NoError(t, err)

	return syncedTo, startBlock
}

// TestSyncState checks the block stamp the manager is synced to, in memory and in the database, after it is created,
// moved forward, reset to the start block, reopened, and after a database write that fails.
func TestSyncState(t *testing.T) {
	t.Parallel()

	db := createManagerDB(t)
	mgr, err := openManager(t, db)
	require.NoError(t, err)
	t.Cleanup(func() { mgr.Close() })

	params := &chaincfg.MainNetParams
	genesis := BlockStamp{
		Height:    0,
		Hash:      *params.GenesisHash,
		Timestamp: time.Unix(params.GenesisBlock.BlockHeader().Timestamp.Unix(), 0),
	}

	// The start block is stored without its timestamp, and the synced-to stamp with it.
	startBlock := BlockStamp{Height: 0, Hash: *params.GenesisHash}
	// Resetting to the start block stores the zero time, which the database holds as its low 32 bits.
	resetStamp := BlockStamp{
		Height: 0, Hash: *params.GenesisHash, Timestamp: time.Unix(int64(uint32(time.Time{}.Unix())), 0),
	}

	block1 := *blockAt(0xaa, 1)
	block1.Timestamp = time.Unix(1234, 0)
	block2 := *blockAt(0xaa, 2)
	block2.Timestamp = time.Unix(5678, 0)

	setSyncedTo := func(mgr *Manager, bs *BlockStamp) error {
		return walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return mgr.SetSyncedTo(tx.ReadWriteBucket(waddrmgrNamespaceKey), bs)
		})
	}
	requireState := func(mgr *Manager, wantMem, wantStored BlockStamp, stage string) {
		t.Helper()

		requireStamp(t, wantMem, mgr.SyncedTo(), "%s: in memory", stage)
		stored, start := storedSyncState(t, db)
		requireStamp(t, wantStored, stored, "%s: synced to in the database", stage)
		requireStamp(t, startBlock, start, "%s: start block in the database", stage)
	}

	requireState(mgr, genesis, genesis, "after create")

	require.NoError(t, setSyncedTo(mgr, &block1))
	requireState(mgr, block1, block1, "after a block")

	require.NoError(t, setSyncedTo(mgr, nil))
	requireState(mgr, startBlock, resetStamp, "after a reset")

	require.NoError(t, setSyncedTo(mgr, &block1))
	require.NoError(t, setSyncedTo(mgr, &block2))
	requireState(mgr, block2, block2, "after two blocks")

	// A reopened manager is synced to what the database holds, and resets to the start block it holds.
	mgr.Close()
	mgr, err = openManager(t, db)
	require.NoError(t, err)
	requireState(mgr, block2, block2, "after reopen")

	require.NoError(t, setSyncedTo(mgr, nil))
	requireState(mgr, startBlock, resetStamp, "after a reset after reopen")

	require.NoError(t, setSyncedTo(mgr, &block1))
	requireState(mgr, block1, block1, "after a block after reopen")

	// Once the birthday block is set, a block whose parent hash is not stored is refused, and the manager stays
	// synced to the block it was synced to.
	require.NoError(t, walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		return PutBirthdayBlock(tx.ReadWriteBucket(waddrmgrNamespaceKey), block1)
	}))
	err = setSyncedTo(mgr, blockAt(0xbb, 5))
	require.True(t, IsError(err, ErrBlockNotFound), "unexpected error: %v", err)
	requireState(mgr, block1, block1, "after a failed write")

	// Rolling back moves the synced-to stamp to the given block.
	require.NoError(t, setSyncedTo(mgr, &block2))
	require.NoError(t, walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		return mgr.Rollback(tx.ReadWriteBucket(waddrmgrNamespaceKey), &block1)
	}))
	requireState(mgr, block1, block1, "after a rollback")
}

// timedBlockAt returns the stamp of blockAt on branch 0xaa, with a timestamp the database stores unchanged.
func timedBlockAt(height int32) BlockStamp {
	bs := *blockAt(0xaa, height)
	bs.Timestamp = time.Unix(1_700_000_000+int64(height)*600, 0)
	return bs
}

// TestSyncStateTransaction checks that the block stamp the manager is synced to in memory follows its transaction:
// it moves when the transaction commits, to the last stamp written in it, and stays when the transaction rolls back.
// Inside the transaction, SyncedTo still returns the committed stamp and FetchSyncedTo the one just written.
func TestSyncStateTransaction(t *testing.T) {
	t.Parallel()

	block1, block2, block3, block4 := timedBlockAt(1), timedBlockAt(2), timedBlockAt(3), timedBlockAt(4)

	type call = func(*Manager, walletdb.ReadWriteBucket) error
	setSyncedTo := func(bs BlockStamp) call {
		return func(mgr *Manager, ns walletdb.ReadWriteBucket) error { return mgr.SetSyncedTo(ns, &bs) }
	}
	rollback := func(bs BlockStamp) call {
		return func(mgr *Manager, ns walletdb.ReadWriteBucket) error { return mgr.Rollback(ns, &bs) }
	}

	tests := []struct {
		name   string
		calls  []call
		commit bool
		want   BlockStamp
	}{
		{"SetSyncedTo committed", []call{setSyncedTo(block3)}, true, block3},
		{"SetSyncedTo rolled back", []call{setSyncedTo(block3)}, false, block2},
		{"Rollback committed", []call{rollback(block1)}, true, block1},
		{"Rollback rolled back", []call{rollback(block1)}, false, block2},
		{
			"several calls committed",
			[]call{setSyncedTo(block3), setSyncedTo(block4)},
			true, block4,
		},
		{
			"several calls ending in Rollback committed",
			[]call{setSyncedTo(block3), setSyncedTo(block4), rollback(block3)},
			true, block3,
		},
		{
			"several calls rolled back",
			[]call{setSyncedTo(block3), setSyncedTo(block4), rollback(block3)},
			false, block2,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			db := createManagerDB(t)
			mgr, err := openManager(t, db)
			require.NoError(t, err)
			t.Cleanup(func() { mgr.Close() })

			require.NoError(t, walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
				ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
				if err := mgr.SetSyncedTo(ns, &block1); err != nil {
					return err
				}
				return mgr.SetSyncedTo(ns, &block2)
			}))
			requireStamp(t, block2, mgr.SyncedTo(), "before the transaction")

			err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
				ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
				for _, call := range tc.calls {
					require.NoError(t, call(mgr, ns))

					// The transaction reads what it wrote from the database, and memory is not yet changed.
					assert.Equal(t, block2.Height, mgr.SyncedTo().Height, "in memory inside the transaction")
				}
				stored, err := FetchSyncedTo(ns)
				require.NoError(t, err)
				if tc.commit {
					requireStamp(t, tc.want, *stored, "in the database inside the transaction")
					return nil
				}
				return errTestRollback
			})
			if tc.commit {
				require.NoError(t, err)
			} else {
				require.ErrorIs(t, err, errTestRollback)
			}

			requireStamp(t, tc.want, mgr.SyncedTo(), "in memory")
			stored, _ := storedSyncState(t, db)
			requireStamp(t, tc.want, stored, "in the database")
		})
	}
}

// heldCommitTx is a transaction whose commit callbacks are held back until the test runs them.
type heldCommitTx struct {
	walletdb.ReadWriteTx
	callbacks []func()
}

func (tx *heldCommitTx) OnCommit(f func()) {
	tx.callbacks = append(tx.callbacks, f)
}

// heldCommitBucket is a bucket whose transaction holds its commit callbacks back.
type heldCommitBucket struct {
	walletdb.ReadWriteBucket
	tx *heldCommitTx
}

func (b heldCommitBucket) Tx() walletdb.ReadWriteTx {
	return b.tx
}

// TestSyncStateCommitOrder checks that the manager ends synced to the stamp of the later of two transactions when the
// commit callbacks of the earlier one run last, as they can: the database lets the next transaction start before the
// callbacks of the previous one run.
func TestSyncStateCommitOrder(t *testing.T) {
	t.Parallel()

	db := createManagerDB(t)
	mgr, err := openManager(t, db)
	require.NoError(t, err)
	t.Cleanup(func() { mgr.Close() })

	block1, block2, block3 := timedBlockAt(1), timedBlockAt(2), timedBlockAt(3)

	var first, second *heldCommitTx
	require.NoError(t, walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		first, second = &heldCommitTx{ReadWriteTx: tx}, &heldCommitTx{ReadWriteTx: tx}

		// The first transaction moves forward, the second rolls back to a lower block.
		if err := mgr.SetSyncedTo(heldCommitBucket{ns, first}, &block1); err != nil {
			return err
		}
		if err := mgr.SetSyncedTo(heldCommitBucket{ns, first}, &block3); err != nil {
			return err
		}
		return mgr.Rollback(heldCommitBucket{ns, second}, &block2)
	}))

	for _, f := range second.callbacks {
		f()
	}
	for _, f := range first.callbacks {
		f()
	}
	requireStamp(t, block2, mgr.SyncedTo(), "in memory")
	stored, _ := storedSyncState(t, db)
	requireStamp(t, block2, stored, "in the database")
}
