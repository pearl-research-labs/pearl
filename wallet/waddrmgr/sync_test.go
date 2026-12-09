// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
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
