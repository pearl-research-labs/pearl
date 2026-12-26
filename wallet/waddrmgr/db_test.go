package waddrmgr

import (
	"encoding/binary"
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// TestStoreMaxReorgDepth ensures that we can only store up to MaxReorgDepth
// blocks at any given time.
func TestStoreMaxReorgDepth(t *testing.T) {
	t.Parallel()

	db, _ := setupManager(t)

	// Simulate a synced chain of MaxReorgDepth blocks starting at height 1000.
	const (
		startHeight = 1000
		numBlocks   = MaxReorgDepth - 1
	)
	blockAtHeight := func(height int32) *BlockStamp {
		var hash chainhash.Hash
		binary.BigEndian.PutUint32(hash[:], uint32(height))
		return &BlockStamp{Hash: hash, Height: height}
	}
	blocks := make([]*BlockStamp, 0, numBlocks)
	for i := int32(startHeight); i <= startHeight+numBlocks; i++ {
		blocks = append(blocks, blockAtHeight(i))
	}

	// requireSyncedTo checks that the synced-to block is last, and whether the first block is still recorded.
	requireSyncedTo := func(last *BlockStamp, firstKept bool) {
		t.Helper()
		err := walletdb.View(db, func(tx walletdb.ReadTx) error {
			ns := tx.ReadBucket(waddrmgrNamespaceKey)
			syncedTo, err := FetchSyncedTo(ns)
			require.NoError(t, err)
			require.Equal(t, last.Height, syncedTo.Height)
			require.Equal(t, last.Hash, syncedTo.Hash)

			hash, err := fetchBlockHash(ns, blocks[0].Height)
			if !firstKept {
				require.True(t, IsError(err, ErrBlockNotFound), "expected ErrBlockNotFound, got %v", err)
				return nil
			}
			require.NoError(t, err)
			require.Equal(t, blocks[0].Hash, *hash)
			return nil
		})
		require.NoError(t, err)
	}

	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
		for _, block := range blocks {
			if err := PutSyncedTo(ns, block); err != nil {
				return err
			}
		}
		return nil
	})

	// We should be able to retrieve them all as we have MaxReorgDepth blocks.
	requireSyncedTo(blocks[len(blocks)-1], true)

	// Extending the chain would exceed MaxReorgDepth blocks stored, so the first block we ever added is removed.
	newBlock := blockAtHeight(blocks[len(blocks)-1].Height + 1)
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
		return PutSyncedTo(ns, newBlock)
	})
	requireSyncedTo(newBlock, false)
}
