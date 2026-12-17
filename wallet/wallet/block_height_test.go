// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// heightCountingChainClient counts the calls to GetBlockHeight.
type heightCountingChainClient struct {
	mockChainClient
	asked int
}

func (c *heightCountingChainClient) GetBlockHeight(*chainhash.Hash) (int32, error) {
	c.asked++
	return 1, nil
}

// TestV115BlockHeight pins that the v1.1.5 simnet wallet stores the hash of every block from the genesis block to its
// sync height, and that BlockHeight and ListSinceBlock answer from those hashes. Since the stored hashes reach the
// genesis block, a hash the wallet does not store is not found without asking the chain backend. It does not run in
// parallel, since it sets the package-level key scopes.
func TestV115BlockHeight(t *testing.T) {
	useSimnetKeyScopes(t)
	loader := NewLoader(&chaincfg.SimNetParams, copyV115Wallet(t), true, defaultDBTimeout, 250)
	w, err := loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })
	client := &heightCountingChainClient{}
	w.chainClient = client
	require.Equal(t, int32(v115SyncedHeight), w.Manager.SyncedTo().Height)

	var hashes []chainhash.Hash
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		for height := int32(0); height <= v115SyncedHeight; height++ {
			hash, err := w.Manager.BlockHash(ns, height)
			if err != nil {
				return err
			}
			hashes = append(hashes, *hash)
		}
		_, err := w.Manager.BlockHash(ns, v115SyncedHeight+1)
		require.True(t, waddrmgr.IsError(err, waddrmgr.ErrBlockNotFound), "%v", err)
		return nil
	})
	require.NoError(t, err)
	require.Equal(t, *chaincfg.SimNetParams.GenesisHash, hashes[0])
	require.Equal(t, w.Manager.SyncedTo().Hash, hashes[v115SyncedHeight])

	for height, hash := range hashes {
		got, err := w.BlockHeight(&hash)
		require.NoError(t, err)
		require.Equal(t, int32(height), got)

		_, gotHash, err := w.ListSinceBlock(nil, int64(v115SyncedHeight+1-height))
		require.NoError(t, err)
		require.Equal(t, hash, gotHash)
	}

	_, err = w.BlockHeight(&chainhash.Hash{1})
	require.ErrorIs(t, err, ErrBlockNotFound)
	require.Zero(t, client.asked)
}

// TestV115ListSinceBlockSyncBlock pins that ListSinceBlock returns the sync block of the database transaction it
// lists the transactions with: the committed block while a transaction that advances the sync height is
// uncommitted, and the new block once it has committed, also before its commit callbacks have moved the manager's
// in-memory block. It does not run in parallel, since it sets the package-level key scopes.
func TestV115ListSinceBlockSyncBlock(t *testing.T) {
	useSimnetKeyScopes(t)
	loader := NewLoader(&chaincfg.SimNetParams, copyV115Wallet(t), true, defaultDBTimeout, 250)
	w, err := loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })

	committed := w.Manager.SyncedTo()
	require.Equal(t, int32(v115SyncedHeight), committed.Height)
	before, syncBlock, err := w.ListSinceBlock(nil, 1)
	require.NoError(t, err)
	require.NotEmpty(t, before)
	require.Equal(t, committed.Hash, syncBlock)

	next := waddrmgr.BlockStamp{Height: v115SyncedHeight + 1, Hash: chainhash.Hash{0xcc}, Timestamp: committed.Timestamp}
	held := &heldCommitTx{}
	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		held.ReadWriteTx = tx
		ns := heldCommitBucket{tx.ReadWriteBucket(waddrmgrNamespaceKey), held}
		if err := w.Manager.SetSyncedTo(ns, &next); err != nil {
			return err
		}
		require.Equal(t, committed.Height, w.Manager.SyncedTo().Height)

		during, syncBlock, err := w.ListSinceBlock(nil, 1)
		require.NoError(t, err)
		require.Equal(t, committed.Hash, syncBlock)
		require.Equal(t, before, during)
		return nil
	})
	require.NoError(t, err)
	require.Equal(t, committed.Height, w.Manager.SyncedTo().Height)

	after, syncBlock, err := w.ListSinceBlock(nil, 1)
	require.NoError(t, err)
	require.Equal(t, next.Hash, syncBlock)
	require.Len(t, after, len(before))
	for i := range after {
		require.Equal(t, before[i].Confirmations+1, after[i].Confirmations)
	}

	for _, f := range held.callbacks {
		f()
	}
	require.Equal(t, next.Height, w.Manager.SyncedTo().Height)
}

type afterViewDB struct {
	walletdb.DB
	after func()
}

func (db *afterViewDB) View(f func(walletdb.ReadTx) error, reset func()) error {
	err := db.DB.View(f, reset)
	if db.after != nil {
		hook := db.after
		db.after = nil
		hook()
	}
	return err
}

func TestListSinceBlockRevalidatesStartAfterReorg(t *testing.T) {
	w, _ := testWallet(t)
	t.Cleanup(w.Stop)
	syncManagerTo(t, w, orphanedBranch, forkHeight-2, forkHeight)
	setBirthdayBlock(t, w)
	old := w.Manager.SyncedTo()
	w.db = &afterViewDB{DB: w.db, after: func() {
		require.NoError(t, walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.connectBlock(tx, blockMeta(canonicalBranch, forkHeight))
		}))
	}}
	_, _, err := w.ListSinceBlock(&old.Hash, 1)
	require.ErrorIs(t, err, ErrBlockNotFound)
}

func TestListSinceBlockRequiresKnownTip(t *testing.T) {
	w, cleanup := testWallet(t)
	t.Cleanup(cleanup)
	w.chainClient = &chainReadClient{tip: 1}
	release := setSyncedToHeld(t, w, waddrmgr.BlockStamp{Height: 1})
	release()
	_, _, err := w.ListSinceBlock(nil, 1)
	require.ErrorIs(t, err, ErrBlockNotFound)
}

type changingCursorClient struct {
	chainReadClient
	switched bool
}

func (c *changingCursorClient) GetBlockHash(height int64) (*chainhash.Hash, error) {
	hash := blockHashAt(int32(height))
	if !c.switched {
		hash[8] = 0xff
		c.switched = true
	}
	return &hash, nil
}

func TestListSinceBlockChecksTipBeforeMissingCursor(t *testing.T) {
	w, cleanup := testWallet(t)
	t.Cleanup(cleanup)
	setSyncedTip(t, w, 7)
	w.chainClient = &changingCursorClient{}
	_, _, err := w.ListSinceBlock(nil, 2)
	require.ErrorIs(t, err, ErrBlockNotFound)
}
