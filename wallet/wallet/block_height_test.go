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
// sync height, and that BlockHeight and BlockHashAt answer from those hashes. Since the stored hashes reach the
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

		gotHash, err := w.BlockHashAt(int32(height))
		require.NoError(t, err)
		require.Equal(t, hash, *gotHash)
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
	before, syncBlock, err := w.ListSinceBlock(0, -1)
	require.NoError(t, err)
	require.NotEmpty(t, before)
	require.Equal(t, committed.Height, syncBlock.Height)
	require.Equal(t, committed.Hash, syncBlock.Hash)

	next := waddrmgr.BlockStamp{Height: v115SyncedHeight + 1, Hash: chainhash.Hash{0xcc}, Timestamp: committed.Timestamp}
	held := &heldCommitTx{}
	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		held.ReadWriteTx = tx
		ns := heldCommitBucket{tx.ReadWriteBucket(waddrmgrNamespaceKey), held}
		if err := w.Manager.SetSyncedTo(ns, &next); err != nil {
			return err
		}
		require.Equal(t, committed.Height, w.Manager.SyncedTo().Height)

		during, syncBlock, err := w.ListSinceBlock(0, -1)
		require.NoError(t, err)
		require.Equal(t, committed.Height, syncBlock.Height)
		require.Equal(t, committed.Hash, syncBlock.Hash)
		require.Equal(t, before, during)
		return nil
	})
	require.NoError(t, err)
	require.Equal(t, committed.Height, w.Manager.SyncedTo().Height)

	after, syncBlock, err := w.ListSinceBlock(0, -1)
	require.NoError(t, err)
	require.Equal(t, next.Height, syncBlock.Height)
	require.Equal(t, next.Hash, syncBlock.Hash)
	require.Len(t, after, len(before))
	for i := range after {
		require.Equal(t, before[i].Confirmations+1, after[i].Confirmations)
	}

	for _, f := range held.callbacks {
		f()
	}
	require.Equal(t, next.Height, w.Manager.SyncedTo().Height)
}
