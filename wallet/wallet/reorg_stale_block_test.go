// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"math"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	// forkHeight is the height at which the two mocked branches diverge.
	// Every hash below it is shared by both branches.
	forkHeight int32 = 100

	// tipHeight is the chain tip the mocked backend reports by default.
	tipHeight int32 = 250

	orphanedBranch  byte = 0xaa
	canonicalBranch byte = 0xbb
	sharedBranch    byte = 0x11
)

var reorgBaseTime = time.Unix(1700000000, 0)

// branchHash returns the hash of the block at the given height on the given
// branch, encoding the height so that headers can be served for it.
func branchHash(branch byte, height int32) chainhash.Hash {
	if height == 0 {
		return *chaincfg.TestNetParams.GenesisHash
	}
	if height < forkHeight {
		branch = sharedBranch
	}

	var hash chainhash.Hash
	hash[0] = branch
	hash[1] = byte(height >> 24)
	hash[2] = byte(height >> 16)
	hash[3] = byte(height >> 8)
	hash[4] = byte(height)

	return hash
}

func branchTime(height int32) time.Time {
	return reorgBaseTime.Add(time.Duration(height) * time.Minute)
}

func blockMeta(branch byte, height int32) wtxmgr.BlockMeta {
	return wtxmgr.BlockMeta{
		Block: wtxmgr.Block{
			Hash:   branchHash(branch, height),
			Height: height,
		},
		Time: branchTime(height),
	}
}

// reorgChainConn serves one of the two mocked branches and counts the block
// hash lookups made against it.
type reorgChainConn struct {
	branch byte
	tip    int32

	blockHashCalls int
}

var _ chainConn = (*reorgChainConn)(nil)

func (c *reorgChainConn) GetBestBlock() (*chainhash.Hash, int32, error) {
	hash := branchHash(c.branch, c.tip)

	return &hash, c.tip, nil
}

func (c *reorgChainConn) GetBlockHash(height int64) (*chainhash.Hash, error) {
	c.blockHashCalls++
	hash := branchHash(c.branch, int32(height))

	return &hash, nil
}

func (c *reorgChainConn) GetBlockHeader(hash *chainhash.Hash) (*wire.BlockHeader, error) {
	height := int32(hash[1])<<24 | int32(hash[2])<<16 |
		int32(hash[3])<<8 | int32(hash[4])

	return &wire.BlockHeader{
		PrevBlock: branchHash(c.branch, height-1),
		Timestamp: branchTime(height),
	}, nil
}

// testBirthdayStamp returns a birthday well below the fork, so that a rollback
// never has to relocate it.
func testBirthdayStamp() *waddrmgr.BlockStamp {
	return &waddrmgr.BlockStamp{
		Hash:      branchHash(sharedBranch, 1),
		Height:    1,
		Timestamp: branchTime(1),
	}
}

// setBirthdayBlock persists a birthday block. Production always has one by the
// time a rollback runs, and its presence turns on the continuity check in
// PutSyncedTo, so the tests have to set it to exercise the same path.
func setBirthdayBlock(t *testing.T, w *Wallet) {
	t.Helper()

	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

		return w.Manager.SetBirthdayBlock(ns, *testBirthdayStamp(), true)
	})
	require.NoError(t, err)
}

// syncManagerTo records the given branch's hash at every height in the range
// and leaves the address manager synced to the last one.
func syncManagerTo(t *testing.T, w *Wallet, branch byte, from, to int32) {
	t.Helper()

	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		for height := from; height <= to; height++ {
			bs := waddrmgr.BlockStamp{
				Hash:      branchHash(branch, height),
				Height:    height,
				Timestamp: branchTime(height),
			}
			if err := w.Manager.SetSyncedTo(ns, &bs); err != nil {
				return err
			}
		}

		return nil
	})
	require.NoError(t, err)
}

// mineCoinbase records a coinbase paying the wallet in the block at the given
// height on the given branch.
func mineCoinbase(t *testing.T, w *Wallet, branch byte, height int32) wire.OutPoint {
	t.Helper()

	coinbase := &wire.MsgTx{
		TxIn: []*wire.TxIn{{
			PreviousOutPoint: wire.OutPoint{Index: math.MaxUint32},
			SignatureScript:  []byte{branch, byte(height >> 8), byte(height)},
		}},
		TxOut: []*wire.TxOut{wire.NewTxOut(5_000_000_000, []byte{txscript.OP_TRUE})},
	}
	rec, err := wtxmgr.NewTxRecordFromMsgTx(coinbase, branchTime(height))
	require.NoError(t, err)

	block := blockMeta(branch, height)
	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(wtxmgrNamespaceKey)
		if err := w.TxStore.InsertTx(ns, rec, &block); err != nil {
			return err
		}

		return w.TxStore.AddCredit(ns, rec, &block, 0, false)
	})
	require.NoError(t, err)

	return wire.OutPoint{Hash: rec.Hash, Index: 0}
}

// spendCoinbase records a transaction spending the given outpoint in the block
// at the given height on the given branch.
func spendCoinbase(t *testing.T, w *Wallet, branch byte, height int32, op wire.OutPoint) chainhash.Hash {
	t.Helper()

	spend := &wire.MsgTx{
		TxIn:  []*wire.TxIn{{PreviousOutPoint: op}},
		TxOut: []*wire.TxOut{wire.NewTxOut(4_000_000_000, []byte{txscript.OP_TRUE})},
	}
	rec, err := wtxmgr.NewTxRecordFromMsgTx(spend, branchTime(height))
	require.NoError(t, err)

	block := blockMeta(branch, height)
	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.TxStore.InsertTx(tx.ReadWriteBucket(wtxmgrNamespaceKey), rec, &block)
	})
	require.NoError(t, err)

	return rec.Hash
}

// hasStoredCredit reports whether the store still holds a credit for op,
// including credits spent by unmined transactions.
func hasStoredCredit(t *testing.T, w *Wallet, op wire.OutPoint) bool {
	t.Helper()

	var found bool
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(wtxmgrNamespaceKey)
		credits, err := w.TxStore.OutputsToWatch(ns)
		if err != nil {
			return err
		}

		for _, credit := range credits {
			if credit.OutPoint == op {
				found = true
			}
		}

		return nil
	})
	require.NoError(t, err)

	return found
}

func lowestStaleHeight(t *testing.T, w *Wallet, conn chainConn) int32 {
	t.Helper()

	var blocks []wtxmgr.Block
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		var err error
		blocks, err = w.TxStore.Blocks(tx.ReadBucket(wtxmgrNamespaceKey))

		return err
	})
	require.NoError(t, err)

	_, best, err := conn.GetBestBlock()
	require.NoError(t, err)
	height, err := lowestStaleBlockHeight(conn, blocks, best)
	require.NoError(t, err)

	return height
}

func txDetails(t *testing.T, w *Wallet, hash chainhash.Hash) *wtxmgr.TxDetails {
	t.Helper()

	var details *wtxmgr.TxDetails
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		var err error
		details, err = w.TxStore.TxDetails(tx.ReadBucket(wtxmgrNamespaceKey), &hash)
		return err
	})
	require.NoError(t, err)

	return details
}

func TestLowestStaleBlockHeight(t *testing.T) {
	type record struct {
		branch byte
		height int32
	}

	tests := []struct {
		name       string
		records    []record
		tip        int32
		wantHeight int32
		wantCalls  int
	}{{
		name: "every record canonical",
		records: []record{
			{sharedBranch, forkHeight - 10},
			{canonicalBranch, forkHeight + 10},
			{canonicalBranch, forkHeight + 20},
		},
		tip:       tipHeight,
		wantCalls: 3,
	}, {
		name: "stale record below canonical ones",
		records: []record{
			{sharedBranch, forkHeight - 10},
			{orphanedBranch, forkHeight},
			{canonicalBranch, forkHeight + 10},
			{canonicalBranch, forkHeight + 20},
		},
		tip:        tipHeight,
		wantHeight: forkHeight,
		wantCalls:  2,
	}, {
		name: "record above the chain tip",
		records: []record{
			{sharedBranch, forkHeight - 10},
			{canonicalBranch, tipHeight + 5},
		},
		tip:        tipHeight,
		wantHeight: tipHeight + 5,
		wantCalls:  1,
	}, {
		name: "stale record deeper than the manager keeps hashes",
		records: []record{
			{orphanedBranch, forkHeight},
			{canonicalBranch, forkHeight + waddrmgr.MaxReorgDepth},
		},
		tip:        forkHeight + waddrmgr.MaxReorgDepth,
		wantHeight: forkHeight,
		wantCalls:  1,
	}}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := testWallet(t)

			for _, rec := range tt.records {
				mineCoinbase(t, w, rec.branch, rec.height)
			}

			conn := &reorgChainConn{branch: canonicalBranch, tip: tt.tip}

			assert.Equal(t, tt.wantHeight, lowestStaleHeight(t, w, conn))
			assert.Equal(t, tt.wantCalls, conn.blockHashCalls)
		})
	}
}

// TestRollbackToChainOrphanedCoinbase checks the rollback when a coinbase from an orphaned block is still in the
// store while the address manager has been advanced over the canonical branch.
func TestRollbackToChainOrphanedCoinbase(t *testing.T) {
	w := testWallet(t)

	orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
	canonical := mineCoinbase(t, w, canonicalBranch, forkHeight+10)

	// Connects on the new branch overwrote the manager's hash history, so
	// nothing but the store remembers the orphaned block.
	syncManagerTo(t, w, canonicalBranch, forkHeight, tipHeight)
	setBirthdayBlock(t, w)
	require.True(t, hasStoredCredit(t, w, orphan))

	conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
	require.NoError(t, w.rollbackToChain(conn))

	assert.False(t, hasStoredCredit(t, w, orphan))
	assert.Nil(t, txDetails(t, w, orphan.Hash))

	// The canonical block above the orphan is detached as well, and the
	// manager is rewound so that the rescan replays both.
	assert.False(t, hasStoredCredit(t, w, canonical))
	assert.Equal(t, forkHeight-1, w.Manager.SyncedTo().Height)
	assert.Equal(t, branchHash(canonicalBranch, forkHeight-1), w.Manager.SyncedTo().Hash)
}

// TestRollbackToChainSpentOnlyBlock covers an orphaned block that holds no
// unspent output of its own: it only spends one, which leaves a live UTXO
// wrongly marked as spent.
func TestRollbackToChainSpentOnlyBlock(t *testing.T) {
	w := testWallet(t)

	spendable := mineCoinbase(t, w, canonicalBranch, forkHeight-5)
	spender := spendCoinbase(t, w, orphanedBranch, forkHeight, spendable)
	syncManagerTo(t, w, canonicalBranch, forkHeight, tipHeight)
	setBirthdayBlock(t, w)

	// The spend removed the coinbase from the store's unspent set.
	require.False(t, hasStoredCredit(t, w, spendable))

	conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
	require.NoError(t, w.rollbackToChain(conn))

	assert.True(t, hasStoredCredit(t, w, spendable))

	details := txDetails(t, w, spender)
	require.NotNil(t, details)
	assert.Equal(t, int32(-1), details.Block.Height)
}

// TestRollbackToChainDeepStaleBlock ensures a mismatch further below the tip
// than the manager keeps block hashes for is still repaired.
func TestRollbackToChainDeepStaleBlock(t *testing.T) {
	w := testWallet(t)

	tip := forkHeight + waddrmgr.MaxReorgDepth
	orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
	syncManagerTo(t, w, canonicalBranch, tip, tip)
	setBirthdayBlock(t, w)

	conn := &reorgChainConn{branch: canonicalBranch, tip: tip}
	require.NoError(t, w.rollbackToChain(conn))

	assert.False(t, hasStoredCredit(t, w, orphan))
	assert.Equal(t, forkHeight-1, w.Manager.SyncedTo().Height)
}

// TestRollbackToChainCanonicalStore ensures a wallet that agrees with the
// chain is left untouched.
func TestRollbackToChainCanonicalStore(t *testing.T) {
	w := testWallet(t)

	coinbase := mineCoinbase(t, w, canonicalBranch, forkHeight+10)
	syncManagerTo(t, w, canonicalBranch, forkHeight, tipHeight)
	setBirthdayBlock(t, w)

	conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
	require.NoError(t, w.rollbackToChain(conn))

	assert.True(t, hasStoredCredit(t, w, coinbase))
	assert.Equal(t, tipHeight, w.Manager.SyncedTo().Height)
}

// TestRollbackToChainStaleManager checks the rollback when the address manager itself holds the stale hashes.
func TestRollbackToChainStaleManager(t *testing.T) {
	w := testWallet(t)

	coinbase := mineCoinbase(t, w, canonicalBranch, forkHeight+10)
	syncManagerTo(t, w, orphanedBranch, forkHeight-1, forkHeight+20)
	setBirthdayBlock(t, w)

	conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
	require.NoError(t, w.rollbackToChain(conn))

	assert.False(t, hasStoredCredit(t, w, coinbase))
	assert.Equal(t, forkHeight-1, w.Manager.SyncedTo().Height)
}

// TestDisconnectBlockNotChainSynced checks that the live disconnect path changes nothing while the wallet is not chain
// synced: the block's credits stay and the sync height does not move.
func TestDisconnectBlockNotChainSynced(t *testing.T) {
	w := testWallet(t)

	orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
	syncManagerTo(t, w, orphanedBranch, forkHeight, forkHeight)
	w.SetChainSynced(false)

	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.disconnectBlock(tx, blockMeta(orphanedBranch, forkHeight))
	})
	require.NoError(t, err)

	assert.True(t, hasStoredCredit(t, w, orphan))
	assert.Equal(t, forkHeight, w.Manager.SyncedTo().Height)
}

// TestDisconnectBlockKeepsForkPointHash pins that disconnecting the wallet's tip rolls the wallet back to the block
// below it with that block's stored hash: the stored hashes at and below the new tip are unchanged, SyncedTo has the
// hash, height and header time of the new tip, the hash recorded at the disconnected height stays until a block
// replaces it, and the transactions of the disconnected block are rolled back.
func TestDisconnectBlockKeepsForkPointHash(t *testing.T) {
	w := testWallet(t)

	orphan := mineCoinbase(t, w, orphanedBranch, forkHeight+1)
	syncManagerTo(t, w, orphanedBranch, forkHeight-2, forkHeight+1)
	setBirthdayBlock(t, w)
	w.chainClient.(*mockChainClient).getBlockHeader = &wire.BlockHeader{Timestamp: branchTime(forkHeight)}
	w.SetChainSynced(true)

	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.disconnectBlock(tx, blockMeta(orphanedBranch, forkHeight+1))
	})
	require.NoError(t, err)

	assert.Equal(t, waddrmgr.BlockStamp{
		Height:    forkHeight,
		Hash:      branchHash(orphanedBranch, forkHeight),
		Timestamp: branchTime(forkHeight),
	}, w.Manager.SyncedTo())
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		for height := forkHeight - 2; height <= forkHeight+1; height++ {
			hash, err := w.Manager.BlockHash(ns, height)
			require.NoError(t, err)
			assert.Equal(t, branchHash(orphanedBranch, height), *hash, "height %d", height)
		}

		return nil
	})
	require.NoError(t, err)
	assert.False(t, hasStoredCredit(t, w, orphan))
}

// TestDisconnectBlockAfterStop delivers a disconnected tip after Wallet.Stop has cleared the chain client, as a
// notification handled during shutdown does. The disconnect is ignored because the wallet is no longer synced, so the
// next start finds the stale tip and rolls it back.
func TestDisconnectBlockAfterStop(t *testing.T) {
	w := testWallet(t)

	orphan := mineCoinbase(t, w, orphanedBranch, forkHeight+1)
	syncManagerTo(t, w, orphanedBranch, forkHeight-2, forkHeight+1)
	setBirthdayBlock(t, w)
	w.SetChainSynced(true)
	w.Stop()
	require.Nil(t, w.ChainClient())

	var err error
	require.NotPanics(t, func() {
		err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.disconnectBlock(tx, blockMeta(orphanedBranch, forkHeight+1))
		})
	})
	require.NoError(t, err)
	require.False(t, w.ChainSynced())

	assert.True(t, hasStoredCredit(t, w, orphan))
	assert.Equal(t, forkHeight+1, w.Manager.SyncedTo().Height)
}

func TestLaggingCachePreservesPendingCoinbaseSpend(t *testing.T) {
	w := testWallet(t)
	client := &chainReadClient{tip: tipHeight}
	w.chainClient = client
	setSyncedTip(t, w, forkHeight-1)
	setSyncedTip(t, w, tipHeight)
	setBirthdayBlock(t, w)
	op := addCredit(t, w, forkHeight, true, 100_000)
	signed := sendTo(t, w, 50_000, 1)
	require.Equal(t, op, signed.TxIn[0].PreviousOutPoint)
	client.tip = forkHeight - 1
	require.Error(t, w.rollbackToChain(client))
	require.Equal(t, tipHeight, w.SyncedTo().Height)
	client.tip = tipHeight
	require.NoError(t, w.rollbackToChain(client))
	rec := txDetails(t, w, signed.TxHash())
	require.NotNil(t, rec)
	require.Equal(t, signed.WitnessHash(), rec.MsgTx.WitnessHash())
	require.Empty(t, eligibleOutputs(t, w, 0, 1))
}

// Older wallets can have an orphan below a canonical reward. Repair must
// replay that reward without forgetting a still valid signed spend.
func TestRepairPreservesPendingCoinbaseSpend(t *testing.T) {
	w := testWallet(t)
	client := &chainReadClient{tip: tipHeight}
	w.chainClient = client
	setSyncedTip(t, w, forkHeight-1)
	setSyncedTip(t, w, tipHeight)
	setBirthdayBlock(t, w)
	orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
	reward := addCredit(t, w, forkHeight+10, true, 100_000)
	signed := sendTo(t, w, 50_000, 1)
	require.Equal(t, reward, signed.TxIn[0].PreviousOutPoint)
	require.NoError(t, w.rollbackToChain(client))
	require.Nil(t, txDetails(t, w, orphan.Hash))
	require.Equal(t, forkHeight-1, w.SyncedTo().Height)
	rec := txDetails(t, w, signed.TxHash())
	require.NotNil(t, rec)
	require.Equal(t, signed.WitnessHash(), rec.MsgTx.WitnessHash())
	require.Equal(t, reward, addCredit(t, w, forkHeight+10, true, 100_000))
	for h := forkHeight; h <= tipHeight; h++ {
		setSyncedTip(t, w, h)
	}
	require.Empty(t, eligibleOutputs(t, w, 0, 1))
}
