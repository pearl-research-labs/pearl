// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/spv/headerfs"
	"github.com/pearl-research-labs/pearl/wallet/chain"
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
	branch      byte
	tip         int32
	genesisHash *chainhash.Hash

	blockHashCalls int
}

var _ chainConn = (*reorgChainConn)(nil)

func (c *reorgChainConn) GetBestBlock() (*chainhash.Hash, int32, error) {
	hash := branchHash(c.branch, c.tip)

	return &hash, c.tip, nil
}

func (c *reorgChainConn) GetBlockHash(height int64) (*chainhash.Hash, error) {
	c.blockHashCalls++
	if height > int64(c.tip) {
		return nil, fmt.Errorf("block height %d is above the chain tip %d", height, c.tip)
	}
	if height == 0 && c.genesisHash != nil {
		hash := *c.genesisHash

		return &hash, nil
	}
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

	return mineCoinbaseTo(t, w, branch, height, []byte{txscript.OP_TRUE})
}

// mineCoinbaseTo records a coinbase paying pkScript in the block at the given height on the given branch.
func mineCoinbaseTo(t *testing.T, w *Wallet, branch byte, height int32, pkScript []byte) wire.OutPoint {
	t.Helper()

	return mineCoinbaseInBlock(t, w, blockMeta(branch, height), branch, pkScript)
}

// mineCoinbaseInBlock records a coinbase paying pkScript in the exact block metadata provided.
func mineCoinbaseInBlock(t *testing.T, w *Wallet, block wtxmgr.BlockMeta, tag byte, pkScript []byte) wire.OutPoint {
	t.Helper()

	coinbase := &wire.MsgTx{
		TxIn: []*wire.TxIn{{
			PreviousOutPoint: wire.OutPoint{Index: math.MaxUint32},
			SignatureScript:  []byte{tag, byte(block.Height >> 8), byte(block.Height)},
		}},
		TxOut: []*wire.TxOut{wire.NewTxOut(5_000_000_000, pkScript)},
	}
	rec, err := wtxmgr.NewTxRecordFromMsgTx(coinbase, block.Time)
	require.NoError(t, err)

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

// appendLegacyCoinbase writes a coinbase into the transaction store's buckets in the legacy same-height corruption
// shape: the block record at height keeps its original hash with the new transaction hash appended, while the
// transaction record, credit, and unspent entry are filed under the replacement block hash.
func appendLegacyCoinbase(t *testing.T, w *Wallet, branch byte, height int32) wire.OutPoint {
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

		var blockKey [4]byte
		binary.BigEndian.PutUint32(blockKey[:], uint32(height))
		blocksBucket := ns.NestedReadWriteBucket([]byte("b"))
		blockVal := blocksBucket.Get(blockKey[:])
		require.GreaterOrEqual(t, len(blockVal), 44)

		updated := make([]byte, len(blockVal)+len(rec.Hash))
		copy(updated, blockVal)
		copy(updated[len(blockVal):], rec.Hash[:])
		binary.BigEndian.PutUint32(updated[40:44], binary.BigEndian.Uint32(updated[40:44])+1)
		if err := blocksBucket.Put(blockKey[:], updated); err != nil {
			return err
		}

		var recKey [68]byte
		copy(recKey[:32], rec.Hash[:])
		binary.BigEndian.PutUint32(recKey[32:36], uint32(height))
		copy(recKey[36:68], block.Hash[:])

		recVal := make([]byte, 8+len(rec.SerializedTx))
		binary.BigEndian.PutUint64(recVal[:8], uint64(rec.Received.Unix()))
		copy(recVal[8:], rec.SerializedTx)
		if err := ns.NestedReadWriteBucket([]byte("t")).Put(recKey[:], recVal); err != nil {
			return err
		}

		return w.TxStore.AddCredit(ns, rec, &block, 0, false)
	})
	require.NoError(t, err)

	return wire.OutPoint{Hash: rec.Hash, Index: 0}
}

type nilHashChainClient struct {
	*reorgChainClient
	nilHeight int64
}

func (c *nilHashChainClient) GetBlockHash(height int64) (*chainhash.Hash, error) {
	if height == c.nilHeight {
		return nil, nil //nolint:nilnil // Exercises nil-hash error handling.
	}

	return c.reorgChainClient.GetBlockHash(height)
}

type nilHashChainConn struct {
	*reorgChainConn
	nilHeight int64
}

func (c *nilHashChainConn) GetBlockHash(height int64) (*chainhash.Hash, error) {
	if height == c.nilHeight {
		return nil, nil //nolint:nilnil // Exercises nil-hash error handling.
	}

	return c.reorgChainConn.GetBlockHash(height)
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

	_, bestHeight, err := conn.GetBestBlock()
	require.NoError(t, err)

	height, err := lowestStaleBlockHeight(conn, blocks, bestHeight)
	require.NoError(t, err)

	return height
}

func txDetails(t *testing.T, w *Wallet, hash chainhash.Hash) *wtxmgr.TxDetails {
	t.Helper()

	details, err := UnstableAPI(w).TxDetails(&hash)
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
		name: "record above the chain tip is unverified",
		records: []record{
			{sharedBranch, forkHeight - 10},
			{canonicalBranch, tipHeight + 5},
		},
		tip:       tipHeight,
		wantCalls: 1,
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
			w, cleanup := testWallet(t)
			defer cleanup()

			for _, rec := range tt.records {
				mineCoinbase(t, w, rec.branch, rec.height)
			}

			conn := &reorgChainConn{branch: canonicalBranch, tip: tt.tip}

			assert.Equal(t, tt.wantHeight, lowestStaleHeight(t, w, conn))
			assert.Equal(t, tt.wantCalls, conn.blockHashCalls)
		})
	}
}

// TestRollbackToChainOrphanedCoinbase covers the reported failure: a coinbase
// from an orphaned block survives in the store while the address manager has
// long since been advanced over the canonical branch.
func TestRollbackToChainOrphanedCoinbase(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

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
	w, cleanup := testWallet(t)
	defer cleanup()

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
	w, cleanup := testWallet(t)
	defer cleanup()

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
	w, cleanup := testWallet(t)
	defer cleanup()

	coinbase := mineCoinbase(t, w, canonicalBranch, forkHeight+10)
	syncManagerTo(t, w, canonicalBranch, forkHeight, tipHeight)
	setBirthdayBlock(t, w)

	conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
	require.NoError(t, w.rollbackToChain(conn))

	assert.True(t, hasStoredCredit(t, w, coinbase))
	assert.Equal(t, tipHeight, w.Manager.SyncedTo().Height)
}

// TestRollbackToChainStaleManager is a regression test for the pre-existing
// repair path, where the address manager itself holds the stale hashes.
func TestRollbackToChainStaleManager(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	coinbase := mineCoinbase(t, w, canonicalBranch, forkHeight+10)
	syncManagerTo(t, w, orphanedBranch, forkHeight-1, forkHeight+20)
	setBirthdayBlock(t, w)

	conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
	require.NoError(t, w.rollbackToChain(conn))

	assert.False(t, hasStoredCredit(t, w, coinbase))
	assert.Equal(t, forkHeight-1, w.Manager.SyncedTo().Height)
}

// TestRollbackToChainRepairsLegacySameHeightBlock ensures startup rollback repairs a store whose block record at
// forkHeight still holds an orphaned block header with a replacement block's transaction appended to it.
func TestRollbackToChainRepairsLegacySameHeightBlock(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
	canonical := appendLegacyCoinbase(t, w, canonicalBranch, forkHeight)
	syncManagerTo(t, w, canonicalBranch, forkHeight, tipHeight)
	setBirthdayBlock(t, w)

	conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
	require.NoError(t, w.rollbackToChain(conn))

	assert.False(t, hasStoredCredit(t, w, orphan))
	assert.False(t, hasStoredCredit(t, w, canonical))
	assert.Nil(t, txDetails(t, w, orphan.Hash))
	assert.Nil(t, txDetails(t, w, canonical.Hash))
	assert.Equal(t, forkHeight-1, w.Manager.SyncedTo().Height)
	assert.Equal(t, branchHash(sharedBranch, forkHeight-1), w.Manager.SyncedTo().Hash)

	bal, err := w.CalculateBalance(1)
	require.NoError(t, err)
	assert.Zero(t, bal)

	replayed := mineCoinbase(t, w, canonicalBranch, forkHeight)
	assert.Equal(t, canonical, replayed)
	assert.True(t, hasStoredCredit(t, w, replayed))
	assert.Zero(t, lowestStaleHeight(t, w, conn))

	syncManagerTo(t, w, canonicalBranch, forkHeight, tipHeight)
	bal, err = w.CalculateBalance(1)
	require.NoError(t, err)
	assert.Equal(t, btcutil.Amount(5_000_000_000), bal)
}

// TestRollbackToChainAboveTip ensures a wallet synced past the tip of a shorter chain rewinds to the fork point instead
// of failing on the heights that chain does not have.
func TestRollbackToChainAboveTip(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	coinbase := mineCoinbase(t, w, orphanedBranch, forkHeight+10)
	syncManagerTo(t, w, orphanedBranch, forkHeight-1, forkHeight+20)
	setBirthdayBlock(t, w)

	conn := &reorgChainConn{branch: canonicalBranch, tip: forkHeight + 5}
	require.NoError(t, w.rollbackToChain(conn))

	assert.False(t, hasStoredCredit(t, w, coinbase))
	assert.Nil(t, txDetails(t, w, coinbase.Hash))
	assert.Equal(t, forkHeight-1, w.Manager.SyncedTo().Height)
	assert.Equal(t, branchHash(sharedBranch, forkHeight-1), w.Manager.SyncedTo().Hash)
}

// TestRollbackToChainLaggingBackend ensures a backend that is behind the wallet, but agrees with it at the heights it
// has, fails the sync instead of rolling back blocks it has not reached yet.
func TestRollbackToChainLaggingBackend(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	coinbase := mineCoinbase(t, w, canonicalBranch, forkHeight+10)
	syncManagerTo(t, w, canonicalBranch, forkHeight-1, forkHeight+20)
	setBirthdayBlock(t, w)

	conn := &reorgChainConn{branch: canonicalBranch, tip: forkHeight + 5}
	require.ErrorIs(t, w.rollbackToChain(conn), errChainBehindWallet)

	assert.True(t, hasStoredCredit(t, w, coinbase))
	assert.Equal(t, forkHeight+20, w.Manager.SyncedTo().Height)
}

// TestRollbackToChainUnverifiableAboveTip ensures a wallet whose block hashes no longer reach down to the chain's tip
// keeps its history, as nothing then shows where the two diverge.
func TestRollbackToChainUnverifiableAboveTip(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	coinbase := mineCoinbase(t, w, orphanedBranch, forkHeight+10)
	syncManagerTo(t, w, orphanedBranch, forkHeight+20, forkHeight+20)
	setBirthdayBlock(t, w)

	conn := &reorgChainConn{branch: canonicalBranch, tip: forkHeight + 5}
	require.Error(t, w.rollbackToChain(conn))

	assert.True(t, hasStoredCredit(t, w, coinbase))
	assert.Equal(t, forkHeight+20, w.Manager.SyncedTo().Height)
}

// TestRollbackToChainFirstRecordedBlockReorged ensures an offline reorg through the earliest block recorded in the
// address manager rewinds below it instead of failing with ErrBlockNotFound at height-1.
func TestRollbackToChainFirstRecordedBlockReorged(t *testing.T) {
	tests := []struct {
		name          string
		firstRecorded int32
		syncedTo      int32
		coinbaseAt    int32
		wantBranch    byte
	}{{
		name:          "single block offline reorg",
		firstRecorded: forkHeight,
		syncedTo:      forkHeight,
		coinbaseAt:    forkHeight,
		wantBranch:    sharedBranch,
	}, {
		name:          "multi block offline reorg from first recorded block",
		firstRecorded: forkHeight,
		syncedTo:      forkHeight + 2,
		coinbaseAt:    forkHeight + 1,
		wantBranch:    sharedBranch,
	}, {
		name:          "deeper fork rewinds to canonical branch",
		firstRecorded: forkHeight + 1,
		syncedTo:      forkHeight + 2,
		coinbaseAt:    forkHeight + 1,
		wantBranch:    canonicalBranch,
	}}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w, cleanup := testWallet(t)
			defer cleanup()

			orphan := mineCoinbase(t, w, orphanedBranch, tt.coinbaseAt)
			syncManagerTo(t, w, orphanedBranch, tt.firstRecorded, tt.syncedTo)
			err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
				ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

				return w.Manager.SetBirthdayBlock(ns, waddrmgr.BlockStamp{
					Height:    tt.firstRecorded,
					Hash:      branchHash(orphanedBranch, tt.firstRecorded),
					Timestamp: branchTime(tt.firstRecorded),
				}, true)
			})
			require.NoError(t, err)

			conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
			require.NoError(t, w.rollbackToChain(conn))

			wantTarget := tt.firstRecorded - 1
			assert.False(t, hasStoredCredit(t, w, orphan))
			assert.Nil(t, txDetails(t, w, orphan.Hash))
			assert.Equal(t, wantTarget, w.Manager.SyncedTo().Height)
			assert.Equal(t, branchHash(tt.wantBranch, wantTarget), w.Manager.SyncedTo().Hash)

			err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
				birthday, verified, err := w.Manager.BirthdayBlock(tx.ReadBucket(waddrmgrNamespaceKey))
				require.NoError(t, err)
				assert.Equal(t, wantTarget, birthday.Height)
				assert.Equal(t, branchHash(tt.wantBranch, wantTarget), birthday.Hash)
				assert.True(t, verified)

				return nil
			})
			require.NoError(t, err)

			err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
				return w.connectBlock(tx, blockMeta(canonicalBranch, tt.firstRecorded))
			})
			require.NoError(t, err)
			assert.Equal(t, tt.firstRecorded, w.Manager.SyncedTo().Height)
		})
	}

	rejectCases := []struct {
		name       string
		syncedTo   int32
		coinbaseAt int32
		birthday   waddrmgr.BlockStamp
		verified   bool
	}{{
		name:       "gap above birthday fails rollback",
		syncedTo:   forkHeight + 1,
		coinbaseAt: forkHeight + 1,
		birthday: waddrmgr.BlockStamp{
			Height:    forkHeight - 1,
			Hash:      branchHash(sharedBranch, forkHeight-1),
			Timestamp: branchTime(forkHeight - 1),
		},
		verified: true,
	}, {
		name:       "block below forward-moved birthday fails rollback",
		syncedTo:   forkHeight + 1,
		coinbaseAt: forkHeight,
		birthday: waddrmgr.BlockStamp{
			Height:    forkHeight + 1,
			Hash:      branchHash(orphanedBranch, forkHeight+1),
			Timestamp: branchTime(forkHeight + 1),
		},
		verified: true,
	}, {
		name:       "unverified birthday fails rollback",
		syncedTo:   forkHeight,
		coinbaseAt: forkHeight,
		birthday: waddrmgr.BlockStamp{
			Height:    forkHeight,
			Hash:      branchHash(orphanedBranch, forkHeight),
			Timestamp: branchTime(forkHeight),
		},
		verified: false,
	}, {
		name:       "birthday hash mismatch fails rollback",
		syncedTo:   forkHeight,
		coinbaseAt: forkHeight,
		birthday: waddrmgr.BlockStamp{
			Height:    forkHeight,
			Hash:      branchHash(canonicalBranch, forkHeight),
			Timestamp: branchTime(forkHeight),
		},
		verified: true,
	}, {
		name:       "birthday height mismatch fails rollback",
		syncedTo:   forkHeight,
		coinbaseAt: forkHeight,
		birthday: waddrmgr.BlockStamp{
			Height:    forkHeight - 1,
			Hash:      branchHash(orphanedBranch, forkHeight),
			Timestamp: branchTime(forkHeight - 1),
		},
		verified: true,
	}}

	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			w, cleanup := testWallet(t)
			defer cleanup()

			orphan := mineCoinbase(t, w, orphanedBranch, tc.coinbaseAt)
			syncManagerTo(t, w, orphanedBranch, forkHeight, tc.syncedTo)
			err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
				ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

				return w.Manager.SetBirthdayBlock(ns, tc.birthday, tc.verified)
			})
			require.NoError(t, err)

			conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
			err = w.rollbackToChain(conn)
			var mgrErr waddrmgr.ManagerError
			require.ErrorAs(t, err, &mgrErr)
			assert.Equal(t, waddrmgr.ErrBlockNotFound, mgrErr.ErrorCode)

			assert.True(t, hasStoredCredit(t, w, orphan))
			assert.NotNil(t, txDetails(t, w, orphan.Hash))
			assert.Equal(t, tc.syncedTo, w.Manager.SyncedTo().Height)
			assert.Equal(t, branchHash(orphanedBranch, tc.syncedTo), w.Manager.SyncedTo().Hash)
		})
	}

	t.Run("genesis mismatch fails rollback", func(t *testing.T) {
		w, cleanup := testWallet(t)
		defer cleanup()

		orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
		syncManagerTo(t, w, orphanedBranch, forkHeight, forkHeight)
		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

			return w.Manager.SetBirthdayBlock(ns, waddrmgr.BlockStamp{
				Height:    forkHeight,
				Hash:      branchHash(orphanedBranch, forkHeight),
				Timestamp: branchTime(forkHeight),
			}, true)
		})
		require.NoError(t, err)

		otherGenesis := chainhash.Hash{0xde, 0xad}
		conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight, genesisHash: &otherGenesis}
		err = w.rollbackToChain(conn)
		var mgrErr waddrmgr.ManagerError
		require.ErrorAs(t, err, &mgrErr)
		assert.Equal(t, waddrmgr.ErrBlockNotFound, mgrErr.ErrorCode)

		assert.True(t, hasStoredCredit(t, w, orphan))
		assert.NotNil(t, txDetails(t, w, orphan.Hash))
		assert.Equal(t, forkHeight, w.Manager.SyncedTo().Height)
		assert.Equal(t, branchHash(orphanedBranch, forkHeight), w.Manager.SyncedTo().Hash)
	})

	t.Run("missing birthday fails rollback", func(t *testing.T) {
		w, cleanup := testWallet(t)
		defer cleanup()

		orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
		syncManagerTo(t, w, orphanedBranch, forkHeight, forkHeight)

		conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
		err := w.rollbackToChain(conn)
		var mgrErr waddrmgr.ManagerError
		require.ErrorAs(t, err, &mgrErr)
		assert.Equal(t, waddrmgr.ErrBirthdayBlockNotSet, mgrErr.ErrorCode)

		assert.True(t, hasStoredCredit(t, w, orphan))
		assert.Equal(t, forkHeight, w.Manager.SyncedTo().Height)
		assert.Equal(t, branchHash(orphanedBranch, forkHeight), w.Manager.SyncedTo().Hash)
	})

	t.Run("nil genesis hash fails rollback", func(t *testing.T) {
		w, cleanup := testWallet(t)
		defer cleanup()

		orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
		syncManagerTo(t, w, orphanedBranch, forkHeight, forkHeight)
		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

			return w.Manager.SetBirthdayBlock(ns, waddrmgr.BlockStamp{
				Height:    forkHeight,
				Hash:      branchHash(orphanedBranch, forkHeight),
				Timestamp: branchTime(forkHeight),
			}, true)
		})
		require.NoError(t, err)

		conn := &nilHashChainConn{
			reorgChainConn: &reorgChainConn{branch: canonicalBranch, tip: tipHeight},
			nilHeight:      0,
		}
		err = w.rollbackToChain(conn)
		require.Error(t, err)
		assert.True(t, hasStoredCredit(t, w, orphan))
		assert.Equal(t, forkHeight, w.Manager.SyncedTo().Height)
	})
}

// TestReconcileWithChainBeforeRecovery ensures a stale block above the wallet's sync point is rolled back before
// recovery records the chain's block at that height, which the store would otherwise reject.
func TestReconcileWithChainBeforeRecovery(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	// Recovery reads the address of every stored credit, so the stale coinbase pays the wallet.
	addr, err := w.NewAddress(waddrmgr.DefaultAccountNum, waddrmgr.KeyScopeBIP0086)
	require.NoError(t, err)
	pkScript, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)

	stale := mineCoinbaseTo(t, w, orphanedBranch, forkHeight+1, pkScript)
	syncManagerTo(t, w, canonicalBranch, forkHeight-1, forkHeight)
	setBirthdayBlock(t, w)

	var recovered *wire.MsgTx
	client := &reorgChainClient{
		mockChainClient: &mockChainClient{
			getBestBlockHeight: forkHeight + 1,
			getBlockHeader:     &wire.BlockHeader{Timestamp: branchTime(forkHeight + 1)},
			filterBlocksFunc: func(req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
				if recovered != nil {
					return nil, nil //nolint:nilnil
				}

				response, _, _, tx, err := newRecoveryTestResponse(req, waddrmgr.KeyScopeBIP0086, 1000)
				recovered = tx

				return response, err
			},
		},
		blockHashes: map[int64]chainhash.Hash{
			int64(forkHeight):     branchHash(canonicalBranch, forkHeight),
			int64(forkHeight + 1): branchHash(canonicalBranch, forkHeight+1),
		},
	}
	w.chainClient = client

	require.NoError(t, w.reconcileWithChain(client, testBirthdayStamp()))

	assert.False(t, hasStoredCredit(t, w, stale))
	require.NotNil(t, recovered)
	details := txDetails(t, w, recovered.TxHash())
	require.NotNil(t, details)
	assert.Equal(t, branchHash(canonicalBranch, forkHeight+1), details.Block.Hash)
}

// TestDisconnectBlockNotChainSynced ensures a disconnect that arrives before the wallet is chain synced still rolls the
// block back, so its orphaned coinbase does not stay in the balance.
func TestDisconnectBlockNotChainSynced(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
	syncManagerTo(t, w, orphanedBranch, forkHeight-1, forkHeight)
	w.SetChainSynced(false)
	w.chainClient = &reorgChainClient{
		mockChainClient: &mockChainClient{
			getBestBlockHeight: tipHeight,
			getBlockHeader:     &wire.BlockHeader{Timestamp: branchTime(forkHeight - 1)},
		},
		blockHashes: map[int64]chainhash.Hash{
			int64(forkHeight): branchHash(canonicalBranch, forkHeight),
		},
	}

	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.disconnectBlock(tx, blockMeta(orphanedBranch, forkHeight))
	})
	require.NoError(t, err)

	assert.False(t, hasStoredCredit(t, w, orphan))
	assert.Nil(t, txDetails(t, w, orphan.Hash))
	assert.Equal(t, forkHeight-1, w.Manager.SyncedTo().Height)
	assert.Equal(t, branchHash(sharedBranch, forkHeight-1), w.Manager.SyncedTo().Hash)
}

// TestDisconnectBlockPrunedAncestors ensures disconnecting an orphaned branch rewinds the manager to a block whose
// ancestors it has already pruned, and leaves none of the branch's hashes above the new tip.
func TestDisconnectBlockPrunedAncestors(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
	syncManagerTo(t, w, orphanedBranch, forkHeight-1, forkHeight+1)
	setBirthdayBlock(t, w)
	w.chainClient = &reorgChainClient{
		mockChainClient: &mockChainClient{
			getBestBlockHeight: tipHeight,
			getBlockHeader:     &wire.BlockHeader{Timestamp: branchTime(forkHeight - 1)},
		},
		blockHashes: map[int64]chainhash.Hash{
			int64(forkHeight):     branchHash(canonicalBranch, forkHeight),
			int64(forkHeight + 1): branchHash(canonicalBranch, forkHeight+1),
		},
	}

	for height := forkHeight + 1; height >= forkHeight; height-- {
		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.disconnectBlock(tx, blockMeta(orphanedBranch, height))
		})
		require.NoError(t, err, "disconnect at height %d", height)
	}

	assert.False(t, hasStoredCredit(t, w, orphan))
	assert.Equal(t, waddrmgr.BlockStamp{
		Height:    forkHeight - 1,
		Hash:      branchHash(sharedBranch, forkHeight-1),
		Timestamp: branchTime(forkHeight - 1),
	}, w.Manager.SyncedTo())

	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		for height := forkHeight; height <= forkHeight+1; height++ {
			_, err := w.Manager.BlockHash(ns, height)
			assert.True(t, waddrmgr.IsError(err, waddrmgr.ErrBlockNotFound), "hash left at height %d", height)
		}

		return nil
	})
	require.NoError(t, err)
}

// TestDisconnectBlockStillOnChain ensures a disconnect of a block the backend still has leaves the manager in place, as
// the next connect needs the hashes a rewind would discard.
func TestDisconnectBlockStillOnChain(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	syncManagerTo(t, w, canonicalBranch, forkHeight-1, forkHeight+1)
	setBirthdayBlock(t, w)
	w.chainClient = &reorgChainClient{
		mockChainClient: &mockChainClient{
			getBestBlockHeight: tipHeight,
			getBlockHeader:     &wire.BlockHeader{Timestamp: branchTime(forkHeight)},
		},
		blockHashes: map[int64]chainhash.Hash{
			int64(forkHeight + 1): branchHash(canonicalBranch, forkHeight+1),
		},
	}

	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.disconnectBlock(tx, blockMeta(canonicalBranch, forkHeight+1))
	})
	require.NoError(t, err)
	assert.Equal(t, forkHeight+1, w.Manager.SyncedTo().Height)

	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.connectBlock(tx, blockMeta(canonicalBranch, forkHeight+2))
	})
	require.NoError(t, err)
	assert.Equal(t, forkHeight+2, w.Manager.SyncedTo().Height)
}

// TestDisconnectBlockStillOnChainLaggingBackend ensures a disconnect for a block the backend still has keeps the
// history above that backend's tip, which it has not reached yet.
func TestDisconnectBlockStillOnChainLaggingBackend(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	disconnected := mineCoinbase(t, w, canonicalBranch, forkHeight+1)
	aboveTip := mineCoinbase(t, w, canonicalBranch, forkHeight+2)
	syncManagerTo(t, w, canonicalBranch, forkHeight-1, forkHeight+2)
	setBirthdayBlock(t, w)
	w.chainClient = &reorgChainClient{
		mockChainClient: &mockChainClient{
			getBestBlockHeight: forkHeight + 1,
			getBlockHeader:     &wire.BlockHeader{Timestamp: branchTime(forkHeight)},
		},
		blockHashes: map[int64]chainhash.Hash{
			int64(forkHeight + 1): branchHash(canonicalBranch, forkHeight+1),
		},
	}

	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.disconnectBlock(tx, blockMeta(canonicalBranch, forkHeight+1))
	})
	require.NoError(t, err)

	assert.True(t, hasStoredCredit(t, w, disconnected))
	assert.True(t, hasStoredCredit(t, w, aboveTip))
	assert.Equal(t, forkHeight+2, w.Manager.SyncedTo().Height)
}

// TestDisconnectBlockAboveReportedTip ensures a disconnect for a block the backend still has is ignored even when the
// block is above the backend's reported tip, as an SPV backend reports its lagging filter-header tip.
func TestDisconnectBlockAboveReportedTip(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	coinbase := mineCoinbase(t, w, canonicalBranch, forkHeight+1)
	syncManagerTo(t, w, canonicalBranch, forkHeight-1, forkHeight+1)
	setBirthdayBlock(t, w)
	w.chainClient = &reorgChainClient{
		mockChainClient: &mockChainClient{
			getBestBlockHeight: forkHeight - 1,
			getBlockHeader:     &wire.BlockHeader{Timestamp: branchTime(forkHeight)},
		},
		blockHashes: map[int64]chainhash.Hash{
			int64(forkHeight + 1): branchHash(canonicalBranch, forkHeight+1),
		},
	}

	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.disconnectBlock(tx, blockMeta(canonicalBranch, forkHeight+1))
	})
	require.NoError(t, err)

	assert.True(t, hasStoredCredit(t, w, coinbase))
	assert.Equal(t, forkHeight+1, w.Manager.SyncedTo().Height)
}

// TestDisconnectBlockWithoutChainClient ensures a disconnect handled after Stop has cleared the chain client fails
// without touching the wallet's history, rather than crashing the wallet.
func TestDisconnectBlockWithoutChainClient(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()

	coinbase := mineCoinbase(t, w, orphanedBranch, forkHeight+1)
	syncManagerTo(t, w, orphanedBranch, forkHeight-1, forkHeight+1)
	setBirthdayBlock(t, w)
	w.chainClient = nil

	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.disconnectBlock(tx, blockMeta(orphanedBranch, forkHeight+1))
	})
	require.Error(t, err)

	assert.True(t, hasStoredCredit(t, w, coinbase))
	assert.Equal(t, forkHeight+1, w.Manager.SyncedTo().Height)
}

// TestDisconnectFirstRecordedBlock covers disconnecting the earliest block the address manager recorded, where height-1
// is absent from the manager's block-hash history.
func TestDisconnectFirstRecordedBlock(t *testing.T) {
	setBirthdayAt := func(t *testing.T, w *Wallet, branch byte, height int32) {
		t.Helper()

		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

			return w.Manager.SetBirthdayBlock(ns, waddrmgr.BlockStamp{
				Height:    height,
				Hash:      branchHash(branch, height),
				Timestamp: branchTime(height),
			}, true)
		})
		require.NoError(t, err)
	}

	assertBirthdayAt := func(t *testing.T, w *Wallet, branch byte, height int32) {
		t.Helper()

		err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
			ns := tx.ReadBucket(waddrmgrNamespaceKey)
			birthday, verified, err := w.Manager.BirthdayBlock(ns)
			require.NoError(t, err)
			assert.Equal(t, height, birthday.Height)
			assert.Equal(t, branchHash(branch, height), birthday.Hash)
			assert.True(t, verified)

			return nil
		})
		require.NoError(t, err)
	}

	chainedHeader := func(branch byte, height int32, prev chainhash.Hash) (*wire.BlockHeader, wtxmgr.BlockMeta) {
		hdr := &wire.BlockHeader{
			Version:    int32(branch),
			PrevBlock:  prev,
			MerkleRoot: chainhash.Hash{branch, byte(height >> 8), byte(height)},
			Timestamp:  branchTime(height),
		}
		meta := wtxmgr.BlockMeta{
			Block: wtxmgr.Block{
				Hash:   hdr.BlockHash(),
				Height: height,
			},
			Time: hdr.Timestamp,
		}

		return hdr, meta
	}

	syncManagerBlock := func(t *testing.T, w *Wallet, block wtxmgr.BlockMeta) {
		t.Helper()

		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

			return w.Manager.SetSyncedTo(ns, &waddrmgr.BlockStamp{
				Height:    block.Height,
				Hash:      block.Hash,
				Timestamp: block.Time,
			})
		})
		require.NoError(t, err)
	}

	setBirthdayMeta := func(t *testing.T, w *Wallet, block wtxmgr.BlockMeta) {
		t.Helper()

		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

			return w.Manager.SetBirthdayBlock(ns, waddrmgr.BlockStamp{
				Height:    block.Height,
				Hash:      block.Hash,
				Timestamp: block.Time,
			}, true)
		})
		require.NoError(t, err)
	}

	assertBirthdayMeta := func(t *testing.T, w *Wallet, want wtxmgr.BlockMeta) {
		t.Helper()

		err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
			ns := tx.ReadBucket(waddrmgrNamespaceKey)
			birthday, verified, err := w.Manager.BirthdayBlock(ns)
			require.NoError(t, err)
			assert.Equal(t, want.Height, birthday.Height)
			assert.Equal(t, want.Hash, birthday.Hash)
			assert.True(t, verified)

			return nil
		})
		require.NoError(t, err)
	}

	t.Run("single block reorg", func(t *testing.T) {
		w, cleanup := testWallet(t)
		defer cleanup()

		parentHdr, parentBlock := chainedHeader(sharedBranch, forkHeight-1, branchHash(sharedBranch, forkHeight-2))
		orphanHdr, orphanBlock := chainedHeader(orphanedBranch, forkHeight, parentBlock.Hash)
		_, canonicalBlock := chainedHeader(canonicalBranch, forkHeight, parentBlock.Hash)

		orphan := mineCoinbaseInBlock(t, w, orphanBlock, orphanedBranch, []byte{txscript.OP_TRUE})
		syncManagerBlock(t, w, orphanBlock)
		setBirthdayMeta(t, w, orphanBlock)

		headers := map[chainhash.Hash]*wire.BlockHeader{
			orphanBlock.Hash: orphanHdr,
			parentBlock.Hash: parentHdr,
		}
		w.chainClient = &reorgChainClient{
			mockChainClient: &mockChainClient{getBestBlockHeight: tipHeight},
			blockHashes: map[int64]chainhash.Hash{
				int64(forkHeight - 1): parentBlock.Hash,
				int64(forkHeight):     canonicalBlock.Hash,
			},
			headerFunc: func(hash *chainhash.Hash) (*wire.BlockHeader, error) {
				header, ok := headers[*hash]
				if !ok {
					return nil, fmt.Errorf("missing header %v: %w", hash, errReorgBackend)
				}

				return header, nil
			},
		}

		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.disconnectBlock(tx, orphanBlock)
		})
		require.NoError(t, err)

		assert.False(t, hasStoredCredit(t, w, orphan))
		assert.Nil(t, txDetails(t, w, orphan.Hash))
		assert.Equal(t, waddrmgr.BlockStamp{
			Height:    parentBlock.Height,
			Hash:      parentBlock.Hash,
			Timestamp: parentBlock.Time,
		}, w.Manager.SyncedTo())
		assertBirthdayMeta(t, w, parentBlock)

		err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.connectBlock(tx, canonicalBlock)
		})
		require.NoError(t, err)
		assert.Equal(t, canonicalBlock.Height, w.Manager.SyncedTo().Height)
		assert.Equal(t, canonicalBlock.Hash, w.Manager.SyncedTo().Hash)
	})

	t.Run("multi block reorg uses prev block", func(t *testing.T) {
		w, cleanup := testWallet(t)
		defer cleanup()

		parentHdr, parentBlock := chainedHeader(sharedBranch, forkHeight-1, branchHash(sharedBranch, forkHeight-2))
		orphanForkHdr, orphanForkBlock := chainedHeader(orphanedBranch, forkHeight, parentBlock.Hash)
		orphanTipHdr, orphanTipBlock := chainedHeader(orphanedBranch, forkHeight+1, orphanForkBlock.Hash)
		_, canonicalForkBlock := chainedHeader(canonicalBranch, forkHeight, parentBlock.Hash)
		_, canonicalTipBlock := chainedHeader(canonicalBranch, forkHeight+1, canonicalForkBlock.Hash)

		orphanFork := mineCoinbaseInBlock(t, w, orphanForkBlock, orphanedBranch, []byte{txscript.OP_TRUE})
		orphanTip := mineCoinbaseInBlock(t, w, orphanTipBlock, orphanedBranch, []byte{txscript.OP_TRUE})
		syncManagerBlock(t, w, orphanTipBlock)
		setBirthdayMeta(t, w, orphanTipBlock)

		headers := map[chainhash.Hash]*wire.BlockHeader{
			orphanTipBlock.Hash:  orphanTipHdr,
			orphanForkBlock.Hash: orphanForkHdr,
			parentBlock.Hash:     parentHdr,
		}
		w.chainClient = &reorgChainClient{
			mockChainClient: &mockChainClient{getBestBlockHeight: tipHeight},
			blockHashes: map[int64]chainhash.Hash{
				int64(forkHeight - 1): parentBlock.Hash,
				int64(forkHeight):     canonicalForkBlock.Hash,
				int64(forkHeight + 1): canonicalTipBlock.Hash,
			},
			headerFunc: func(hash *chainhash.Hash) (*wire.BlockHeader, error) {
				header, ok := headers[*hash]
				if !ok {
					return nil, fmt.Errorf("missing header %v: %w", hash, errReorgBackend)
				}

				return header, nil
			},
		}

		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.disconnectBlock(tx, orphanTipBlock)
		})
		require.NoError(t, err)
		assert.False(t, hasStoredCredit(t, w, orphanTip))
		assert.Equal(t, waddrmgr.BlockStamp{
			Height:    orphanForkBlock.Height,
			Hash:      orphanForkBlock.Hash,
			Timestamp: orphanForkBlock.Time,
		}, w.Manager.SyncedTo())

		err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.disconnectBlock(tx, orphanForkBlock)
		})
		require.NoError(t, err)
		assert.False(t, hasStoredCredit(t, w, orphanFork))
		assert.Equal(t, waddrmgr.BlockStamp{
			Height:    parentBlock.Height,
			Hash:      parentBlock.Hash,
			Timestamp: parentBlock.Time,
		}, w.Manager.SyncedTo())
		assertBirthdayMeta(t, w, parentBlock)

		for _, block := range []wtxmgr.BlockMeta{canonicalForkBlock, canonicalTipBlock} {
			err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
				return w.connectBlock(tx, block)
			})
			require.NoError(t, err, "connect at height %d", block.Height)
		}

		assert.Equal(t, canonicalTipBlock.Height, w.Manager.SyncedTo().Height)
		assert.Equal(t, canonicalTipBlock.Hash, w.Manager.SyncedTo().Hash)
	})

	notFoundShapes := []struct {
		name string
		err  error
	}{{
		name: "rpc",
		err: &btcjson.RPCError{
			Code:    btcjson.ErrRPCBlockNotFound,
			Message: "Block not found",
		},
	}, {
		name: "spv",
		err:  headerfs.ErrHashNotFound,
	}}
	for _, shape := range notFoundShapes {
		t.Run("header unavailable falls back to height ("+shape.name+")", func(t *testing.T) {
			w, cleanup := testWallet(t)
			defer cleanup()

			orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
			syncManagerTo(t, w, orphanedBranch, forkHeight, forkHeight)
			setBirthdayAt(t, w, orphanedBranch, forkHeight)

			w.chainClient = &reorgChainClient{
				mockChainClient: &mockChainClient{getBestBlockHeight: tipHeight},
				blockHashes: map[int64]chainhash.Hash{
					int64(forkHeight - 1): branchHash(sharedBranch, forkHeight-1),
					int64(forkHeight):     branchHash(canonicalBranch, forkHeight),
				},
				headerFunc: func(hash *chainhash.Hash) (*wire.BlockHeader, error) {
					if *hash == branchHash(sharedBranch, forkHeight-1) {
						return &wire.BlockHeader{
							PrevBlock: branchHash(sharedBranch, forkHeight-2),
							Timestamp: branchTime(forkHeight - 1),
						}, nil
					}

					return nil, shape.err
				},
			}

			err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
				return w.disconnectBlock(tx, blockMeta(orphanedBranch, forkHeight))
			})
			require.NoError(t, err)

			assert.False(t, hasStoredCredit(t, w, orphan))
			assert.Equal(t, waddrmgr.BlockStamp{
				Height:    forkHeight - 1,
				Hash:      branchHash(sharedBranch, forkHeight-1),
				Timestamp: branchTime(forkHeight - 1),
			}, w.Manager.SyncedTo())
			assertBirthdayAt(t, w, sharedBranch, forkHeight-1)

			err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
				return w.connectBlock(tx, blockMeta(canonicalBranch, forkHeight))
			})
			require.NoError(t, err)
			assert.Equal(t, forkHeight, w.Manager.SyncedTo().Height)
		})
	}

	t.Run("prev block succeeds above birthday", func(t *testing.T) {
		w, cleanup := testWallet(t)
		defer cleanup()

		parentHdr, parentBlock := chainedHeader(sharedBranch, forkHeight-1, branchHash(sharedBranch, forkHeight-2))
		orphanHdr, orphanBlock := chainedHeader(orphanedBranch, forkHeight, parentBlock.Hash)
		_, canonicalBlock := chainedHeader(canonicalBranch, forkHeight, parentBlock.Hash)

		orphan := mineCoinbaseInBlock(t, w, orphanBlock, orphanedBranch, []byte{txscript.OP_TRUE})
		syncManagerBlock(t, w, orphanBlock)
		setBirthdayAt(t, w, sharedBranch, forkHeight-10)

		headers := map[chainhash.Hash]*wire.BlockHeader{
			orphanBlock.Hash: orphanHdr,
			parentBlock.Hash: parentHdr,
		}
		w.chainClient = &reorgChainClient{
			mockChainClient: &mockChainClient{getBestBlockHeight: tipHeight},
			blockHashes: map[int64]chainhash.Hash{
				int64(forkHeight - 1): parentBlock.Hash,
				int64(forkHeight):     canonicalBlock.Hash,
			},
			headerFunc: func(hash *chainhash.Hash) (*wire.BlockHeader, error) {
				header, ok := headers[*hash]
				if !ok {
					return nil, fmt.Errorf("missing header %v: %w", hash, errReorgBackend)
				}

				return header, nil
			},
		}

		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.disconnectBlock(tx, orphanBlock)
		})
		require.NoError(t, err)

		assert.False(t, hasStoredCredit(t, w, orphan))
		assert.Equal(t, parentBlock.Height, w.Manager.SyncedTo().Height)
		assert.Equal(t, parentBlock.Hash, w.Manager.SyncedTo().Hash)
		assertBirthdayAt(t, w, sharedBranch, forkHeight-10)
	})

	t.Run("mismatched header fails disconnect", func(t *testing.T) {
		w, cleanup := testWallet(t)
		defer cleanup()

		parentHdr, parentBlock := chainedHeader(sharedBranch, forkHeight-1, branchHash(sharedBranch, forkHeight-2))
		_, orphanBlock := chainedHeader(orphanedBranch, forkHeight, parentBlock.Hash)
		wrongParentHdr, wrongParentBlock := chainedHeader(
			canonicalBranch, forkHeight-1, branchHash(sharedBranch, forkHeight-2),
		)
		wrongHdr, canonicalBlock := chainedHeader(canonicalBranch, forkHeight, wrongParentBlock.Hash)

		orphan := mineCoinbaseInBlock(t, w, orphanBlock, orphanedBranch, []byte{txscript.OP_TRUE})
		syncManagerBlock(t, w, orphanBlock)
		setBirthdayMeta(t, w, orphanBlock)

		w.chainClient = &reorgChainClient{
			mockChainClient: &mockChainClient{getBestBlockHeight: tipHeight},
			blockHashes: map[int64]chainhash.Hash{
				int64(forkHeight - 1): parentBlock.Hash,
				int64(forkHeight):     canonicalBlock.Hash,
			},
			headerFunc: func(hash *chainhash.Hash) (*wire.BlockHeader, error) {
				switch *hash {
				case orphanBlock.Hash:
					return wrongHdr, nil
				case parentBlock.Hash:
					return parentHdr, nil
				case wrongParentBlock.Hash:
					return wrongParentHdr, nil
				default:
					return nil, fmt.Errorf("missing header %v: %w", hash, errReorgBackend)
				}
			},
		}

		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.disconnectBlock(tx, orphanBlock)
		})
		require.ErrorContains(t, err, "does not match requested block")

		assert.True(t, hasStoredCredit(t, w, orphan))
		assert.NotNil(t, txDetails(t, w, orphan.Hash))
		assert.Equal(t, waddrmgr.BlockStamp{
			Height:    orphanBlock.Height,
			Hash:      orphanBlock.Hash,
			Timestamp: orphanBlock.Time,
		}, w.Manager.SyncedTo())
		assertBirthdayMeta(t, w, orphanBlock)
	})

	t.Run("nil fallback hash fails disconnect", func(t *testing.T) {
		w, cleanup := testWallet(t)
		defer cleanup()

		orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
		syncManagerTo(t, w, orphanedBranch, forkHeight, forkHeight)
		setBirthdayAt(t, w, orphanedBranch, forkHeight)

		w.chainClient = &nilHashChainClient{
			reorgChainClient: &reorgChainClient{
				mockChainClient: &mockChainClient{getBestBlockHeight: tipHeight},
				blockHashes: map[int64]chainhash.Hash{
					int64(forkHeight): branchHash(canonicalBranch, forkHeight),
				},
				headerFunc: func(*chainhash.Hash) (*wire.BlockHeader, error) {
					return nil, headerfs.ErrHashNotFound
				},
			},
			nilHeight: int64(forkHeight - 1),
		}

		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.disconnectBlock(tx, blockMeta(orphanedBranch, forkHeight))
		})
		require.Error(t, err)
		assert.True(t, hasStoredCredit(t, w, orphan))
		assert.Equal(t, forkHeight, w.Manager.SyncedTo().Height)
		assertBirthdayAt(t, w, orphanedBranch, forkHeight)
	})

	fallbackRejectCases := []struct {
		name     string
		syncedTo int32
		birthday waddrmgr.BlockStamp
		verified bool
	}{{
		name:     "above birthday",
		syncedTo: forkHeight,
		birthday: waddrmgr.BlockStamp{
			Height:    forkHeight - 1,
			Hash:      branchHash(sharedBranch, forkHeight-1),
			Timestamp: branchTime(forkHeight - 1),
		},
		verified: true,
	}, {
		name:     "below forward-moved birthday",
		syncedTo: forkHeight + 1,
		birthday: waddrmgr.BlockStamp{
			Height:    forkHeight + 1,
			Hash:      branchHash(orphanedBranch, forkHeight+1),
			Timestamp: branchTime(forkHeight + 1),
		},
		verified: true,
	}, {
		name:     "unverified birthday",
		syncedTo: forkHeight,
		birthday: waddrmgr.BlockStamp{
			Height:    forkHeight,
			Hash:      branchHash(orphanedBranch, forkHeight),
			Timestamp: branchTime(forkHeight),
		},
		verified: false,
	}, {
		name:     "birthday hash mismatch",
		syncedTo: forkHeight,
		birthday: waddrmgr.BlockStamp{
			Height:    forkHeight,
			Hash:      branchHash(canonicalBranch, forkHeight),
			Timestamp: branchTime(forkHeight),
		},
		verified: true,
	}}

	for _, tc := range fallbackRejectCases {
		for _, shape := range notFoundShapes {
			t.Run("header unavailable "+tc.name+" fails ("+shape.name+")", func(t *testing.T) {
				w, cleanup := testWallet(t)
				defer cleanup()

				orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
				syncManagerTo(t, w, orphanedBranch, forkHeight, tc.syncedTo)
				err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
					ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

					return w.Manager.SetBirthdayBlock(ns, tc.birthday, tc.verified)
				})
				require.NoError(t, err)

				w.chainClient = &reorgChainClient{
					mockChainClient: &mockChainClient{getBestBlockHeight: tipHeight},
					blockHashes: map[int64]chainhash.Hash{
						int64(forkHeight - 1): branchHash(sharedBranch, forkHeight-1),
						int64(forkHeight):     branchHash(canonicalBranch, forkHeight),
					},
					headerFunc: func(hash *chainhash.Hash) (*wire.BlockHeader, error) {
						if *hash == branchHash(sharedBranch, forkHeight-1) {
							return &wire.BlockHeader{
								PrevBlock: branchHash(sharedBranch, forkHeight-2),
								Timestamp: branchTime(forkHeight - 1),
							}, nil
						}

						return nil, shape.err
					},
				}

				err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
					return w.disconnectBlock(tx, blockMeta(orphanedBranch, forkHeight))
				})
				require.ErrorIs(t, err, shape.err)

				assert.True(t, hasStoredCredit(t, w, orphan))
				assert.NotNil(t, txDetails(t, w, orphan.Hash))
				assert.Equal(t, waddrmgr.BlockStamp{
					Height:    tc.syncedTo,
					Hash:      branchHash(orphanedBranch, tc.syncedTo),
					Timestamp: branchTime(tc.syncedTo),
				}, w.Manager.SyncedTo())

				err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
					birthday, verified, err := w.Manager.BirthdayBlock(tx.ReadBucket(waddrmgrNamespaceKey))
					require.NoError(t, err)
					assert.Equal(t, tc.birthday.Height, birthday.Height)
					assert.Equal(t, tc.birthday.Hash, birthday.Hash)
					assert.Equal(t, tc.verified, verified)

					return nil
				})
				require.NoError(t, err)
			})
		}
	}

	t.Run("header unavailable without birthday fails", func(t *testing.T) {
		w, cleanup := testWallet(t)
		defer cleanup()

		orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
		syncManagerTo(t, w, orphanedBranch, forkHeight, forkHeight)

		w.chainClient = &reorgChainClient{
			mockChainClient: &mockChainClient{getBestBlockHeight: tipHeight},
			blockHashes: map[int64]chainhash.Hash{
				int64(forkHeight - 1): branchHash(sharedBranch, forkHeight-1),
				int64(forkHeight):     branchHash(canonicalBranch, forkHeight),
			},
			headerFunc: func(hash *chainhash.Hash) (*wire.BlockHeader, error) {
				if *hash == branchHash(sharedBranch, forkHeight-1) {
					return &wire.BlockHeader{
						PrevBlock: branchHash(sharedBranch, forkHeight-2),
						Timestamp: branchTime(forkHeight - 1),
					}, nil
				}

				return nil, headerfs.ErrHashNotFound
			},
		}

		err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.disconnectBlock(tx, blockMeta(orphanedBranch, forkHeight))
		})
		var mgrErr waddrmgr.ManagerError
		require.ErrorAs(t, err, &mgrErr)
		assert.Equal(t, waddrmgr.ErrBirthdayBlockNotSet, mgrErr.ErrorCode)

		assert.True(t, hasStoredCredit(t, w, orphan))
		assert.NotNil(t, txDetails(t, w, orphan.Hash))
		assert.Equal(t, forkHeight, w.Manager.SyncedTo().Height)
		assert.Equal(t, branchHash(orphanedBranch, forkHeight), w.Manager.SyncedTo().Hash)
	})

	headerErrCases := []struct {
		name    string
		err     error
		wantErr error
	}{{
		name:    "header transport error fails disconnect",
		err:     fmt.Errorf("header lookup: %w", errReorgBackend),
		wantErr: errReorgBackend,
	}, {
		name:    "header rpc internal error fails disconnect",
		err:     btcjson.ErrRPCInternal,
		wantErr: btcjson.ErrRPCInternal,
	}, {
		name:    "header flat-file error fails disconnect",
		err:     neutrinoHeaderStoreError(t),
		wantErr: neutrinoHeaderStoreError(t),
	}}

	for _, tc := range headerErrCases {
		t.Run(tc.name, func(t *testing.T) {
			w, cleanup := testWallet(t)
			defer cleanup()

			orphan := mineCoinbase(t, w, orphanedBranch, forkHeight)
			syncManagerTo(t, w, orphanedBranch, forkHeight, forkHeight)
			setBirthdayAt(t, w, orphanedBranch, forkHeight)

			w.chainClient = &reorgChainClient{
				mockChainClient: &mockChainClient{getBestBlockHeight: tipHeight},
				blockHashes: map[int64]chainhash.Hash{
					int64(forkHeight - 1): branchHash(sharedBranch, forkHeight-1),
					int64(forkHeight):     branchHash(canonicalBranch, forkHeight),
				},
				headerFunc: func(hash *chainhash.Hash) (*wire.BlockHeader, error) {
					if *hash == branchHash(sharedBranch, forkHeight-1) {
						return &wire.BlockHeader{
							PrevBlock: branchHash(sharedBranch, forkHeight-2),
							Timestamp: branchTime(forkHeight - 1),
						}, nil
					}

					return nil, tc.err
				},
			}

			err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
				return w.disconnectBlock(tx, blockMeta(orphanedBranch, forkHeight))
			})
			require.ErrorIs(t, err, tc.wantErr)

			assert.True(t, hasStoredCredit(t, w, orphan))
			assert.NotNil(t, txDetails(t, w, orphan.Hash))
			assert.Equal(t, waddrmgr.BlockStamp{
				Height:    forkHeight,
				Hash:      branchHash(orphanedBranch, forkHeight),
				Timestamp: branchTime(forkHeight),
			}, w.Manager.SyncedTo())
			assertBirthdayAt(t, w, orphanedBranch, forkHeight)
		})
	}

	t.Run("height zero ignored", func(t *testing.T) {
		w, cleanup := testWallet(t)
		defer cleanup()

		credit := mineCoinbase(t, w, sharedBranch, 1)
		w.chainClient = &reorgChainClient{
			mockChainClient: &mockChainClient{getBestBlockHeight: tipHeight},
			blockHashes: map[int64]chainhash.Hash{
				0: {0xff},
			},
			headerFunc: func(hash *chainhash.Hash) (*wire.BlockHeader, error) {
				t.Fatalf("unexpected GetBlockHeader call for %v", hash)

				return nil, errReorgBackend
			},
		}

		genesis := blockMeta(sharedBranch, 0)
		err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
			stamp, err := w.disconnectedBlockStamp(tx.ReadBucket(waddrmgrNamespaceKey), &genesis.Block)
			require.NoError(t, err)
			assert.Nil(t, stamp)

			return nil
		})
		require.NoError(t, err)

		err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			return w.disconnectBlock(tx, genesis)
		})
		require.NoError(t, err)
		assert.True(t, hasStoredCredit(t, w, credit))
		assert.Equal(t, int32(0), w.Manager.SyncedTo().Height)
		assert.Equal(t, *chaincfg.TestNetParams.GenesisHash, w.Manager.SyncedTo().Hash)
	})
}
