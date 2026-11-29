// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"bytes"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// siblingBlock returns a block that competes with b for its height.
func siblingBlock(b BlockMeta) BlockMeta {
	b.Hash[0] ^= 0xff
	b.Time = b.Time.Add(time.Minute)

	return b
}

// insertAppendedMinedTx records a mined transaction the way earlier versions did when a different block was already
// recorded at its height: it joins that block's record while its own record is filed under the new block.
func insertAppendedMinedTx(t *testing.T, s *Store, ns walletdb.ReadWriteBucket, msgTx *wire.MsgTx, block *BlockMeta) {
	t.Helper()

	rec, err := NewTxRecordFromMsgTx(msgTx, block.Time)
	require.NoError(t, err)

	blockKey, blockValue := existsBlockRecord(ns, block.Height)
	blockValue, err = appendRawBlockRecord(blockValue, &rec.Hash)
	require.NoError(t, err)
	require.NoError(t, putRawBlockRecord(ns, blockKey, blockValue))
	require.NoError(t, putTxRecord(ns, rec, &block.Block))
	require.NoError(t, s.updateMinedBalance(ns, rec, block))
	require.NoError(t, s.AddCredit(ns, rec, block, 0, false))
}

// TestRollbackRepairsAppendedBlockRecord ensures a store that earlier versions corrupted can still be rolled back, so
// that the sync which finds the orphaned block is not stuck on it, and takes the canonical block afterwards.
func TestRollbackRepairsAppendedBlockRecord(t *testing.T) {
	t.Parallel()

	s, db, err := testStore(t)
	require.NoError(t, err)
	defer db.Close()

	orphaned := makeBlockMeta(100)
	canonical := siblingBlock(orphaned)
	deposit := spendOutput(&chainhash.Hash{1}, 0, 10e8)
	depositHash := deposit.TxHash()

	insertConfirmedCredit(t, s, db, deposit, 0, &orphaned)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		insertAppendedMinedTx(t, s, ns, deposit, &canonical)

		require.NoError(t, s.Rollback(ns, orphaned.Height))

		blocks, err := s.Blocks(ns)
		require.NoError(t, err)
		assert.Empty(t, blocks)

		details, err := s.TxDetails(ns, &depositHash)
		require.NoError(t, err)
		require.NotNil(t, details)
		assert.EqualValues(t, -1, details.Block.Height)

		minedBalance, err := fetchMinedBalance(ns)
		require.NoError(t, err)
		assert.Zero(t, minedBalance)
	})

	insertConfirmedCredit(t, s, db, deposit, 0, &canonical)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		blocks, err := s.Blocks(ns)
		require.NoError(t, err)
		assert.Equal(t, []Block{canonical.Block}, blocks)

		details, err := s.UniqueTxDetails(ns, &depositHash, &canonical.Block)
		require.NoError(t, err)
		require.NotNil(t, details)
		assert.Equal(t, canonical, details.Block)

		assertBalance(t, s, ns, true, canonical.Height, 10e8)
	})
}

// TestRollbackDetachesTransactionRecordedTwice covers a transaction recorded under a block the chain dropped and again
// under the block that mined it next, so that its output is credited under both. Rolling both back must leave none of
// it in the mined balance.
func TestRollbackDetachesTransactionRecordedTwice(t *testing.T) {
	t.Parallel()

	s, db, err := testStore(t)
	require.NoError(t, err)
	defer db.Close()

	stale := makeBlockMeta(100)
	next := makeBlockMeta(101)
	deposit := spendOutput(&chainhash.Hash{1}, 0, 10e8)

	insertConfirmedCredit(t, s, db, deposit, 0, &stale)
	insertConfirmedCredit(t, s, db, deposit, 0, &next)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.Rollback(ns, stale.Height))

		minedBalance, err := fetchMinedBalance(ns)
		require.NoError(t, err)
		assert.Zero(t, minedBalance)
	})

	insertConfirmedCredit(t, s, db, deposit, 0, &next)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		assertBalance(t, s, ns, true, next.Height, 10e8)
	})
}

// TestRollbackRepairsAppendedSpend ensures the debit of a transaction filed under the replacing block is undone, so the
// credit it spent is unspent again until the transaction is mined anew.
func TestRollbackRepairsAppendedSpend(t *testing.T) {
	t.Parallel()

	s, db, err := testStore(t)
	require.NoError(t, err)
	defer db.Close()

	funding := makeBlockMeta(99)
	orphaned := makeBlockMeta(100)
	canonical := siblingBlock(orphaned)

	fundingTx := spendOutput(&chainhash.Hash{9}, 0, 5e8)
	fundingHash := fundingTx.TxHash()
	spend := spendOutput(&fundingHash, 0, 4e8)

	insertConfirmedCredit(t, s, db, fundingTx, 0, &funding)
	insertConfirmedCredit(t, s, db, spendOutput(&chainhash.Hash{1}, 0, 10e8), 0, &orphaned)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		insertAppendedMinedTx(t, s, ns, spend, &canonical)

		require.NoError(t, s.Rollback(ns, orphaned.Height))

		minedBalance, err := fetchMinedBalance(ns)
		require.NoError(t, err)
		assert.Equal(t, btcutil.Amount(5e8), minedBalance)
	})

	insertConfirmedCredit(t, s, db, spend, 0, &canonical)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		assertBalance(t, s, ns, true, canonical.Height, 4e8)
	})
}

// TestRollbackRepairsAppendedCoinbase ensures a replacement coinbase filed under a sibling block hash is detached
// cleanly along with any unmined spend of its output, while conflicting inserts at that height stay rejected.
func TestRollbackRepairsAppendedCoinbase(t *testing.T) {
	t.Parallel()

	s, db, err := testStore(t)
	require.NoError(t, err)
	defer db.Close()

	orphaned := makeBlockMeta(100)
	canonical := siblingBlock(orphaned)

	oldCoinbase := newCoinBase(50e8)
	oldCoinbase.TxIn[0].SignatureScript = []byte{1}
	oldCoinbaseHash := oldCoinbase.TxHash()

	newCoinbase := newCoinBase(50e8)
	newCoinbase.TxIn[0].SignatureScript = []byte{2}
	newCoinbaseHash := newCoinbase.TxHash()

	unminedSpend := spendOutput(&newCoinbaseHash, 0, 49e8)
	unminedSpendHash := unminedSpend.TxHash()

	insertConfirmedCredit(t, s, db, oldCoinbase, 0, &orphaned)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		insertAppendedMinedTx(t, s, ns, newCoinbase, &canonical)

		spendRec, err := NewTxRecordFromMsgTx(unminedSpend, canonical.Time)
		require.NoError(t, err)
		require.NoError(t, s.InsertTx(ns, spendRec, nil))
		require.NoError(t, s.AddCredit(ns, spendRec, nil, 0, false))

		// Conflicting inserts at the occupied height remain rejected until the height is rolled back.
		otherRec, err := NewTxRecordFromMsgTx(spendOutput(&chainhash.Hash{3}, 0, 1e8), canonical.Time)
		require.NoError(t, err)
		var storeErr Error
		require.ErrorAs(t, s.InsertTx(ns, otherRec, &canonical), &storeErr)
		assert.Equal(t, ErrInput, storeErr.Code)

		require.NoError(t, s.Rollback(ns, orphaned.Height))

		blocks, err := s.Blocks(ns)
		require.NoError(t, err)
		assert.Empty(t, blocks)

		minedBalance, err := fetchMinedBalance(ns)
		require.NoError(t, err)
		assert.Zero(t, minedBalance)

		utxos, err := s.UnspentOutputs(ns)
		require.NoError(t, err)
		assert.Empty(t, utxos)

		for _, hash := range []*chainhash.Hash{&oldCoinbaseHash, &newCoinbaseHash, &unminedSpendHash} {
			details, err := s.TxDetails(ns, hash)
			require.NoError(t, err)
			assert.Nil(t, details)
		}
	})

	insertConfirmedCredit(t, s, db, newCoinbase, 0, &canonical)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		matureHeight := canonical.Height + int32(s.chainParams.CoinbaseMaturity)
		assertBalance(t, s, ns, true, matureHeight, 50e8)
	})
}

// TestRollbackRepairsDuplicateCoinbase covers the same coinbase txid recorded under two block hashes at one height so
// its output is credited twice while the unspent index tracks only one copy. Rolling back must clear both credits from
// the mined balance rather than relying on the single unspent index entry.
func TestRollbackRepairsDuplicateCoinbase(t *testing.T) {
	t.Parallel()

	s, db, err := testStore(t)
	require.NoError(t, err)
	defer db.Close()

	orphaned := makeBlockMeta(100)
	canonical := siblingBlock(orphaned)

	coinbase := newCoinBase(50e8)
	coinbaseHash := coinbase.TxHash()

	insertConfirmedCredit(t, s, db, coinbase, 0, &orphaned)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		insertAppendedMinedTx(t, s, ns, coinbase, &canonical)

		require.NoError(t, s.Rollback(ns, orphaned.Height))

		blocks, err := s.Blocks(ns)
		require.NoError(t, err)
		assert.Empty(t, blocks)

		minedBalance, err := fetchMinedBalance(ns)
		require.NoError(t, err)
		assert.Zero(t, minedBalance)

		utxos, err := s.UnspentOutputs(ns)
		require.NoError(t, err)
		assert.Empty(t, utxos)

		assert.Nil(t, existsRawUnspent(ns, canonicalOutPoint(&coinbaseHash, 0)))

		details, err := s.TxDetails(ns, &coinbaseHash)
		require.NoError(t, err)
		assert.Nil(t, details)
	})

	insertConfirmedCredit(t, s, db, coinbase, 0, &canonical)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		matureHeight := canonical.Height + int32(s.chainParams.CoinbaseMaturity)
		assertBalance(t, s, ns, true, matureHeight, 50e8)
	})
}

// TestRollbackRepairsAppendedCreditSpentAbove covers a duplicate credit whose first copy was spent by a higher block
// before the sibling copy was appended. Rolling back from the lower height unspends the first copy and redirects the
// unspent index back to it before both copies are detached.
func TestRollbackRepairsAppendedCreditSpentAbove(t *testing.T) {
	t.Parallel()

	s, db, err := testStore(t)
	require.NoError(t, err)
	defer db.Close()

	orphaned := makeBlockMeta(100)
	orphanedChild := makeBlockMeta(101)
	canonical := siblingBlock(orphaned)
	canonicalChild := siblingBlock(orphanedChild)

	deposit := spendOutput(&chainhash.Hash{1}, 0, 10e8)
	depositHash := deposit.TxHash()
	spend := spendOutput(&depositHash, 0, 9e8)
	spendHash := spend.TxHash()

	insertConfirmedCredit(t, s, db, deposit, 0, &orphaned)
	insertConfirmedCredit(t, s, db, spend, 0, &orphanedChild)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		insertAppendedMinedTx(t, s, ns, deposit, &canonical)

		require.NoError(t, s.Rollback(ns, orphaned.Height))

		blocks, err := s.Blocks(ns)
		require.NoError(t, err)
		assert.Empty(t, blocks)

		minedBalance, err := fetchMinedBalance(ns)
		require.NoError(t, err)
		assert.Zero(t, minedBalance)
		assertBalance(t, s, ns, true, orphanedChild.Height, 0)

		assert.Nil(t, existsRawUnspent(ns, canonicalOutPoint(&depositHash, 0)))
		assert.Nil(t, existsRawUnspent(ns, canonicalOutPoint(&spendHash, 0)))
	})

	insertConfirmedCredit(t, s, db, deposit, 0, &canonical)
	insertConfirmedCredit(t, s, db, spend, 0, &canonicalChild)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		assertBalance(t, s, ns, true, canonicalChild.Height, 9e8)
	})
}

// TestRollbackKeepsSurvivingCreditUnspent ensures a partial rollback that detaches one copy of a duplicate credit does
// not delete an unspent index entry pointing to another copy at an earlier surviving block.
func TestRollbackKeepsSurvivingCreditUnspent(t *testing.T) {
	t.Parallel()

	s, db, err := testStore(t)
	require.NoError(t, err)
	defer db.Close()

	earlier := makeBlockMeta(99)
	orphaned := makeBlockMeta(100)
	canonical := siblingBlock(orphaned)

	coinbase := newCoinBase(50e8)
	coinbaseHash := coinbase.TxHash()
	coinbaseOutPoint := wire.OutPoint{Hash: coinbaseHash, Index: 0}
	spend := spendOutput(&coinbaseHash, 0, 49e8)
	matureHeight := earlier.Height + int32(s.chainParams.CoinbaseMaturity)

	insertConfirmedCredit(t, s, db, coinbase, 0, &earlier)
	insertConfirmedCredit(t, s, db, spend, 0, &orphaned)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		// Appending after spend leaves spend first in height 100's block record, so rollback unspends the height 99
		// credit and redirects the unspent index to it before detaching this sibling copy.
		insertAppendedMinedTx(t, s, ns, coinbase, &canonical)

		require.NoError(t, s.Rollback(ns, orphaned.Height))

		blocks, err := s.Blocks(ns)
		require.NoError(t, err)
		assert.Equal(t, []Block{earlier.Block}, blocks)

		assert.Equal(
			t,
			keyCredit(&coinbaseHash, 0, &earlier.Block),
			existsRawUnspent(ns, canonicalOutPoint(&coinbaseHash, 0)),
		)

		utxos, err := s.UnspentOutputs(ns)
		require.NoError(t, err)
		require.Len(t, utxos, 1)
		assert.Equal(t, coinbaseOutPoint, utxos[0].OutPoint)
		assert.Equal(t, earlier.Block, utxos[0].Block)
		assert.Equal(t, btcutil.Amount(50e8), utxos[0].Amount)

		minedBalance, err := fetchMinedBalance(ns)
		require.NoError(t, err)
		assert.Equal(t, btcutil.Amount(50e8), minedBalance)
		assertBalance(t, s, ns, true, matureHeight, 50e8)
		assertBalance(t, s, ns, false, matureHeight, 50e8)
	})

	respend := spendOutput(&coinbaseHash, 0, 48e8)
	respendHash := respend.TxHash()
	insertConfirmedCredit(t, s, db, respend, 0, &canonical)
	commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
		minedBalance, err := fetchMinedBalance(ns)
		require.NoError(t, err)
		assert.Equal(t, btcutil.Amount(48e8), minedBalance)
		assertBalance(t, s, ns, true, matureHeight, 48e8)
		assertUtxos(t, s, ns, []wire.OutPoint{{Hash: respendHash, Index: 0}})
		assert.Nil(t, existsRawUnspent(ns, canonicalOutPoint(&coinbaseHash, 0)))
	})
}

// TestRollbackFailsWithoutListedTxRecord ensures a transaction that a block record lists but the store has no record of
// at that height is still reported, as only records filed under another block at the same height are repaired.
func TestRollbackFailsWithoutListedTxRecord(t *testing.T) {
	t.Parallel()

	t.Run("missing record", func(t *testing.T) {
		t.Parallel()

		s, db, err := testStore(t)
		require.NoError(t, err)
		defer db.Close()

		block := makeBlockMeta(100)
		txA := spendOutput(&chainhash.Hash{1}, 0, 10e8)
		txB := spendOutput(&chainhash.Hash{2}, 0, 5e8)
		deposit, other := txA, txB
		aHash, bHash := txA.TxHash(), txB.TxHash()
		if bytes.Compare(aHash[:], bHash[:]) > 0 {
			deposit, other = txB, txA
		}
		depositHash, otherHash := deposit.TxHash(), other.TxHash()

		// Listing other after deposit keeps a record with a greater tx hash at the same height in bucketTxRecords when
		// deposit is looked up, so Cursor.Seek returns that key rather than nil.
		insertConfirmedCredit(t, s, db, deposit, 0, &block)
		insertConfirmedCredit(t, s, db, other, 0, &block)

		commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
			require.NoError(t, deleteTxRecord(ns, &depositHash, &block.Block))

			var storeErr Error
			require.ErrorAs(t, s.Rollback(ns, block.Height), &storeErr)
			assert.Equal(t, ErrData, storeErr.Code)

			_, otherRec := existsTxRecord(ns, &otherHash, &block.Block)
			assert.NotNil(t, otherRec)
			assert.Nil(t, existsRawUnmined(ns, depositHash[:]))
		})
	})

	t.Run("record at another height is not matched", func(t *testing.T) {
		t.Parallel()

		s, db, err := testStore(t)
		require.NoError(t, err)
		defer db.Close()

		earlier := makeBlockMeta(99)
		block := makeBlockMeta(100)
		later := makeBlockMeta(101)
		deposit := spendOutput(&chainhash.Hash{1}, 0, 10e8)
		insertConfirmedCredit(t, s, db, deposit, 0, &earlier)
		insertConfirmedCredit(t, s, db, deposit, 0, &block)

		commitDBTx(t, s, db, func(ns walletdb.ReadWriteBucket) {
			hash := deposit.TxHash()
			require.NoError(t, deleteTxRecord(ns, &hash, &block.Block))

			// Rollback walks blocks from highest to lowest, so a block record at height 101 would be detached before
			// height 100 is checked. Seeding only the tx record places a matching tx hash after the sought height
			// prefix so Cursor.Seek returns it.
			laterRec, err := NewTxRecordFromMsgTx(deposit, later.Time)
			require.NoError(t, err)
			require.NoError(t, putTxRecord(ns, laterRec, &later.Block))

			var storeErr Error
			require.ErrorAs(t, s.Rollback(ns, block.Height), &storeErr)
			assert.Equal(t, ErrData, storeErr.Code)

			_, earlierRec := existsTxRecord(ns, &hash, &earlier.Block)
			assert.NotNil(t, earlierRec)
			_, seededLaterRec := existsTxRecord(ns, &hash, &later.Block)
			assert.NotNil(t, seededLaterRec)
		})
	})
}
