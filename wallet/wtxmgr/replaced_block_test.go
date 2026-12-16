// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A block record names one block, and the records of its transactions are keyed by that block. These tests cover a
// transaction mined in a block that replaced the one the store holds at that height, with no rollback in between:
// the store must refuse it, and a rollback must still work on a store in which an earlier release listed the
// transaction under the replaced block.

// Funding pays A and B. S spends the first output of A.
func replacementTxs(t *testing.T) (funding, a, b, spend *creditedTx) {
	t.Helper()
	funding = creditAll(t, spendOutput(&chainhash.Hash{0x99}, 0, 10e8, 20e8))
	a = creditAll(t, spendOutput(&funding.Hash, 0, 4e8, 5e8), 1)
	b = creditAll(t, spendOutput(&funding.Hash, 1, 19e8))
	spend = creditAll(t, spendOutput(&a.Hash, 0, 3e8))
	return
}

// replacementOf returns another block at the height of block.
func replacementOf(block *BlockMeta) *BlockMeta {
	r := *block
	r.Hash[31] ^= 0xff

	return &r
}

// insertUnderRecordedBlock records a transaction as mined in block the way releases before the store
// detached a replaced block did: its hash is appended to the block record the store already holds at that height,
// whichever block that record names, and its record and credits are keyed by block.
func (s *scanTestStore) insertUnderRecordedBlock(t *testing.T, block *BlockMeta, txs ...*creditedTx) {
	t.Helper()

	s.update(t, func(ns walletdb.ReadWriteBucket) {
		for _, tx := range txs {
			rec := tx.TxRecord
			blockKey, blockValue := existsBlockRecord(ns, block.Height)
			require.NotNil(t, blockValue)
			blockValue, err := appendRawBlockRecord(blockValue, &rec.Hash)
			require.NoError(t, err)
			require.NoError(t, putRawBlockRecord(ns, blockKey, blockValue))
			require.NoError(t, putTxRecord(ns, rec, &block.Block))
			require.NoError(t, s.store.updateMinedBalance(ns, rec, block))
			require.NoError(t, s.store.removeDoubleSpends(ns, rec))
			tx.addCredits(t, s.store, ns, block)
		}
	})
}

func rollback(t *testing.T, s *scanTestStore, height int32) {
	t.Helper()

	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.Rollback(ns, height))
	})
}

// TestInsertMinedTxRefusesReplacementBlock records a transaction mined in a block other than the one the store holds
// at that height. The store must refuse it and change nothing, and take it once the caller has rolled back.
func TestInsertMinedTxRefusesReplacementBlock(t *testing.T) {
	t.Parallel()

	funding, a, b, spend := replacementTxs(t)
	first, old, above := makeBlockMeta(100), makeBlockMeta(101), makeBlockMeta(102)
	replacement := replacementOf(&old)

	s := newScanTestStore(t)
	s.insertAt(t, &first, funding)
	s.insertAt(t, &old, a)
	s.insertAt(t, &above, spend)

	// B is new to the store; A was mined in the recorded block as well.
	before := dumpStore(t, s)
	for _, tx := range []*creditedTx{b, a} {
		s.update(t, func(ns walletdb.ReadWriteBucket) {
			require.ErrorIs(t, s.store.InsertTx(ns, tx.TxRecord, replacement), ErrBlockReplaced, tx.Hash)
		})
	}
	require.Equal(t, before, dumpStore(t, s))

	rollback(t, s, old.Height)
	s.insertAt(t, replacement, b, a)

	s.view(t, func(ns walletdb.ReadBucket) {
		_, v := existsBlockRecord(ns, old.Height)
		require.True(t, recordsBlock(v, &replacement.Block), "the block record names the replacement")

		details, err := s.store.TxDetails(ns, &a.Hash)
		require.NoError(t, err)
		assert.Equal(t, replacement.Block, details.Block.Block)

		// S spent an output of A in the block above the replaced one, so the rollback made it unmined again.
		details, err = s.store.TxDetails(ns, &spend.Hash)
		require.NoError(t, err)
		assert.Equal(t, int32(-1), details.Block.Height)
	})

	// The same block again is no replacement.
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.InsertTx(ns, a.TxRecord, replacement))
	})
}

// TestRollbackDetachesDisplacedRecords rolls back a store in which an earlier release recorded transactions of a
// replacement block under the record of the block it replaced: one transaction is listed twice, with a record under
// each block, and one is listed with a record under the replacement only. The rollback must detach them all and
// leave the store as a rollback of a well-formed store does.
func TestRollbackDetachesDisplacedRecords(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		// spent mines S, which spends an output of the transaction listed twice, in the block above.
		spent bool
	}{
		{name: "outputs unspent"},
		{name: "an output spent in the block above", spent: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			funding, a, b, spend := replacementTxs(t)
			first, old, above := makeBlockMeta(100), makeBlockMeta(101), makeBlockMeta(102)
			replacement := replacementOf(&old)

			s := newScanTestStore(t)
			s.insertAt(t, &first, funding)
			s.insertAt(t, &old, a)
			s.insertUnderRecordedBlock(t, replacement, a, b)
			if test.spent {
				s.insertAt(t, &above, spend)
			}
			rollback(t, s, old.Height)

			// The same transactions, unmined, over the funding block.
			want := newScanTestStore(t)
			want.insertAt(t, &first, funding)
			want.insertAt(t, &old, a)
			if test.spent {
				want.insertAt(t, &above, spend)
			}
			rollback(t, want, old.Height)
			want.insertAt(t, nil, b)
			require.Equal(t, dumpStore(t, want), dumpStore(t, s))

			if test.spent {
				s.checkFunds(t, []wire.OutPoint{a.out(1), b.out(0), spend.out(0)}, a.Hash, b.Hash, spend.Hash)
			} else {
				s.checkFunds(t, []wire.OutPoint{a.out(0), a.out(1), b.out(0)}, a.Hash, b.Hash)
			}
		})
	}
}

func TestRollbackTransactionMinedAtTwoHeights(t *testing.T) {
	funding, payment, _, _ := replacementTxs(t)
	first, old, replacement := makeBlockMeta(100), makeBlockMeta(101), makeBlockMeta(102)
	s := newScanTestStore(t)
	s.insertAt(t, &first, funding)
	s.insertAt(t, &old, payment)
	s.insertAt(t, &replacement, payment)
	rollback(t, s, old.Height)
	s.view(t, func(ns walletdb.ReadBucket) {
		key := canonicalOutPoint(&funding.Hash, 0)
		require.Equal(t, []chainhash.Hash{payment.Hash}, fetchUnminedInputSpendTxHashes(ns, key))
		requireStoredBalance(t, ns)
	})
	s.insertAt(t, &replacement, payment)
	s.view(t, func(ns walletdb.ReadBucket) { requireStoredBalance(t, ns) })
}

func TestRollbackKeepsEarlierConfirmation(t *testing.T) {
	funding, payment, _, _ := replacementTxs(t)
	first, kept, orphan := makeBlockMeta(100), makeBlockMeta(101), makeBlockMeta(102)
	s := newScanTestStore(t)
	s.insertAt(t, &first, funding)
	s.insertAt(t, &orphan, payment)
	s.insertAt(t, &kept, payment)
	rollback(t, s, orphan.Height)

	want := newScanTestStore(t)
	want.insertAt(t, &first, funding)
	want.insertAt(t, &kept, payment)
	require.Equal(t, dumpStore(t, want), dumpStore(t, s))
}

func TestRollbackKeepsEarlierParentAndChild(t *testing.T) {
	for _, tc := range []struct {
		name              string
		childFirst        bool
		orphanChildHeight int32
	}{
		{"duplicate parent only", false, 0},
		{"canonical first", true, 102},
		{"orphan first in one block", false, 102},
		{"orphan first in two blocks", false, 103},
	} {
		t.Run(tc.name, func(t *testing.T) {
			funding, payment, _, child := replacementTxs(t)
			first, parentBlock, childBlock := makeBlockMeta(99), makeBlockMeta(100), makeBlockMeta(101)
			orphan, orphanChild := makeBlockMeta(102), makeBlockMeta(tc.orphanChildHeight)
			if tc.orphanChildHeight == orphan.Height {
				orphanChild = orphan
			}
			want := newScanTestStore(t)
			s := newScanTestStore(t)
			for _, store := range []*scanTestStore{want, s} {
				store.insertAt(t, &first, funding)
				store.insertAt(t, &parentBlock, payment)
			}
			want.insertAt(t, &childBlock, child)
			if tc.childFirst {
				s.insertAt(t, &childBlock, child)
			}
			s.insertAt(t, &orphan, payment)
			if tc.orphanChildHeight != 0 {
				s.insertAt(t, &orphanChild, child)
			}
			if !tc.childFirst {
				s.insertAt(t, &childBlock, child)
			}
			rollback(t, s, orphan.Height)
			require.Equal(t, dumpStore(t, want), dumpStore(t, s))

			// The retained debit must still point to the earlier parent credit.
			rollback(t, s, childBlock.Height)
			rollback(t, want, childBlock.Height)
			require.Equal(t, dumpStore(t, want), dumpStore(t, s))
		})
	}
}

func TestRollbackDuplicateReward(t *testing.T) {
	original := makeBlockMeta(100)
	replacement := replacementOf(&original)
	for _, tc := range []struct {
		name string
		kept *BlockMeta
	}{
		{"original wins", &original},
		{"replacement wins", replacement},
		{"neither replayed", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := newScanTestStore(t)
			reward := creditAll(t, newCoinBase(50e8))
			spend := creditAll(t, spendOutput(&reward.Hash, 0, 40e8))
			s.insertAt(t, &original, reward)
			s.insertUnderRecordedBlock(t, replacement, reward)
			s.view(t, func(ns walletdb.ReadBucket) {
				blocks, err := s.store.Blocks(ns)
				require.NoError(t, err)
				require.ElementsMatch(t, []Block{original.Block, replacement.Block}, blocks)
			})
			s.insertAt(t, nil, spend)

			var replay map[int32]chainhash.Hash
			if tc.kept != nil {
				replay = map[int32]chainhash.Hash{original.Height: tc.kept.Hash}
			}
			s.update(t, func(ns walletdb.ReadWriteBucket) {
				require.NoError(t, s.store.RollbackForRescan(ns, original.Height, replay))
				balance, err := fetchMinedBalance(ns)
				require.NoError(t, err)
				require.Zero(t, balance)
			})
			if tc.kept == nil {
				s.checkFunds(t, nil)
				return
			}

			s.insertAt(t, tc.kept, reward)
			s.checkFunds(t, []wire.OutPoint{spend.out(0)}, spend.Hash)
		})
	}
}
