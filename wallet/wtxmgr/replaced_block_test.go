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
// the store must detach the replaced block first, and a rollback must still work on a store in which an earlier
// release listed the transaction under the replaced block.

// replacedBlockWorld returns the transactions of these tests: F funds A and B, and S spends A.
func replacedBlockWorld(t *testing.T) *spenderWorld {
	t.Helper()

	w := newSpenderWorld()
	w.add(t, "F", spendOutput(&chainhash.Hash{0x99}, 0, 10e8, 20e8), []uint32{0, 1}, nil)
	w.add(t, "A", spendOutput(w.hash("F"), 0, 4e8, 5e8), []uint32{0}, []uint32{1})
	w.add(t, "B", spendOutput(w.hash("F"), 1, 19e8), []uint32{0}, nil)
	w.add(t, "S", spendOutput(w.hash("A"), 0, 3e8), []uint32{0}, nil)

	return w
}

// replacementOf returns another block at the height of block.
func replacementOf(block *BlockMeta) *BlockMeta {
	r := *block
	r.Hash[31] ^= 0xff

	return &r
}

// insertAt records the named transaction and its credits, mined in block or unmined if block is nil.
func (w *spenderWorld) insertAt(t *testing.T, s *scanTestStore, block *BlockMeta, names ...string) {
	t.Helper()

	s.update(t, func(ns walletdb.ReadWriteBucket) {
		for _, name := range names {
			rec := w.recs[name]
			require.NoError(t, s.store.InsertTx(ns, rec, block), name)
			w.addCredits(t, s, ns, block, name)
		}
	})
}

func (w *spenderWorld) addCredits(t *testing.T, s *scanTestStore, ns walletdb.ReadWriteBucket, block *BlockMeta,
	name string) {

	t.Helper()

	for _, i := range w.txs[name].credits {
		require.NoError(t, s.store.AddCredit(ns, w.recs[name], block, i, false), name)
	}
	for _, i := range w.txs[name].change {
		require.NoError(t, s.store.AddCredit(ns, w.recs[name], block, i, true), name)
	}
}

// insertUnderRecordedBlock records the named transaction as mined in block the way releases before the store
// detached a replaced block did: its hash is appended to the block record the store already holds at that height,
// whichever block that record names, and its record and credits are keyed by block.
func (w *spenderWorld) insertUnderRecordedBlock(t *testing.T, s *scanTestStore, block *BlockMeta, names ...string) {
	t.Helper()

	s.update(t, func(ns walletdb.ReadWriteBucket) {
		for _, name := range names {
			rec := w.recs[name]
			blockKey, blockValue := existsBlockRecord(ns, block.Height)
			require.NotNil(t, blockValue)
			blockValue, err := appendRawBlockRecord(blockValue, &rec.Hash)
			require.NoError(t, err)
			require.NoError(t, putRawBlockRecord(ns, blockKey, blockValue))
			require.NoError(t, putTxRecord(ns, rec, &block.Block))
			require.NoError(t, s.store.updateMinedBalance(ns, rec, block))
			require.NoError(t, s.store.removeDoubleSpends(ns, rec))
			w.addCredits(t, s, ns, block, name)
		}
	})
}

func rollback(t *testing.T, s *scanTestStore, height int32) {
	t.Helper()

	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.Rollback(ns, height))
	})
}

// TestInsertMinedTxInReplacementBlock records transactions mined in a block that replaced the one the store holds
// at that height. The store must end as if the replaced block and the block above it had been rolled back first.
func TestInsertMinedTxInReplacementBlock(t *testing.T) {
	t.Parallel()

	w := replacedBlockWorld(t)
	old, above := w.block(101), w.block(102)
	replacement := replacementOf(old)

	s := newScanTestStore(t)
	w.insertAt(t, s, w.block(100), "F")
	w.insertAt(t, s, old, "A")
	w.insertAt(t, s, above, "S")
	// B is new to the store; A was mined in the replaced block as well.
	w.insertAt(t, s, replacement, "B", "A")

	want := newScanTestStore(t)
	w.insertAt(t, want, w.block(100), "F")
	w.insertAt(t, want, old, "A")
	w.insertAt(t, want, above, "S")
	rollback(t, want, old.Height)
	w.insertAt(t, want, replacement, "B", "A")
	require.Equal(t, dumpStore(t, want), dumpStore(t, s))

	s.view(t, func(ns walletdb.ReadBucket) {
		_, v := existsBlockRecord(ns, old.Height)
		require.True(t, recordsBlock(v, &replacement.Block), "the block record names the replacement")

		details, err := s.store.TxDetails(ns, w.hash("A"))
		require.NoError(t, err)
		assert.Equal(t, replacement.Block, details.Block.Block)

		// S spent an output of A in the block above the replaced one, so it is unmined again.
		details, err = s.store.TxDetails(ns, w.hash("S"))
		require.NoError(t, err)
		assert.Equal(t, int32(-1), details.Block.Height)
	})

	// The same block again is no replacement: nothing is rolled back.
	before := dumpStore(t, s)
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.InsertTx(ns, w.recs["A"], replacement))
	})
	require.Equal(t, before, dumpStore(t, s))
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

			w := replacedBlockWorld(t)
			old, above := w.block(101), w.block(102)
			replacement := replacementOf(old)

			s := newScanTestStore(t)
			w.insertAt(t, s, w.block(100), "F")
			w.insertAt(t, s, old, "A")
			w.insertUnderRecordedBlock(t, s, replacement, "A", "B")
			if test.spent {
				w.insertAt(t, s, above, "S")
			}
			rollback(t, s, old.Height)

			// The same transactions, unmined, over the funding block.
			want := newScanTestStore(t)
			w.insertAt(t, want, w.block(100), "F")
			w.insertAt(t, want, old, "A")
			if test.spent {
				w.insertAt(t, want, above, "S")
			}
			rollback(t, want, old.Height)
			w.insertAt(t, want, nil, "B")
			require.Equal(t, dumpStore(t, want), dumpStore(t, s))

			s.view(t, func(ns walletdb.ReadBucket) {
				unspent, err := s.store.UnspentOutputs(ns)
				require.NoError(t, err)
				outPoints := make([]wire.OutPoint, 0, len(unspent))
				for _, c := range unspent {
					outPoints = append(outPoints, c.OutPoint)
				}
				wantUnspent := []wire.OutPoint{w.out("A", 1), w.out("B", 0)}
				if test.spent {
					wantUnspent = append(wantUnspent, w.out("S", 0))
				} else {
					wantUnspent = append(wantUnspent, w.out("A", 0))
				}
				assert.ElementsMatch(t, wantUnspent, outPoints)
			})
		})
	}
}
