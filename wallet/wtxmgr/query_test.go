// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"encoding/binary"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Returns time.Now() with seconds resolution, this is what Store saves.
func timeNow() time.Time {
	return time.Unix(time.Now().Unix(), 0)
}

func makeBlockMeta(height int32) BlockMeta {
	if height == -1 {
		return BlockMeta{Block: Block{Height: -1}}
	}

	b := BlockMeta{
		Block: Block{Height: height},
		Time:  timeNow(),
	}
	// Give it a fake block hash created from the height and time.
	binary.LittleEndian.PutUint32(b.Hash[0:4], uint32(height))
	binary.LittleEndian.PutUint64(b.Hash[4:12], uint64(b.Time.Unix()))
	return b
}

func TestStoreQueries(t *testing.T) {
	t.Parallel()
	s := newScanTestStore(t)
	parent := s.insert(t, "parent", spendOutput(&chainhash.Hash{}, 0, 100e8), nil, nil, nil)
	s.requireAllDetails(t, "parent", nil, scanWant{height: -1})
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.AddCredit(ns, parent, nil, 0, true))
	})
	change := CreditRecord{Amount: 100e8, Change: true}
	s.requireAllDetails(t, "parent", nil, scanWant{height: -1, credits: []CreditRecord{change}})

	child := s.insert(t, "child", spendOutput(&parent.Hash, 0, 40e8, 60e8), nil, []uint32{0}, nil)
	change.Spent = true
	s.requireAllDetails(t, "parent", nil, scanWant{height: -1, credits: []CreditRecord{change}})
	wantChild := scanWant{
		height:  -1,
		credits: []CreditRecord{{Amount: 40e8}},
		debits:  []DebitRecord{{Amount: 100e8}},
	}
	s.requireAllDetails(t, "child", nil, wantChild)

	// Moving the parent to a block must not break its pending child's debit.
	block := makeBlockMeta(100)
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.InsertTx(ns, parent, &block))
	})
	s.requireAllDetails(t, "parent", &block.Block, scanWant{height: 100, credits: []CreditRecord{change}})
	s.requireAllDetails(t, "child", nil, wantChild)
	s.view(t, func(ns walletdb.ReadBucket) {
		missing, err := s.store.TxDetails(ns, &chainhash.Hash{1})
		require.NoError(t, err)
		require.Nil(t, missing)
		// Both transactions exist, but neither is in the requested location.
		missing, err = s.store.UniqueTxDetails(ns, &parent.Hash, nil)
		require.NoError(t, err)
		require.Nil(t, missing)
		missing, err = s.store.UniqueTxDetails(ns, &child.Hash, &block.Block)
		require.NoError(t, err)
		require.Nil(t, missing)
	})
}

func TestTransactionGroups(t *testing.T) {
	t.Parallel()
	s := newScanTestStore(t)
	block := makeBlockMeta(100)
	a := s.insert(t, "a", spendOutput(&chainhash.Hash{}, 0, 100e8), &block, nil, nil)
	b := s.insert(t, "b", spendOutput(&a.Hash, 0, 90e8), &block, nil, nil)
	c := s.insert(t, "c", spendOutput(&b.Hash, 0, 80e8), nil, nil, nil)

	type entry struct {
		hash  chainhash.Hash
		block Block
	}
	groups := func(begin, end int32, stop bool) [][]entry {
		t.Helper()
		var got [][]entry
		s.view(t, func(ns walletdb.ReadBucket) {
			err := s.store.RangeTransactions(ns, begin, end, func(details []TxDetails) (bool, error) {
				var group []entry
				for _, d := range details {
					group = append(group, entry{d.Hash, d.Block.Block})
				}
				got = append(got, group)
				return stop, nil
			})
			require.NoError(t, err)
		})
		return got
	}

	unmined := Block{Height: -1}
	mined := []entry{{a.Hash, block.Block}, {b.Hash, block.Block}}
	pending := []entry{{c.Hash, unmined}}
	require.Equal(t, [][]entry{mined, pending}, groups(0, -1, false))
	require.Equal(t, [][]entry{pending, mined}, groups(-1, 0, false))
	require.Equal(t, [][]entry{mined}, groups(0, -1, true))
	require.Equal(t, [][]entry{pending}, groups(-1, 0, true))

	// Detached transactions form a single pending group, in no promised order.
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.Rollback(ns, block.Height))
	})
	got := groups(0, -1, false)
	require.Len(t, got, 1)
	require.ElementsMatch(t, []entry{{a.Hash, unmined}, {b.Hash, unmined}, {c.Hash, unmined}}, got[0])
}

func TestBlocks(t *testing.T) {
	t.Parallel()

	s, db := testStore(t)

	// Record a transaction in three blocks, inserted out of order, plus an
	// unmined one which must not show up as a block.
	mined := []BlockMeta{makeBlockMeta(105), makeBlockMeta(100), makeBlockMeta(101)}
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		for i, block := range mined {
			rec := txRecord(t, spendOutput(&chainhash.Hash{}, uint32(i), 10e8), timeNow())
			require.NoError(t, s.InsertTx(ns, rec, &block))
		}

		rec := txRecord(t, spendOutput(&chainhash.Hash{}, 99, 10e8), timeNow())
		require.NoError(t, s.InsertTx(ns, rec, nil))
	})

	var blocks []Block
	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		var err error
		blocks, err = s.Blocks(tx.ReadBucket(namespaceKey))

		return err
	})
	require.NoError(t, err)

	want := []Block{mined[1].Block, mined[2].Block, mined[0].Block}
	assert.Equal(t, want, blocks)
}
