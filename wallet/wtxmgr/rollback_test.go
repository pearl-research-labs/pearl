// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

func TestRollbackAcrossBlocks(t *testing.T) {
	s := newScanTestStore(t)
	b100, b101, b105, b110 := makeBlockMeta(100), makeBlockMeta(101), makeBlockMeta(105), makeBlockMeta(110)
	a := s.insert(t, "A", spendOutput(&chainhash.Hash{}, 0, 10e8, 20e8), &b100, []uint32{0}, []uint32{1})
	b := s.insert(t, "B", spendOutput(&a.Hash, 0, 6e8), &b101, nil, []uint32{0})
	s.insert(t, "reward", newCoinBase(50e8), &b105, []uint32{0}, nil)
	inputs := []wire.OutPoint{s.outPoint("A", 1), s.outPoint("B", 0)}
	c := s.insert(t, "C", spendOutputs(inputs, 25e8), &b105, []uint32{0}, nil)
	d := s.insert(t, "D", spendOutput(&chainhash.Hash{}, 1, 7e8), &b105, []uint32{0}, nil)
	e := s.insert(t, "E", spendOutput(&d.Hash, 0, 1e8), &b110, nil, nil)
	full := []wire.OutPoint{s.outPoint("C", 0), s.outPoint("reward", 0)}
	s.checkFunds(t, full)

	rollback := func(height int32, want []wire.OutPoint, pending ...chainhash.Hash) {
		t.Helper()
		s.update(t, func(ns walletdb.ReadWriteBucket) {
			require.NoError(t, s.store.Rollback(ns, height))
		})
		s.checkFunds(t, want, pending...)
	}
	rollback(111, full)
	// The detached spend still reserves D. Detaching the reward drops it
	// entirely, while ordinary transactions and their dependencies survive.
	rollback(110, full, e.Hash)
	rollback(103, full[:1], c.Hash, d.Hash, e.Hash)
	rollback(101, full[:1], b.Hash, c.Hash, d.Hash, e.Hash)
	rollback(100, full[:1], a.Hash, b.Hash, c.Hash, d.Hash, e.Hash)

	s.insert(t, "A", &a.MsgTx, &b100, nil, nil)
	s.insert(t, "B", &b.MsgTx, &b101, nil, nil)
	s.insert(t, "reward", newCoinBase(50e8), &b105, []uint32{0}, nil)
	s.insert(t, "C", &c.MsgTx, &b105, nil, nil)
	s.insert(t, "D", &d.MsgTx, &b105, nil, nil)
	s.insert(t, "E", &e.MsgTx, &b110, nil, nil)
	s.checkFunds(t, full)
	s.requireAllDetails(t, "C", &b105.Block, scanWant{
		height:  105,
		credits: []CreditRecord{{Index: 0, Amount: 25e8}},
		debits:  []DebitRecord{{Index: 0, Amount: 20e8}, {Index: 1, Amount: 6e8}},
	})
}

func TestRangeTransactionsHeightRanges(t *testing.T) {
	s, db := testStore(t)
	ns := openRW(t, db)
	for _, h := range []int32{100, 101, 105, 110} {
		b := makeBlockMeta(h)
		require.NoError(t, s.InsertTx(ns, txRecord(t, newCoinBase(int64(h)), b.Time), &b))
	}
	for _, tc := range []struct {
		begin, end int32
		want       []int32
	}{
		{0, -1, []int32{100, 101, 105, 110}},
		{-1, 0, []int32{110, 105, 101, 100}},
		{101, 105, []int32{101, 105}},
		{105, 101, []int32{105, 101}},
		{102, 108, []int32{105}},
		{108, 102, []int32{105}},
		{500, 105, []int32{110, 105}},
		{106, 109, nil},
		{109, 106, nil},
		{101, 101, []int32{101}},
	} {
		var heights []int32
		err := s.RangeTransactions(ns, tc.begin, tc.end, func(group []TxDetails) (bool, error) {
			heights = append(heights, group[0].Block.Height)
			return false, nil
		})
		require.NoError(t, err)
		require.Equal(t, tc.want, heights, "range %d to %d", tc.begin, tc.end)
	}
}

// Cross several database pages. Each reward has a pending spend. Only
// spends of surviving rewards may remain after each rewind.
func TestRollbackLargeChain(t *testing.T) {
	s, db := testStore(t)
	var changes []wire.OutPoint
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		for h := int32(1); h <= 600; h++ {
			b := makeBlockMeta(h)
			cb := txRecord(t, newCoinBase(50e8+int64(h)), b.Time)
			require.NoError(t, s.InsertTx(ns, cb, &b))
			require.NoError(t, s.AddCredit(ns, cb, &b, 0, false))
			spend := txRecord(t, spendOutput(&cb.Hash, 0, 40e8), b.Time)
			require.NoError(t, s.InsertTx(ns, spend, nil))
			require.NoError(t, s.AddCredit(ns, spend, nil, 0, true))
			changes = append(changes, wire.OutPoint{Hash: spend.Hash})
		}
	})
	for _, height := range []int32{596, 300, 101, 2, 1} {
		commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
			require.NoError(t, s.Rollback(ns, height))
		})
		require.NoError(t, walletdb.View(db, func(tx walletdb.ReadTx) error {
			ns := tx.ReadBucket(namespaceKey)
			blocks, err := s.Blocks(ns)
			require.NoError(t, err)
			require.Len(t, blocks, int(height)-1)
			require.ElementsMatch(t, changes[:height-1], unspentOutPoints(t, s, ns))
			require.Len(t, unminedHashes(t, s, ns), int(height)-1)
			requireStoredBalance(t, ns)
			return nil
		}))
	}
}
