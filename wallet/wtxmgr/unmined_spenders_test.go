// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"bytes"
	"encoding/hex"
	"slices"
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// These fixtures credit every output, with optional change indexes.
type creditedTx struct {
	*TxRecord
	change []uint32
}

func creditAll(t *testing.T, tx *wire.MsgTx, change ...uint32) *creditedTx {
	t.Helper()
	return &creditedTx{txRecord(t, tx, timeNow()), change}
}

func (tx *creditedTx) out(index uint32) wire.OutPoint {
	return wire.OutPoint{Hash: tx.Hash, Index: index}
}

func (tx *creditedTx) addCredits(t *testing.T, s *Store, ns walletdb.ReadWriteBucket, block *BlockMeta) {
	t.Helper()
	for i := range tx.MsgTx.TxOut {
		idx := uint32(i)
		require.NoError(t, s.AddCredit(ns, tx.TxRecord, block, idx, slices.Contains(tx.change, idx)))
	}
}

func (s *scanTestStore) insertAt(t *testing.T, block *BlockMeta, txs ...*creditedTx) {
	t.Helper()
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		for _, tx := range txs {
			require.NoError(t, s.store.InsertTx(ns, tx.TxRecord, block))
			tx.addCredits(t, s.store, ns, block)
		}
	})
}

// Older stores can contain several pending spends of the same input.
// Reproduce that layout without triggering InsertTx's conflict removal.
func insertUnminedKeepingConflicts(t *testing.T, ns walletdb.ReadWriteBucket, rec *TxRecord) {
	t.Helper()

	v, err := valueTxRecord(rec)
	require.NoError(t, err)
	require.NoError(t, putRawUnmined(ns, rec.Hash[:], v))
	for _, in := range rec.MsgTx.TxIn {
		op := &in.PreviousOutPoint
		require.NoError(t, putRawUnminedInput(ns, canonicalOutPoint(&op.Hash, op.Index), rec.Hash[:]))
	}
}

// Compare all transaction records and indexes. Independent databases
// may have been created in different seconds.
func dumpStore(t *testing.T, s *scanTestStore) map[string]map[string]string {
	t.Helper()

	dump := map[string]map[string]string{"": {}}
	s.view(t, func(ns walletdb.ReadBucket) {
		err := ns.ForEach(func(k, v []byte) error {
			if v != nil {
				if bytes.Equal(k, rootCreateDate) {
					return nil
				}
				dump[""][hex.EncodeToString(k)] = hex.EncodeToString(v)
				return nil
			}
			entries := make(map[string]string)
			dump[string(k)] = entries
			return ns.NestedReadBucket(k).ForEach(func(k, v []byte) error {
				entries[hex.EncodeToString(k)] = hex.EncodeToString(v)
				return nil
			})
		})
		require.NoError(t, err)
	})

	return dump
}

// Both children of payment feed joint. The other payment spends a
// separate output from the same funding transaction.
type spendFamily struct {
	funding, payment, left, right, joint, other *creditedTx
}

func newSpendFamily(t *testing.T) spendFamily {
	t.Helper()
	funding := creditAll(t, newCoinBase(10e8, 20e8))
	payment := creditAll(t, spendOutput(&funding.Hash, 0, 5e8, 4e8), 1)
	left := creditAll(t, spendOutput(&payment.Hash, 0, 4e8))
	right := creditAll(t, spendOutput(&payment.Hash, 1, 3e8))
	joint := creditAll(t, spendOutputs([]wire.OutPoint{left.out(0), right.out(0)}, 6e8))
	other := creditAll(t, spendOutput(&funding.Hash, 1, 19e8), 0)
	return spendFamily{funding, payment, left, right, joint, other}
}

func (f spendFamily) store(t *testing.T, block *BlockMeta, pending ...*creditedTx) *scanTestStore {
	t.Helper()
	s := newScanTestStore(t)
	s.insertAt(t, block, f.funding)
	s.insertAt(t, nil, pending...)
	return s
}

func TestRemoveUnminedTxRemovesSpenders(t *testing.T) {
	t.Parallel()
	f := newSpendFamily(t)
	block := makeBlockMeta(100)
	for _, tc := range []struct {
		name   string
		remove *creditedTx
		keep   []*creditedTx
	}{
		{"root", f.payment, []*creditedTx{f.other}},
		{"one branch", f.left, []*creditedTx{f.payment, f.right, f.other}},
		{"leaf", f.joint, []*creditedTx{f.payment, f.left, f.right, f.other}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := f.store(t, &block, f.payment, f.left, f.right, f.joint, f.other)
			s.update(t, func(ns walletdb.ReadWriteBucket) {
				require.NoError(t, s.store.RemoveUnminedTx(ns, tc.remove.TxRecord))
			})
			want := f.store(t, &block, tc.keep...)
			require.Equal(t, dumpStore(t, want), dumpStore(t, s))
		})
	}
}

func TestConflictingSpendRemovesDescendants(t *testing.T) {
	t.Parallel()
	f := newSpendFamily(t)
	funding, mined := makeBlockMeta(100), makeBlockMeta(200)
	for _, tc := range []struct {
		name   string
		inputs []wire.OutPoint
		keep   []*creditedTx
	}{
		{"replace payment", []wire.OutPoint{f.funding.out(0)}, []*creditedTx{f.other}},
		{"replace both payments", []wire.OutPoint{f.funding.out(0), f.funding.out(1)}, nil},
		{"replace one child", []wire.OutPoint{f.payment.out(0)}, []*creditedTx{f.payment, f.right, f.other}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			winner := creditAll(t, spendOutputs(tc.inputs, 3e8))
			for _, block := range []*BlockMeta{nil, &mined} {
				s := f.store(t, &funding, f.payment, f.left, f.right, f.joint, f.other)
				s.insertAt(t, block, winner)
				want := f.store(t, &funding, tc.keep...)
				want.insertAt(t, block, winner)
				require.Equal(t, dumpStore(t, want), dumpStore(t, s), "mined=%v", block != nil)
			}
		})
	}
}

func TestLegacyConflictingSpenders(t *testing.T) {
	t.Parallel()
	f := newSpendFamily(t)
	funding, mined := makeBlockMeta(100), makeBlockMeta(200)
	winner := creditAll(t, spendOutput(&f.funding.Hash, 0, 9e8))
	// An old database can list the same spender under both the original
	// outpoint and a descendant's input. It must only be removed once.
	repeated := creditAll(t, spendOutputs([]wire.OutPoint{f.funding.out(0), f.left.out(0)}, 8e8))
	for _, block := range []*BlockMeta{nil, &mined} {
		s := f.store(t, &funding, f.payment, f.left, f.right, f.joint, f.other)
		s.update(t, func(ns walletdb.ReadWriteBucket) {
			insertUnminedKeepingConflicts(t, ns, repeated.TxRecord)
			repeated.addCredits(t, s.store, ns, nil)
			if block != nil {
				insertUnminedKeepingConflicts(t, ns, winner.TxRecord)
				winner.addCredits(t, s.store, ns, nil)
			}
		})
		s.insertAt(t, block, winner)
		want := f.store(t, &funding, f.other)
		want.insertAt(t, block, winner)
		require.Equal(t, dumpStore(t, want), dumpStore(t, s), "mined=%v", block != nil)
	}
}

func TestRollbackRemovesCoinbaseSpenders(t *testing.T) {
	t.Parallel()
	s := newScanTestStore(t)
	block := makeBlockMeta(100)
	reward := creditAll(t, newCoinBase(50e8))
	regular := creditAll(t, spendOutput(&chainhash.Hash{2}, 0, 8e8, 12e8))
	payment := creditAll(t, spendOutput(&reward.Hash, 0, 40e8))
	child := creditAll(t, spendOutputs([]wire.OutPoint{payment.out(0), regular.out(0)}, 45e8))
	other := creditAll(t, spendOutput(&regular.Hash, 1, 11e8))
	s.insertAt(t, &block, reward, regular)
	s.insertAt(t, nil, payment, child, other)
	rollback(t, s, block.Height)
	// The ordinary receipt survives as pending. Only its first output
	// becomes available again when the reward and its descendants disappear.
	s.checkFunds(t, []wire.OutPoint{regular.out(0), other.out(0)}, regular.Hash, other.Hash)
}

func TestCorruptDescendantAbortsRemoval(t *testing.T) {
	t.Parallel()
	f := newSpendFamily(t)
	funding, mined := makeBlockMeta(100), makeBlockMeta(200)
	winner := creditAll(t, spendOutput(&f.funding.Hash, 0, 9e8))
	s := f.store(t, &funding, f.payment, f.left, f.right, f.joint, f.other)
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, putRawUnmined(ns, f.joint.Hash[:], []byte{1, 2, 3}))
	})
	before := dumpStore(t, s)
	for name, act := range map[string]func(walletdb.ReadWriteBucket) error{
		"local removal": func(ns walletdb.ReadWriteBucket) error {
			return s.store.RemoveUnminedTx(ns, f.payment.TxRecord)
		},
		"pending replacement": func(ns walletdb.ReadWriteBucket) error {
			return s.store.InsertTx(ns, winner.TxRecord, nil)
		},
		"mined replacement": func(ns walletdb.ReadWriteBucket) error {
			return s.store.InsertTx(ns, winner.TxRecord, &mined)
		},
		"coinbase rollback": func(ns walletdb.ReadWriteBucket) error { return s.store.Rollback(ns, funding.Height) },
	} {
		t.Run(name, func(t *testing.T) {
			err := walletdb.Update(s.db, func(tx walletdb.ReadWriteTx) error {
				return act(tx.ReadWriteBucket(namespaceKey))
			})
			require.ErrorIs(t, err, ErrData)
			require.Equal(t, before, dumpStore(t, s))
		})
	}
}

// TestRemoveConflictCycle checks that removing a transaction terminates on a corrupt store in which two unmined
// transactions are each recorded as spending the other's output, and removes both. A valid store cannot hold such a
// cycle.
func TestRemoveConflictCycle(t *testing.T) {
	t.Parallel()

	s := newScanTestStore(t)
	s.insert(t, "U1", spendOutput(&chainhash.Hash{0x51}, 0, 1e8), nil, []uint32{0}, nil)
	s.insert(t, "U2", spendOutput(&chainhash.Hash{0x52}, 0, 1e8), nil, []uint32{0}, nil)
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, putRawUnminedInput(ns, canonicalOutPoint(s.hash("U2"), 0), s.hash("U1")[:]))
		require.NoError(t, putRawUnminedInput(ns, canonicalOutPoint(s.hash("U1"), 0), s.hash("U2")[:]))
	})

	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.RemoveUnminedTx(ns, s.recs["U1"]))
	})
	s.view(t, func(ns walletdb.ReadBucket) {
		hashes, err := s.store.UnminedTxHashes(ns)
		require.NoError(t, err)
		require.Empty(t, hashes)
	})
}
