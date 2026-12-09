// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"bytes"
	"encoding/hex"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// The tests in this file pin how the store reads the credit, debit and unmined credit records of one transaction,
// which it finds by scanning a bucket for the keys that start with the transaction's key prefix.

// scanTestStore is a store with a set of named transactions inserted through the public API.
type scanTestStore struct {
	store *Store
	db    walletdb.DB
	recs  map[string]*TxRecord
}

func newScanTestStore(t *testing.T) *scanTestStore {
	t.Helper()

	s, db, err := testStore(t)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })

	return &scanTestStore{store: s, db: db, recs: make(map[string]*TxRecord)}
}

// insert records tx under name, mined in block (unmined if block is nil), and marks the outputs listed in credits
// as credits, those listed in change as change credits.
func (s *scanTestStore) insert(t *testing.T, name string, tx *wire.MsgTx, block *BlockMeta, credits,
	change []uint32) *TxRecord {

	t.Helper()

	rec, err := NewTxRecordFromMsgTx(tx, timeNow())
	require.NoError(t, err)
	if prev, ok := s.recs[name]; ok {
		require.Equal(t, prev.Hash, rec.Hash, "name %s reused for another transaction", name)
	}
	s.recs[name] = rec

	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.InsertTx(ns, rec, block))
		for _, i := range credits {
			require.NoError(t, s.store.AddCredit(ns, rec, block, i, false))
		}
		for _, i := range change {
			require.NoError(t, s.store.AddCredit(ns, rec, block, i, true))
		}
	})

	return rec
}

func (s *scanTestStore) hash(name string) *chainhash.Hash {
	return &s.recs[name].Hash
}

func (s *scanTestStore) outPoint(name string, index uint32) wire.OutPoint {
	return wire.OutPoint{Hash: *s.hash(name), Index: index}
}

func (s *scanTestStore) update(t *testing.T, f func(ns walletdb.ReadWriteBucket)) {
	t.Helper()

	err := walletdb.Update(s.db, func(dbtx walletdb.ReadWriteTx) error {
		f(dbtx.ReadWriteBucket(namespaceKey))
		return nil
	})
	require.NoError(t, err)
}

func (s *scanTestStore) view(t *testing.T, f func(ns walletdb.ReadBucket)) {
	t.Helper()

	err := walletdb.View(s.db, func(dbtx walletdb.ReadTx) error {
		f(dbtx.ReadBucket(namespaceKey))
		return nil
	})
	require.NoError(t, err)
}

// scanWant is what the store must report about one transaction record.
type scanWant struct {
	height  int32
	credits []CreditRecord
	debits  []DebitRecord
}

// requireDetails requires that d is the record of txHash described by want, read from a transaction serialized as
// msgTx.
func requireDetails(t *testing.T, d *TxDetails, txHash *chainhash.Hash, msgTx *wire.MsgTx, want scanWant) {
	t.Helper()

	require.NotNil(t, d)
	require.Equal(t, *txHash, d.Hash)
	require.Equal(t, msgTx.TxHash(), d.MsgTx.TxHash(), "transaction read for %v", txHash)
	require.Equal(t, want.height, d.Block.Height)
	require.Equal(t, want.credits, d.Credits, "credits of %v", txHash)
	require.Equal(t, want.debits, d.Debits, "debits of %v", txHash)
}

// requireAllDetails requires that TxDetails, UniqueTxDetails and RangeTransactions over the record's height report
// want for the transaction recorded under name, and that TxDetails reports the record at want.height.
func (s *scanTestStore) requireAllDetails(t *testing.T, name string, block *Block, want scanWant) {
	t.Helper()

	rec := s.recs[name]
	s.view(t, func(ns walletdb.ReadBucket) {
		d, err := s.store.TxDetails(ns, &rec.Hash)
		require.NoError(t, err)
		requireDetails(t, d, &rec.Hash, &rec.MsgTx, want)

		d, err = s.store.UniqueTxDetails(ns, &rec.Hash, block)
		require.NoError(t, err)
		requireDetails(t, d, &rec.Hash, &rec.MsgTx, want)

		var found int
		err = s.store.RangeTransactions(ns, want.height, want.height, func(details []TxDetails) (bool, error) {
			for i := range details {
				if details[i].Hash == rec.Hash {
					found++
					requireDetails(t, &details[i], &rec.Hash, &rec.MsgTx, want)
				}
			}
			return false, nil
		})
		require.NoError(t, err)
		require.Equal(t, 1, found, "RangeTransactions(%d, %d) reports %s once", want.height, want.height, name)
	})
}

// adjacentHash returns the hash that follows h (or precedes it, if up is false) in database key order, in which the
// hash bytes are compared from first to last.
func adjacentHash(h chainhash.Hash, up bool) chainhash.Hash {
	for i := len(h) - 1; i >= 0; i-- {
		if up {
			h[i]++
			if h[i] != 0 {
				break
			}
		} else {
			h[i]--
			if h[i] != 0xff {
				break
			}
		}
	}

	return h
}

// bucketEntries returns the entries of a bucket of the store whose keys start with prefix, hex encoded.
func bucketEntries(t *testing.T, ns walletdb.ReadBucket, bucket, prefix []byte) map[string]string {
	t.Helper()

	entries := make(map[string]string)
	err := ns.NestedReadBucket(bucket).ForEach(func(k, v []byte) error {
		if bytes.HasPrefix(k, prefix) {
			entries[hex.EncodeToString(k)] = hex.EncodeToString(v)
		}
		return nil
	})
	require.NoError(t, err)

	return entries
}

func hexEntry(entries map[string]string, k, v []byte) {
	entries[hex.EncodeToString(k)] = hex.EncodeToString(v)
}

// TestTxDetailsCreditsAndDebits pins the exact credits and debits, in index order, reported for mined and unmined
// transactions with several credits and debits: credits at non-contiguous indexes, change credits, and credits spent
// by mined and by unmined transactions.
func TestTxDetailsCreditsAndDebits(t *testing.T) {
	t.Parallel()

	s := newScanTestStore(t)
	b100, b101, b102 := makeBlockMeta(100), makeBlockMeta(101), makeBlockMeta(102)

	s.insert(t, "P", spendOutput(&chainhash.Hash{1}, 0, 1e8, 2e8, 3e8), &b100, []uint32{0, 1, 2}, nil)
	s.insert(t, "Q", spendOutput(&chainhash.Hash{2}, 0, 4e8), &b100, []uint32{0}, nil)
	// T debits P:0, P:2 and Q:0 at inputs 0, 2 and 3; input 1 is not the wallet's.
	txT := spendOutputs([]wire.OutPoint{s.outPoint("P", 0), {Hash: chainhash.Hash{3}}, s.outPoint("P", 2),
		s.outPoint("Q", 0)}, 11e8, 12e8, 13e8, 14e8, 15e8, 16e8, 17e8)
	s.insert(t, "T", txT, &b101, []uint32{4, 6}, []uint32{1, 3})
	// S spends T:1 in a block, U spends T:4 from the mempool, and V spends U:2 from the mempool.
	s.insert(t, "S", spendOutput(s.hash("T"), 1, 5e8), &b102, nil, nil)
	s.insert(t, "U", spendOutput(s.hash("T"), 4, 6e8, 7e8, 8e8), nil, []uint32{0}, []uint32{2})
	s.insert(t, "V", spendOutput(s.hash("U"), 2, 9e8), nil, nil, nil)

	tests := []struct {
		name  string
		block *Block
		want  scanWant
	}{
		{
			name:  "P",
			block: &b100.Block,
			want: scanWant{height: 100, credits: []CreditRecord{
				{Amount: 1e8, Index: 0, Spent: true},
				{Amount: 2e8, Index: 1},
				{Amount: 3e8, Index: 2, Spent: true},
			}},
		},
		{
			name:  "Q",
			block: &b100.Block,
			want:  scanWant{height: 100, credits: []CreditRecord{{Amount: 4e8, Index: 0, Spent: true}}},
		},
		{
			name:  "T",
			block: &b101.Block,
			want: scanWant{
				height: 101,
				credits: []CreditRecord{
					{Amount: 12e8, Index: 1, Spent: true, Change: true},
					{Amount: 14e8, Index: 3, Change: true},
					// Spent by the unmined U, which only the unmined inputs bucket records.
					{Amount: 15e8, Index: 4, Spent: true},
					{Amount: 17e8, Index: 6},
				},
				debits: []DebitRecord{{Amount: 1e8, Index: 0}, {Amount: 3e8, Index: 2}, {Amount: 4e8, Index: 3}},
			},
		},
		{
			name:  "S",
			block: &b102.Block,
			want:  scanWant{height: 102, debits: []DebitRecord{{Amount: 12e8, Index: 0}}},
		},
		{
			name: "U",
			want: scanWant{
				height:  -1,
				credits: []CreditRecord{{Amount: 6e8, Index: 0}, {Amount: 8e8, Index: 2, Spent: true, Change: true}},
				debits:  []DebitRecord{{Amount: 15e8, Index: 0}},
			},
		},
		{
			name: "V",
			want: scanWant{height: -1, debits: []DebitRecord{{Amount: 8e8, Index: 0}}},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			s.requireAllDetails(t, tc.name, tc.block, tc.want)
		})
	}
}

// TestTxDetailsStayWithinPrefix pins that the records read for one transaction are exactly its own: never those of
// the same transaction recorded in another block, of a transaction whose hash is next to it in key order, or of
// keys beyond the end of the bucket.
func TestTxDetailsStayWithinPrefix(t *testing.T) {
	t.Parallel()

	t.Run("same transaction in two blocks", func(t *testing.T) {
		t.Parallel()

		s := newScanTestStore(t)
		b199, b200, b201 := makeBlockMeta(199), makeBlockMeta(200), makeBlockMeta(201)

		s.insert(t, "W", spendOutput(&chainhash.Hash{4}, 0, 5e8), &b199, []uint32{0}, nil)
		txX := spendOutput(s.hash("W"), 0, 1e8, 2e8, 3e8)
		// The record in block 200 debits W:0. The record in block 201 has no debit, since W:0 is spent by then,
		// and other credits.
		s.insert(t, "X", txX, &b200, []uint32{0}, []uint32{2})
		s.insert(t, "X", txX, &b201, []uint32{1}, nil)

		want200 := scanWant{
			height:  200,
			credits: []CreditRecord{{Amount: 1e8, Index: 0}, {Amount: 3e8, Index: 2, Change: true}},
			debits:  []DebitRecord{{Amount: 5e8, Index: 0}},
		}
		want201 := scanWant{height: 201, credits: []CreditRecord{{Amount: 2e8, Index: 1}}}

		// TxDetails reports the newest record.
		s.requireAllDetails(t, "X", &b201.Block, want201)

		s.view(t, func(ns walletdb.ReadBucket) {
			k, v := latestTxRecord(ns, s.hash("X"))
			require.Equal(t, keyTxRecord(s.hash("X"), &b201.Block), k)
			_, wantV := existsTxRecord(ns, s.hash("X"), &b201.Block)
			require.Equal(t, wantV, v)

			for _, tc := range []struct {
				block *Block
				want  scanWant
			}{{&b200.Block, want200}, {&b201.Block, want201}} {
				d, err := s.store.UniqueTxDetails(ns, s.hash("X"), tc.block)
				require.NoError(t, err)
				requireDetails(t, d, s.hash("X"), txX, tc.want)

				var details []TxDetails
				h := tc.block.Height
				err = s.store.RangeTransactions(ns, h, h, func(ds []TxDetails) (bool, error) {
					details = append(details, ds...)
					return false, nil
				})
				require.NoError(t, err)
				require.Len(t, details, 1)
				requireDetails(t, &details[0], s.hash("X"), txX, tc.want)
			}
		})
	})

	t.Run("neighbouring hashes", func(t *testing.T) {
		t.Parallel()

		s := newScanTestStore(t)
		b300, b301, b302 := makeBlockMeta(300), makeBlockMeta(301), makeBlockMeta(302)

		s.insert(t, "W", spendOutput(&chainhash.Hash{5}, 0, 5e8), &b300, []uint32{0}, nil)
		txM := spendOutput(s.hash("W"), 0, 1e8, 2e8, 3e8)
		s.insert(t, "M", txM, &b301, []uint32{0}, []uint32{2})
		txU := spendOutput(&chainhash.Hash{6}, 0, 4e8, 5e8)
		s.insert(t, "U", txU, nil, []uint32{0}, []uint32{1})
		// Z and Y have no credits and no debits.
		txZ := spendOutput(&chainhash.Hash{7}, 0, 1e8)
		s.insert(t, "Z", txZ, &b302, nil, nil)
		txY := spendOutput(&chainhash.Hash{8}, 0, 1e8)
		s.insert(t, "Y", txY, nil, nil, nil)

		wantM := scanWant{
			height:  301,
			credits: []CreditRecord{{Amount: 1e8, Index: 0}, {Amount: 3e8, Index: 2, Change: true}},
			debits:  []DebitRecord{{Amount: 5e8, Index: 0}},
		}
		wantU := scanWant{
			height:  -1,
			credits: []CreditRecord{{Amount: 4e8, Index: 0}, {Amount: 5e8, Index: 1, Change: true}},
		}

		// Write records for transactions whose hashes are right before and right after those of M and U in key
		// order: a mined record of each of M's neighbours in block 301, and an unmined record of each of U's.
		// Each neighbour has a credit at output 1 and, if mined, a debit at input 1.
		neighbourTx := spendOutputs([]wire.OutPoint{{Hash: chainhash.Hash{9}}, {Hash: chainhash.Hash{10}}},
			6e8, 7e8, 8e8)
		minedNeighbours := []chainhash.Hash{adjacentHash(*s.hash("M"), false), adjacentHash(*s.hash("M"), true)}
		unminedNeighbours := []chainhash.Hash{adjacentHash(*s.hash("U"), false), adjacentHash(*s.hash("U"), true)}
		s.update(t, func(ns walletdb.ReadWriteBucket) {
			for i := range minedNeighbours {
				h := &minedNeighbours[i]
				rec := &TxRecord{MsgTx: *neighbourTx, Hash: *h, Received: timeNow()}
				require.NoError(t, putTxRecord(ns, rec, &b301.Block))
				require.NoError(t, putRawCredit(ns, keyCredit(h, 1, &b301.Block),
					valueUnspentCredit(&credit{amount: 7e8})))
				require.NoError(t, putDebit(ns, h, 1, 9e8, &b301.Block, make([]byte, 72)))
			}
			for i := range unminedNeighbours {
				h := &unminedNeighbours[i]
				v, err := valueTxRecord(&TxRecord{MsgTx: *neighbourTx, Hash: *h, Received: timeNow()})
				require.NoError(t, err)
				require.NoError(t, putRawUnmined(ns, h[:], v))
				require.NoError(t, putRawUnminedCredit(ns, canonicalOutPoint(h, 1), valueUnminedCredit(7e8, true)))
			}
		})

		s.requireAllDetails(t, "M", &b301.Block, wantM)
		s.requireAllDetails(t, "U", nil, wantU)
		s.requireAllDetails(t, "Z", &b302.Block, scanWant{height: 302})
		s.requireAllDetails(t, "Y", nil, scanWant{height: -1})

		s.view(t, func(ns walletdb.ReadBucket) {
			k, _ := latestTxRecord(ns, s.hash("M"))
			require.Equal(t, keyTxRecord(s.hash("M"), &b301.Block), k)

			for i := range minedNeighbours {
				h := &minedNeighbours[i]
				want := scanWant{
					height:  301,
					credits: []CreditRecord{{Amount: 7e8, Index: 1}},
					debits:  []DebitRecord{{Amount: 9e8, Index: 1}},
				}
				d, err := s.store.TxDetails(ns, h)
				require.NoError(t, err)
				requireDetails(t, d, h, neighbourTx, want)
				d, err = s.store.UniqueTxDetails(ns, h, &b301.Block)
				require.NoError(t, err)
				requireDetails(t, d, h, neighbourTx, want)
			}
			for i := range unminedNeighbours {
				h := &unminedNeighbours[i]
				want := scanWant{height: -1, credits: []CreditRecord{{Amount: 7e8, Index: 1, Change: true}}}
				d, err := s.store.TxDetails(ns, h)
				require.NoError(t, err)
				requireDetails(t, d, h, neighbourTx, want)
				d, err = s.store.UniqueTxDetails(ns, h, nil)
				require.NoError(t, err)
				requireDetails(t, d, h, neighbourTx, want)
			}
		})
	})

	// lastHash and nextToLastHash sort after every transaction hash the tests generate, and beforeLastHash right
	// before them.
	lastHash := chainhash.Hash(bytes.Repeat([]byte{0xff}, chainhash.HashSize))
	nextToLastHash := adjacentHash(lastHash, false)
	beforeLastHash := adjacentHash(nextToLastHash, false)

	for _, populated := range []bool{false, true} {
		name := "empty buckets"
		if populated {
			name = "prefix after every key"
		}

		t.Run(name, func(t *testing.T) {
			t.Parallel()

			s := newScanTestStore(t)
			b400, b401 := makeBlockMeta(400), makeBlockMeta(401)
			if populated {
				s.insert(t, "W", spendOutput(&chainhash.Hash{11}, 0, 5e8), &b400, []uint32{0}, nil)
				s.insert(t, "M", spendOutput(s.hash("W"), 0, 1e8, 2e8), &b401, []uint32{0}, []uint32{1})
				s.insert(t, "U", spendOutput(&chainhash.Hash{12}, 0, 4e8), nil, []uint32{0}, nil)
			}

			// A transaction with nothing recorded under either hash is not found.
			s.view(t, func(ns walletdb.ReadBucket) {
				for _, h := range []*chainhash.Hash{&lastHash, &nextToLastHash} {
					d, err := s.store.TxDetails(ns, h)
					require.NoError(t, err)
					require.Nil(t, d)
					k, v := latestTxRecord(ns, h)
					require.Nil(t, k)
					require.Nil(t, v)
				}
			})

			// A mined record of lastHash and an unmined one of nextToLastHash, neither with credits or debits.
			msgTx := spendOutputs([]wire.OutPoint{{Hash: chainhash.Hash{13}}}, 1e8, 2e8)
			b500 := makeBlockMeta(500)
			s.update(t, func(ns walletdb.ReadWriteBucket) {
				require.NoError(t, putBlockRecord(ns, &b500, &lastHash))
				rec := &TxRecord{MsgTx: *msgTx, Hash: lastHash, Received: timeNow()}
				require.NoError(t, putTxRecord(ns, rec, &b500.Block))
				v, err := valueTxRecord(rec)
				require.NoError(t, err)
				require.NoError(t, putRawUnmined(ns, nextToLastHash[:], v))
			})

			s.view(t, func(ns walletdb.ReadBucket) {
				d, err := s.store.TxDetails(ns, &lastHash)
				require.NoError(t, err)
				requireDetails(t, d, &lastHash, msgTx, scanWant{height: 500})
				d, err = s.store.UniqueTxDetails(ns, &lastHash, &b500.Block)
				require.NoError(t, err)
				requireDetails(t, d, &lastHash, msgTx, scanWant{height: 500})

				d, err = s.store.TxDetails(ns, &nextToLastHash)
				require.NoError(t, err)
				requireDetails(t, d, &nextToLastHash, msgTx, scanWant{height: -1})

				// The hash right before the two records is not found.
				d, err = s.store.TxDetails(ns, &beforeLastHash)
				require.NoError(t, err)
				require.Nil(t, d)

				if populated {
					d, err = s.store.UniqueTxDetails(ns, s.hash("M"), &b401.Block)
					require.NoError(t, err)
					requireDetails(t, d, s.hash("M"), &s.recs["M"].MsgTx, scanWant{
						height:  401,
						credits: []CreditRecord{{Amount: 1e8, Index: 0}, {Amount: 2e8, Index: 1, Change: true}},
						debits:  []DebitRecord{{Amount: 5e8, Index: 0}},
					})
				}
			})
		})
	}
}

// TestTxDetailsMalformedRecords pins the error reported for each malformed credit, debit or unmined credit record of
// a transaction, through every query that reads them, and through mining an unmined transaction.
func TestTxDetailsMalformedRecords(t *testing.T) {
	t.Parallel()

	// The transaction has two inputs and two outputs, so input and output index 2 do not exist. It is recorded
	// with a well-formed credit at output 0 before the malformed record is written.
	msgTx := spendOutputs([]wire.OutPoint{{Hash: chainhash.Hash{14}}, {Hash: chainhash.Hash{15}}}, 1e8, 2e8)
	block := makeBlockMeta(600)

	tests := []struct {
		name  string
		mined bool
		write func(ns walletdb.ReadWriteBucket, h *chainhash.Hash) error
		want  string
	}{
		{
			name:  "short credit key",
			mined: true,
			write: func(ns walletdb.ReadWriteBucket, h *chainhash.Hash) error {
				k := append(keyTxRecord(h, &block.Block), 0, 1)
				return ns.NestedReadWriteBucket(bucketCredits).Put(k, valueUnspentCredit(&credit{amount: 1e8}))
			},
			want: "c: short key (expected 72 bytes, read 70)",
		},
		{
			name:  "short credit value",
			mined: true,
			write: func(ns walletdb.ReadWriteBucket, h *chainhash.Hash) error {
				return putRawCredit(ns, keyCredit(h, 1, &block.Block), make([]byte, 8))
			},
			want: "c: short read (expected 9 bytes, read 8)",
		},
		{
			name:  "credit index past the outputs",
			mined: true,
			write: func(ns walletdb.ReadWriteBucket, h *chainhash.Hash) error {
				return putRawCredit(ns, keyCredit(h, 2, &block.Block), valueUnspentCredit(&credit{amount: 1e8}))
			},
			want: "saved credit index exceeds number of outputs",
		},
		{
			name:  "short debit key",
			mined: true,
			write: func(ns walletdb.ReadWriteBucket, h *chainhash.Hash) error {
				k := append(keyTxRecord(h, &block.Block), 0, 1)
				return ns.NestedReadWriteBucket(bucketDebits).Put(k, make([]byte, 80))
			},
			want: "d: short key (expected 72 bytes, read 70)",
		},
		{
			name:  "short debit value",
			mined: true,
			write: func(ns walletdb.ReadWriteBucket, h *chainhash.Hash) error {
				return ns.NestedReadWriteBucket(bucketDebits).Put(keyDebit(h, 1, &block.Block), make([]byte, 79))
			},
			want: "d: short read (expected 80 bytes, read 79)",
		},
		{
			name:  "debit index past the inputs",
			mined: true,
			write: func(ns walletdb.ReadWriteBucket, h *chainhash.Hash) error {
				return putDebit(ns, h, 2, 1e8, &block.Block, make([]byte, 72))
			},
			want: "saved debit index exceeds number of inputs",
		},
		{
			name: "short unmined credit key",
			write: func(ns walletdb.ReadWriteBucket, h *chainhash.Hash) error {
				k := append(bytes.Clone(h[:]), 0, 1)
				return putRawUnminedCredit(ns, k, valueUnminedCredit(1e8, false))
			},
			want: "short unmined credit key",
		},
		{
			name: "short unmined credit value",
			write: func(ns walletdb.ReadWriteBucket, h *chainhash.Hash) error {
				return putRawUnminedCredit(ns, canonicalOutPoint(h, 1), make([]byte, 8))
			},
			want: "short unmined credit value",
		},
		{
			name: "unmined credit index past the outputs",
			write: func(ns walletdb.ReadWriteBucket, h *chainhash.Hash) error {
				return putRawUnminedCredit(ns, canonicalOutPoint(h, 2), valueUnminedCredit(1e8, false))
			},
			want: "saved credit index exceeds number of outputs",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			s := newScanTestStore(t)
			var inBlock *BlockMeta
			var uniqueBlock *Block
			height := int32(-1)
			if tc.mined {
				inBlock, uniqueBlock, height = &block, &block.Block, block.Height
			}
			rec := s.insert(t, "R", msgTx, inBlock, []uint32{0}, nil)
			s.update(t, func(ns walletdb.ReadWriteBucket) {
				require.NoError(t, tc.write(ns, &rec.Hash))
			})

			wantErr := Error{Code: ErrData, Desc: tc.want}
			s.view(t, func(ns walletdb.ReadBucket) {
				d, err := s.store.TxDetails(ns, &rec.Hash)
				require.Equal(t, wantErr, err, "TxDetails")
				require.Nil(t, d)

				d, err = s.store.UniqueTxDetails(ns, &rec.Hash, uniqueBlock)
				require.Equal(t, wantErr, err, "UniqueTxDetails")
				require.Nil(t, d)

				var calls int
				err = s.store.RangeTransactions(ns, height, height, func([]TxDetails) (bool, error) {
					calls++
					return false, nil
				})
				require.Equal(t, wantErr, err, "RangeTransactions")
				require.Zero(t, calls)
			})

			// Mining the unmined transaction reads its unmined credits, and fails on a short key or value.
			if !tc.mined && tc.want != "saved credit index exceeds number of outputs" {
				err := walletdb.Update(s.db, func(dbtx walletdb.ReadWriteTx) error {
					b := makeBlockMeta(601)
					return s.store.InsertTx(dbtx.ReadWriteBucket(namespaceKey), rec, &b)
				})
				require.Equal(t, wantErr, err, "InsertTx in a block")
			}
		})
	}
}

// TestMineUnminedTxMovesCredits pins what mining an unmined transaction does with its unmined credits: each becomes
// a mined credit with the same amount and change flag, and an unspent output, and the mined balance grows by their
// sum. The unmined credits of transactions whose hashes are next to it in key order are left alone.
func TestMineUnminedTxMovesCredits(t *testing.T) {
	t.Parallel()

	s := newScanTestStore(t)
	b700, b701 := makeBlockMeta(700), makeBlockMeta(701)

	s.insert(t, "F", spendOutput(&chainhash.Hash{16}, 0, 10e8), &b700, []uint32{0}, nil)
	txM := spendOutput(s.hash("F"), 0, 1e8, 2e8, 3e8, 4e8, 5e8)
	rec := s.insert(t, "M", txM, nil, []uint32{0, 3}, []uint32{2, 4})

	// Unmined records of M's neighbours in key order, each with unmined credits at outputs 1 and 3.
	neighbourTx := spendOutput(&chainhash.Hash{17}, 0, 6e8, 7e8, 8e8, 9e8)
	neighbours := []chainhash.Hash{adjacentHash(rec.Hash, false), adjacentHash(rec.Hash, true)}
	wantUnmined := make(map[string]string)
	wantUnminedCredits := make(map[string]string)
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		for i := range neighbours {
			h := &neighbours[i]
			v, err := valueTxRecord(&TxRecord{MsgTx: *neighbourTx, Hash: *h, Received: timeNow()})
			require.NoError(t, err)
			require.NoError(t, putRawUnmined(ns, h[:], v))
			hexEntry(wantUnmined, h[:], v)
			for _, c := range []struct {
				index  uint32
				amount btcutil.Amount
				change bool
			}{{1, 7e8, false}, {3, 9e8, true}} {
				k, v := canonicalOutPoint(h, c.index), valueUnminedCredit(c.amount, c.change)
				require.NoError(t, putRawUnminedCredit(ns, k, v))
				hexEntry(wantUnminedCredits, k, v)
			}
		}
	})

	s.view(t, func(ns walletdb.ReadBucket) {
		bal, err := fetchMinedBalance(ns)
		require.NoError(t, err)
		require.Equal(t, btcutil.Amount(10e8), bal, "mined balance before mining M")
	})

	s.insert(t, "M", txM, &b701, nil, nil)

	wantCredits := make(map[string]string)
	wantUnspent := make(map[string]string)
	for _, c := range []credit{
		{outPoint: wire.OutPoint{Hash: rec.Hash, Index: 0}, amount: 1e8},
		{outPoint: wire.OutPoint{Hash: rec.Hash, Index: 2}, amount: 3e8, change: true},
		{outPoint: wire.OutPoint{Hash: rec.Hash, Index: 3}, amount: 4e8},
		{outPoint: wire.OutPoint{Hash: rec.Hash, Index: 4}, amount: 5e8, change: true},
	} {
		hexEntry(wantCredits, keyCredit(&rec.Hash, c.outPoint.Index, &b701.Block), valueUnspentCredit(&c))
		hexEntry(wantUnspent, canonicalOutPoint(&rec.Hash, c.outPoint.Index), valueUnspent(&b701.Block))
	}

	s.view(t, func(ns walletdb.ReadBucket) {
		require.Equal(t, wantCredits, bucketEntries(t, ns, bucketCredits, rec.Hash[:]), "mined credits of M")
		// F:0 is spent by M, so M's outputs are the only unspent ones.
		require.Equal(t, wantUnspent, bucketEntries(t, ns, bucketUnspent, nil), "unspent outputs")
		require.Equal(t, wantUnminedCredits, bucketEntries(t, ns, bucketUnminedCredits, nil), "unmined credits")
		require.Equal(t, wantUnmined, bucketEntries(t, ns, bucketUnmined, nil), "unmined transactions")

		bal, err := fetchMinedBalance(ns)
		require.NoError(t, err)
		require.Equal(t, btcutil.Amount(13e8), bal, "mined balance after mining M")
	})

	s.requireAllDetails(t, "M", &b701.Block, scanWant{
		height: 701,
		credits: []CreditRecord{
			{Amount: 1e8, Index: 0},
			{Amount: 3e8, Index: 2, Change: true},
			{Amount: 4e8, Index: 3},
			{Amount: 5e8, Index: 4, Change: true},
		},
		debits: []DebitRecord{{Amount: 10e8, Index: 0}},
	})
	s.requireAllDetails(t, "F", &b700.Block, scanWant{
		height:  700,
		credits: []CreditRecord{{Amount: 10e8, Index: 0, Spent: true}},
	})
}
