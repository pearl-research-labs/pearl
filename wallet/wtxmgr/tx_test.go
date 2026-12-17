// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"bytes"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/stretchr/testify/require"
)

var (
	// TstRecvSerializedTx is a mainnet transaction whose output 0 is received by the wallet.
	TstRecvSerializedTx, _ = hex.DecodeString(
		"010000000114d9ff358894c486b4ae11c2a8cf7851b1df64c53d2e511278eff1" +
			"7c22fb7373000000008c493046022100995447baec31ee9f6d4ec0e05cb2a44f" +
			"6b817a99d5f6de167d1c75354a946410022100c9ffc23b64d770b0e01e7ff4d2" +
			"5fbc2f1ca8091053078a247905c39fce3760b601410458b8e267add3c1e374cf" +
			"40f1de02b59213a82e1d84c2b94096e22e2f09387009c96debe1d0bcb2356ffd" +
			"cf65d2a83d4b34e72c62eccd8490dbf2110167783b2bffffffff028096980000" +
			"0000001976a914479ed307831d0ac19ebc5f63de7d5f1a430ddb9d88ac38bfaa" +
			"00000000001976a914dadf9e3484f28b385ddeaa6c575c0c0d18e9788a88ac00" +
			"000000",
	)

	// TstSpendingSerializedTx is a mainnet transaction with three legacy inputs, the first of which spends output
	// 0 of TstRecvSerializedTx.
	TstSpendingSerializedTx, _ = hex.DecodeString("0100000003ad3fba7ebd67c09baa9538898e10d6726dcb8eadb006be0c7388c8e46d69d361000000006b4830450220702c4fbde5532575fed44f8d6e8c3432a2a9bd8cff2f966c3a79b2245a7c88db02210095d6505a57e350720cb52b89a9b56243c15ddfcea0596aedc1ba55d9fb7d5aa0012103cccb5c48a699d3efcca6dae277fee6b82e0229ed754b742659c3acdfed2651f9ffffffffdbd36173f5610e34de5c00ed092174603761595d90190f790e79cda3e5b45bc2010000006b483045022000fa20735e5875e64d05bed43d81b867f3bd8745008d3ff4331ef1617eac7c44022100ad82261fc57faac67fc482a37b6bf18158da0971e300abf5fe2f9fd39e107f58012102d4e1caf3e022757512c204bf09ff56a9981df483aba3c74bb60d3612077c9206ffffffff65536c9d964b6f89b8ef17e83c6666641bc495cb27bab60052f76cd4556ccd0d040000006a473044022068e3886e0299ffa69a1c3ee40f8b6700f5f6d463a9cf9dbf22c055a131fc4abc02202b58957fe19ff1be7a84c458d08016c53fbddec7184ac5e633f2b282ae3420ae012103b4e411b81d32a69fb81178a8ea1abaa12f613336923ee920ffbb1b313af1f4d2ffffffff02ab233200000000001976a91418808b2fbd8d2c6d022aed5cd61f0ce6c0a4cbb688ac4741f011000000001976a914f081088a300c80ce36b717a9914ab5ec8a7d283988ac00000000")
)

// defaultDBTimeout is the timeout for opening a test database.
const defaultDBTimeout = 10 * time.Second

var namespaceKey = []byte("txstore")

// exampleDB creates a new database in a new temporary directory, for the example functions, which have no
// testing.T. The returned function closes the database and removes the directory.
func exampleDB() (walletdb.DB, func(), error) {
	tmpDir, err := os.MkdirTemp("", "example_*")
	if err != nil {
		return nil, nil, err
	}

	db, err := walletdb.Create("bdb", filepath.Join(tmpDir, "db"), true, defaultDBTimeout, false)
	if err != nil {
		return nil, nil, errors.Join(err, os.RemoveAll(tmpDir))
	}

	return db, func() {
		if err := errors.Join(db.Close(), os.RemoveAll(tmpDir)); err != nil {
			panic(err)
		}
	}, nil
}

// exampleStore is exampleDB with a store created and opened under namespaceKey.
func exampleStore() (*Store, walletdb.DB, func(), error) {
	db, cleanup, err := exampleDB()
	if err != nil {
		return nil, nil, nil, err
	}

	var s *Store
	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns, err := tx.CreateTopLevelBucket(namespaceKey)
		if err != nil {
			return err
		}
		if err := Create(ns); err != nil {
			return err
		}
		s, err = Open(ns, &chaincfg.TestNetParams)
		return err
	})
	if err != nil {
		cleanup()
		return nil, nil, nil, err
	}

	return s, db, cleanup, nil
}

// testStore returns a store created and opened under namespaceKey in a new database, which is closed when the test
// ends.
func testStore(t *testing.T) (*Store, walletdb.DB) {
	t.Helper()

	db, err := walletdb.Create("bdb", filepath.Join(t.TempDir(), "db"), true, defaultDBTimeout, false)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })

	var s *Store
	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns, err := tx.CreateTopLevelBucket(namespaceKey)
		if err != nil {
			return err
		}
		if err := Create(ns); err != nil {
			return err
		}
		s, err = Open(ns, &chaincfg.TestNetParams)
		return err
	})
	require.NoError(t, err)

	return s, db
}

// scanTestStore is a store with a set of named transactions inserted through the public API.
type scanTestStore struct {
	store *Store
	db    walletdb.DB
	recs  map[string]*TxRecord
}

func newScanTestStore(t *testing.T) *scanTestStore {
	t.Helper()

	s, db := testStore(t)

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

	commitDBTx(t, s.db, f)
}

func (s *scanTestStore) view(t *testing.T, f func(ns walletdb.ReadBucket)) {
	t.Helper()

	err := walletdb.View(s.db, func(dbtx walletdb.ReadTx) error {
		f(dbtx.ReadBucket(namespaceKey))
		return nil
	})
	require.NoError(t, err)
}

// txRecord returns a record of tx received at received.
func txRecord(t *testing.T, tx *wire.MsgTx, received time.Time) *TxRecord {
	t.Helper()

	rec, err := NewTxRecordFromMsgTx(tx, received)
	require.NoError(t, err)

	return rec
}

func serializeTx(t *testing.T, tx *wire.MsgTx) []byte {
	t.Helper()

	var buf bytes.Buffer
	require.NoError(t, tx.Serialize(&buf))

	return buf.Bytes()
}

// commitDBTx runs f on the store's namespace in one read-write transaction of db and commits it.
func commitDBTx(t *testing.T, db walletdb.DB, f func(walletdb.ReadWriteBucket)) {
	t.Helper()

	err := walletdb.Update(db, func(dbTx walletdb.ReadWriteTx) error {
		f(dbTx.ReadWriteBucket(namespaceKey))
		return nil
	})
	require.NoError(t, err)
}

// openRW begins a read-write transaction of db, which is rolled back when the test ends, and returns the store's
// namespace in it.
func openRW(t *testing.T, db walletdb.DB) walletdb.ReadWriteBucket {
	t.Helper()

	dbTx, err := db.BeginReadWriteTx()
	require.NoError(t, err)
	t.Cleanup(func() { _ = dbTx.Rollback() })

	return dbTx.ReadWriteBucket(namespaceKey)
}

func newCoinBase(outputValues ...int64) *wire.MsgTx {
	return spendOutput(&chainhash.Hash{}, ^uint32(0), outputValues...)
}

func spendOutput(txHash *chainhash.Hash, index uint32, outputValues ...int64) *wire.MsgTx {
	return spendOutputs([]wire.OutPoint{{Hash: *txHash, Index: index}}, outputValues...)
}

func spendOutputs(outputs []wire.OutPoint, outputValues ...int64) *wire.MsgTx {
	tx := &wire.MsgTx{}
	for _, output := range outputs {
		tx.TxIn = append(tx.TxIn, &wire.TxIn{PreviousOutPoint: output})
	}
	for _, value := range outputValues {
		tx.TxOut = append(tx.TxOut, &wire.TxOut{Value: value})
	}

	return tx
}

// unspentOutPoints returns the outpoints UnspentOutputs reports.
func unspentOutPoints(t *testing.T, s *Store, ns walletdb.ReadBucket) []wire.OutPoint {
	t.Helper()

	unspent, err := s.UnspentOutputs(ns)
	require.NoError(t, err)
	var ops []wire.OutPoint
	for _, cred := range unspent {
		ops = append(ops, cred.OutPoint)
	}

	return ops
}

// unminedHashes returns the hashes of the transactions UnminedTxs reports, in its order.
func unminedHashes(t *testing.T, s *Store, ns walletdb.ReadBucket) []chainhash.Hash {
	t.Helper()

	txs, err := s.UnminedTxs(ns)
	require.NoError(t, err)
	var hashes []chainhash.Hash
	for _, tx := range txs {
		hashes = append(hashes, tx.TxHash())
	}

	return hashes
}

// Check the outpoints available to spend and the pending transactions that
// reserve the others. The legacy mined total is checked independently.
func (s *scanTestStore) checkFunds(t *testing.T, outputs []wire.OutPoint, pending ...chainhash.Hash) {
	t.Helper()
	s.view(t, func(ns walletdb.ReadBucket) {
		require.ElementsMatch(t, outputs, unspentOutPoints(t, s.store, ns))
		require.ElementsMatch(t, pending, unminedHashes(t, s.store, ns))
		requireStoredBalance(t, ns)
	})
}

func TestPaymentReservationLifecycle(t *testing.T) {
	s := newScanTestStore(t)
	funding, mined := makeBlockMeta(100), makeBlockMeta(200)
	f := s.insert(t, "funding", newCoinBase(1e8), &funding, []uint32{0}, nil)
	pay := spendOutput(&f.Hash, 0, 5e7, 4e7)
	coin := []wire.OutPoint{s.outPoint("funding", 0)}
	s.checkFunds(t, coin)
	p := s.insert(t, "payment", pay, nil, nil, []uint32{1})
	change := []wire.OutPoint{s.outPoint("payment", 1)}
	s.checkFunds(t, change, p.Hash)
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.RemoveUnminedTx(ns, p))
	})
	s.checkFunds(t, coin)

	// Repeated notifications must neither resurrect the spent coin nor
	// duplicate change, even if a mempool notification arrives late.
	for _, b := range []*BlockMeta{nil, &mined} {
		s.insert(t, "payment", pay, b, nil, []uint32{1})
		s.update(t, func(ns walletdb.ReadWriteBucket) {
			duplicate, err := s.store.InsertTxCheckIfExists(ns, p, b)
			require.NoError(t, err)
			require.True(t, duplicate)
		})
	}
	s.insert(t, "payment", pay, nil, nil, []uint32{1})
	s.insert(t, "funding", &f.MsgTx, nil, []uint32{0}, nil)
	s.checkFunds(t, change)
	s.view(t, func(ns walletdb.ReadBucket) {
		require.Nil(t, existsRawUnminedInput(ns, canonicalOutPoint(&f.Hash, 0)))
		require.Nil(t, existsRawUnminedCredit(ns, canonicalOutPoint(&f.Hash, 0)))
		require.Nil(t, existsRawUnminedCredit(ns, canonicalOutPoint(&p.Hash, 1)))
	})

	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.Rollback(ns, mined.Height))
	})
	s.checkFunds(t, change, p.Hash)
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.Rollback(ns, funding.Height))
	})
	s.checkFunds(t, nil)
}

func TestCompetingSpends(t *testing.T) {
	for _, winner := range []string{"first", "replacement", "both inputs"} {
		t.Run(winner, func(t *testing.T) {
			s := newScanTestStore(t)
			funding, mined := makeBlockMeta(100), makeBlockMeta(200)
			f := s.insert(t, "F", newCoinBase(1e8, 2e8), &funding, []uint32{0, 1}, nil)
			s.insert(t, "first", spendOutput(&f.Hash, 0, 5e7), nil, []uint32{0}, nil)
			other := s.insert(t, "other", spendOutput(&f.Hash, 1, 6e7), nil, []uint32{0}, nil)
			replacement := s.insert(t, "replacement", spendOutput(&f.Hash, 0, 4e7), nil, []uint32{0}, nil)
			s.checkFunds(t, []wire.OutPoint{s.outPoint("other", 0), s.outPoint("replacement", 0)},
				other.Hash, replacement.Hash)

			if winner == "both inputs" {
				tx := spendOutputs([]wire.OutPoint{s.outPoint("F", 0), s.outPoint("F", 1)}, 3e7)
				s.insert(t, winner, tx, &mined, []uint32{0}, nil)
				s.checkFunds(t, []wire.OutPoint{s.outPoint(winner, 0)})
				return
			}
			s.insert(t, winner, &s.recs[winner].MsgTx, &mined, []uint32{0}, nil)
			s.checkFunds(t, []wire.OutPoint{s.outPoint(winner, 0), s.outPoint("other", 0)}, other.Hash)
		})
	}
}

func TestRemovingOneConflictKeepsInputReserved(t *testing.T) {
	s := newScanTestStore(t)
	b := makeBlockMeta(100)
	f := s.insert(t, "funding", newCoinBase(1e8), &b, []uint32{0}, nil)
	a := s.insert(t, "first", spendOutput(&f.Hash, 0, 1e7), nil, []uint32{0}, nil)
	// Old stores can hold two pending spends of the same input.
	second := txRecord(t, spendOutput(&f.Hash, 0, 2e7), timeNow())
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		insertUnminedKeepingConflicts(t, ns, second)
		require.NoError(t, s.store.AddCredit(ns, second, nil, 0, false))
		require.NoError(t, s.store.RemoveUnminedTx(ns, second))
	})
	s.checkFunds(t, []wire.OutPoint{s.outPoint("first", 0)}, a.Hash)
}

func TestBatchedCredits(t *testing.T) {
	s := newScanTestStore(t)
	mined := makeBlockMeta(1)
	want := make(map[wire.OutPoint]int64)
	for i := range 4 {
		var block *BlockMeta
		if i < 2 {
			block = &mined
		}
		tx := creditAll(t, spendOutput(&chainhash.Hash{byte(i)}, 0, 10+int64(i), 20+int64(i)))
		s.insertAt(t, block, tx)
		for j, out := range tx.MsgTx.TxOut {
			want[wire.OutPoint{Hash: tx.Hash, Index: uint32(j)}] = out.Value
		}
	}
	s.view(t, func(ns walletdb.ReadBucket) {
		credits, err := s.store.UnspentOutputs(ns)
		require.NoError(t, err)
		require.Len(t, credits, len(want))
		for _, credit := range credits {
			require.Equal(t, want[credit.OutPoint], int64(credit.Amount))
			delete(want, credit.OutPoint)
		}
	})
}
