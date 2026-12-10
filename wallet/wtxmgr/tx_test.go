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

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

var (
	// TstRecvSerializedTx is a mainnet transaction whose output 0 is received by the wallet.
	TstRecvSerializedTx, _ = hex.DecodeString("010000000114d9ff358894c486b4ae11c2a8cf7851b1df64c53d2e511278eff17c22fb7373000000008c493046022100995447baec31ee9f6d4ec0e05cb2a44f6b817a99d5f6de167d1c75354a946410022100c9ffc23b64d770b0e01e7ff4d25fbc2f1ca8091053078a247905c39fce3760b601410458b8e267add3c1e374cf40f1de02b59213a82e1d84c2b94096e22e2f09387009c96debe1d0bcb2356ffdcf65d2a83d4b34e72c62eccd8490dbf2110167783b2bffffffff0280969800000000001976a914479ed307831d0ac19ebc5f63de7d5f1a430ddb9d88ac38bfaa00000000001976a914dadf9e3484f28b385ddeaa6c575c0c0d18e9788a88ac00000000")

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

// txRecord returns a record of tx received at received.
func txRecord(t *testing.T, tx *wire.MsgTx, received time.Time) *TxRecord {
	t.Helper()

	rec, err := NewTxRecordFromMsgTx(tx, received)
	require.NoError(t, err)

	return rec
}

// txRecordFromBytes deserializes a transaction and returns a new record of it.
func txRecordFromBytes(t *testing.T, serializedTx []byte) *TxRecord {
	t.Helper()

	return txRecord(t, fixtureTx(t, serializedTx), time.Now())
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
	tx := wire.MsgTx{
		TxIn: []*wire.TxIn{
			{
				PreviousOutPoint: wire.OutPoint{Index: ^uint32(0)},
			},
		},
	}
	for _, val := range outputValues {
		tx.TxOut = append(tx.TxOut, &wire.TxOut{Value: val})
	}
	return &tx
}

func spendOutput(txHash *chainhash.Hash, index uint32, outputValues ...int64) *wire.MsgTx {
	tx := wire.MsgTx{
		TxIn: []*wire.TxIn{
			{
				PreviousOutPoint: wire.OutPoint{Hash: *txHash, Index: index},
			},
		},
	}
	for _, val := range outputValues {
		tx.TxOut = append(tx.TxOut, &wire.TxOut{Value: val})
	}
	return &tx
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

func TestInsertsCreditsDebitsRollbacks(t *testing.T) {
	t.Parallel()

	recvTx := fixtureTx(t, TstRecvSerializedTx)
	recvHash := recvTx.TxHash()
	// Both blocks have the same hash, at different heights.
	blockHash, err := chainhash.NewHashFromStr("00000000000000017188b968a371bab95aa43522665353b646e41865abae02a4")
	require.NoError(t, err)
	recvBlock := &BlockMeta{
		Block: Block{Hash: *blockHash, Height: 276425},
		Time:  time.Unix(1387737310, 0),
	}
	spendBlock := &BlockMeta{
		Block: Block{Hash: *blockHash, Height: 279143},
		Time:  time.Unix(1389114091, 0),
	}
	const currentHeight = int32(284498)

	// A double spend of the received transaction: output 0 pays 1 PRL instead. The store does not validate
	// transactions, so this is enough to test the removal of a double spend.
	doubleSpendTx := fixtureTx(t, TstRecvSerializedTx)
	doubleSpendTx.TxOut[0].Value = 1e8
	doubleSpendHash := doubleSpendTx.TxHash()
	doubleSpendSerializedTx := serializeTx(t, doubleSpendTx)

	// A "signed" (with invalid signatures) transaction that spends output 0 of the double spend.
	spendingTx := wire.NewMsgTx(wire.TxVersion)
	spendingTx.AddTxIn(wire.NewTxIn(wire.NewOutPoint(&doubleSpendHash, 0), []byte{0, 1, 2, 3, 4}, nil))
	spendingTx.AddTxOut(wire.NewTxOut(1e7, []byte{5, 6, 7, 8, 9}))
	spendingTx.AddTxOut(wire.NewTxOut(9e7, []byte{10, 11, 12, 13, 14}))
	spendingHash := spendingTx.TxHash()
	spendingSerializedTx := serializeTx(t, spendingTx)

	recvAmt := btcutil.Amount(recvTx.TxOut[0].Value)
	doubleSpendAmt := btcutil.Amount(doubleSpendTx.TxOut[0].Value)
	spendingAmt0 := btcutil.Amount(spendingTx.TxOut[0].Value)
	spendingAmt1 := btcutil.Amount(spendingTx.TxOut[1].Value)

	// insertCredit inserts the serialized transaction in block (unmined if nil) and marks output index a credit.
	insertCredit := func(serializedTx []byte, block *BlockMeta, index uint32, change bool) func(
		*Store, walletdb.ReadWriteBucket) error {

		return func(s *Store, ns walletdb.ReadWriteBucket) error {
			rec := txRecordFromBytes(t, serializedTx)
			if err := s.InsertTx(ns, rec, block); err != nil {
				return err
			}
			return s.AddCredit(ns, rec, block, index, change)
		}
	}
	// insertDuplicate inserts the received transaction in block (unmined if nil), checks that inserting it again
	// reports it as already recorded, and marks output 0 a credit.
	insertDuplicate := func(block *BlockMeta) func(*Store, walletdb.ReadWriteBucket) error {
		return func(s *Store, ns walletdb.ReadWriteBucket) error {
			rec := txRecordFromBytes(t, TstRecvSerializedTx)
			if err := s.InsertTx(ns, rec, block); err != nil {
				return err
			}
			if exists, _ := s.InsertTxCheckIfExists(ns, rec, block); !exists {
				return errors.New("duplicate transaction was not found as already recorded")
			}
			return s.AddCredit(ns, rec, block, 0, false)
		}
	}
	insert := func(serializedTx []byte, block *BlockMeta) func(*Store, walletdb.ReadWriteBucket) error {
		return func(s *Store, ns walletdb.ReadWriteBucket) error {
			return s.InsertTx(ns, txRecordFromBytes(t, serializedTx), block)
		}
	}
	rollback := func(height int32) func(*Store, walletdb.ReadWriteBucket) error {
		return func(s *Store, ns walletdb.ReadWriteBucket) error {
			return s.Rollback(ns, height)
		}
	}

	tests := []struct {
		name     string
		f        func(*Store, walletdb.ReadWriteBucket) error
		bal, unc btcutil.Amount
		unspents []wire.OutPoint
		unmined  []chainhash.Hash
	}{
		{
			name: "new store",
			f:    func(*Store, walletdb.ReadWriteBucket) error { return nil },
		},
		{
			name:     "txout insert",
			f:        insertCredit(TstRecvSerializedTx, nil, 0, false),
			unc:      recvAmt,
			unspents: []wire.OutPoint{{Hash: recvHash, Index: 0}},
			unmined:  []chainhash.Hash{recvHash},
		},
		{
			name:     "insert duplicate unconfirmed",
			f:        insertDuplicate(nil),
			unc:      recvAmt,
			unspents: []wire.OutPoint{{Hash: recvHash, Index: 0}},
			unmined:  []chainhash.Hash{recvHash},
		},
		{
			name:     "confirmed txout insert",
			f:        insertCredit(TstRecvSerializedTx, recvBlock, 0, false),
			bal:      recvAmt,
			unspents: []wire.OutPoint{{Hash: recvHash, Index: 0}},
		},
		{
			name:     "insert duplicate confirmed",
			f:        insertDuplicate(recvBlock),
			bal:      recvAmt,
			unspents: []wire.OutPoint{{Hash: recvHash, Index: 0}},
		},
		{
			name:     "rollback confirmed credit",
			f:        rollback(recvBlock.Height),
			unc:      recvAmt,
			unspents: []wire.OutPoint{{Hash: recvHash, Index: 0}},
			unmined:  []chainhash.Hash{recvHash},
		},
		{
			name:     "insert confirmed double spend",
			f:        insertCredit(doubleSpendSerializedTx, recvBlock, 0, false),
			bal:      doubleSpendAmt,
			unspents: []wire.OutPoint{{Hash: doubleSpendHash, Index: 0}},
		},
		{
			name:    "insert unconfirmed debit",
			f:       insert(spendingSerializedTx, nil),
			unmined: []chainhash.Hash{spendingHash},
		},
		{
			name:    "insert unconfirmed debit again",
			f:       insert(doubleSpendSerializedTx, recvBlock),
			unmined: []chainhash.Hash{spendingHash},
		},
		{
			name:     "insert change (index 0)",
			f:        insertCredit(spendingSerializedTx, nil, 0, true),
			unc:      spendingAmt0,
			unspents: []wire.OutPoint{{Hash: spendingHash, Index: 0}},
			unmined:  []chainhash.Hash{spendingHash},
		},
		{
			name:     "insert output back to this own wallet (index 1)",
			f:        insertCredit(spendingSerializedTx, nil, 1, true),
			unc:      spendingAmt0 + spendingAmt1,
			unspents: []wire.OutPoint{{Hash: spendingHash, Index: 0}, {Hash: spendingHash, Index: 1}},
			unmined:  []chainhash.Hash{spendingHash},
		},
		{
			name:     "confirm signed tx",
			f:        insert(spendingSerializedTx, spendBlock),
			bal:      spendingAmt0 + spendingAmt1,
			unspents: []wire.OutPoint{{Hash: spendingHash, Index: 0}, {Hash: spendingHash, Index: 1}},
		},
		{
			name:     "rollback after spending tx",
			f:        rollback(spendBlock.Height + 1),
			bal:      spendingAmt0 + spendingAmt1,
			unspents: []wire.OutPoint{{Hash: spendingHash, Index: 0}, {Hash: spendingHash, Index: 1}},
		},
		{
			name:     "rollback spending tx block",
			f:        rollback(spendBlock.Height),
			unc:      spendingAmt0 + spendingAmt1,
			unspents: []wire.OutPoint{{Hash: spendingHash, Index: 0}, {Hash: spendingHash, Index: 1}},
			unmined:  []chainhash.Hash{spendingHash},
		},
		{
			name:     "rollback double spend tx block",
			f:        rollback(recvBlock.Height),
			unc:      spendingAmt0 + spendingAmt1,
			unspents: []wire.OutPoint{{Hash: spendingHash, Index: 0}, {Hash: spendingHash, Index: 1}},
			unmined:  []chainhash.Hash{doubleSpendHash, spendingHash},
		},
		{
			name:     "insert original recv txout",
			f:        insertCredit(TstRecvSerializedTx, recvBlock, 0, false),
			bal:      recvAmt,
			unspents: []wire.OutPoint{{Hash: recvHash, Index: 0}},
		},
	}

	// The steps run in order on one store, so they are not subtests.
	s, db := testStore(t)
	for _, test := range tests {
		commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
			require.NoError(t, test.f(s, ns), test.name)

			bal, err := s.balance(ns, 1, currentHeight)
			require.NoError(t, err, "%s: confirmed balance", test.name)
			require.Equal(t, test.bal, bal, "%s: balance", test.name)
			unc, err := s.balance(ns, 0, currentHeight)
			require.NoError(t, err, "%s: unconfirmed balance", test.name)
			require.Equal(t, test.unc, unc-bal, "%s: unconfirmed balance", test.name)

			require.ElementsMatch(t, test.unspents, unspentOutPoints(t, s, ns), "%s: unspent outputs", test.name)
			require.ElementsMatch(t, test.unmined, unminedHashes(t, s, ns), "%s: unmined transactions", test.name)
		})
	}
}

// balTest is a balance the released balance formula (Store.balance) must report.
type balTest struct {
	height  int32
	minConf int32
	bal     btcutil.Amount
}

// requireBalances checks every balance of tests, and stops the test after them if any is wrong.
func requireBalances(t *testing.T, s *Store, ns walletdb.ReadBucket, step string, tests []balTest) {
	t.Helper()

	for i, tst := range tests {
		bal, err := s.balance(ns, tst.minConf, tst.height)
		require.NoError(t, err, "%s: balance test %d", step, i)
		assert.Equal(t, tst.bal, bal, "%s: balance test %d (height %d, minConf %d)", step, i, tst.height,
			tst.minConf)
	}
	require.False(t, t.Failed(), "failed balance checks %s", step)
}

func TestCoinbases(t *testing.T) {
	t.Parallel()

	s, db := testStore(t)
	ns := openRW(t, db)

	b100 := BlockMeta{
		Block: Block{Height: 100},
		Time:  time.Now(),
	}

	cb := newCoinBase(20e8, 10e8, 30e8)
	cbRec := txRecord(t, cb, b100.Time)

	// Insert coinbase and mark outputs 0 and 2 as credits.
	require.NoError(t, s.InsertTx(ns, cbRec, &b100))
	require.NoError(t, s.AddCredit(ns, cbRec, &b100, 0, false))
	require.NoError(t, s.AddCredit(ns, cbRec, &b100, 2, false))

	coinbaseMaturity := int32(chaincfg.TestNetParams.CoinbaseMaturity)

	// Balance should be 0 if the coinbase is immature, 50 PRL at and beyond
	// maturity.
	//
	// Outputs when depth is below maturity are never included, no matter
	// the required number of confirmations.  Matured outputs which have
	// greater depth than minConf are still excluded.
	requireBalances(t, s, ns, "after inserting coinbase", []balTest{
		// Next block it is still immature
		{height: b100.Height + coinbaseMaturity - 2, minConf: 0, bal: 0},
		{height: b100.Height + coinbaseMaturity - 2, minConf: coinbaseMaturity, bal: 0},

		// Next block it matures
		{height: b100.Height + coinbaseMaturity - 1, minConf: 0, bal: 50e8},
		{height: b100.Height + coinbaseMaturity - 1, minConf: 1, bal: 50e8},
		{height: b100.Height + coinbaseMaturity - 1, minConf: coinbaseMaturity - 1, bal: 50e8},
		{height: b100.Height + coinbaseMaturity - 1, minConf: coinbaseMaturity, bal: 50e8},
		{height: b100.Height + coinbaseMaturity - 1, minConf: coinbaseMaturity + 1, bal: 0},

		// Matures at this block
		{height: b100.Height + coinbaseMaturity, minConf: 0, bal: 50e8},
		{height: b100.Height + coinbaseMaturity, minConf: 1, bal: 50e8},
		{height: b100.Height + coinbaseMaturity, minConf: coinbaseMaturity, bal: 50e8},
		{height: b100.Height + coinbaseMaturity, minConf: coinbaseMaturity + 1, bal: 50e8},
		{height: b100.Height + coinbaseMaturity, minConf: coinbaseMaturity + 2, bal: 0},
	})

	// Spend an output from the coinbase tx in an unmined transaction when
	// the next block will mature the coinbase.
	spenderA := spendOutput(&cbRec.Hash, 0, 5e8, 15e8)
	spenderARec := txRecord(t, spenderA, time.Now())
	require.NoError(t, s.InsertTx(ns, spenderARec, nil))
	require.NoError(t, s.AddCredit(ns, spenderARec, nil, 0, false))

	balTestsBeforeMaturity := []balTest{
		// Next block it matures
		{height: b100.Height + coinbaseMaturity - 1, minConf: 0, bal: 35e8},
		{height: b100.Height + coinbaseMaturity - 1, minConf: 1, bal: 30e8},
		{height: b100.Height + coinbaseMaturity - 1, minConf: coinbaseMaturity, bal: 30e8},
		{height: b100.Height + coinbaseMaturity - 1, minConf: coinbaseMaturity + 1, bal: 0},

		// Matures at this block
		{height: b100.Height + coinbaseMaturity, minConf: 0, bal: 35e8},
		{height: b100.Height + coinbaseMaturity, minConf: 1, bal: 30e8},
		{height: b100.Height + coinbaseMaturity, minConf: coinbaseMaturity, bal: 30e8},
		{height: b100.Height + coinbaseMaturity, minConf: coinbaseMaturity + 1, bal: 30e8},
		{height: b100.Height + coinbaseMaturity, minConf: coinbaseMaturity + 2, bal: 0},
	}
	requireBalances(t, s, ns, "after spending coinbase with unmined transaction", balTestsBeforeMaturity)

	// Mine the spending transaction in the block the coinbase matures.
	bMaturity := BlockMeta{
		Block: Block{Height: b100.Height + coinbaseMaturity},
		Time:  time.Now(),
	}
	require.NoError(t, s.InsertTx(ns, spenderARec, &bMaturity))

	balTestsMined := []balTest{
		// Maturity height
		{height: bMaturity.Height, minConf: 0, bal: 35e8},
		{height: bMaturity.Height, minConf: 1, bal: 35e8},
		{height: bMaturity.Height, minConf: 2, bal: 30e8},
		{height: bMaturity.Height, minConf: coinbaseMaturity, bal: 30e8},
		{height: bMaturity.Height, minConf: coinbaseMaturity + 1, bal: 30e8},
		{height: bMaturity.Height, minConf: coinbaseMaturity + 2, bal: 0},

		// Next block after maturity height
		{height: bMaturity.Height + 1, minConf: 0, bal: 35e8},
		{height: bMaturity.Height + 1, minConf: 2, bal: 35e8},
		{height: bMaturity.Height + 1, minConf: 3, bal: 30e8},
		{height: bMaturity.Height + 1, minConf: coinbaseMaturity + 2, bal: 30e8},
		{height: bMaturity.Height + 1, minConf: coinbaseMaturity + 3, bal: 0},
	}
	requireBalances(t, s, ns, "mining coinbase spending transaction", balTestsMined)

	// Create another spending transaction which spends the credit from the
	// first spender.  This will be used to test removing the entire
	// conflict chain when the coinbase is later reorged out.
	//
	// Use the same output amount as spender A and mark it as a credit.
	// This will mean the balance tests should report identical results.
	spenderB := spendOutput(&spenderARec.Hash, 0, 5e8)
	spenderBRec := txRecord(t, spenderB, time.Now())
	require.NoError(t, s.InsertTx(ns, spenderBRec, &bMaturity))
	require.NoError(t, s.AddCredit(ns, spenderBRec, &bMaturity, 0, false))
	requireBalances(t, s, ns, "mining second spending transaction", balTestsMined)

	// Reorg out the block that matured the coinbase and check balances
	// again.
	require.NoError(t, s.Rollback(ns, bMaturity.Height))
	requireBalances(t, s, ns, "after reorging maturity block", balTestsBeforeMaturity)

	// Reorg out the block which contained the coinbase.  There should be no
	// more transactions in the store (since the previous outputs referenced
	// by the spending tx no longer exist), and the balance will always be
	// zero.
	require.NoError(t, s.Rollback(ns, b100.Height))
	requireBalances(t, s, ns, "after reorging coinbase block", []balTest{
		// Current height
		{height: b100.Height - 1, minConf: 0, bal: 0},
		{height: b100.Height - 1, minConf: 1, bal: 0},

		// Next height
		{height: b100.Height, minConf: 0, bal: 0},
		{height: b100.Height, minConf: 1, bal: 0},
	})
	require.Empty(t, unminedHashes(t, s, ns), "unmined transactions after coinbase reorg")
}

// TestRemoveUnminedTx tests that if we add an umined transaction, then we're
// able to remove that unmined transaction later along with any of its
// descendants. Any balance modifications due to the unmined transaction should
// be revered.
func TestRemoveUnminedTx(t *testing.T) {
	t.Parallel()

	store, db := testStore(t)

	// In order to reproduce real-world scenarios, we'll use a new database
	// transaction for each interaction with the wallet.
	//
	// We'll start off the test by creating a new coinbase output at height
	// 100 and inserting it into the store.
	b100 := &BlockMeta{
		Block: Block{Height: 100},
		Time:  time.Now(),
	}
	initialBalance := int64(1e8)
	cb := newCoinBase(initialBalance)
	cbRec := txRecord(t, cb, b100.Time)
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, store.InsertTx(ns, cbRec, b100))
		require.NoError(t, store.AddCredit(ns, cbRec, b100, 0, false))
	})

	// Determine the maturity height for the coinbase output created.
	coinbaseMaturity := int32(chaincfg.TestNetParams.CoinbaseMaturity)
	maturityHeight := b100.Block.Height + coinbaseMaturity

	// checkBalance is a helper function that compares the balance of the
	// store with the expected value. The includeUnconfirmed boolean can be
	// used to include the unconfirmed balance as a part of the total
	// balance.
	checkBalance := func(expectedBalance btcutil.Amount, includeUnconfirmed bool) {
		t.Helper()

		minConfs := int32(1)
		if includeUnconfirmed {
			minConfs = 0
		}

		commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
			t.Helper()

			b, err := store.balance(ns, minConfs, maturityHeight)
			require.NoError(t, err)
			require.Equal(t, expectedBalance, b, "balance with %d confirmations", minConfs)
		})
	}

	// Since we don't have any unconfirmed transactions within the store,
	// the total balance reflecting confirmed and unconfirmed outputs should
	// match the initial balance.
	checkBalance(btcutil.Amount(initialBalance), false)
	checkBalance(btcutil.Amount(initialBalance), true)

	// Then, we'll create an unconfirmed spend for the coinbase output and
	// insert it into the store.
	changeAmount := int64(4e7)
	spendTx := spendOutput(&cbRec.Hash, 0, 5e7, changeAmount)
	spendTxRec := txRecord(t, spendTx, time.Now())
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, store.InsertTx(ns, spendTxRec, nil))
		require.NoError(t, store.AddCredit(ns, spendTxRec, nil, 1, true))
	})

	// With the unconfirmed spend inserted into the store, we'll query it
	// for its unconfirmed tranasctions to ensure it was properly added.
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.Equal(t, []chainhash.Hash{spendTx.TxHash()}, unminedHashes(t, store, ns))
	})

	// Now that an unconfirmed spend exists, there should no longer be any
	// confirmed balance. The total balance should now all be unconfirmed
	// and it should match the change amount of the unconfirmed spend
	// tranasction.
	checkBalance(0, false)
	checkBalance(btcutil.Amount(changeAmount), true)

	// Now, we'll remove the unconfirmed spend tranaction from the store.
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, store.RemoveUnminedTx(ns, spendTxRec))
	})

	// We'll query the store one last time for its unconfirmed transactions
	// to ensure the unconfirmed spend was properly removed above.
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.Empty(t, unminedHashes(t, store, ns))
	})

	// Finally, the total balance (including confirmed and unconfirmed)
	// should once again match the initial balance, as the uncofirmed spend
	// has already been removed.
	checkBalance(btcutil.Amount(initialBalance), false)
	checkBalance(btcutil.Amount(initialBalance), true)
}

// TestInsertMempoolTxAlreadyConfirmed ensures that transactions that already
// exist within the store as confirmed cannot be added as unconfirmed.
func TestInsertMempoolTxAlreadyConfirmed(t *testing.T) {
	t.Parallel()

	store, db := testStore(t)

	// In order to reproduce real-world scenarios, we'll use a new database
	// transaction for each interaction with the wallet.
	//
	// We'll start off the test by creating a new coinbase output at height
	// 100 and inserting it into the store.
	b100 := &BlockMeta{
		Block: Block{Height: 100},
		Time:  time.Now(),
	}
	txRec := txRecord(t, newCoinBase(1e8), b100.Time)
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, store.InsertTx(ns, txRec, b100))
	})

	// checkStore is a helper we'll use to ensure the transaction only
	// exists within the store's confirmed bucket.
	checkStore := func() {
		t.Helper()

		commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
			require.Nil(t, existsRawUnmined(ns, txRec.Hash[:]), "transaction in unconfirmed bucket")
			_, v := existsTxRecord(ns, &txRec.Hash, &b100.Block)
			require.NotNil(t, v, "transaction in confirmed bucket")
		})
	}

	checkStore()

	// Inserting the transaction again as unconfirmed should result in a
	// NOP, i.e., no error should be returned and no disk modifications are
	// needed.
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, store.InsertTx(ns, txRec, nil))
	})

	checkStore()
}

// TestInsertMempoolTxAfterSpentOutput ensures that transactions that were
// both confirmed and spent cannot be added as unconfirmed.
func TestInsertMempoolTxAfterSpentOutput(t *testing.T) {
	t.Parallel()

	store, db := testStore(t)

	// First we add a confirmed transaction to the wallet.
	b100 := BlockMeta{
		Block: Block{Height: 100},
		Time:  time.Now(),
	}
	cbRec := txRecord(t, newCoinBase(1e8), b100.Time)
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, store.InsertTx(ns, cbRec, &b100))
		require.NoError(t, store.AddCredit(ns, cbRec, &b100, 0, false))
	})

	// Then create a transaction that spends the previous tx output.
	b101 := BlockMeta{
		Block: Block{Height: 101},
		Time:  time.Now(),
	}
	spendRec := txRecord(t, spendOutput(&cbRec.Hash, 0, 1e7), time.Now())

	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		// We add the spending tx to the wallet as confirmed.
		require.NoError(t, store.InsertTx(ns, spendRec, &b101))
		require.NoError(t, store.AddCredit(ns, spendRec, &b101, 0, false))

		// We now adding the original transaction as mempool to simulate
		// a real case where trying to broadcast a tx after it has been
		// confirmed and spent.
		require.NoError(t, store.InsertTx(ns, cbRec, nil))
		require.NoError(t, store.AddCredit(ns, cbRec, nil, 0, false))
	})

	// now we check that there no unminedCredit exists for the original tx.
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		k := canonicalOutPoint(&cbRec.Hash, 0)
		require.Nil(t, existsRawUnminedCredit(ns, k), "output in unmined credit bucket")
	})
}

// TestOutputsAfterRemoveDoubleSpend ensures that when we remove a transaction
// that double spends an existing output within the wallet, it doesn't remove
// any other spending transactions of the same output.
func TestOutputsAfterRemoveDoubleSpend(t *testing.T) {
	t.Parallel()

	store, db := testStore(t)

	// In order to reproduce real-world scenarios, we'll use a new database
	// transaction for each interaction with the wallet.
	//
	// We'll start off the test by creating a new coinbase output at height
	// 100 and inserting it into the store.
	b100 := BlockMeta{
		Block: Block{Height: 100},
		Time:  time.Now(),
	}
	cbRec := txRecord(t, newCoinBase(1e8), b100.Time)
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, store.InsertTx(ns, cbRec, &b100))
		require.NoError(t, store.AddCredit(ns, cbRec, nil, 0, false))
	})

	// We'll create three spending transactions for the same output and add
	// them to the store, keeping all three as an older release did.
	const numSpendRecs = 3
	spendRecs := make([]*TxRecord, 0, numSpendRecs)
	for i := 0; i < numSpendRecs; i++ {
		amt := int64((i + 1) * 1e7)
		spendRec := txRecord(t, spendOutput(&cbRec.Hash, 0, amt), time.Now())
		commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
			insertUnminedKeepingConflicts(t, ns, spendRec)
			require.NoError(t, store.AddCredit(ns, spendRec, nil, 0, false))
		})

		spendRecs = append(spendRecs, spendRec)
	}

	// checkOutputs is a helper closure we'll use to ensure none of the
	// other outputs from spending transactions have been removed from the
	// store just because we removed one of the spending transactions.
	checkOutputs := func(txs ...*TxRecord) {
		t.Helper()

		var ops []wire.OutPoint
		for _, tx := range txs {
			for i := range tx.MsgTx.TxOut {
				ops = append(ops, wire.OutPoint{Hash: tx.Hash, Index: uint32(i)})
			}
		}

		commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
			t.Helper()

			require.ElementsMatch(t, ops, unspentOutPoints(t, store, ns))
		})
	}

	// All of the outputs of our spending transactions should exist.
	checkOutputs(spendRecs...)

	// We'll then remove the last transaction we crafted from the store and
	// check our outputs again to ensure they still exist.
	spendToRemove := spendRecs[numSpendRecs-1]
	spendRecs = spendRecs[:numSpendRecs-1]
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, store.RemoveUnminedTx(ns, spendToRemove))
	})

	checkOutputs(spendRecs...)
}

// TestInsertMempoolDoubleSpendTx ensures that when a double spend occurs, the second unmined spend replaces the first,
// and that whichever of them confirms, the other one is gone from the wallet's store.
func TestInsertMempoolDoubleSpendTx(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		first bool
	}{
		{name: "first spend confirms", first: true},
		{name: "second spend confirms", first: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			store, db := testStore(t)

			// In order to reproduce real-world scenarios, we'll use a new database
			// transaction for each interaction with the wallet.
			//
			// We'll start off the test by creating a new coinbase output at height
			// 100 and inserting it into the store.
			b100 := BlockMeta{
				Block: Block{Height: 100},
				Time:  time.Now(),
			}
			cbRec := txRecord(t, newCoinBase(1e8), b100.Time)
			commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
				require.NoError(t, store.InsertTx(ns, cbRec, &b100))
				require.NoError(t, store.AddCredit(ns, cbRec, &b100, 0, false))
			})

			// Then, we'll create two spends from the same coinbase output, in order
			// to replicate a double spend scenario.
			firstSpendRec := txRecord(t, spendOutput(&cbRec.Hash, 0, 5e7, 5e7), time.Now())
			secondSpendRec := txRecord(t, spendOutput(&cbRec.Hash, 0, 4e7, 6e7), time.Now())

			// We'll insert both of them into the store without confirming them.
			for _, rec := range []*TxRecord{firstSpendRec, secondSpendRec} {
				commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
					require.NoError(t, store.InsertTx(ns, rec, nil))
					require.NoError(t, store.AddCredit(ns, rec, nil, 0, false))
				})
			}

			// Only the second spend, which replaced the first, is left within the
			// unconfirmed transactions in the wallet's store.
			commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
				require.Equal(t, []chainhash.Hash{secondSpendRec.Hash}, unminedHashes(t, store, ns))
				require.Equal(t, []wire.OutPoint{{Hash: secondSpendRec.Hash, Index: 0}},
					unspentOutPoints(t, store, ns))
			})

			// Then, we'll confirm either the first or second spend, depending on
			// the case, with a height deep enough that allows us to
			// succesfully spend the coinbase output.
			coinbaseMaturity := int32(chaincfg.TestNetParams.CoinbaseMaturity)
			bMaturity := BlockMeta{
				Block: Block{Height: b100.Height + coinbaseMaturity},
				Time:  time.Now(),
			}

			confirmedSpendRec := secondSpendRec
			if tc.first {
				confirmedSpendRec = firstSpendRec
			}
			commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
				require.NoError(t, store.InsertTx(ns, confirmedSpendRec, &bMaturity))
				require.NoError(t, store.AddCredit(ns, confirmedSpendRec, &bMaturity, 0, false))
			})

			// This should now trigger the store to remove any other pending double
			// spends for this coinbase output, as we've already seen the confirmed
			// one. Therefore, we shouldn't see any other unconfirmed transactions
			// within it. We also ensure that the transaction that confirmed and is
			// now listed as a UTXO within the wallet is the correct one.
			commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
				require.Empty(t, unminedHashes(t, store, ns), "unmined transactions")
				require.Equal(t, []wire.OutPoint{{Hash: confirmedSpendRec.Hash, Index: 0}},
					unspentOutPoints(t, store, ns))
			})
		})
	}
}

// TestInsertConfirmedDoubleSpendTx tests that when one or more double spends
// occur and a spending transaction confirms that was not known to the wallet,
// then the unconfirmed double spends within the mempool should be removed from
// the wallet's store.
func TestInsertConfirmedDoubleSpendTx(t *testing.T) {
	t.Parallel()

	store, db := testStore(t)

	// insertCredit records rec, mined in block or unmined if block is nil, and marks output 0 a credit, in its own
	// database transaction to reproduce real-world scenarios.
	insertCredit := func(rec *TxRecord, block *BlockMeta) {
		t.Helper()

		commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
			require.NoError(t, store.InsertTx(ns, rec, block))
			require.NoError(t, store.AddCredit(ns, rec, block, 0, false))
		})
	}

	// We'll start off the test by creating a new coinbase output at height
	// 100 and inserting it into the store.
	b100 := BlockMeta{
		Block: Block{Height: 100},
		Time:  time.Now(),
	}
	cbRec1 := txRecord(t, newCoinBase(1e8), b100.Time)
	insertCredit(cbRec1, &b100)

	// Then, we'll create three spends from the same coinbase output. The
	// second replaces the first, while the last should confirm and remove
	// the remaining unconfirmed from the wallet's store.
	insertCredit(txRecord(t, spendOutput(&cbRec1.Hash, 0, 5e7), time.Now()), nil)
	insertCredit(txRecord(t, spendOutput(&cbRec1.Hash, 0, 4e7), time.Now()), nil)

	// We'll also create another output and have one unconfirmed and one
	// confirmed spending transaction also spend it.
	cbRec2 := txRecord(t, newCoinBase(2e8), b100.Time)
	insertCredit(cbRec2, &b100)
	insertCredit(txRecord(t, spendOutput(&cbRec2.Hash, 0, 5e7), time.Now()), nil)

	// At this point, we should see one unconfirmed spend of each coinbase
	// output within the store.
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.Len(t, unminedHashes(t, store, ns), 2, "unmined transactions")
	})

	// Then, we'll insert the confirmed spend at a height deep enough that
	// allows us to successfully spend the coinbase outputs.
	coinbaseMaturity := int32(chaincfg.TestNetParams.CoinbaseMaturity)
	bMaturity := BlockMeta{
		Block: Block{Height: b100.Height + coinbaseMaturity},
		Time:  time.Now(),
	}
	outputsToSpend := []wire.OutPoint{
		{Hash: cbRec1.Hash, Index: 0},
		{Hash: cbRec2.Hash, Index: 0},
	}
	confirmedSpendRec := txRecord(t, spendOutputs(outputsToSpend, 3e7), bMaturity.Time)
	insertCredit(confirmedSpendRec, &bMaturity)

	// Now that the confirmed spend exists within the store, we should no
	// longer see the unconfirmed spends within it. We also ensure that the
	// transaction that confirmed and is now listed as a UTXO within the
	// wallet is the correct one.
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.Empty(t, unminedHashes(t, store, ns), "unmined transactions")
		require.Equal(t, []wire.OutPoint{{Hash: confirmedSpendRec.Hash, Index: 0}}, unspentOutPoints(t, store, ns))
	})
}

// TestAddDuplicateCreditAfterConfirm aims to test the case where a duplicate
// unconfirmed credit is added to the store after the intial credit has already
// confirmed. This can lead to outputs being duplicated in the store, which can
// lead to creating double spends when querying the wallet's UTXO set.
func TestAddDuplicateCreditAfterConfirm(t *testing.T) {
	t.Parallel()

	store, db := testStore(t)

	// insertCredit records rec, mined in block or unmined if block is nil, and marks output index a credit, in its
	// own database transaction to reproduce real-world scenarios.
	insertCredit := func(rec *TxRecord, block *BlockMeta, index uint32, change bool) {
		t.Helper()

		commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
			require.NoError(t, store.InsertTx(ns, rec, block))
			require.NoError(t, store.AddCredit(ns, rec, block, index, change))
		})
	}
	requireUnspent := func(want wire.OutPoint) {
		t.Helper()

		commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
			require.Equal(t, []wire.OutPoint{want}, unspentOutPoints(t, store, ns))
		})
	}

	// We'll start off the test by creating a new coinbase output at height
	// 100 and inserting it into the store.
	b100 := &BlockMeta{
		Block: Block{Height: 100},
		Time:  time.Now(),
	}
	cbRec := txRecord(t, newCoinBase(1e8), b100.Time)
	insertCredit(cbRec, b100, 0, false)

	// We'll confirm that there is one unspent output in the store, which
	// should be the coinbase output created above.
	requireUnspent(wire.OutPoint{Hash: cbRec.Hash, Index: 0})

	// Then, we'll create an unconfirmed spend for the coinbase output.
	b101 := &BlockMeta{
		Block: Block{Height: 101},
		Time:  time.Now(),
	}
	spendTxRec := txRecord(t, spendOutput(&cbRec.Hash, 0, 5e7, 4e7), b101.Time)
	insertCredit(spendTxRec, nil, 1, true)

	// Confirm the spending transaction at the next height.
	insertCredit(spendTxRec, b101, 1, true)

	// We should see one unspent output within the store once again, this
	// time being the change output of the spending transaction.
	requireUnspent(wire.OutPoint{Hash: spendTxRec.Hash, Index: 1})

	// Now, we'll insert the spending transaction once again, this time as
	// unconfirmed. This can happen if the backend happens to forward an
	// unconfirmed chain.RelevantTx notification to the client even after it
	// has confirmed, which results in us adding it to the store once again.
	insertCredit(spendTxRec, nil, 1, true)

	// Finally, we'll ensure the change output is still the only unspent
	// output within the store.
	requireUnspent(wire.OutPoint{Hash: spendTxRec.Hash, Index: 1})
}

// TestInsertMempoolTxAndConfirm ensures that there aren't any lingering
// unconfirmed records for a transaction that existed within the store as
// unconfirmed before becoming confirmed.
func TestInsertMempoolTxAndConfirm(t *testing.T) {
	t.Parallel()

	store, db := testStore(t)

	// Create a transaction which we'll insert into the store as
	// unconfirmed.
	tx := newCoinBase(1e8)
	txRec := txRecord(t, tx, time.Now())
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, store.InsertTx(ns, txRec, nil))
		require.NoError(t, store.AddCredit(ns, txRec, nil, 0, false))
	})

	// Then, proceed to confirm it.
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		block := &BlockMeta{
			Block: Block{Height: 1337},
			Time:  time.Now(),
		}
		require.NoError(t, store.InsertTx(ns, txRec, block))
		require.NoError(t, store.AddCredit(ns, txRec, block, 0, false))
	})

	// We should not see any lingering unconfirmed records for it once it's
	// been confirmed.
	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		for _, input := range tx.TxIn {
			prevOut := input.PreviousOutPoint
			k := canonicalOutPoint(&prevOut.Hash, prevOut.Index)
			require.Nil(t, existsRawUnminedInput(ns, k), "transaction input %v as unconfirmed", prevOut)
		}
		require.Nil(t, existsRawUnmined(ns, txRec.Hash[:]), "transaction as unconfirmed")
		for i := range tx.TxOut {
			k := canonicalOutPoint(&txRec.Hash, uint32(i))
			require.Nil(t, existsRawUnminedCredit(ns, k), "transaction output %v as unconfirmed", i)
		}
	})
}
