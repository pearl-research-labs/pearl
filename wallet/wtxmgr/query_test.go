// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"encoding/binary"
	"encoding/hex"
	"slices"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type queryState struct {
	// slice items are ordered by height, mempool comes last.
	blocks    [][]TxDetails
	txDetails map[chainhash.Hash][]TxDetails
}

func newQueryState() *queryState {
	return &queryState{
		txDetails: make(map[chainhash.Hash][]TxDetails),
	}
}

func (q *queryState) deepCopy() *queryState {
	cpy := newQueryState()
	for _, blockDetails := range q.blocks {
		var cpyDetails []TxDetails
		for _, detail := range blockDetails {
			cpyDetails = append(cpyDetails, *deepCopyTxDetails(&detail))
		}
		cpy.blocks = append(cpy.blocks, cpyDetails)
	}
	cpy.txDetails = make(map[chainhash.Hash][]TxDetails)
	for txHash, details := range q.txDetails {
		detailsSlice := make([]TxDetails, len(details))
		for i, detail := range details {
			detailsSlice[i] = *deepCopyTxDetails(&detail)
		}
		cpy.txDetails[txHash] = detailsSlice
	}
	return cpy
}

func deepCopyTxDetails(d *TxDetails) *TxDetails {
	cpy := *d
	cpy.MsgTx = *d.MsgTx.Copy()
	cpy.Credits = make([]CreditRecord, len(d.Credits))
	copy(cpy.Credits, d.Credits)
	cpy.Debits = make([]DebitRecord, len(d.Debits))
	copy(cpy.Debits, d.Debits)
	return &cpy
}

// requireState requires that the store's queries report q: RangeTransactions over every height in both
// directions, UniqueTxDetails for every recorded incidence and TxDetails for the latest one of each hash.
func (q *queryState) requireState(t *testing.T, s *Store, ns walletdb.ReadBucket, changeDesc string) {
	t.Helper()

	fwdBlocks := q.blocks
	revBlocks := slices.Clone(q.blocks)
	slices.Reverse(revBlocks)
	requireRange := func(begin, end int32, blocks [][]TxDetails, direction string) {
		t.Helper()

		err := s.RangeTransactions(ns, begin, end, func(got []TxDetails) (bool, error) {
			require.NotEmpty(t, blocks, "%s: entered range (%s) when no more details expected", changeDesc,
				direction)
			exp := blocks[0]
			require.Len(t, got, len(exp), "%s: len(details) in transaction range (%s)", changeDesc, direction)
			for i := range got {
				requireEqualTxDetails(t, &exp[i], &got[i], "%s: range of transaction details (%s)", changeDesc,
					direction)
			}
			blocks = blocks[1:]
			return false, nil
		})
		require.NoError(t, err, "%s: RangeTransactions (%s iteration)", changeDesc, direction)
		require.Empty(t, blocks, "%s: details not reached by RangeTransactions (%s)", changeDesc, direction)
	}
	requireRange(0, -1, fwdBlocks, "forwards")
	requireRange(-1, 0, revBlocks, "reverse")

	for txHash, details := range q.txDetails {
		for _, detail := range details {
			blk := &detail.Block.Block
			if blk.Height == -1 {
				blk = nil
			}
			d, err := s.UniqueTxDetails(ns, &txHash, blk)
			require.NoError(t, err)
			require.NotNil(t, d, "%s: found no matching transaction at height %d", changeDesc, detail.Block.Height)
			requireEqualTxDetails(t, &detail, d, "%s: details of transaction %v", changeDesc, txHash)
		}

		// For the most recent tx with this hash, check that
		// TxDetails (not looking up a tx at any particular
		// height) matches the last.
		d, err := s.TxDetails(ns, &txHash)
		require.NoError(t, err)
		require.NotNil(t, d, "%s: latest details of transaction %v", changeDesc, txHash)
		requireEqualTxDetails(t, &details[len(details)-1], d, "%s: latest details of transaction %v", changeDesc,
			txHash)
	}
}

// requireEqualTxDetails requires that got has the details of exp. A nil and an empty credit or debit slice are
// equal.
func requireEqualTxDetails(t *testing.T, exp, got *TxDetails, msgAndArgs ...any) {
	t.Helper()

	requireSameTx(t, &exp.MsgTx, &got.MsgTx, msgAndArgs...)
	require.Equal(t, exp.Hash, got.Hash, msgAndArgs...)
	require.Equal(t, exp.Received, got.Received, msgAndArgs...)
	require.Equal(t, exp.Block, got.Block, msgAndArgs...)
	require.Equal(t, append([]CreditRecord{}, exp.Credits...), append([]CreditRecord{}, got.Credits...),
		msgAndArgs...)
	require.Equal(t, append([]DebitRecord{}, exp.Debits...), append([]DebitRecord{}, got.Debits...),
		msgAndArgs...)
}

// requireSameTx requires that got serializes to the same bytes as exp.
func requireSameTx(t *testing.T, exp, got *wire.MsgTx, msgAndArgs ...any) {
	t.Helper()

	require.Equal(t, hex.EncodeToString(serializeTx(t, exp)), hex.EncodeToString(serializeTx(t, got)),
		msgAndArgs...)
}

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

type queryTest struct {
	desc    string
	updates func(ns walletdb.ReadWriteBucket) error
	state   *queryState
}

// runQueryTests applies the updates of each test in turn, each in its own database transaction, and requires the
// state of the test after it. The tests depend on each other, so they are not subtests.
func runQueryTests(t *testing.T, s *Store, db walletdb.DB, tests []queryTest) {
	t.Helper()

	for _, tst := range tests {
		commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
			require.NoError(t, tst.updates(ns), tst.desc)
			tst.state.requireState(t, s, ns, tst.desc)
		})
	}
}

func TestStoreQueries(t *testing.T) {
	t.Parallel()

	var tests []queryTest

	// Create the store and test initial state.
	s, db := testStore(t)

	lastState := newQueryState()
	tests = append(tests, queryTest{
		desc:    "initial store",
		updates: func(walletdb.ReadWriteBucket) error { return nil },
		state:   lastState,
	})

	// Insert an unmined transaction.  Mark no credits yet.
	txA := spendOutput(&chainhash.Hash{}, 0, 100e8)
	recA := txRecord(t, txA, timeNow())
	newState := lastState.deepCopy()
	newState.blocks = [][]TxDetails{
		{
			{
				TxRecord: *recA,
				Block:    BlockMeta{Block: Block{Height: -1}},
			},
		},
	}
	newState.txDetails[recA.Hash] = []TxDetails{
		newState.blocks[0][0],
	}
	lastState = newState
	tests = append(tests, queryTest{
		desc: "insert tx A unmined",
		updates: func(ns walletdb.ReadWriteBucket) error {
			return s.InsertTx(ns, recA, nil)
		},
		state: newState,
	})

	// Add txA:0 as a change credit.
	newState = lastState.deepCopy()
	newState.blocks[0][0].Credits = []CreditRecord{
		{
			Index:  0,
			Amount: btcutil.Amount(recA.MsgTx.TxOut[0].Value),
			Spent:  false,
			Change: true,
		},
	}
	newState.txDetails[recA.Hash][0].Credits = newState.blocks[0][0].Credits
	lastState = newState
	tests = append(tests, queryTest{
		desc: "mark unconfirmed txA:0 as credit",
		updates: func(ns walletdb.ReadWriteBucket) error {
			return s.AddCredit(ns, recA, nil, 0, true)
		},
		state: newState,
	})

	// Insert another unmined transaction which spends txA:0, splitting the
	// amount into outputs of 40 and 60 PRL.
	txB := spendOutput(&recA.Hash, 0, 40e8, 60e8)
	recB := txRecord(t, txB, timeNow())
	newState = lastState.deepCopy()
	newState.blocks[0][0].Credits[0].Spent = true
	newState.blocks[0] = append(newState.blocks[0], TxDetails{
		TxRecord: *recB,
		Block:    BlockMeta{Block: Block{Height: -1}},
		Debits: []DebitRecord{
			{
				Amount: btcutil.Amount(recA.MsgTx.TxOut[0].Value),
				Index:  0, // recB.MsgTx.TxIn index
			},
		},
	})
	newState.txDetails[recA.Hash][0].Credits[0].Spent = true
	newState.txDetails[recB.Hash] = []TxDetails{newState.blocks[0][1]}
	lastState = newState
	tests = append(tests, queryTest{
		desc: "insert tx B unmined",
		updates: func(ns walletdb.ReadWriteBucket) error {
			return s.InsertTx(ns, recB, nil)
		},
		state: newState,
	})
	newState = lastState.deepCopy()
	newState.blocks[0][1].Credits = []CreditRecord{
		{
			Index:  0,
			Amount: btcutil.Amount(recB.MsgTx.TxOut[0].Value),
			Spent:  false,
			Change: false,
		},
	}
	newState.txDetails[recB.Hash][0].Credits = newState.blocks[0][1].Credits
	lastState = newState
	tests = append(tests, queryTest{
		desc: "mark txB:0 as non-change credit",
		updates: func(ns walletdb.ReadWriteBucket) error {
			return s.AddCredit(ns, recB, nil, 0, false)
		},
		state: newState,
	})

	// Mine tx A at block 100.  Leave tx B unmined.
	b100 := makeBlockMeta(100)
	newState = lastState.deepCopy()
	newState.blocks[0] = newState.blocks[0][:1]
	newState.blocks[0][0].Block = b100
	newState.blocks = append(newState.blocks, lastState.blocks[0][1:])
	newState.txDetails[recA.Hash][0].Block = b100
	lastState = newState
	tests = append(tests, queryTest{
		desc: "mine tx A",
		updates: func(ns walletdb.ReadWriteBucket) error {
			return s.InsertTx(ns, recA, &b100)
		},
		state: newState,
	})

	// Mine tx B at block 101.
	b101 := makeBlockMeta(101)
	newState = lastState.deepCopy()
	newState.blocks[1][0].Block = b101
	newState.txDetails[recB.Hash][0].Block = b101
	lastState = newState
	tests = append(tests, queryTest{
		desc: "mine tx B",
		updates: func(ns walletdb.ReadWriteBucket) error {
			return s.InsertTx(ns, recB, &b101)
		},
		state: newState,
	})

	runQueryTests(t, s, db, tests)

	// Run some additional query tests with the current store's state:
	//   - Verify that querying for a transaction not in the store returns
	//     nil without failure.
	//   - Verify that querying for a unique transaction at the wrong block
	//     returns nil without failure.
	//   - Verify that breaking early on RangeTransactions stops further
	//     iteration.

	commitDBTx(t, db, func(ns walletdb.ReadWriteBucket) {
		missingRec := txRecord(t, spendOutput(&recB.Hash, 0, 40e8), timeNow())
		missingBlock := makeBlockMeta(102)
		missingDetails, err := s.TxDetails(ns, &missingRec.Hash)
		require.NoError(t, err)
		require.Nil(t, missingDetails, "details of a transaction not in the store")
		missingUniqueTests := []struct {
			hash  *chainhash.Hash
			block *Block
		}{
			{&missingRec.Hash, &b100.Block},
			{&missingRec.Hash, &missingBlock.Block},
			{&missingRec.Hash, nil},
			{&recB.Hash, &b100.Block},
			{&recB.Hash, &missingBlock.Block},
			{&recB.Hash, nil},
		}
		for _, tst := range missingUniqueTests {
			missingDetails, err = s.UniqueTxDetails(ns, tst.hash, tst.block)
			require.NoError(t, err)
			assert.Nil(t, missingDetails, "unique details of %v in block %v", tst.hash, tst.block)
		}

		// rangeCalls returns how often RangeTransactions(begin, end) calls a function that asks it to stop.
		rangeCalls := func(begin, end int32) int {
			t.Helper()

			iterations := 0
			err := s.RangeTransactions(ns, begin, end, func([]TxDetails) (bool, error) {
				iterations++
				return true, nil
			})
			require.NoError(t, err)
			return iterations
		}
		assert.Equal(t, 1, rangeCalls(0, -1), "RangeTransactions (forwards) calls")
		assert.Equal(t, 1, rangeCalls(-1, 0), "RangeTransactions (reverse) calls")
		// Make sure it also breaks early after one iteration through unmined transactions.
		require.NoError(t, s.Rollback(ns, b101.Height))
		assert.Equal(t, 1, rangeCalls(-1, 0), "RangeTransactions (reverse) calls with unmined transactions")
	})

	// None of the above tests have tested RangeTransactions with multiple
	// txs per block, so do that now.  Start by moving tx B to block 100
	// (same block as tx A), and then rollback from block 100 onwards so
	// both are unmined.
	newState = lastState.deepCopy()
	newState.blocks[0] = append(newState.blocks[0], newState.blocks[1]...)
	newState.blocks[0][1].Block = b100
	newState.blocks = newState.blocks[:1]
	newState.txDetails[recB.Hash][0].Block = b100
	lastState = newState
	tests = append(tests[:0:0], queryTest{
		desc: "move tx B to block 100",
		updates: func(ns walletdb.ReadWriteBucket) error {
			return s.InsertTx(ns, recB, &b100)
		},
		state: newState,
	})
	newState = lastState.deepCopy()
	newState.blocks[0][0].Block = makeBlockMeta(-1)
	newState.blocks[0][1].Block = makeBlockMeta(-1)
	newState.txDetails[recA.Hash][0].Block = makeBlockMeta(-1)
	newState.txDetails[recB.Hash][0].Block = makeBlockMeta(-1)
	lastState = newState
	tests = append(tests, queryTest{
		desc: "rollback block 100",
		updates: func(ns walletdb.ReadWriteBucket) error {
			return s.Rollback(ns, b100.Height)
		},
		state: newState,
	})

	runQueryTests(t, s, db, tests)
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
