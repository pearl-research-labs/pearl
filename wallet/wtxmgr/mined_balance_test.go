// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math/rand"
	"sort"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// The store keeps, under the root key "bal", the total of the mined credits that no mined transaction spends. The
// current code never reads it for a balance, but released binaries (v1.1.5 to v1.6.0) compute getbalance and getinfo
// from it through Store.Balance, so a database written by this code must keep it exact for a downgrade. The tests in
// this file check it against the credits themselves after every change.

// requireStoredBalance requires that the mined balance stored in the root bucket ns of a store equals the total of the
// mined credits not spent by a mined transaction, as read from the raw credits bucket, and that the unspent index
// holds exactly those credits. A spent credit must name a debit that records its key and amount. It returns the
// stored balance.
func requireStoredBalance(t *testing.T, ns walletdb.ReadBucket) btcutil.Amount {
	t.Helper()

	v := ns.Get([]byte("bal"))
	require.Len(t, v, 8, "stored mined balance")
	stored := btcutil.Amount(binary.BigEndian.Uint64(v))

	var unspentTotal btcutil.Amount
	wantUnspent := make(map[string]string)
	debits := ns.NestedReadBucket(bucketDebits)
	err := ns.NestedReadBucket(bucketCredits).ForEach(func(k, v []byte) error {
		// Key: transaction hash, block height, block hash, output index. Value: amount, flags (0x01 spent) and,
		// when spent, the key of the spending debit.
		require.Len(t, k, 72, "credit key")
		require.GreaterOrEqual(t, len(v), 9, "credit value of %x", k)
		amount := btcutil.Amount(binary.BigEndian.Uint64(v[:8]))
		if v[8]&0x01 != 0 {
			require.Len(t, v, 81, "spent credit value of %x", k)
			debit := debits.Get(v[9:81])
			require.NotNil(t, debit, "debit %x spending credit %x", v[9:81], k)
			require.Equal(t, v[:8], debit[:8], "amount of debit %x", v[9:81])
			require.Equal(t, k, debit[8:80], "credit of debit %x", v[9:81])
			return nil
		}
		unspentTotal += amount
		outPoint := append(append([]byte{}, k[:32]...), k[68:72]...)
		wantUnspent[hex.EncodeToString(outPoint)] = hex.EncodeToString(k[32:68])
		return nil
	})
	require.NoError(t, err)

	require.Equal(t, wantUnspent, bucketEntries(t, ns, bucketUnspent, nil), "unspent index")
	require.Equal(t, unspentTotal, stored, "stored mined balance against the unspent mined credits")
	return stored
}

// TestStoredMinedBalance walks a store through mined and unmined credits, spends by mined and unmined transactions,
// rollbacks, re-mining, double spends, removals and duplicate inserts, and checks the stored mined balance after
// every step, both against the credits and against the value worked out by hand.
func TestStoredMinedBalance(t *testing.T) {
	t.Parallel()

	s := newScanTestStore(t)
	block := func(height int32, tag byte) *BlockMeta {
		b := BlockMeta{Block: Block{Height: height}, Time: time.Unix(1700000000+int64(height), 0)}
		binary.BigEndian.PutUint32(b.Hash[:4], uint32(height))
		b.Hash[4] = tag
		return &b
	}
	update := func(f func(ns walletdb.ReadWriteBucket) error) {
		t.Helper()
		s.update(t, func(ns walletdb.ReadWriteBucket) { require.NoError(t, f(ns)) })
	}
	rollback := func(height int32) {
		t.Helper()
		update(func(ns walletdb.ReadWriteBucket) error { return s.store.Rollback(ns, height) })
	}
	unminedNames := func() []string {
		t.Helper()
		var names []string
		s.view(t, func(ns walletdb.ReadBucket) {
			hashes, err := s.store.UnminedTxHashes(ns)
			require.NoError(t, err)
			for _, h := range hashes {
				for name, rec := range s.recs {
					if rec.Hash == *h {
						names = append(names, name)
					}
				}
			}
		})
		sort.Strings(names)
		return names
	}
	step := func(name string, want btcutil.Amount) {
		t.Helper()
		s.view(t, func(ns walletdb.ReadBucket) { require.Equal(t, want, requireStoredBalance(t, ns), name) })
	}

	step("empty", 0)

	// Mined credits in several blocks, with change, a coinbase, and an output that is not the wallet's.
	b100, b101, b102 := block(100, 0), block(101, 0), block(102, 0)
	s.insert(t, "F1", spendOutput(&chainhash.Hash{0xa1}, 0, 10e8, 2e8, 3e8), b100, []uint32{0, 2}, []uint32{1})
	step("F1 mined", 15e8)
	s.insert(t, "CB", newCoinBase(50e8, 7e8), b101, []uint32{0, 1}, nil)
	step("coinbase mined", 72e8)
	s.insert(t, "F2", spendOutput(&chainhash.Hash{0xa2}, 0, 4e8, 1e8), b102, []uint32{0}, nil)
	step("F2 mined", 76e8)

	// A spend by an unmined transaction leaves the stored balance alone; mining the spender takes the spent credit
	// out and moves the spender's change in.
	uTx := spendOutput(s.hash("F1"), 2, 29e7)
	s.insert(t, "U", uTx, nil, nil, []uint32{0})
	step("F1:2 spent by unmined U", 76e8)
	s.insert(t, "U", uTx, block(103, 0), nil, []uint32{0})
	step("U mined", 76e8-3e8+29e7)

	// A transaction inserted mined that spends two mined credits, one of them a coinbase output.
	mTx := spendOutputs([]wire.OutPoint{s.outPoint("F1", 0), s.outPoint("CB", 0)}, 55e8, 4e8)
	s.insert(t, "M", mTx, block(104, 0), []uint32{0}, nil)
	step("M mined", 76e8-3e8+29e7-10e8-50e8+55e8)

	// An unmined credit, later mined.
	xTx := spendOutput(&chainhash.Hash{0xa3}, 0, 6e8)
	s.insert(t, "X", xTx, nil, []uint32{0}, nil)
	step("X unmined", 76e8-3e8+29e7-10e8-50e8+55e8)
	s.insert(t, "X", xTx, block(105, 0), []uint32{0}, nil)
	step("X mined", 76e8-3e8+29e7-10e8-50e8+55e8+6e8)

	// Rolling back blocks 104 and 105 un-mines X and M; the credits M spent become unspent again.
	rollback(104)
	step("rolled back to 104", 76e8-3e8+29e7)
	require.Equal(t, []string{"M", "X"}, unminedNames())

	// Mining them again, in new blocks, gives back the balance before the rollback.
	s.insert(t, "M", mTx, block(104, 1), []uint32{0}, nil)
	s.insert(t, "X", xTx, block(105, 1), []uint32{0}, nil)
	step("M and X mined again", 76e8-3e8+29e7-10e8-50e8+55e8+6e8)

	// Rolling back to 101 removes the coinbase, whose output M spent: M is un-mined first, then removed with the
	// coinbase. Only F1's credits are left, all unspent.
	rollback(101)
	step("rolled back to 101", 15e8)
	require.Equal(t, []string{"F2", "U", "X"}, unminedNames())

	s.insert(t, "U", uTx, block(101, 2), nil, []uint32{0})
	s.insert(t, "F2", spendOutput(&chainhash.Hash{0xa2}, 0, 4e8, 1e8), block(101, 2), []uint32{0}, nil)
	step("U and F2 mined again", 15e8-3e8+29e7+4e8)

	// An unmined chain A, B spending F2:0 is removed by D, a mined double spend of F2:0.
	s.insert(t, "A", spendOutput(s.hash("F2"), 0, 39e7), nil, []uint32{0}, nil)
	s.insert(t, "B", spendOutput(s.hash("A"), 0, 38e7), nil, []uint32{0}, nil)
	step("unmined chain A, B", 15e8-3e8+29e7+4e8)
	dTx := spendOutput(s.hash("F2"), 0, 35e7)
	s.insert(t, "D", dTx, block(102, 2), []uint32{0}, nil)
	step("double spend D mined", 15e8-3e8+29e7+35e7)
	require.Equal(t, []string{"X"}, unminedNames())

	// RemoveUnminedTx of an unmined spend of a mined credit and of an unmined credit.
	s.insert(t, "E", spendOutput(s.hash("F1"), 0, 9e8), nil, []uint32{0}, nil)
	step("F1:0 spent by unmined E", 15e8-3e8+29e7+35e7)
	update(func(ns walletdb.ReadWriteBucket) error { return s.store.RemoveUnminedTx(ns, s.recs["E"]) })
	update(func(ns walletdb.ReadWriteBucket) error { return s.store.RemoveUnminedTx(ns, s.recs["X"]) })
	step("E and X removed", 15e8-3e8+29e7+35e7)
	require.Empty(t, unminedNames())

	// Inserting a transaction that is already recorded changes nothing: mined again into its block, as unmined, and
	// an unmined one again as unmined.
	s.insert(t, "D", dTx, block(102, 2), []uint32{0}, nil)
	s.insert(t, "D", dTx, nil, []uint32{0}, nil)
	s.insert(t, "Y", spendOutput(s.hash("F1"), 1, 1e8), nil, []uint32{0}, nil)
	s.insert(t, "Y", spendOutput(s.hash("F1"), 1, 1e8), nil, []uint32{0}, nil)
	step("duplicates", 15e8-3e8+29e7+35e7)

	// Rolling back everything leaves nothing mined.
	rollback(0)
	step("rolled back to 0", 0)
}

// TestStoredMinedBalanceRandom applies deterministic pseudo-random sequences of store operations and checks after
// each one that the stored mined balance matches the credits, and that Balance as released binaries compute it
// from the stored balance equals the total that UnspentOutputs gives with the wallet's confirmation rules.
func TestStoredMinedBalanceRandom(t *testing.T) {
	t.Parallel()

	for seed := int64(1); seed <= 8; seed++ {
		t.Run(fmt.Sprintf("seed %d", seed), func(t *testing.T) {
			t.Parallel()
			runStoredBalanceOps(t, rand.New(rand.NewSource(seed)), 150)
		})
	}
}

// balanceTestBlock returns the block meta used at height by runStoredBalanceOps.
func balanceTestBlock(height int32) *BlockMeta {
	b := BlockMeta{Block: Block{Height: height}, Time: time.Unix(1700000000+int64(height), 0)}
	binary.BigEndian.PutUint32(b.Hash[:4], uint32(height))
	return &b
}

func runStoredBalanceOps(t *testing.T, rng *rand.Rand, ops int) {
	s := newScanTestStore(t)
	const firstHeight = 100
	tip := int32(firstHeight - 1)
	nonce := uint32(0)
	var all []*TxRecord

	update := func(f func(ns walletdb.ReadWriteBucket) error) {
		t.Helper()
		s.update(t, func(ns walletdb.ReadWriteBucket) { require.NoError(t, f(ns)) })
	}

	// insert records tx mined in block (unmined if nil) and marks a random non-empty subset of its outputs as
	// credits, some of them change.
	insert := func(tx *wire.MsgTx, block *BlockMeta) {
		t.Helper()
		rec, err := NewTxRecordFromMsgTx(tx, time.Unix(1700000000, 0))
		require.NoError(t, err)
		all = append(all, rec)
		update(func(ns walletdb.ReadWriteBucket) error {
			if err := s.store.InsertTx(ns, rec, block); err != nil {
				return err
			}
			for i := range tx.TxOut {
				if i == 0 || rng.Intn(3) != 0 {
					if err := s.store.AddCredit(ns, rec, block, uint32(i), rng.Intn(3) == 0); err != nil {
						return err
					}
				}
			}
			return nil
		})
	}

	// newTx returns a transaction spending spends, from outside the wallet when spends is empty, or a coinbase.
	newTx := func(coinbase bool, spends []wire.OutPoint) *wire.MsgTx {
		nonce++
		tx := &wire.MsgTx{Version: 2, LockTime: nonce}
		switch {
		case coinbase:
			tx.TxIn = []*wire.TxIn{{
				PreviousOutPoint: wire.OutPoint{Index: ^uint32(0)},
				SignatureScript:  binary.BigEndian.AppendUint32(nil, nonce),
			}}
		case len(spends) == 0:
			tx.TxIn = []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Hash: chainhash.Hash{0xee}, Index: nonce}}}
		}
		for _, op := range spends {
			tx.TxIn = append(tx.TxIn, &wire.TxIn{PreviousOutPoint: op})
		}
		for n := 1 + rng.Intn(3); n > 0; n-- {
			tx.TxOut = append(tx.TxOut, wire.NewTxOut(int64(1000+rng.Intn(1e8)), nil))
		}
		return tx
	}

	// pick returns up to n distinct random elements of outs.
	pick := func(outs []wire.OutPoint, n int) []wire.OutPoint {
		rng.Shuffle(len(outs), func(i, j int) { outs[i], outs[j] = outs[j], outs[i] })
		if len(outs) > n {
			outs = outs[:n]
		}
		return outs
	}

	// spendable returns the credits not spent by a mined transaction, the mined ones only when mined is set,
	// sorted.
	spendable := func(mined bool) []wire.OutPoint {
		t.Helper()
		var outs []wire.OutPoint
		s.view(t, func(ns walletdb.ReadBucket) {
			credits, err := s.store.OutputsToWatch(ns)
			require.NoError(t, err)
			for _, c := range credits {
				if !mined || existsRawUnspent(ns, canonicalOutPoint(&c.Hash, c.Index)) != nil {
					outs = append(outs, c.OutPoint)
				}
			}
		})
		sort.Slice(outs, func(i, j int) bool { return outs[i].String() < outs[j].String() })
		return outs
	}

	// unmined returns the unmined transactions in hash order.
	unmined := func() []*TxRecord {
		t.Helper()
		var recs []*TxRecord
		s.view(t, func(ns walletdb.ReadBucket) {
			byHash, err := s.store.unminedTxRecords(ns)
			require.NoError(t, err)
			hashes, err := s.store.UnminedTxHashes(ns)
			require.NoError(t, err)
			for _, h := range hashes {
				recs = append(recs, byHash[*h])
			}
		})
		return recs
	}

	for i := 0; i < ops; i++ {
		var op string
		switch k := rng.Intn(10); {
		case k <= 2:
			// A new mined transaction, in the tip block or a new one.
			height := tip + int32(rng.Intn(2))
			if height < firstHeight {
				height = firstHeight
			}
			tip = height
			switch rng.Intn(3) {
			case 0:
				op = "mine coinbase"
				insert(newTx(true, nil), balanceTestBlock(height))
			case 1:
				op = "mine payment"
				insert(newTx(false, nil), balanceTestBlock(height))
			default:
				op = "mine spend"
				insert(newTx(false, pick(spendable(true), 1+rng.Intn(2))), balanceTestBlock(height))
			}
		case k <= 4:
			if rng.Intn(2) == 0 {
				op = "unmined payment"
				insert(newTx(false, nil), nil)
			} else {
				op = "unmined spend"
				insert(newTx(false, pick(spendable(false), 1+rng.Intn(2))), nil)
			}
		case k == 5:
			// Mine an unmined transaction whose inputs are all mined, in a new block.
			op = "mine unmined"
			recs := unmined()
			isUnmined := make(map[chainhash.Hash]bool)
			for _, rec := range recs {
				isUnmined[rec.Hash] = true
			}
			var ready []*TxRecord
			for _, rec := range recs {
				ok := true
				for _, in := range rec.MsgTx.TxIn {
					ok = ok && !isUnmined[in.PreviousOutPoint.Hash]
				}
				if ok {
					ready = append(ready, rec)
				}
			}
			if len(ready) == 0 {
				continue
			}
			tip++
			if tip < firstHeight {
				tip = firstHeight
			}
			rec := ready[rng.Intn(len(ready))]
			update(func(ns walletdb.ReadWriteBucket) error {
				return s.store.InsertTx(ns, rec, balanceTestBlock(tip))
			})
		case k == 6:
			height := tip - int32(rng.Intn(5))
			op = fmt.Sprintf("rollback to %d", height)
			update(func(ns walletdb.ReadWriteBucket) error { return s.store.Rollback(ns, height) })
			tip = height - 1
		case k == 7:
			op = "remove unmined"
			recs := unmined()
			if len(recs) == 0 {
				continue
			}
			rec := recs[rng.Intn(len(recs))]
			update(func(ns walletdb.ReadWriteBucket) error { return s.store.RemoveUnminedTx(ns, rec) })
		default:
			// Insert a known transaction again as it is now recorded, and mark each of its outputs a credit: the
			// credits it has are left as they are, its other outputs become credits.
			op = "insert again"
			if len(all) == 0 {
				continue
			}
			rec := all[rng.Intn(len(all))]
			var block *BlockMeta
			var recorded bool
			s.view(t, func(ns walletdb.ReadBucket) {
				d, err := s.store.TxDetails(ns, &rec.Hash)
				require.NoError(t, err)
				if d != nil {
					recorded = true
					if d.Block.Height != -1 {
						block = balanceTestBlock(d.Block.Height)
					}
				}
			})
			if !recorded {
				continue
			}
			update(func(ns walletdb.ReadWriteBucket) error {
				if err := s.store.InsertTx(ns, rec, block); err != nil {
					return err
				}
				for i := range rec.MsgTx.TxOut {
					if err := s.store.AddCredit(ns, rec, block, uint32(i), false); err != nil {
						return err
					}
				}
				return nil
			})
		}

		s.view(t, func(ns walletdb.ReadBucket) { requireStoredBalance(t, ns) })
		requireReleasedBalance(t, s, tip, fmt.Sprintf("op %d: %s", i, op))
	}
}

// requireReleasedBalance requires that the balance released binaries compute from the stored mined balance (see
// Store.balance) equals the total of UnspentOutputs counted with the confirmation rules of the current wallet, for
// several sync heights at or above tip, the highest block, and several confirmation targets.
func requireReleasedBalance(t *testing.T, s *scanTestStore, tip int32, step string) {
	t.Helper()

	maturity := int32(s.store.chainParams.CoinbaseMaturity)
	s.view(t, func(ns walletdb.ReadBucket) {
		unspent, err := s.store.UnspentOutputs(ns)
		require.NoError(t, err)
		for _, syncHeight := range []int32{tip, tip + 1, tip + 5, tip + maturity} {
			for _, minConf := range []int32{0, 1, 2, 6, maturity + 1} {
				var want btcutil.Amount
				for _, c := range unspent {
					var confs int32
					if c.Height != -1 && c.Height <= syncHeight {
						confs = syncHeight - c.Height + 1
					}
					if (c.FromCoinBase && confs < maturity) || confs < minConf {
						continue
					}
					want += c.Amount
				}
				got, err := s.store.balance(ns, minConf, syncHeight)
				require.NoError(t, err)
				require.Equal(t, want, got, "%s: sync height %d, minConf %d", step, syncHeight, minConf)
			}
		}
	})
}

// TestReleasedBalanceConfirmations pins the balance released binaries report for a credit unmined, then mined in
// block 100, for 0, 1 and 6 confirmations at sync heights 100 and 105.
func TestReleasedBalanceConfirmations(t *testing.T) {
	t.Parallel()

	s := newScanTestStore(t)
	balances := func(syncHeight int32) []btcutil.Amount {
		t.Helper()
		var got []btcutil.Amount
		s.view(t, func(ns walletdb.ReadBucket) {
			for _, minConf := range []int32{0, 1, 6} {
				bal, err := s.store.balance(ns, minConf, syncHeight)
				require.NoError(t, err)
				got = append(got, bal)
			}
		})
		return got
	}

	tx := spendOutput(&chainhash.Hash{}, 0, 10e8)
	s.insert(t, "A", tx, nil, []uint32{0}, nil)
	require.Equal(t, []btcutil.Amount{10e8, 0, 0}, balances(100), "unmined")

	b100 := makeBlockMeta(100)
	s.insert(t, "A", tx, &b100, nil, nil)
	require.Equal(t, []btcutil.Amount{10e8, 10e8, 0}, balances(100), "mined, sync height 100")
	require.Equal(t, []btcutil.Amount{10e8, 10e8, 10e8}, balances(105), "mined, sync height 105")
}

// balance is Store.Balance of released binaries (v1.1.5 to v1.6.0), unchanged: their getbalance and getinfo compute
// the wallet balance with it, from the stored mined balance. It returns the total of the unspent outputs with at least
// minConf confirmations at sync height syncHeight, leaving out immature coinbase outputs, and is kept here to check
// that the stored mined balance gives those binaries correct results.
//
// It may return unexpected results if syncHeight is lower than the block height of the most recent mined transaction
// in the store.
func (s *Store) balance(ns walletdb.ReadBucket, minConf int32, syncHeight int32) (btcutil.Amount, error) {
	bal, err := fetchMinedBalance(ns)
	if err != nil {
		return 0, err
	}

	// Subtract the balance for each credit that is spent by an unmined
	// transaction.
	var op wire.OutPoint
	var block Block
	err = ns.NestedReadBucket(bucketUnspent).ForEach(func(k, v []byte) error {
		err := readCanonicalOutPoint(k, &op)
		if err != nil {
			return err
		}
		err = readUnspentBlock(v, &block)
		if err != nil {
			return err
		}

		if existsRawUnminedInput(ns, k) != nil {
			_, v := existsCredit(ns, &op.Hash, op.Index, &block)
			cred, err := readRawCreditValue(v)
			if err != nil {
				return err
			}
			bal -= cred.Amount
		}

		return nil
	})
	if err != nil {
		if _, ok := err.(kindError); ok {
			return 0, err
		}
		return 0, fmt.Errorf("failed iterating unspent outputs: %w", err)
	}

	// Decrement the balance for any unspent credit with less than
	// minConf confirmations and any (unspent) immature coinbase credit.
	coinbaseMaturity := int32(s.chainParams.CoinbaseMaturity)
	stopConf := minConf
	if coinbaseMaturity > stopConf {
		stopConf = coinbaseMaturity
	}
	lastHeight := syncHeight - stopConf
	blockIt := makeReadReverseBlockIterator(ns)
	for blockIt.prev() {
		block := &blockIt.elem

		if block.Height < lastHeight {
			break
		}

		for i := range block.transactions {
			txHash := &block.transactions[i]
			rec, err := fetchTxRecord(ns, txHash, &block.Block)
			if err != nil {
				return 0, err
			}
			numOuts := uint32(len(rec.MsgTx.TxOut))
			for i := uint32(0); i < numOuts; i++ {
				// Avoid double decrementing the credit amount
				// if it was already removed for being spent by
				// an unmined tx.
				opKey := canonicalOutPoint(txHash, i)
				if existsRawUnminedInput(ns, opKey) != nil {
					continue
				}

				_, v := existsCredit(ns, txHash, i, &block.Block)
				if v == nil {
					continue
				}
				cred, err := readRawCreditValue(v)
				if err != nil {
					return 0, err
				}
				if cred.Spent {
					continue
				}
				confs := syncHeight - block.Height + 1
				if confs < minConf || (blockchain.IsCoinBaseTx(&rec.MsgTx) &&
					confs < coinbaseMaturity) {
					bal -= cred.Amount
				}
			}
		}
	}
	if blockIt.err != nil {
		return 0, blockIt.err
	}

	// If unmined outputs are included, increment the balance for each
	// output that is unspent.
	if minConf == 0 {
		err = ns.NestedReadBucket(bucketUnminedCredits).ForEach(func(k, v []byte) error {
			if err := readCanonicalOutPoint(k, &op); err != nil {
				return err
			}

			if existsRawUnminedInput(ns, k) != nil {
				// Output is spent by an unmined transaction.
				// Skip to next unmined credit.
				return nil
			}

			cred, err := readRawUnminedCreditRecord(k, v)
			if err != nil {
				return err
			}
			bal += cred.Amount
			return nil
		})
		if err != nil {
			if _, ok := err.(kindError); ok {
				return 0, err
			}
			return 0, fmt.Errorf("failed to iterate over unmined credits bucket: %w", err)
		}
	}

	return bal, nil
}
