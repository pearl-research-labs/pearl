// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"encoding/hex"
	"sort"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// The tests in this file pin how the store removes the unmined transactions that spend an outpoint, and every
// unmined transaction that spends their outputs in turn: when a mined transaction double spends them, when a
// rollback removes the coinbase they spend, and when RemoveUnminedTx removes the transaction they spend.
//
// Each test compares a dump of every bucket of the store after the removal with a dump of a reference store into
// which only the surviving transactions were inserted: the removal must leave no trace of the removed transactions
// and change nothing else.

// spenderTx is a transaction of a spender test, with the outputs the wallet holds as credits and as change.
type spenderTx struct {
	tx      *wire.MsgTx
	credits []uint32
	change  []uint32
}

// spenderWorld holds named transactions shared by every store of one test, so that stores built from the same
// steps hold the same bytes. It is read only once its transactions are added.
type spenderWorld struct {
	txs   map[string]spenderTx
	recs  map[string]*TxRecord
	names map[chainhash.Hash]string
}

func newSpenderWorld() *spenderWorld {
	return &spenderWorld{
		txs:   make(map[string]spenderTx),
		recs:  make(map[string]*TxRecord),
		names: make(map[chainhash.Hash]string),
	}
}

// add names a transaction. Its outputs listed in credits are recorded as credits, those in change as change.
func (w *spenderWorld) add(t *testing.T, name string, tx *wire.MsgTx, credits, change []uint32) {
	t.Helper()

	rec, err := NewTxRecordFromMsgTx(tx, time.Unix(1700000000, 0))
	require.NoError(t, err)
	require.NotContains(t, w.names, rec.Hash, name)
	w.txs[name] = spenderTx{tx: tx, credits: credits, change: change}
	w.recs[name] = rec
	w.names[rec.Hash] = name
}

func (w *spenderWorld) out(name string, index uint32) wire.OutPoint {
	return wire.OutPoint{Hash: w.recs[name].Hash, Index: index}
}

func (w *spenderWorld) hash(name string) *chainhash.Hash {
	return &w.recs[name].Hash
}

// block returns the block at height; every call for one height returns the same block.
func (w *spenderWorld) block(height int32) *BlockMeta {
	return &BlockMeta{
		Block: Block{Hash: chainhash.Hash{byte(height), byte(height >> 8), 0xb1}, Height: height},
		Time:  time.Unix(1700000000+int64(height)*600, 0),
	}
}

// spenderStep inserts the named transaction, mined at height, or unmined if height is -1.
type spenderStep struct {
	name   string
	height int32
}

func unmined(names ...string) []spenderStep {
	steps := make([]spenderStep, 0, len(names))
	for _, n := range names {
		steps = append(steps, spenderStep{name: n, height: -1})
	}

	return steps
}

func steps(parts ...[]spenderStep) []spenderStep {
	var all []spenderStep
	for _, p := range parts {
		all = append(all, p...)
	}

	return all
}

// insertUnminedKeepingConflicts records rec unmined as releases before the store removed conflicting unmined
// transactions did: it keeps every unmined transaction that spends an output rec spends. Stores those releases wrote
// can hold such conflicts, and the removal paths must still handle them.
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

// insert inserts each step in order through InsertTx and AddCredit. An unmined step is recorded with
// insertUnminedKeepingConflicts instead of InsertTx, so a step may conflict with an earlier one.
func (w *spenderWorld) insert(t *testing.T, s *scanTestStore, steps []spenderStep) {
	t.Helper()

	s.update(t, func(ns walletdb.ReadWriteBucket) {
		for _, st := range steps {
			var block *BlockMeta
			if st.height != -1 {
				block = w.block(st.height)
			}
			rec := w.recs[st.name]
			if block == nil {
				insertUnminedKeepingConflicts(t, ns, rec)
			} else {
				require.NoError(t, s.store.InsertTx(ns, rec, block), st.name)
			}
			for _, i := range w.txs[st.name].credits {
				require.NoError(t, s.store.AddCredit(ns, rec, block, i, false), st.name)
			}
			for _, i := range w.txs[st.name].change {
				require.NoError(t, s.store.AddCredit(ns, rec, block, i, true), st.name)
			}
		}
	})
}

// build returns a new store holding the steps.
func (w *spenderWorld) build(t *testing.T, steps []spenderStep) *scanTestStore {
	t.Helper()

	s := newScanTestStore(t)
	w.insert(t, s, steps)

	return s
}

// unminedNames returns the names of the unmined transactions of the store, sorted.
func (w *spenderWorld) unminedNames(t *testing.T, s *scanTestStore) []string {
	t.Helper()

	var names []string
	s.view(t, func(ns walletdb.ReadBucket) {
		hashes, err := s.store.UnminedTxHashes(ns)
		require.NoError(t, err)
		for _, h := range hashes {
			names = append(names, w.names[*h])
		}
	})
	sort.Strings(names)

	return names
}

// spendersOf returns the names of the unmined transactions recorded as spending op, in stored order.
func (w *spenderWorld) spendersOf(t *testing.T, s *scanTestStore, op wire.OutPoint) []string {
	t.Helper()

	var names []string
	s.view(t, func(ns walletdb.ReadBucket) {
		for _, h := range fetchUnminedInputSpendTxHashes(ns, canonicalOutPoint(&op.Hash, op.Index)) {
			names = append(names, w.names[h])
		}
	})

	return names
}

// dumpStore returns every key and value of the store's namespace, hex encoded: the root keys under "" and the
// entries of each bucket under the bucket's name.
func dumpStore(t *testing.T, s *scanTestStore) map[string]map[string]string {
	t.Helper()

	dump := map[string]map[string]string{"": {}}
	s.view(t, func(ns walletdb.ReadBucket) {
		err := ns.ForEach(func(k, v []byte) error {
			if v != nil {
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

// corruptUnmined overwrites the stored unmined record of the named transaction with bytes too short to read.
func (w *spenderWorld) corruptUnmined(t *testing.T, s *scanTestStore, name string) {
	t.Helper()

	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NotNil(t, existsRawUnmined(ns, w.hash(name)[:]), name)
		require.NoError(t, putRawUnmined(ns, w.hash(name)[:], []byte{1, 2, 3}))
	})
}

var errShortUnmined = storeError(ErrData, "t: short read (expected 8 bytes, read 3)", nil)

// spenderCase is one removal: the store is built from setup, act runs in one database transaction, and the store
// must then hold the same bytes as a store built from want.
type spenderCase struct {
	name string
	// setup builds the store and wantUnmined lists its unmined transactions before act.
	setup       []spenderStep
	wantUnmined []string
	// wantSpenders lists, for some outpoints, the unmined transactions recorded as spending them before act.
	wantSpenders map[wire.OutPoint][]string
	act          func(ns walletdb.ReadWriteBucket, s *Store) error
	// want builds the reference store; wantAfter lists the unmined transactions after act.
	want      []spenderStep
	wantAfter []string
	// actOnWant runs act on the reference store too, after it is built (for a rollback).
	actOnWant bool
	// corrupt names a transaction whose unmined record is made unreadable in a second store built from setup, on
	// which act must then fail with errShortUnmined.
	corrupt string
}

func runSpenderCases(t *testing.T, w *spenderWorld, tests []spenderCase) {
	t.Helper()

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			s := w.build(t, tc.setup)
			require.Equal(t, tc.wantUnmined, w.unminedNames(t, s), "before")
			for op, want := range tc.wantSpenders {
				require.Equal(t, want, w.spendersOf(t, s, op), "spenders of %s:%d before", w.names[op.Hash],
					op.Index)
			}
			s.update(t, func(ns walletdb.ReadWriteBucket) {
				require.NoError(t, tc.act(ns, s.store))
			})
			require.Equal(t, tc.wantAfter, w.unminedNames(t, s), "after")

			ref := w.build(t, tc.want)
			if tc.actOnWant {
				ref.update(t, func(ns walletdb.ReadWriteBucket) {
					require.NoError(t, tc.act(ns, ref.store))
				})
			}
			require.Equal(t, tc.wantAfter, w.unminedNames(t, ref), "reference")
			require.Equal(t, dumpStore(t, ref), dumpStore(t, s))

			if tc.corrupt == "" {
				return
			}
			bad := w.build(t, tc.setup)
			w.corruptUnmined(t, bad, tc.corrupt)
			err := walletdb.Update(bad.db, func(dbtx walletdb.ReadWriteTx) error {
				return tc.act(dbtx.ReadWriteBucket(namespaceKey), bad.store)
			})
			require.Equal(t, errShortUnmined, err)
		})
	}
}

// TestMinedDoubleSpendRemovesSpenders pins what inserting a mined transaction removes: every unmined transaction
// that spends one of its inputs, with every unmined transaction that spends their outputs, directly or further down.
func TestMinedDoubleSpendRemovesSpenders(t *testing.T) {
	t.Parallel()

	w := newSpenderWorld()
	w.add(t, "F", spendOutput(&chainhash.Hash{0x99}, 0, 10e8, 20e8, 30e8), []uint32{0, 1, 2}, nil)
	// C spends F:0. D spends F:0 and C:0, so the list of spenders of F:0 still names D once C, and with it D,
	// is removed. K spends C:1 and GK spends K:0 and F:1, which S spends as well.
	w.add(t, "C", spendOutput(w.hash("F"), 0, 4e8, 5e8), []uint32{0}, []uint32{1})
	w.add(t, "D", spendOutputs([]wire.OutPoint{w.out("F", 0), w.out("C", 0)}, 8e8), []uint32{0}, nil)
	w.add(t, "K", spendOutput(w.hash("C"), 1, 4e8), []uint32{0}, nil)
	w.add(t, "S", spendOutput(w.hash("F"), 1, 19e8), nil, []uint32{0})
	w.add(t, "GK", spendOutputs([]wire.OutPoint{w.out("K", 0), w.out("F", 1)}, 3e8), []uint32{0}, nil)
	w.add(t, "T", spendOutput(w.hash("F"), 2, 29e8), []uint32{0}, nil)
	// M spends F:0; X spends F:0 too and is first recorded unmined; N spends F:2 and C:0.
	w.add(t, "M", spendOutput(w.hash("F"), 0, 9e8), []uint32{0}, nil)
	w.add(t, "X", spendOutput(w.hash("F"), 0, 9.5e8), []uint32{0}, nil)
	w.add(t, "N", spendOutputs([]wire.OutPoint{w.out("F", 2), w.out("C", 0)}, 2e8), []uint32{0}, nil)

	mine := func(name string, height int32) func(ns walletdb.ReadWriteBucket, s *Store) error {
		return func(ns walletdb.ReadWriteBucket, s *Store) error {
			block := w.block(height)
			if err := s.InsertTx(ns, w.recs[name], block); err != nil {
				return err
			}
			for _, i := range w.txs[name].credits {
				if err := s.AddCredit(ns, w.recs[name], block, i, false); err != nil {
					return err
				}
			}

			return nil
		}
	}
	chain := steps([]spenderStep{{"F", 100}}, unmined("C", "D", "K", "S", "GK"))

	runSpenderCases(t, w, []spenderCase{
		{
			name:        "chain with a child, a grandchild and a repeated spender",
			setup:       chain,
			wantUnmined: []string{"C", "D", "GK", "K", "S"},
			wantSpenders: map[wire.OutPoint][]string{
				w.out("F", 0): {"C", "D"},
				w.out("F", 1): {"S", "GK"},
				w.out("C", 0): {"D"},
				w.out("C", 1): {"K"},
				w.out("K", 0): {"GK"},
			},
			act:       mine("M", 101),
			want:      steps([]spenderStep{{"F", 100}}, unmined("S"), []spenderStep{{"M", 101}}),
			wantAfter: []string{"S"},
			corrupt:   "C",
		},
		{
			name:        "spender found through a grandchild input is corrupt",
			setup:       chain,
			wantUnmined: []string{"C", "D", "GK", "K", "S"},
			act:         mine("M", 101),
			want:        steps([]spenderStep{{"F", 100}}, unmined("S"), []spenderStep{{"M", 101}}),
			wantAfter:   []string{"S"},
			corrupt:     "GK",
		},
		{
			name:         "mined transaction spending an outpoint no unmined transaction spends",
			setup:        steps(chain, unmined("T")),
			wantUnmined:  []string{"C", "D", "GK", "K", "S", "T"},
			wantSpenders: map[wire.OutPoint][]string{w.out("F", 2): {"T"}},
			act:          mine("T", 101),
			want:         steps([]spenderStep{{"F", 100}}, unmined("C", "D", "K", "S", "GK"), []spenderStep{{"T", 101}}),
			wantAfter:    []string{"C", "D", "GK", "K", "S"},
		},
		{
			// An older release kept X and C, which spend the same outpoint, both unmined; mining X removes C's chain.
			name:        "unmined double spend that is then mined",
			setup:       steps(chain, unmined("X")),
			wantUnmined: []string{"C", "D", "GK", "K", "S", "X"},
			wantSpenders: map[wire.OutPoint][]string{
				w.out("F", 0): {"C", "D", "X"},
			},
			act:       mine("X", 101),
			want:      steps([]spenderStep{{"F", 100}}, unmined("S"), []spenderStep{{"X", 101}}),
			wantAfter: []string{"S"},
			corrupt:   "D",
		},
		{
			// N spends F:2, which nothing else spends, and C:0: mining N removes D, then C is left alone.
			name:        "mined transaction spending an output of an unmined transaction",
			setup:       chain,
			wantUnmined: []string{"C", "D", "GK", "K", "S"},
			act:         mine("N", 101),
			want: steps([]spenderStep{{"F", 100}}, unmined("C", "K", "S", "GK"),
				[]spenderStep{{"N", 101}}),
			wantAfter: []string{"C", "GK", "K", "S"},
			corrupt:   "D",
		},
	})
}

// TestUnminedDoubleSpendRemovesSpenders pins that inserting an unmined transaction removes what inserting it mined
// removes: every unmined transaction that spends one of its inputs, with every unmined transaction that spends their
// outputs, directly or further down. Each removal is checked on both paths.
func TestUnminedDoubleSpendRemovesSpenders(t *testing.T) {
	t.Parallel()

	w := newSpenderWorld()
	w.add(t, "F", spendOutput(&chainhash.Hash{0x99}, 0, 10e8, 20e8, 30e8), []uint32{0, 1, 2}, nil)
	// C, D, K, S and GK are the chain of TestMinedDoubleSpendRemovesSpenders; D and GK conflict with C and S, as an
	// older release could store them.
	w.add(t, "C", spendOutput(w.hash("F"), 0, 4e8, 5e8), []uint32{0}, []uint32{1})
	w.add(t, "D", spendOutputs([]wire.OutPoint{w.out("F", 0), w.out("C", 0)}, 8e8), []uint32{0}, nil)
	w.add(t, "K", spendOutput(w.hash("C"), 1, 4e8), []uint32{0}, nil)
	w.add(t, "S", spendOutput(w.hash("F"), 1, 19e8), nil, []uint32{0})
	w.add(t, "GK", spendOutputs([]wire.OutPoint{w.out("K", 0), w.out("F", 1)}, 3e8), []uint32{0}, nil)
	w.add(t, "M", spendOutput(w.hash("F"), 0, 9e8), []uint32{0}, nil)
	w.add(t, "T", spendOutput(w.hash("F"), 2, 29e8), []uint32{0}, nil)
	w.add(t, "N", spendOutputs([]wire.OutPoint{w.out("F", 2), w.out("C", 0)}, 2e8), []uint32{0}, nil)
	// A1, A2 and A3 each spend F:2: a payment replaced twice.
	w.add(t, "A1", spendOutput(w.hash("F"), 2, 28e8), []uint32{0}, nil)
	w.add(t, "A2", spendOutput(w.hash("F"), 2, 27e8), []uint32{0}, nil)
	w.add(t, "A3", spendOutput(w.hash("F"), 2, 26e8), []uint32{0}, nil)
	// E1 spends H:0 and E1c spends E1:0; E2 spends H:1 and E3 spends H:2. Z spends H:0 and H:1, so it conflicts
	// with E1 and with E2. Y spends E1:1 and E2:0, outputs no other transaction spends.
	w.add(t, "H", spendOutput(&chainhash.Hash{0x97}, 0, 10e8, 20e8, 30e8), []uint32{0, 1, 2}, nil)
	w.add(t, "E1", spendOutput(w.hash("H"), 0, 4e8, 5e8), []uint32{0, 1}, nil)
	w.add(t, "E1c", spendOutput(w.hash("E1"), 0, 3e8), []uint32{0}, nil)
	w.add(t, "E2", spendOutput(w.hash("H"), 1, 19e8), []uint32{0}, nil)
	w.add(t, "E3", spendOutput(w.hash("H"), 2, 29e8), []uint32{0}, nil)
	w.add(t, "Z", spendOutputs([]wire.OutPoint{w.out("H", 0), w.out("H", 1)}, 29e8), []uint32{0}, nil)
	w.add(t, "Y", spendOutputs([]wire.OutPoint{w.out("E1", 1), w.out("E2", 0)}, 23e8), []uint32{0}, nil)

	// insert returns an act that records the named transactions in order, mined at height, or unmined through
	// InsertTx if height is -1, with their credits.
	insert := func(height int32, names ...string) func(ns walletdb.ReadWriteBucket, s *Store) error {
		return func(ns walletdb.ReadWriteBucket, s *Store) error {
			var block *BlockMeta
			if height != -1 {
				block = w.block(height)
			}
			for _, name := range names {
				if err := s.InsertTx(ns, w.recs[name], block); err != nil {
					return err
				}
				for _, i := range w.txs[name].credits {
					if err := s.AddCredit(ns, w.recs[name], block, i, false); err != nil {
						return err
					}
				}
				for _, i := range w.txs[name].change {
					if err := s.AddCredit(ns, w.recs[name], block, i, true); err != nil {
						return err
					}
				}
			}

			return nil
		}
	}
	chain := steps([]spenderStep{{"F", 100}}, unmined("C", "D", "K", "S", "GK"))
	family := steps([]spenderStep{{"H", 100}}, unmined("E1", "E1c", "E2", "E3"))

	// both returns the case of inserting tx unmined and the case of inserting it mined at 101, from setup, which
	// mines its first step at 100. Both must leave the unmined transactions kept, and tx.
	both := func(name string, setup []spenderStep, wantUnmined []string, tx string, kept []string,
		corrupt string) []spenderCase {

		sorted := append([]string(nil), kept...)
		sort.Strings(sorted)
		withTx := append(append([]string{}, kept...), tx)
		sort.Strings(withTx)
		return []spenderCase{
			{
				name: "unmined: " + name, setup: setup, wantUnmined: wantUnmined,
				act:       insert(-1, tx),
				want:      steps(setup[:1], unmined(kept...), unmined(tx)),
				wantAfter: withTx, corrupt: corrupt,
			},
			{
				name: "mined: " + name, setup: setup, wantUnmined: wantUnmined,
				act:       insert(101, tx),
				want:      steps(setup[:1], unmined(kept...), []spenderStep{{tx, 101}}),
				wantAfter: sorted, corrupt: corrupt,
			},
		}
	}

	chainNames := []string{"C", "D", "GK", "K", "S"}
	var tests []spenderCase
	tests = append(tests, both("chain with a child, a grandchild and a repeated spender", chain, chainNames, "M",
		[]string{"S"}, "C")...)
	tests = append(tests, both("spending an outpoint no unmined transaction spends", chain, chainNames, "T",
		[]string{"C", "D", "K", "S", "GK"}, "")...)
	tests = append(tests, both("spending an output of an unmined transaction", chain, chainNames, "N",
		[]string{"C", "K", "S", "GK"}, "D")...)
	tests = append(tests, both("conflicting with two earlier transactions, one with a child",
		family, []string{"E1", "E1c", "E2", "E3"}, "Z", []string{"E3"}, "E1c")...)
	tests = append(tests, both("three conflicting transactions", steps(chain[:1], unmined("A1", "A2")),
		[]string{"A1", "A2"}, "A3", nil, "A1")...)
	tests = append(tests,
		spenderCase{
			// Each insertion replaces the one before it.
			name:        "unmined: a payment replaced twice",
			setup:       chain[:1],
			wantUnmined: nil,
			act:         insert(-1, "A1", "A2", "A3"),
			want:        steps(chain[:1], unmined("A3")),
			wantAfter:   []string{"A3"},
		},
		spenderCase{
			name:         "unmined: spending outputs of two earlier transactions",
			setup:        family,
			wantUnmined:  []string{"E1", "E1c", "E2", "E3"},
			wantSpenders: map[wire.OutPoint][]string{w.out("E1", 1): nil, w.out("E2", 0): nil},
			act:          insert(-1, "Y"),
			want:         steps(family, unmined("Y")),
			wantAfter:    []string{"E1", "E1c", "E2", "E3", "Y"},
		},
	)

	runSpenderCases(t, w, tests)
}

// TestRollbackRemovesCoinbaseSpenders pins that a rollback that removes a coinbase removes every unmined
// transaction that spends it, directly or further down, and nothing else.
func TestRollbackRemovesCoinbaseSpenders(t *testing.T) {
	t.Parallel()

	w := newSpenderWorld()
	w.add(t, "F", spendOutput(&chainhash.Hash{0x99}, 0, 10e8, 20e8), []uint32{0, 1}, nil)
	w.add(t, "CB", newCoinBase(50e8), []uint32{0}, nil)
	w.add(t, "G", spendOutput(&chainhash.Hash{0x98}, 0, 7e8), []uint32{0}, nil)
	// U spends CB:0; Q spends CB:0 and U:1, so the list of spenders of CB:0 still names Q once U, and with it Q,
	// is removed. V spends U:0, W spends V:0 and F:0, which S spends as well. R spends G:0, which rolls back too.
	w.add(t, "U", spendOutput(w.hash("CB"), 0, 40e8, 9e8), []uint32{0}, []uint32{1})
	w.add(t, "Q", spendOutputs([]wire.OutPoint{w.out("CB", 0), w.out("U", 1)}, 8e8), []uint32{0}, nil)
	w.add(t, "V", spendOutput(w.hash("U"), 0, 39e8), []uint32{0}, nil)
	w.add(t, "S", spendOutput(w.hash("F"), 0, 9e8), nil, []uint32{0})
	w.add(t, "W", spendOutputs([]wire.OutPoint{w.out("V", 0), w.out("F", 0)}, 38e8), []uint32{0}, nil)
	w.add(t, "R", spendOutput(w.hash("G"), 0, 6e8), []uint32{0}, nil)

	rollback := func(height int32) func(ns walletdb.ReadWriteBucket, s *Store) error {
		return func(ns walletdb.ReadWriteBucket, s *Store) error {
			return s.Rollback(ns, height)
		}
	}
	mined := []spenderStep{{"F", 100}, {"CB", 101}, {"G", 101}}

	runSpenderCases(t, w, []spenderCase{
		{
			name:        "coinbase with a spender chain",
			setup:       steps(mined, unmined("U", "Q", "V", "S", "W", "R")),
			wantUnmined: []string{"Q", "R", "S", "U", "V", "W"},
			wantSpenders: map[wire.OutPoint][]string{
				w.out("CB", 0): {"U", "Q"},
				w.out("F", 0):  {"S", "W"},
				w.out("U", 0):  {"V"},
				w.out("U", 1):  {"Q"},
				w.out("V", 0):  {"W"},
				w.out("G", 0):  {"R"},
			},
			act:       rollback(101),
			want:      steps(mined, unmined("S", "R")),
			actOnWant: true,
			// G is unmined now and R still spends it.
			wantAfter: []string{"G", "R", "S"},
			corrupt:   "U",
		},
		{
			name:        "rollback that keeps the coinbase",
			setup:       steps(mined, unmined("U", "Q", "V", "S", "W", "R")),
			wantUnmined: []string{"Q", "R", "S", "U", "V", "W"},
			act:         rollback(102),
			want:        steps(mined, unmined("U", "Q", "V", "S", "W", "R")),
			wantAfter:   []string{"Q", "R", "S", "U", "V", "W"},
		},
	})
}

// TestRemoveUnminedTxRemovesSpenders pins that RemoveUnminedTx removes the transaction and every unmined
// transaction that spends its outputs, directly or further down, including one reached along two paths.
func TestRemoveUnminedTxRemovesSpenders(t *testing.T) {
	t.Parallel()

	w := newSpenderWorld()
	w.add(t, "F", spendOutput(&chainhash.Hash{0x99}, 0, 10e8, 20e8), []uint32{0, 1}, nil)
	// P spends F:0. C1 spends P:0 and C2 spends P:1; G spends C1:0 and C2:0, so it is reached along two paths. Q
	// spends P:0 and C1:1, so the list of spenders of P:0 still names Q once C1, and with it Q, is removed.
	w.add(t, "P", spendOutput(w.hash("F"), 0, 5e8, 4e8), []uint32{0}, []uint32{1})
	w.add(t, "C1", spendOutput(w.hash("P"), 0, 2e8, 2.5e8), []uint32{0, 1}, nil)
	w.add(t, "C2", spendOutput(w.hash("P"), 1, 3e8), []uint32{0}, nil)
	w.add(t, "Q", spendOutputs([]wire.OutPoint{w.out("P", 0), w.out("C1", 1)}, 4.5e8), []uint32{0}, nil)
	w.add(t, "G", spendOutputs([]wire.OutPoint{w.out("C1", 0), w.out("C2", 0)}, 4.9e8), []uint32{0}, nil)
	w.add(t, "S", spendOutput(w.hash("F"), 1, 19e8), nil, []uint32{0})

	remove := func(name string) func(ns walletdb.ReadWriteBucket, s *Store) error {
		return func(ns walletdb.ReadWriteBucket, s *Store) error {
			return s.RemoveUnminedTx(ns, w.recs[name])
		}
	}
	setup := steps([]spenderStep{{"F", 100}}, unmined("P", "C1", "C2", "Q", "G", "S"))
	all := []string{"C1", "C2", "G", "P", "Q", "S"}
	spenders := map[wire.OutPoint][]string{
		w.out("F", 0):  {"P"},
		w.out("P", 0):  {"C1", "Q"},
		w.out("P", 1):  {"C2"},
		w.out("C1", 0): {"G"},
		w.out("C1", 1): {"Q"},
		w.out("C2", 0): {"G"},
	}

	runSpenderCases(t, w, []spenderCase{
		{
			name:         "root of a diamond",
			setup:        setup,
			wantUnmined:  all,
			wantSpenders: spenders,
			act:          remove("P"),
			want:         steps([]spenderStep{{"F", 100}}, unmined("S")),
			wantAfter:    []string{"S"},
			corrupt:      "C1",
		},
		{
			name:        "one side of a diamond",
			setup:       setup,
			wantUnmined: all,
			act:         remove("C1"),
			want:        steps([]spenderStep{{"F", 100}}, unmined("P", "C2", "S")),
			wantAfter:   []string{"C2", "P", "S"},
			corrupt:     "Q",
		},
		{
			name:        "other side of a diamond",
			setup:       setup,
			wantUnmined: all,
			act:         remove("C2"),
			want:        steps([]spenderStep{{"F", 100}}, unmined("P", "C1", "Q", "S")),
			wantAfter:   []string{"C1", "P", "Q", "S"},
			corrupt:     "G",
		},
		{
			name:        "leaf",
			setup:       setup,
			wantUnmined: all,
			act:         remove("G"),
			want:        steps([]spenderStep{{"F", 100}}, unmined("P", "C1", "C2", "Q", "S")),
			wantAfter:   []string{"C1", "C2", "P", "Q", "S"},
		},
	})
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
