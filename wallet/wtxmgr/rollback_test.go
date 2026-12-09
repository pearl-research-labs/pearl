// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"fmt"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// rollbackChain is a store holding wallet transactions mined in four blocks, with a gap in the heights:
//
//	100: A  (outputs 10 and 20 PRL, both credits; A:1 is change)
//	101: B  (spends A:0; outputs 6 and 3 PRL, credit B:0 is change)
//	105: CB (coinbase, credit CB:0 of 50 PRL)
//	     C  (spends A:1 and B:0; credit C:0 of 25 PRL)
//	     D  (credit D:0 of 7 PRL)
//	110: E  (spends D:0; no credits)
//
// After everything is mined, the only unspent outputs are CB:0 and C:0.
type rollbackChain struct {
	store  *Store
	db     walletdb.DB
	names  map[chainhash.Hash]string
	txs    []rollbackChainTx
	blocks map[int32]BlockMeta
}

type rollbackChainTx struct {
	name    string
	height  int32
	rec     *TxRecord
	credits []rollbackChainCredit
}

type rollbackChainCredit struct {
	index  uint32
	change bool
}

func newRollbackChain(t *testing.T) *rollbackChain {
	t.Helper()

	s, db, err := testStore(t)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })

	chain := &rollbackChain{
		store:  s,
		db:     db,
		names:  make(map[chainhash.Hash]string),
		blocks: make(map[int32]BlockMeta),
	}

	txA := spendOutput(&chainhash.Hash{}, 0, 10e8, 20e8)
	txB := spendOutput(ptrHash(txA.TxHash()), 0, 6e8, 3e8)
	txCB := newCoinBase(50e8)
	txC := spendOutputs([]wire.OutPoint{{Hash: txA.TxHash(), Index: 1}, {Hash: txB.TxHash(), Index: 0}}, 25e8)
	txD := spendOutput(&chainhash.Hash{}, 1, 7e8)
	txE := spendOutput(ptrHash(txD.TxHash()), 0, 1e8)

	txs := []struct {
		name    string
		height  int32
		tx      *wire.MsgTx
		credits []rollbackChainCredit
	}{
		{name: "A", height: 100, tx: txA, credits: []rollbackChainCredit{{0, false}, {1, true}}},
		{name: "B", height: 101, tx: txB, credits: []rollbackChainCredit{{0, true}}},
		{name: "CB", height: 105, tx: txCB, credits: []rollbackChainCredit{{0, false}}},
		{name: "C", height: 105, tx: txC, credits: []rollbackChainCredit{{0, false}}},
		{name: "D", height: 105, tx: txD, credits: []rollbackChainCredit{{0, false}}},
		{name: "E", height: 110, tx: txE},
	}
	for _, tx := range txs {
		rec, err := NewTxRecordFromMsgTx(tx.tx, timeNow())
		require.NoError(t, err)
		chain.names[rec.Hash] = tx.name
		chain.txs = append(chain.txs, rollbackChainTx{name: tx.name, height: tx.height, rec: rec, credits: tx.credits})
		if _, ok := chain.blocks[tx.height]; !ok {
			chain.blocks[tx.height] = makeBlockMeta(tx.height)
		}
	}

	chain.mine(t, 0)

	return chain
}

// mine inserts every transaction of the chain at or above the given height into its block, in chain order, and
// marks its credits.
func (c *rollbackChain) mine(t *testing.T, fromHeight int32) {
	t.Helper()

	err := walletdb.Update(c.db, func(dbtx walletdb.ReadWriteTx) error {
		ns := dbtx.ReadWriteBucket(namespaceKey)
		for _, tx := range c.txs {
			if tx.height < fromHeight {
				continue
			}

			block := c.blocks[tx.height]
			if err := c.store.InsertTx(ns, tx.rec, &block); err != nil {
				return err
			}
			for _, cred := range tx.credits {
				if err := c.store.AddCredit(ns, tx.rec, &block, cred.index, cred.change); err != nil {
					return err
				}
			}
		}

		return nil
	})
	require.NoError(t, err)
}

func ptrHash(h chainhash.Hash) *chainhash.Hash {
	return &h
}

// coins formats an amount in whole coins; every amount in rollbackChain is a whole number of coins.
func coins(a btcutil.Amount) int64 {
	return int64(a) / 1e8
}

// describe renders a TxDetails as "name@height" followed by its credits ("+index=coins", with "c" for change and
// "s" for spent) and debits ("-index=coins").
func (c *rollbackChain) describe(d *TxDetails) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s@%d", c.names[d.Hash], d.Block.Height)
	for _, cred := range d.Credits {
		fmt.Fprintf(&b, " +%d=%d", cred.Index, coins(cred.Amount))
		if cred.Change || cred.Spent {
			b.WriteString("=")
		}
		if cred.Change {
			b.WriteString("c")
		}
		if cred.Spent {
			b.WriteString("s")
		}
	}
	for _, deb := range d.Debits {
		fmt.Fprintf(&b, " -%d=%d", deb.Index, coins(deb.Amount))
	}

	return b.String()
}

// rangeTxs returns one group per call RangeTransactions makes to its callback. The unmined group is sorted by name
// because the store returns it in transaction hash order.
func (c *rollbackChain) rangeTxs(t *testing.T, ns walletdb.ReadBucket, begin, end int32) [][]string {
	t.Helper()

	var groups [][]string
	err := c.store.RangeTransactions(ns, begin, end, func(details []TxDetails) (bool, error) {
		group := make([]string, 0, len(details))
		for i := range details {
			group = append(group, c.describe(&details[i]))
		}
		if details[0].Block.Height == -1 {
			sort.Strings(group)
		}
		groups = append(groups, group)

		return false, nil
	})
	require.NoError(t, err)

	return groups
}

// storeSnapshot is what the public API reports about the store.
type storeSnapshot struct {
	// Blocks holds the heights reported by Store.Blocks.
	Blocks []int32
	// Forward is RangeTransactions(0, -1): blocks in ascending order, then the unmined group.
	Forward [][]string
	// Unspent holds the outputs reported by UnspentOutputs as "name:index@height=coins", sorted.
	Unspent []string
	// Unmined holds the names of the unmined transactions, sorted.
	Unmined []string
	// Balance1 and Balance0 are Balance with one and zero confirmations at the sync height of the snapshot.
	Balance1 int64
	Balance0 int64
}

func (c *rollbackChain) snapshot(t *testing.T, syncHeight int32) storeSnapshot {
	t.Helper()

	var snap storeSnapshot
	err := walletdb.View(c.db, func(dbtx walletdb.ReadTx) error {
		ns := dbtx.ReadBucket(namespaceKey)

		blocks, err := c.store.Blocks(ns)
		require.NoError(t, err)
		for _, b := range blocks {
			snap.Blocks = append(snap.Blocks, b.Height)
		}

		snap.Forward = c.rangeTxs(t, ns, 0, -1)

		// The reverse range must report the same groups in the opposite order.
		reverse := c.rangeTxs(t, ns, -1, 0)
		slices.Reverse(reverse)
		require.Equal(t, snap.Forward, reverse, "RangeTransactions(-1, 0)")

		unspent, err := c.store.UnspentOutputs(ns)
		require.NoError(t, err)
		for _, cred := range unspent {
			snap.Unspent = append(snap.Unspent, fmt.Sprintf("%s:%d@%d=%d", c.names[cred.Hash], cred.Index,
				cred.Height, coins(cred.Amount)))
		}
		sort.Strings(snap.Unspent)

		hashes, err := c.store.UnminedTxHashes(ns)
		require.NoError(t, err)
		for _, h := range hashes {
			snap.Unmined = append(snap.Unmined, c.names[*h])
		}
		sort.Strings(snap.Unmined)

		bal1, err := c.store.Balance(ns, 1, syncHeight)
		require.NoError(t, err)
		snap.Balance1 = coins(bal1)
		bal0, err := c.store.Balance(ns, 0, syncHeight)
		require.NoError(t, err)
		snap.Balance0 = coins(bal0)

		return nil
	})
	require.NoError(t, err)

	return snap
}

// TestRollbackAcrossBlocks pins what Store.Rollback leaves behind when it detaches one or more blocks holding
// credits, debits and spends, as seen through Blocks, RangeTransactions in both directions, UnspentOutputs,
// UnminedTxHashes and Balance, and that mining the detached blocks again restores the original state.
func TestRollbackAcrossBlocks(t *testing.T) {
	t.Parallel()

	// Mined transactions that stay mined whatever the rollback height, as long as their block stays.
	var (
		minedA  = []string{"A@100 +0=10=s +1=20=cs"}
		minedB  = []string{"B@101 +0=6=cs -0=10"}
		mined5  = []string{"CB@105 +0=50", "C@105 +0=25 -0=20 -1=6", "D@105 +0=7=s"}
		minedE  = []string{"E@110 -0=7"}
		fullTip = storeSnapshot{
			Blocks:  []int32{100, 101, 105, 110},
			Forward: [][]string{minedA, minedB, mined5, minedE},
			Unspent: []string{"C:0@105=25", "CB:0@105=50"},
			// The coinbase output is immature, so only C:0 counts.
			Balance1: 25,
			Balance0: 25,
		}
	)

	tests := []struct {
		name       string
		height     int32
		syncHeight int32
		want       storeSnapshot
	}{
		{
			name:       "above the tip changes nothing",
			height:     111,
			syncHeight: 110,
			want:       fullTip,
		},
		{
			name:       "tip block only",
			height:     110,
			syncHeight: 109,
			want: storeSnapshot{
				Blocks:  []int32{100, 101, 105},
				Forward: [][]string{minedA, minedB, mined5, {"E@-1 -0=7"}},
				// D:0 is unspent in the mined set again, but E spends it from the mempool.
				Unspent:  []string{"C:0@105=25", "CB:0@105=50"},
				Unmined:  []string{"E"},
				Balance1: 25,
				Balance0: 25,
			},
		},
		{
			name:       "height in a gap between blocks",
			height:     103,
			syncHeight: 102,
			want: storeSnapshot{
				Blocks: []int32{100, 101},
				Forward: [][]string{
					{"A@100 +0=10=s +1=20=cs"},
					{"B@101 +0=6=cs -0=10"},
					// The coinbase is dropped, the rest moves to the mempool with its credits.
					{"C@-1 +0=25 -0=20 -1=6", "D@-1 +0=7=s", "E@-1 -0=7"},
				},
				Unspent:  []string{"C:0@-1=25"},
				Unmined:  []string{"C", "D", "E"},
				Balance1: 0,
				Balance0: 25,
			},
		},
		{
			name:       "height of a block in the middle",
			height:     101,
			syncHeight: 100,
			want: storeSnapshot{
				Blocks: []int32{100},
				Forward: [][]string{
					{"A@100 +0=10=s +1=20=cs"},
					{"B@-1 +0=6=cs -0=10", "C@-1 +0=25 -0=20 -1=6", "D@-1 +0=7=s", "E@-1 -0=7"},
				},
				Unspent:  []string{"C:0@-1=25"},
				Unmined:  []string{"B", "C", "D", "E"},
				Balance1: 0,
				Balance0: 25,
			},
		},
		{
			name:       "lowest block removes every block",
			height:     100,
			syncHeight: 99,
			want: storeSnapshot{
				Forward: [][]string{
					{"A@-1 +0=10=s +1=20=cs", "B@-1 +0=6=cs -0=10", "C@-1 +0=25 -0=20 -1=6", "D@-1 +0=7=s",
						"E@-1 -0=7"},
				},
				Unspent:  []string{"C:0@-1=25"},
				Unmined:  []string{"A", "B", "C", "D", "E"},
				Balance1: 0,
				Balance0: 25,
			},
		},
		{
			name:       "below the lowest block removes every block",
			height:     1,
			syncHeight: 0,
			want: storeSnapshot{
				Forward: [][]string{
					{"A@-1 +0=10=s +1=20=cs", "B@-1 +0=6=cs -0=10", "C@-1 +0=25 -0=20 -1=6", "D@-1 +0=7=s",
						"E@-1 -0=7"},
				},
				Unspent:  []string{"C:0@-1=25"},
				Unmined:  []string{"A", "B", "C", "D", "E"},
				Balance1: 0,
				Balance0: 25,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			chain := newRollbackChain(t)
			require.Equal(t, fullTip, chain.snapshot(t, 110), "before rollback")

			err := walletdb.Update(chain.db, func(dbtx walletdb.ReadWriteTx) error {
				return chain.store.Rollback(dbtx.ReadWriteBucket(namespaceKey), tc.height)
			})
			require.NoError(t, err)
			require.Equal(t, tc.want, chain.snapshot(t, tc.syncHeight))

			// Mining the detached blocks again restores the original state.
			chain.mine(t, tc.height)
			require.Equal(t, fullTip, chain.snapshot(t, 110), "after mining the detached blocks again")
		})
	}
}

// TestRangeTransactionsHeightRanges pins RangeTransactions over partial height ranges in both directions, including
// bounds that fall between blocks, so the block iterator has to seek to a height with no block record.
func TestRangeTransactionsHeightRanges(t *testing.T) {
	t.Parallel()

	chain := newRollbackChain(t)

	var (
		blockA = []string{"A@100 +0=10=s +1=20=cs"}
		blockB = []string{"B@101 +0=6=cs -0=10"}
		block5 = []string{"CB@105 +0=50", "C@105 +0=25 -0=20 -1=6", "D@105 +0=7=s"}
		blockE = []string{"E@110 -0=7"}
	)

	tests := []struct {
		name       string
		begin, end int32
		want       [][]string
	}{
		{name: "forward over everything", begin: 0, end: -1, want: [][]string{blockA, blockB, block5, blockE}},
		{name: "reverse over everything", begin: -1, end: 0, want: [][]string{blockE, block5, blockB, blockA}},
		{name: "forward between existing heights", begin: 101, end: 105, want: [][]string{blockB, block5}},
		{name: "reverse between existing heights", begin: 105, end: 101, want: [][]string{block5, blockB}},
		{name: "forward from and to gaps", begin: 102, end: 108, want: [][]string{block5}},
		{name: "reverse from and to gaps", begin: 108, end: 102, want: [][]string{block5}},
		{name: "reverse from above the tip", begin: 500, end: 105, want: [][]string{blockE, block5}},
		{name: "forward inside a gap", begin: 106, end: 109},
		{name: "reverse inside a gap", begin: 109, end: 106},
		{name: "single block", begin: 101, end: 101, want: [][]string{blockB}},
	}

	err := walletdb.View(chain.db, func(dbtx walletdb.ReadTx) error {
		ns := dbtx.ReadBucket(namespaceKey)
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				require.Equal(t, tc.want, chain.rangeTxs(t, ns, tc.begin, tc.end))
			})
		}

		return nil
	})
	require.NoError(t, err)
}
