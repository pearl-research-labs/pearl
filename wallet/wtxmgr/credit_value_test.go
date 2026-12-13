// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"encoding/hex"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// The tests in this file pin the bytes of mined credit values: an 8-byte big endian amount, a flags byte (0x01
// spent, 0x02 change) and, for a credit spent by a mined transaction, the 72-byte key of the spending debit.

// creditTestStore is a store holding F, mined in block 800, with credits at outputs 0 (10 coins), 1 (2 coins,
// change) and 2 (3 coins), and S, a transaction spending an outpoint of another wallet, F:0 and F:1, not yet
// recorded.
type creditTestStore struct {
	*scanTestStore
	fBlock, sBlock BlockMeta
	sTx            *wire.MsgTx
}

func newCreditTestStore(t *testing.T) *creditTestStore {
	t.Helper()

	s := &creditTestStore{
		scanTestStore: newScanTestStore(t),
		fBlock:        BlockMeta{Block: Block{Hash: chainhash.Hash{0xf0}, Height: 800}, Time: time.Unix(1700000000, 0)},
		sBlock:        BlockMeta{Block: Block{Hash: chainhash.Hash{0x5b}, Height: 801}, Time: time.Unix(1700000600, 0)},
	}
	s.insert(t, "F", spendOutput(&chainhash.Hash{0x99}, 0, 10e8, 2e8, 3e8), &s.fBlock, []uint32{0, 2}, []uint32{1})
	s.sTx = spendOutputs([]wire.OutPoint{{Hash: chainhash.Hash{0x98}}, s.outPoint("F", 0), s.outPoint("F", 1)}, 11e8)

	return s
}

// fCreditKey returns the credits bucket key of output index of F.
func (s *creditTestStore) fCreditKey(index uint32) []byte {
	return keyCredit(s.hash("F"), index, &s.fBlock.Block)
}

// requireCredits requires that F's credits are stored as want, keyed by output index, and that the mined balance
// is wantBalance.
func (s *creditTestStore) requireCredits(
	t *testing.T, step string, want map[uint32]string, wantBalance btcutil.Amount,
) {
	t.Helper()

	wantEntries := make(map[string]string)
	for index, v := range want {
		wantEntries[hex.EncodeToString(s.fCreditKey(index))] = v
	}
	s.view(t, func(ns walletdb.ReadBucket) {
		require.Equal(t, wantEntries, bucketEntries(t, ns, bucketCredits, s.hash("F")[:]), step)
		bal, err := fetchMinedBalance(ns)
		require.NoError(t, err)
		require.Equal(t, wantBalance, bal, "mined balance %s", step)
	})
}

// spentByHex returns the hex of the 72-byte debit key stored after the flags of a credit spent by input index
// (given as 8 hex digits) of txHash, mined in block.
func spentByHex(txHash *chainhash.Hash, block *Block, heightHex, indexHex string) string {
	return hex.EncodeToString(txHash[:]) + heightHex + hex.EncodeToString(block.Hash[:]) + indexHex
}

// TestCreditStoredValue checks the exact bytes of mined credit values through their life: added unspent, added as
// change, spent by an unmined transaction, spent by a mined transaction, and unspent again by a rollback.
func TestCreditStoredValue(t *testing.T) {
	t.Parallel()

	const (
		amount0 = "000000003b9aca00" // 10 coins
		amount1 = "000000000bebc200" // 2 coins
		amount2 = "0000000011e1a300" // 3 coins
	)
	unspent := map[uint32]string{
		0: amount0 + "00",
		1: amount1 + "02",
		2: amount2 + "00",
	}

	s := newCreditTestStore(t)
	s.requireCredits(t, "added", unspent, 15e8)

	// A spend by an unmined transaction is recorded in the unmined inputs bucket; the credit is left as it is.
	s.insert(t, "U", spendOutput(s.hash("F"), 2, 3e8), nil, nil, nil)
	s.requireCredits(t, "spent by unmined", unspent, 15e8)
	s.view(t, func(ns walletdb.ReadBucket) {
		require.Equal(t, s.hash("U")[:], existsRawUnminedInput(ns, canonicalOutPoint(s.hash("F"), 2)))
	})

	s.insert(t, "S", s.sTx, &s.sBlock, nil, nil)
	sHash := s.hash("S")
	s.requireCredits(t, "spent by mined", map[uint32]string{
		0: amount0 + "01" + spentByHex(sHash, &s.sBlock.Block, "00000321", "00000001"),
		1: amount1 + "03" + spentByHex(sHash, &s.sBlock.Block, "00000321", "00000002"),
		2: amount2 + "00",
	}, 3e8)
	s.view(t, func(ns walletdb.ReadBucket) {
		require.Equal(t, map[string]string{
			hex.EncodeToString(keyDebit(sHash, 1, &s.sBlock.Block)): amount0 + hex.EncodeToString(s.fCreditKey(0)),
			hex.EncodeToString(keyDebit(sHash, 2, &s.sBlock.Block)): amount1 + hex.EncodeToString(s.fCreditKey(1)),
		}, bucketEntries(t, ns, bucketDebits, nil), "debits")
	})

	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, s.store.Rollback(ns, s.sBlock.Height))
	})
	s.requireCredits(t, "rolled back", unspent, 15e8)
	s.view(t, func(ns walletdb.ReadBucket) {
		require.Empty(t, bucketEntries(t, ns, bucketDebits, nil), "debits")
		for _, index := range []uint32{0, 1, 2} {
			_, credKey := existsUnspent(ns, &wire.OutPoint{Hash: *s.hash("F"), Index: index})
			require.Equal(t, s.fCreditKey(index), credKey, "unspent output %d", index)
		}
	})
}

// TestSpendCorruptCredit pins what recording a mined spend of an outpoint does when the unspent index names a credit
// whose value is missing or shorter than its 9-byte amount and flags. The store never writes such a value, so this
// needs a corrupt database: the spend fails and nothing is written.
func TestSpendCorruptCredit(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		stored []byte // nil deletes the credit
		want   string
	}{
		{name: "missing credit", want: "c: short read (expected 9 bytes, read 0)"},
		{name: "8-byte value", stored: make([]byte, 8), want: "c: short read (expected 9 bytes, read 8)"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			s := newCreditTestStore(t)
			var before map[string]string
			s.update(t, func(ns walletdb.ReadWriteBucket) {
				if tc.stored == nil {
					require.NoError(t, deleteRawCredit(ns, s.fCreditKey(0)))
				} else {
					require.NoError(t, putRawCredit(ns, s.fCreditKey(0), tc.stored))
				}
				before = bucketEntries(t, ns, bucketCredits, nil)
			})

			rec, err := NewTxRecordFromMsgTx(s.sTx, timeNow())
			require.NoError(t, err)
			err = walletdb.Update(s.db, func(dbtx walletdb.ReadWriteTx) error {
				return s.store.InsertTx(dbtx.ReadWriteBucket(namespaceKey), rec, &s.sBlock)
			})
			require.Equal(t, storeError(ErrData, tc.want, nil), err)

			s.view(t, func(ns walletdb.ReadBucket) {
				require.Equal(t, before, bucketEntries(t, ns, bucketCredits, nil))
				require.Empty(t, bucketEntries(t, ns, bucketDebits, nil))
			})
		})
	}
}

// TestRollbackCorruptSpentCredit pins what rolling back a mined spend does when the spent credit is missing or
// shorter than its 9-byte amount and flags. A missing credit is skipped, as a credit removed earlier in the same
// rollback is. A short value needs a corrupt database: the rollback fails.
func TestRollbackCorruptSpentCredit(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		stored []byte // nil deletes the credit
		want   string // empty if the rollback succeeds
	}{
		{name: "missing credit"},
		{name: "8-byte value", stored: make([]byte, 8), want: "c: short read (expected 9 bytes, read 8)"},
		{name: "5-byte value", stored: make([]byte, 5), want: "c: short read (expected 9 bytes, read 5)"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			s := newCreditTestStore(t)
			s.insert(t, "S", s.sTx, &s.sBlock, nil, nil)
			s.update(t, func(ns walletdb.ReadWriteBucket) {
				if tc.stored == nil {
					require.NoError(t, deleteRawCredit(ns, s.fCreditKey(0)))
				} else {
					require.NoError(t, putRawCredit(ns, s.fCreditKey(0), tc.stored))
				}
			})

			err := walletdb.Update(s.db, func(dbtx walletdb.ReadWriteTx) error {
				return s.store.Rollback(dbtx.ReadWriteBucket(namespaceKey), s.sBlock.Height)
			})
			if tc.want != "" {
				require.Equal(t, storeError(ErrData, tc.want, nil), err)
				return
			}
			require.NoError(t, err)

			// F:1 is unspent again; F:0 has no credit to mark unspent, so it gets no unspent output.
			s.requireCredits(t, "rolled back", map[uint32]string{
				1: "000000000bebc200" + "02",
				2: "0000000011e1a300" + "00",
			}, 5e8)
			s.view(t, func(ns walletdb.ReadBucket) {
				_, credKey := existsUnspent(ns, &wire.OutPoint{Hash: *s.hash("F"), Index: 0})
				require.Nil(t, credKey)
			})
		})
	}
}

// TestUnspentOutputsDetails pins every field of the credits UnspentOutputs returns, the block time of a mined credit
// included, and the two fields OutputsToWatch sets.
func TestUnspentOutputsDetails(t *testing.T) {
	t.Parallel()

	s := newCreditTestStore(t)
	cbBlock := BlockMeta{Block: Block{Hash: chainhash.Hash{0xcb}, Height: 801}, Time: time.Unix(1700000601, 0)}
	cb := s.insert(t, "CB", newCoinBase(50e8), &cbBlock, []uint32{0}, nil)
	// U spends F:2, so UnspentOutputs leaves F:2 out and lists U's credit as unmined.
	u := s.insert(t, "U", spendOutput(s.hash("F"), 2, 25e7), nil, []uint32{0}, nil)
	f := s.recs["F"]

	credit := func(rec *TxRecord, index uint32, block BlockMeta) Credit {
		return Credit{
			OutPoint:     wire.OutPoint{Hash: rec.Hash, Index: index},
			BlockMeta:    block,
			Amount:       btcutil.Amount(rec.MsgTx.TxOut[index].Value),
			PkScript:     rec.MsgTx.TxOut[index].PkScript,
			Received:     rec.Received,
			FromCoinBase: rec == cb,
		}
	}
	want := []Credit{
		credit(f, 0, s.fBlock),
		credit(f, 1, s.fBlock),
		credit(cb, 0, cbBlock),
		credit(u, 0, BlockMeta{Block: Block{Height: -1}}),
	}
	wantWatched := []Credit{
		{OutPoint: wire.OutPoint{Hash: f.Hash, Index: 0}, PkScript: f.MsgTx.TxOut[0].PkScript},
		{OutPoint: wire.OutPoint{Hash: f.Hash, Index: 1}, PkScript: f.MsgTx.TxOut[1].PkScript},
		{OutPoint: wire.OutPoint{Hash: f.Hash, Index: 2}, PkScript: f.MsgTx.TxOut[2].PkScript},
		{OutPoint: wire.OutPoint{Hash: cb.Hash, Index: 0}, PkScript: cb.MsgTx.TxOut[0].PkScript},
		{OutPoint: wire.OutPoint{Hash: u.Hash, Index: 0}, PkScript: u.MsgTx.TxOut[0].PkScript},
	}

	s.view(t, func(ns walletdb.ReadBucket) {
		got, err := s.store.UnspentOutputs(ns)
		require.NoError(t, err)
		require.ElementsMatch(t, comparableCredits(want), comparableCredits(got))

		watched, err := s.store.OutputsToWatch(ns)
		require.NoError(t, err)
		require.ElementsMatch(t, comparableCredits(wantWatched), comparableCredits(watched))
	})
}

// comparableCredit is a Credit with its times as Unix seconds and its script in hex, so that equal credits compare
// equal whatever the location of their times and whether an empty script is nil.
type comparableCredit struct {
	OutPoint     wire.OutPoint
	Block        Block
	Time         int64
	Amount       btcutil.Amount
	PkScript     string
	Received     int64
	FromCoinBase bool
}

func comparableCredits(credits []Credit) []comparableCredit {
	out := make([]comparableCredit, 0, len(credits))
	for _, c := range credits {
		out = append(out, comparableCredit{
			OutPoint: c.OutPoint, Block: c.Block, Time: c.Time.Unix(), Amount: c.Amount,
			PkScript: hex.EncodeToString(c.PkScript), Received: c.Received.Unix(), FromCoinBase: c.FromCoinBase,
		})
	}

	return out
}

func TestRollbackZeroValueCredit(t *testing.T) {
	s := newScanTestStore(t)
	s.insert(t, "funding", spendOutput(&chainhash.Hash{9}, 0, 0), &BlockMeta{Block: Block{Height: 1, Hash: chainhash.Hash{1}}}, []uint32{0}, nil)
	op := s.outPoint("funding", 0)
	spender := spendOutputs([]wire.OutPoint{op, {Hash: chainhash.Hash{10}}}, 1)
	s.insert(t, "spend", spender, &BlockMeta{Block: Block{Height: 2, Hash: chainhash.Hash{2}}}, nil, nil)
	rollback(t, s, 2)
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		rec, err := NewTxRecordFromMsgTx(spender, time.Now())
		require.NoError(t, err)
		require.NoError(t, s.store.RemoveUnminedTx(ns, rec))
		outputs, err := s.store.UnspentOutputs(ns)
		require.NoError(t, err)
		require.Len(t, outputs, 1)
		require.Equal(t, op, outputs[0].OutPoint)
	})
}

func TestResetRejectsDamagedPayment(t *testing.T) {
	s := newCreditTestStore(t)
	s.insert(t, "pending", s.sTx, nil, nil, nil)
	s.update(t, func(ns walletdb.ReadWriteBucket) {
		require.NoError(t, putRawUnmined(ns, s.hash("pending")[:], []byte("short")))
	})
	require.Error(t, s.rw(t, ResetMined))
	s.view(t, func(ns walletdb.ReadBucket) {
		require.NotNil(t, existsRawCredit(ns, s.fCreditKey(0)))
	})
}
