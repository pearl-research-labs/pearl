// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"bytes"
	"encoding/hex"
	"strings"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// recordTestReceived is the received time of every record in these tests. Its Unix seconds, 0x6553f100, are the
// first eight bytes of each stored value, big endian.
var recordTestReceived = time.Unix(1700000000, 0)

// taprootKeySpendValueHex is the stored value of a record of taprootKeySpendTx received at recordTestReceived.
var taprootKeySpendValueHex = "000000006553f100" + // received time, Unix seconds, big endian
	"02000000" + // version
	"0001" + // witness marker and flag
	"01" + // input count
	strings.Repeat("11", 32) + "01000000" + // previous outpoint
	"00" + // empty signature script
	"fdffffff" + // sequence
	"01" + // output count
	"50c3000000000000" + // value, 50,000
	"22" + "5120" + strings.Repeat("33", 32) + // P2TR script
	"01" + "40" + strings.Repeat("22", 64) + // witness: one item of 64 bytes
	"00000000" // lock time

// taprootKeySpendTx returns a version 2 transaction whose one input is spent through the taproot key path, with a
// single 64-byte signature as its witness, and whose one output pays to a P2TR script.
func taprootKeySpendTx() *wire.MsgTx {
	tx := wire.NewMsgTx(2)
	prevOut := wire.OutPoint{Index: 1}
	copy(prevOut.Hash[:], bytes.Repeat([]byte{0x11}, chainhash.HashSize))
	tx.AddTxIn(&wire.TxIn{PreviousOutPoint: prevOut, Sequence: 0xfffffffd})
	tx.TxIn[0].SetWitness(wire.TxWitness{bytes.Repeat([]byte{0x22}, 64)})
	tx.AddTxOut(wire.NewTxOut(50_000, append([]byte{0x51, 0x20}, bytes.Repeat([]byte{0x33}, 32)...)))

	return tx
}

// mixedWitnessTx returns a transaction with three inputs, of which only the middle one has a witness, and three
// outputs. The other inputs are serialized with empty witness stacks.
func mixedWitnessTx() *wire.MsgTx {
	tx := spendOutputs([]wire.OutPoint{
		{Hash: chainhash.Hash{1}, Index: 0},
		{Hash: chainhash.Hash{2}, Index: 3},
		{Hash: chainhash.Hash{3}, Index: 7},
	}, 1e8, 2e8, 3e8)
	tx.Version = 2
	tx.LockTime = 500
	tx.TxIn[0].SignatureScript = []byte{0x01, 0x02}
	tx.TxIn[1].SetWitness(wire.TxWitness{bytes.Repeat([]byte{0x44}, 71), bytes.Repeat([]byte{0x55}, 33)})
	for i, out := range tx.TxOut {
		out.PkScript = []byte{0x00, 0x14, byte(i)}
	}

	return tx
}

// coinbaseTx returns a coinbase with a height push as its signature script and two outputs.
func coinbaseTx() *wire.MsgTx {
	tx := newCoinBase(50e8, 1e8)
	tx.TxIn[0].SignatureScript = []byte{0x01, 0x64}

	return tx
}

// fixtureTx deserializes one of the serialized fixture transactions.
func fixtureTx(t *testing.T, serialized []byte) *wire.MsgTx {
	t.Helper()

	var tx wire.MsgTx
	require.NoError(t, tx.Deserialize(bytes.NewReader(serialized)))

	return &tx
}

// wantRecordValue returns the value a record of tx received at received must be stored as: the received time in
// Unix seconds as eight big endian bytes, then the transaction serialized with its witness data.
func wantRecordValue(t *testing.T, tx *wire.MsgTx, received time.Time) []byte {
	t.Helper()

	var buf bytes.Buffer
	require.NoError(t, tx.Serialize(&buf))
	v := make([]byte, 8, 8+buf.Len())
	byteOrder.PutUint64(v, uint64(received.Unix()))

	return append(v, buf.Bytes()...)
}

// storedRecordValues returns copies of the values stored for txHash in the unmined bucket and, if block is not nil,
// in the tx records bucket under block. A value that is not stored is nil.
func storedRecordValues(t *testing.T, db walletdb.DB, txHash *chainhash.Hash, block *Block) (unmined, mined []byte) {
	t.Helper()

	err := walletdb.View(db, func(dbtx walletdb.ReadTx) error {
		ns := dbtx.ReadBucket(namespaceKey)
		unmined = bytes.Clone(existsRawUnmined(ns, txHash[:]))
		if block != nil {
			_, v := existsTxRecord(ns, txHash, block)
			mined = bytes.Clone(v)
		}

		return nil
	})
	require.NoError(t, err)

	return unmined, mined
}

// insertTx records rec in s, mined in block, or unmined if block is nil.
func insertTx(t *testing.T, s *Store, db walletdb.DB, rec *TxRecord, block *BlockMeta) {
	t.Helper()

	err := walletdb.Update(db, func(dbtx walletdb.ReadWriteTx) error {
		return s.InsertTx(dbtx.ReadWriteBucket(namespaceKey), rec, block)
	})
	require.NoError(t, err)
}

// requireTxDetails requires that the store returns tx, received at received, as the latest details for its txid.
func requireTxDetails(t *testing.T, s *Store, db walletdb.DB, tx *wire.MsgTx, received time.Time) {
	t.Helper()

	txid := tx.TxHash()
	err := walletdb.View(db, func(dbtx walletdb.ReadTx) error {
		details, err := s.TxDetails(dbtx.ReadBucket(namespaceKey), &txid)
		require.NoError(t, err)
		require.NotNil(t, details)
		require.Equal(t, txid, details.Hash)
		require.Equal(t, received, details.Received)
		require.NoError(t, equalTxs(&details.MsgTx, tx))
		require.Equal(t, tx.WitnessHash(), details.MsgTx.WitnessHash())

		return nil
	})
	require.NoError(t, err)
}

type recordValueCase struct {
	name string
	tx   func(t *testing.T) *wire.MsgTx

	// wantHex, if set, is the exact stored value, so that the format cannot drift with the serialization code
	// the test also uses to build the expected value.
	wantHex string
}

// recordValueCases returns the transactions whose stored values the tests check. Coinbases are not included in
// cases that roll back, because a rolled back coinbase is removed rather than moved to the unmined bucket.
func recordValueCases(withCoinbase bool) []recordValueCase {
	cases := []recordValueCase{
		{
			name: "legacy without witness",
			tx:   func(t *testing.T) *wire.MsgTx { return fixtureTx(t, TstRecvSerializedTx) },
		},
		{
			name:    "taproot key path witness",
			tx:      func(*testing.T) *wire.MsgTx { return taprootKeySpendTx() },
			wantHex: taprootKeySpendValueHex,
		},
		{
			name: "several legacy inputs and outputs",
			tx:   func(t *testing.T) *wire.MsgTx { return fixtureTx(t, TstSpendingSerializedTx) },
		},
		{
			name: "several inputs, some with empty witness stacks",
			tx:   func(*testing.T) *wire.MsgTx { return mixedWitnessTx() },
		},
	}
	if withCoinbase {
		cases = append(cases, recordValueCase{
			name: "coinbase",
			tx:   func(*testing.T) *wire.MsgTx { return coinbaseTx() },
		})
	}

	return cases
}

// TestTxRecordStoredValue checks the exact bytes stored for a transaction recorded unmined and recorded mined.
func TestTxRecordStoredValue(t *testing.T) {
	t.Parallel()

	for _, tc := range recordValueCases(true) {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			tx := tc.tx(t)
			txid := tx.TxHash()
			want := wantRecordValue(t, tx, recordTestReceived)
			if tc.wantHex != "" {
				require.Equal(t, tc.wantHex, hex.EncodeToString(want))
			}

			rec, err := NewTxRecordFromMsgTx(tx, recordTestReceived)
			require.NoError(t, err)

			t.Run("unmined", func(t *testing.T) {
				s, db, err := testStore(t)
				require.NoError(t, err)
				t.Cleanup(func() { require.NoError(t, db.Close()) })

				insertTx(t, s, db, rec, nil)
				unmined, _ := storedRecordValues(t, db, &txid, nil)
				require.Equal(t, want, unmined)
				requireTxDetails(t, s, db, tx, recordTestReceived)
			})

			t.Run("mined", func(t *testing.T) {
				s, db, err := testStore(t)
				require.NoError(t, err)
				t.Cleanup(func() { require.NoError(t, db.Close()) })

				block := makeBlockMeta(100)
				insertTx(t, s, db, rec, &block)
				unmined, mined := storedRecordValues(t, db, &txid, &block.Block)
				require.Nil(t, unmined)
				require.Equal(t, want, mined)
				requireTxDetails(t, s, db, tx, recordTestReceived)
			})
		})
	}
}

// TestTxRecordKeyedByTxid checks that a record of a transaction with witness data is stored under its txid, not
// its wtxid, both unmined and mined.
func TestTxRecordKeyedByTxid(t *testing.T) {
	t.Parallel()

	tx := taprootKeySpendTx()
	txid, wtxid := tx.TxHash(), tx.WitnessHash()
	require.NotEqual(t, txid, wtxid)

	rec, err := NewTxRecordFromMsgTx(tx, recordTestReceived)
	require.NoError(t, err)
	require.Equal(t, txid, rec.Hash)

	tests := []struct {
		name  string
		block *BlockMeta
	}{
		{name: "unmined"},
		{
			name:  "mined",
			block: &BlockMeta{Block: Block{Hash: chainhash.Hash{9}, Height: 100}, Time: recordTestReceived},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			s, db, err := testStore(t)
			require.NoError(t, err)
			t.Cleanup(func() { require.NoError(t, db.Close()) })

			insertTx(t, s, db, rec, tc.block)

			var block *Block
			if tc.block != nil {
				block = &tc.block.Block
			}
			unmined, mined := storedRecordValues(t, db, &txid, block)
			wtxidUnmined, wtxidMined := storedRecordValues(t, db, &wtxid, block)
			require.Nil(t, wtxidUnmined)
			require.Nil(t, wtxidMined)
			if tc.block == nil {
				require.NotNil(t, unmined)
			} else {
				require.NotNil(t, mined)
			}
			requireTxDetails(t, s, db, tx, recordTestReceived)
		})
	}
}

// TestTxRecordValueSurvivesMoves checks that the stored bytes of a record stay the same while the transaction is
// recorded unmined, mined, rolled back to unmined, and mined again in another block.
func TestTxRecordValueSurvivesMoves(t *testing.T) {
	t.Parallel()

	for _, tc := range recordValueCases(false) {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			s, db, err := testStore(t)
			require.NoError(t, err)
			t.Cleanup(func() { require.NoError(t, db.Close()) })

			tx := tc.tx(t)
			txid := tx.TxHash()
			want := wantRecordValue(t, tx, recordTestReceived)
			rec, err := NewTxRecordFromMsgTx(tx, recordTestReceived)
			require.NoError(t, err)

			first, second := makeBlockMeta(100), makeBlockMeta(101)
			requireStored := func(step string, wantUnmined bool) {
				t.Helper()

				unmined, minedFirst := storedRecordValues(t, db, &txid, &first.Block)
				_, minedSecond := storedRecordValues(t, db, &txid, &second.Block)
				var wantFirst, wantSecond, wantUnminedValue []byte
				switch {
				case wantUnmined:
					wantUnminedValue = want
				case step == "mined":
					wantFirst = want
				default:
					wantSecond = want
				}
				require.Equal(t, wantUnminedValue, unmined, step)
				require.Equal(t, wantFirst, minedFirst, step)
				require.Equal(t, wantSecond, minedSecond, step)
				requireTxDetails(t, s, db, tx, recordTestReceived)
			}

			insertTx(t, s, db, rec, nil)
			requireStored("unmined", true)

			insertTx(t, s, db, rec, &first)
			requireStored("mined", false)

			err = walletdb.Update(db, func(dbtx walletdb.ReadWriteTx) error {
				return s.Rollback(dbtx.ReadWriteBucket(namespaceKey), first.Height)
			})
			require.NoError(t, err)
			requireStored("rolled back", true)

			insertTx(t, s, db, rec, &second)
			requireStored("mined again", false)
		})
	}
}
