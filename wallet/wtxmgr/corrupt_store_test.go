// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"io"
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

func TestStoreRejectsDamagedRecords(t *testing.T) {
	t.Run("missing funding transaction", func(t *testing.T) {
		s, db := testStore(t)
		ns := openRW(t, db)
		b := makeBlockMeta(700)
		require.NoError(t, putUnspent(ns, &wire.OutPoint{Hash: chainhash.Hash{1}}, &b.Block))
		_, err := s.UnspentOutputs(ns)
		require.ErrorIs(t, err, ErrData)
		_, err = s.OutputsToWatch(ns)
		require.ErrorIs(t, err, ErrData)
	})

	t.Run("pending credit past the last output", func(t *testing.T) {
		s, db := testStore(t)
		ns := openRW(t, db)
		rec := txRecord(t, spendOutput(&chainhash.Hash{1}, 0, 1e8), timeNow())
		require.NoError(t, s.InsertTx(ns, rec, nil))
		require.Error(t, s.AddCredit(ns, rec, nil, 1, false))
		require.NoError(t, putRawUnminedCredit(ns, canonicalOutPoint(&rec.Hash, 1), valueUnminedCredit(1e8, false)))
		_, err := s.OutputsToWatch(ns)
		require.ErrorIs(t, err, ErrData)
	})

	t.Run("truncated pending transaction", func(t *testing.T) {
		s, db := testStore(t)
		ns := openRW(t, db)
		id := chainhash.Hash{1}
		require.NoError(t, putRawUnmined(ns, id[:], make([]byte, 10)))
		_, err := s.TxDetails(ns, &id)
		require.ErrorIs(t, err, ErrData)
		require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	})

	t.Run("missing block transactions", func(t *testing.T) {
		s, db := testStore(t)
		ns := openRW(t, db)
		block := make([]byte, 44)
		byteOrder.PutUint32(block[40:], 2)
		require.NoError(t, putRawBlockRecord(ns, keyBlockRecord(700), block))
		require.ErrorIs(t, s.Rollback(ns, 700), ErrData)
	})
}

func TestStoreWriteFailureRollsBack(t *testing.T) {
	s := newCreditTestStore(t)
	rec := txRecord(t, s.sTx, timeNow())
	// Fail the change credit write after the spend has already been recorded.
	err := walletdb.Update(s.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(namespaceKey)
		require.NoError(t, s.store.InsertTx(ns, rec, &s.sBlock))
		k := keyCredit(&rec.Hash, 0, &s.sBlock.Block)
		_, err := ns.NestedReadWriteBucket(bucketCredits).CreateBucket(k)
		require.NoError(t, err)
		return s.store.AddCredit(ns, rec, &s.sBlock, 0, true)
	})
	require.ErrorIs(t, err, walletdb.ErrIncompatibleValue)
	s.view(t, func(ns walletdb.ReadBucket) {
		details, err := s.store.TxDetails(ns, &rec.Hash)
		require.NoError(t, err)
		require.Nil(t, details)
		require.ElementsMatch(t, []wire.OutPoint{s.outPoint("F", 0), s.outPoint("F", 1), s.outPoint("F", 2)},
			unspentOutPoints(t, s.store, ns))
		require.EqualValues(t, 15e8, requireStoredBalance(t, ns))
	})
}
