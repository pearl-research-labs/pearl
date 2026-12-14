// Copyright (c) 2025-2026 The Pearl Research Labs
// Copyright (c) 2015-2016 The Decred developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"fmt"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

// CheckLocalSpend rejects proposals that would evict an existing spend.
// For wallet-selected inputs, also recheck each credit in the same write
// transaction that records the payment. A parent may have disappeared
// between selection and signing.
func (s *Store) CheckLocalSpend(ns walletdb.ReadBucket, rec *TxRecord, requireCredits bool) error {
	for _, in := range rec.MsgTx.TxIn {
		op := in.PreviousOutPoint
		key := canonicalOutPoint(&op.Hash, op.Index)
		if requireCredits && existsRawUnspent(ns, key) == nil && existsRawUnminedCredit(ns, key) == nil {
			return fmt.Errorf("output %v is no longer available", op)
		}
		for _, spender := range fetchUnminedInputSpendTxHashes(ns, key) {
			if spender != rec.Hash {
				return fmt.Errorf("output %v is already spent by pending transaction %v", op, spender)
			}
		}
	}
	return nil
}

// insertMemPoolTx inserts the unmined transaction record.  It also marks
// previous outputs referenced by the inputs as spent.
func (s *Store) insertMemPoolTx(ns walletdb.ReadWriteBucket, rec *TxRecord) error {
	// Check whether the transaction has already been added to the store,
	// regardless of whether is has confirmed or not. This ensures that we
	// don't add it to the unconfirmed bucket again if it has already
	// confirmed.
	//
	// TODO: compare serialized txs to ensure this isn't a hash
	// collision?
	if txDetails, err := s.TxDetails(ns, &rec.Hash); err != nil {
		return err
	} else if txDetails != nil {
		return ErrDuplicateTx
	}

	// Since transaction records within the store are keyed by their
	// transaction _and_ block confirmation, we'll iterate through the
	// transaction's outputs to determine if we've already seen them to
	// prevent from adding this transaction to the unconfirmed bucket.
	for i := range rec.MsgTx.TxOut {
		k := canonicalOutPoint(&rec.Hash, uint32(i))
		if existsRawUnspent(ns, k) != nil {
			return nil
		}
	}

	// The backend only reports an unmined transaction it accepted, which replaced every one spending an output it
	// spends. Remove those and their spend chains, as insertMinedTx does for a mined transaction.
	if err := s.removeDoubleSpends(ns, rec); err != nil {
		return err
	}

	log.Infof("Inserting unconfirmed transaction %v", rec.Hash)
	v, err := valueTxRecord(rec)
	if err != nil {
		return err
	}
	err = putRawUnmined(ns, rec.Hash[:], v)
	if err != nil {
		return err
	}

	for _, input := range rec.MsgTx.TxIn {
		prevOut := &input.PreviousOutPoint
		k := canonicalOutPoint(&prevOut.Hash, prevOut.Index)
		err = putRawUnminedInput(ns, k, rec.Hash[:])
		if err != nil {
			return err
		}
	}

	// TODO: increment credit amount for each credit (but those are unknown
	// here currently).

	return nil
}

// removeDoubleSpends checks for any unmined transactions which would introduce
// a double spend if tx was added to the store (either as a confirmed or unmined
// transaction).  Each conflicting transaction and all transactions which spend
// it are recursively removed.
func (s *Store) removeDoubleSpends(ns walletdb.ReadWriteBucket, rec *TxRecord) error {
	for _, input := range rec.MsgTx.TxIn {
		prevOut := &input.PreviousOutPoint
		prevOutKey := canonicalOutPoint(&prevOut.Hash, prevOut.Index)
		err := s.removeUnminedSpenders(ns, prevOutKey, rec.Hash, "Removing double spending transaction %v")
		if err != nil {
			return err
		}
	}

	return nil
}

// removeUnminedSpenders removes every unmined transaction recorded as spending the serialized outpoint, other than
// skip, with removeConflict, so each takes its own unmined spenders with it. logFormat, with the hash of the
// transaction as its only argument, is logged at debug level for each one.
func (s *Store) removeUnminedSpenders(ns walletdb.ReadWriteBucket, outPointKey []byte, skip chainhash.Hash,
	logFormat string) error {

	for _, spenderHash := range fetchUnminedInputSpendTxHashes(ns, outPointKey) {
		if spenderHash == skip {
			continue
		}

		// A transaction that spends several of the outpoints walked, or that spends the output of another one
		// removed before it, is listed again after its removal.
		spenderVal := existsRawUnmined(ns, spenderHash[:])
		if spenderVal == nil {
			continue
		}

		var spender TxRecord
		err := readRawTxRecord(&spenderHash, spenderVal, &spender)
		if err != nil {
			return err
		}

		log.Debugf(logFormat, spender.Hash)
		if err := s.removeConflict(ns, &spender); err != nil {
			return err
		}
	}

	return nil
}

// removeConflict removes an unmined transaction record and all spend chains
// deriving from it from the store.  This is designed to remove transactions
// that would otherwise result in double spend conflicts if left in the store,
// and to remove transactions that spend coinbase transactions on reorgs.
func (s *Store) removeConflict(ns walletdb.ReadWriteBucket, rec *TxRecord) error {
	// Delete the record first: removeUnminedSpenders skips a transaction without one, so a corrupt store in which
	// transactions spend each other's outputs cannot make the removal recurse forever.
	if err := deleteRawUnmined(ns, rec.Hash[:]); err != nil {
		return err
	}

	// For each potential credit for this record, each spender (if any) must
	// be recursively removed as well.  Once the spenders are removed, the
	// credit is deleted.
	for i := range rec.MsgTx.TxOut {
		k := canonicalOutPoint(&rec.Hash, uint32(i))
		err := s.removeUnminedSpenders(ns, k, rec.Hash, "Transaction %v is part of a removed conflict "+
			"chain -- removing as well")
		if err != nil {
			return err
		}
		if err := deleteRawUnminedCredit(ns, k); err != nil {
			return err
		}
	}

	// If this tx spends any previous credits (either mined or unmined), set
	// each unspent.  Mined transactions are only marked spent by having the
	// output in the unmined inputs bucket.
	for _, input := range rec.MsgTx.TxIn {
		prevOut := &input.PreviousOutPoint
		k := canonicalOutPoint(&prevOut.Hash, prevOut.Index)
		err := deleteRawUnminedInput(ns, k, rec.Hash)
		if err != nil {
			return err
		}
	}

	return nil
}

// UnminedTxs returns the underlying transactions for all unmined transactions
// which are not known to have been mined in a block.  Transactions are
// guaranteed to be sorted by their dependency order.
func (s *Store) UnminedTxs(ns walletdb.ReadBucket) ([]*wire.MsgTx, error) {
	recSet, err := s.unminedTxRecords(ns)
	if err != nil {
		return nil, err
	}

	txSet := make(map[chainhash.Hash]*wire.MsgTx, len(recSet))
	for txHash, txRec := range recSet {
		txSet[txHash] = &txRec.MsgTx
	}

	return DependencySort(txSet), nil
}

func (s *Store) unminedTxRecords(ns walletdb.ReadBucket) (map[chainhash.Hash]*TxRecord, error) {
	unmined := make(map[chainhash.Hash]*TxRecord)
	err := ns.NestedReadBucket(bucketUnmined).ForEach(func(k, v []byte) error {
		var txHash chainhash.Hash
		err := readRawUnminedHash(k, &txHash)
		if err != nil {
			return err
		}

		rec := new(TxRecord)
		err = readRawTxRecord(&txHash, v, rec)
		if err != nil {
			return err
		}
		unmined[rec.Hash] = rec
		return nil
	})
	return unmined, err
}

// UnminedTxHashes returns the hashes of all transactions not known to have been
// mined in a block.
func (s *Store) UnminedTxHashes(ns walletdb.ReadBucket) ([]*chainhash.Hash, error) {
	var hashes []*chainhash.Hash
	err := ns.NestedReadBucket(bucketUnmined).ForEach(func(k, v []byte) error {
		hash := new(chainhash.Hash)
		err := readRawUnminedHash(k, hash)
		if err == nil {
			hashes = append(hashes, hash)
		}
		return err
	})
	return hashes, err
}

// ResetMined clears chain-derived indexes for an offline rescan. Leave the
// unmined buckets untouched, including witnesses, receipt times and spends.
func ResetMined(ns walletdb.ReadWriteBucket) error {
	if ns == nil {
		return fmt.Errorf("missing transaction store")
	}
	if err := openStore(ns); err != nil {
		return err
	}
	for _, key := range [][]byte{bucketUnmined, bucketUnminedInputs, bucketUnminedCredits} {
		if ns.NestedReadBucket(key) == nil {
			return fmt.Errorf("missing pending transaction data")
		}
	}
	pending, err := new(Store).unminedTxRecords(ns)
	if err != nil {
		return err
	}
	expected := make(map[wire.OutPoint]map[chainhash.Hash]bool)
	for id, rec := range pending {
		if rec.MsgTx.TxHash() != id {
			return fmt.Errorf("pending transaction hash mismatch for %v", id)
		}
		for _, in := range rec.MsgTx.TxIn {
			op := in.PreviousOutPoint
			if expected[op] == nil {
				expected[op] = make(map[chainhash.Hash]bool)
			}
			expected[op][id] = true
		}
	}
	err = ns.NestedReadBucket(bucketUnminedInputs).ForEach(func(k, v []byte) error {
		var op wire.OutPoint
		if err := readCanonicalOutPoint(k, &op); err != nil {
			return err
		}
		if len(v) == 0 || len(v)%chainhash.HashSize != 0 {
			return fmt.Errorf("invalid pending spend of %v", op)
		}
		for len(v) > 0 {
			id := chainhash.Hash(v[:chainhash.HashSize])
			if !expected[op][id] {
				return fmt.Errorf("unexpected pending spend of %v", op)
			}
			delete(expected[op], id)
			v = v[chainhash.HashSize:]
		}
		if len(expected[op]) == 0 {
			delete(expected, op)
		}
		return nil
	})
	if err != nil {
		return err
	}
	if len(expected) > 0 {
		return fmt.Errorf("missing pending input reservations")
	}
	err = ns.NestedReadBucket(bucketUnminedCredits).ForEach(func(k, v []byte) error {
		var op wire.OutPoint
		if err := readCanonicalOutPoint(k, &op); err != nil {
			return err
		}
		credit, err := readRawUnminedCreditRecord(k, v)
		if err != nil {
			return err
		}
		rec := pending[op.Hash]
		if rec == nil ||
			uint64(op.Index) >= uint64(len(rec.MsgTx.TxOut)) ||
			rec.MsgTx.TxOut[op.Index].Value != int64(credit.Amount) {
			return fmt.Errorf("invalid pending credit %v", op)
		}
		return nil
	})
	if err != nil {
		return err
	}
	for _, key := range [][]byte{bucketBlocks, bucketTxRecords, bucketCredits, bucketDebits, bucketUnspent} {
		if err := ns.DeleteNestedBucket(key); err != nil {
			return err
		}
		if _, err := ns.CreateBucket(key); err != nil {
			return err
		}
	}
	return putMinedBalance(ns, 0)
}
