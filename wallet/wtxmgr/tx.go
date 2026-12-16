// Copyright (c) 2025-2026 The Pearl Research Labs
// Copyright (c) 2015-2016 The Decred developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"bytes"
	"errors"
	"fmt"
	"time"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

var (
	// ErrDuplicateTx is returned when attempting to record a mined or
	// unmined transaction that is already recorded.
	ErrDuplicateTx = errors.New("transaction already exists")

	// ErrBlockReplaced is returned when a transaction is recorded as mined in a block other than the one the store
	// holds at that height. The chain has replaced one of the two blocks, which only the caller can tell: it has to
	// roll back to the chain before it records the transaction.
	ErrBlockReplaced = errors.New("the transaction store holds another block at this height")
)

// Block contains the minimum amount of data to uniquely identify any block on
// either the best or side chain.
type Block struct {
	Hash   chainhash.Hash
	Height int32
}

// BlockMeta contains the unique identification for a block and any metadata
// pertaining to the block.  At the moment, this additional metadata only
// includes the block time from the block header.
type BlockMeta struct {
	Block
	Time time.Time
}

// blockRecord is an in-memory representation of the block record saved in the
// database.
type blockRecord struct {
	Block
	Time         time.Time
	transactions []chainhash.Hash
}

// incidence records the block hash and blockchain height of a mined transaction.
// Since a transaction hash alone is not enough to uniquely identify a mined
// transaction (duplicate transaction hashes are allowed), the incidence is used
// instead.
type incidence struct {
	txHash chainhash.Hash
	block  Block
}

// indexedIncidence records the transaction incidence and an input or output
// index.
type indexedIncidence struct {
	incidence
	index uint32
}

// credit describes a transaction output which was or is spendable by wallet.
type credit struct {
	outPoint wire.OutPoint
	block    Block
	amount   btcutil.Amount
	change   bool
	spentBy  indexedIncidence // Index == ^uint32(0) if unspent
}

// TxRecord represents a transaction managed by the Store.
type TxRecord struct {
	MsgTx    wire.MsgTx
	Hash     chainhash.Hash
	Received time.Time
}

// NewTxRecordFromMsgTx creates a new transaction record that may be inserted into the store. The record is keyed by
// the txid of msgTx and keeps a shallow copy of it, which shares its inputs and outputs. The transaction is
// serialized when the record is written to the store, so msgTx must not be changed before then. The error is always
// nil.
func NewTxRecordFromMsgTx(msgTx *wire.MsgTx, received time.Time) (*TxRecord, error) {
	rec := &TxRecord{
		MsgTx:    *msgTx,
		Received: received,
		Hash:     msgTx.TxHash(),
	}

	return rec, nil
}

// Credit is the type representing a transaction output which was spent or
// is still spendable by wallet.  A UTXO is an unspent Credit, but not all
// Credits are UTXOs.
type Credit struct {
	wire.OutPoint
	BlockMeta
	Amount       btcutil.Amount
	PkScript     []byte
	Received     time.Time
	FromCoinBase bool
}

// Store implements a transaction store for storing and managing wallet
// transactions.
type Store struct {
	chainParams *chaincfg.Params
}

// Open opens the wallet transaction store from a walletdb namespace.  If the
// store does not exist, ErrNoExist is returned.
func Open(ns walletdb.ReadBucket, chainParams *chaincfg.Params) (*Store, error) {

	// Open the store.
	err := openStore(ns)
	if err != nil {
		return nil, err
	}
	s := &Store{chainParams}
	return s, nil
}

// updateMinedBalance updates the mined balance within the store, if changed,
// after processing the given transaction record.
func (s *Store) updateMinedBalance(ns walletdb.ReadWriteBucket, rec *TxRecord,
	block *BlockMeta) error {

	// Fetch the mined balance in case we need to update it.
	minedBalance, err := fetchMinedBalance(ns)
	if err != nil {
		return err
	}

	// Add a debit record for each unspent credit spent by this transaction.
	// The index is set in each iteration below.
	spender := indexedIncidence{
		incidence: incidence{
			txHash: rec.Hash,
			block:  block.Block,
		},
	}

	newMinedBalance := minedBalance
	for i, input := range rec.MsgTx.TxIn {
		unspentKey, credKey := existsUnspent(ns, &input.PreviousOutPoint)
		if credKey == nil {
			// Debits for unmined transactions are not explicitly
			// tracked.  Instead, all previous outputs spent by any
			// unmined transaction are added to a map for quick
			// lookups when it must be checked whether a mined
			// output is unspent or not.
			//
			// Tracking individual debits for unmined transactions
			// could be added later to simplify (and increase
			// performance of) determining some details that need
			// the previous outputs (e.g. determining a fee), but at
			// the moment that is not done (and a db lookup is used
			// for those cases instead).  There is also a good
			// chance that all unmined transaction handling will
			// move entirely to the db rather than being handled in
			// memory for atomicity reasons, so the simplist
			// implementation is currently used.
			continue
		}

		// If this output is relevant to us, we'll mark the it as spent
		// and remove its amount from the store.
		spender.index = uint32(i)
		amt, err := spendCredit(ns, credKey, &spender)
		if err != nil {
			return err
		}
		err = putDebit(
			ns, &rec.Hash, uint32(i), amt, &block.Block, credKey,
		)
		if err != nil {
			return err
		}
		if err := deleteRawUnspent(ns, unspentKey); err != nil {
			return err
		}

		newMinedBalance -= amt
	}

	// For each output of the record that is marked as a credit, if the
	// output is marked as a credit by the unconfirmed store, remove the
	// marker and mark the output as a credit in the db.
	//
	// Moved credits are added as unspents, even if there is another
	// unconfirmed transaction which spends them.
	cred := credit{
		outPoint: wire.OutPoint{Hash: rec.Hash},
		block:    block.Block,
		spentBy:  indexedIncidence{index: ^uint32(0)},
	}

	// The scan writes to the credits and unspent buckets only.
	err = forEachWithPrefix(ns.NestedReadBucket(bucketUnminedCredits), rec.Hash[:], func(k, v []byte) error {
		unmined, err := readRawUnminedCreditRecord(k, v)
		if err != nil {
			return err
		}

		cred.outPoint.Index = unmined.Index
		cred.amount = unmined.Amount
		cred.change = unmined.Change

		if err := putUnspentCredit(ns, &cred); err != nil {
			return err
		}
		err = putUnspent(ns, &cred.outPoint, &block.Block)
		if err != nil {
			return err
		}

		newMinedBalance += unmined.Amount
		return nil
	})
	if err != nil {
		return err
	}

	// Update the balance if it has changed.
	if newMinedBalance != minedBalance {
		return putMinedBalance(ns, newMinedBalance)
	}

	return nil
}

// deleteUnminedTx deletes an unmined transaction from the store.
//
// NOTE: This should only be used once the transaction has been mined.
func (s *Store) deleteUnminedTx(ns walletdb.ReadWriteBucket, rec *TxRecord) error {
	for _, input := range rec.MsgTx.TxIn {
		prevOut := input.PreviousOutPoint
		k := canonicalOutPoint(&prevOut.Hash, prevOut.Index)
		if err := deleteRawUnminedInput(ns, k, rec.Hash); err != nil {
			return err
		}
	}
	for i := range rec.MsgTx.TxOut {
		k := canonicalOutPoint(&rec.Hash, uint32(i))
		if err := deleteRawUnminedCredit(ns, k); err != nil {
			return err
		}
	}

	return deleteRawUnmined(ns, rec.Hash[:])
}

// InsertTx records a transaction as belonging to a wallet's transaction
// history.  If block is nil, the transaction is considered unspent, and the
// transaction's index must be unset.
func (s *Store) InsertTx(ns walletdb.ReadWriteBucket, rec *TxRecord,
	block *BlockMeta) error {
	_, err := s.InsertTxCheckIfExists(ns, rec, block)
	return err
}

// InsertTxCheckIfExists records a transaction as belonging to a wallet's
// transaction history.  If block is nil, the transaction is considered unspent,
// and the transaction's index must be unset. It will return true if the
// transaction was already recorded prior to the call.
func (s *Store) InsertTxCheckIfExists(ns walletdb.ReadWriteBucket,
	rec *TxRecord, block *BlockMeta) (bool, error) {

	var err error
	if block == nil {
		if err = s.insertMemPoolTx(ns, rec); err == ErrDuplicateTx {
			return true, nil
		}
		return false, err
	}
	if err = s.insertMinedTx(ns, rec, block); err == ErrDuplicateTx {
		return true, nil
	}
	return false, err
}

// RemoveUnminedTx forgets an unmined transaction and its pending
// descendants. A failed rebroadcast alone does not justify removal.
func (s *Store) RemoveUnminedTx(ns walletdb.ReadWriteBucket, rec *TxRecord) error {
	return s.removeConflict(ns, rec)
}

// insertMinedTx inserts a new transaction record for a mined transaction into
// the database under the confirmed bucket. It guarantees that, if the
// tranasction was previously unconfirmed, then it will take care of cleaning up
// the unconfirmed state. All other unconfirmed double spend attempts will be
// removed as well.
func (s *Store) insertMinedTx(ns walletdb.ReadWriteBucket, rec *TxRecord,
	block *BlockMeta) error {

	// If a transaction record for this hash and block already exists, we
	// can exit early.
	if _, v := existsTxRecord(ns, &rec.Hash, &block.Block); v != nil {
		return ErrDuplicateTx
	}

	// If a block record does not yet exist for any transactions from this
	// block, insert a block record first. Otherwise, update it by adding
	// the transaction hash to the set of transactions from this block.
	var err error
	blockKey, blockValue := existsBlockRecord(ns, block.Height)

	// A block record names one block. Appending this transaction to the record of another block at this height
	// would list it under a block it is not in, and the next rollback of this height would not find its record. A
	// record too short to name a block is left to appendRawBlockRecord, which reports it.
	if len(blockValue) >= chainhash.HashSize && !recordsBlock(blockValue, &block.Block) {
		return fmt.Errorf("%w: height %d, recording a transaction of block %v", ErrBlockReplaced, block.Height,
			block.Hash)
	}
	if blockValue == nil {
		err = putBlockRecord(ns, block, &rec.Hash)
	} else {
		blockValue, err = appendRawBlockRecord(blockValue, &rec.Hash)
		if err != nil {
			return err
		}
		err = putRawBlockRecord(ns, blockKey, blockValue)
	}
	if err != nil {
		return err
	}
	if err := putTxRecord(ns, rec, &block.Block); err != nil {
		return err
	}

	// Determine if this transaction has affected our balance, and if so,
	// update it.
	if err := s.updateMinedBalance(ns, rec, block); err != nil {
		return err
	}

	// If this transaction previously existed within the store as unmined,
	// we'll need to remove it from the unmined bucket.
	if v := existsRawUnmined(ns, rec.Hash[:]); v != nil {
		log.Infof("Marking unconfirmed transaction %v mined in block %d",
			&rec.Hash, block.Height)

		if err := s.deleteUnminedTx(ns, rec); err != nil {
			return err
		}
	}

	// As there may be unconfirmed transactions that are invalidated by this
	// transaction (either being duplicates, or double spends), remove them
	// from the unconfirmed set.  This also handles removing unconfirmed
	// transaction spend chains if any other unconfirmed transactions spend
	// outputs of the removed double spend.
	return s.removeDoubleSpends(ns, rec)
}

// AddCredit marks a transaction record as containing a transaction output
// spendable by wallet.  The output is added unspent, and is marked spent
// when a new transaction spending the output is inserted into the store.  A
// credit that the store already holds is left as it is.
//
// TODO(jrick): This should not be necessary.  Instead, pass the indexes
// that are known to contain credits when a transaction or merkleblock is
// inserted into the store.
func (s *Store) AddCredit(ns walletdb.ReadWriteBucket, rec *TxRecord, block *BlockMeta, index uint32, change bool) error {
	if int(index) >= len(rec.MsgTx.TxOut) {
		return errors.New("transaction output does not exist")
	}

	txOutAmt := btcutil.Amount(rec.MsgTx.TxOut[index].Value)

	if block == nil {
		// If the outpoint that we should mark as credit already exists
		// within the store, either as unconfirmed or confirmed, then we
		// have nothing left to do and can exit.
		k := canonicalOutPoint(&rec.Hash, index)
		if existsRawUnminedCredit(ns, k) != nil {
			log.Tracef("Ignoring credit for outpoint %v:%v",
				rec.Hash.String(), index)

			return nil
		}
		if _, tv := latestTxRecord(ns, &rec.Hash); tv != nil {
			log.Tracef("Ignoring credit for existing confirmed transaction %v",
				rec.Hash.String())
			return nil
		}
		v := valueUnminedCredit(txOutAmt, change)

		log.Debugf("Add unmined credit=%v for outpoint %v:%v", txOutAmt,
			rec.Hash, index)

		return putRawUnminedCredit(ns, k, v)
	}

	k, v := existsCredit(ns, &rec.Hash, index, &block.Block)
	if v != nil {
		log.Tracef("Ignoring exsiting credit for outpoint %v:%v",
			rec.Hash.String(), index)

		return nil
	}

	log.Debugf("Add mined credit=%v for outpoint %v:%v", txOutAmt, rec.Hash,
		index)

	cred := credit{
		outPoint: wire.OutPoint{
			Hash:  rec.Hash,
			Index: index,
		},
		block:   block.Block,
		amount:  txOutAmt,
		change:  change,
		spentBy: indexedIncidence{index: ^uint32(0)},
	}
	v = valueUnspentCredit(&cred)
	err := putRawCredit(ns, k, v)
	if err != nil {
		return err
	}

	minedBalance, err := fetchMinedBalance(ns)
	if err != nil {
		return err
	}
	err = putMinedBalance(ns, minedBalance+txOutAmt)
	if err != nil {
		return err
	}

	return putUnspent(ns, &cred.outPoint, &block.Block)
}

// firstMinedBlock finds the oldest copy in a legacy store that recorded a
// transaction under more than one block. Keys are ordered by hash, then height.
func firstMinedBlock(ns walletdb.ReadBucket, hash *chainhash.Hash) (Block, bool, error) {
	key, _ := ns.NestedReadBucket(bucketTxRecords).ReadCursor().Seek(hash[:])
	if !bytes.HasPrefix(key, hash[:]) {
		return Block{}, false, nil
	}
	var block Block
	if err := readRawTxRecordBlock(key, &block); err != nil {
		return Block{}, false, err
	}
	return block, true, nil
}

// moveDebits keeps a duplicate payment confirmed against its surviving
// parent. The discarded child may have spent the discarded parent's credit
// before the wallet saw the canonical child, leaving that child no debit.
func moveDebits(ns walletdb.ReadWriteBucket, rec *TxRecord, from, to Block, balance *btcutil.Amount) error {
	spender := indexedIncidence{incidence: incidence{txHash: rec.Hash, block: to}}
	for i, input := range rec.MsgTx.TxIn {
		spender.index = uint32(i)
		key, _, err := existsDebit(ns, &rec.Hash, spender.index, &from)
		if err != nil {
			return err
		}
		if key == nil {
			continue
		}
		if err := deleteRawDebit(ns, key); err != nil {
			return err
		}
		prev := input.PreviousOutPoint
		parent, found, err := firstMinedBlock(ns, &prev.Hash)
		if err != nil {
			return err
		}
		if !found || parent.Height > to.Height {
			continue
		}
		if err := bindDebit(ns, prev, parent, spender, balance); err != nil {
			return err
		}
	}
	return nil
}

// bindDebit makes both sides of a retained spend refer to the same credit.
// A duplicated parent may still count that credit in the mined balance.
func bindDebit(ns walletdb.ReadWriteBucket, prev wire.OutPoint, parent Block,
	spender indexedIncidence, balance *btcutil.Amount) error {

	credit, value := existsCredit(ns, &prev.Hash, prev.Index, &parent)
	if value == nil {
		return nil
	}
	before, err := readRawCreditValue(value)
	if err != nil {
		return err
	}
	amount, err := spendCredit(ns, credit, &spender)
	if err != nil {
		return err
	}
	if !before.Spent {
		*balance -= amount
		if err := deleteRawUnspent(ns, canonicalOutPoint(&prev.Hash, prev.Index)); err != nil {
			return err
		}
	}
	return putDebit(ns, &spender.txHash, spender.index, amount, &spender.block, credit)
}

// A transaction recorded twice shares one unspent index entry. Restore
// the entry only if the retained credit exists and is still unspent.
func restoreUnspent(ns walletdb.ReadWriteBucket, op wire.OutPoint, block Block) error {
	_, value := existsCredit(ns, &op.Hash, op.Index, &block)
	if value == nil {
		return nil
	}
	credit, err := readRawCreditValue(value)
	if err != nil || credit.Spent {
		return err
	}
	return putUnspent(ns, &op, &block)
}

// Rollback removes all blocks at height onwards, moving any transactions within
// each block to the unconfirmed pool.
func (s *Store) Rollback(ns walletdb.ReadWriteBucket, height int32) error {
	return s.RollbackForRescan(ns, height, nil)
}

// RollbackForRescan also accepts verified block hashes that will be replayed.
// A coinbase in one of these blocks is temporarily removed, but its spenders
// must keep their original signed bytes and reservations until replay.
func (s *Store) RollbackForRescan(ns walletdb.ReadWriteBucket, height int32, replay map[int32]chainhash.Hash) error {
	minedBalance, err := fetchMinedBalance(ns)
	if err != nil {
		return err
	}

	// A legacy store may list the same reward under two competing blocks.
	// Its spenders survive if either copy will be replayed.
	replayedRewards := make(map[wire.OutPoint]bool)
	var heightsToRemove []int32

	it := makeReadReverseBlockIterator(ns)
	for it.prev() {
		b := &it.elem
		if it.elem.Height < height {
			break
		}

		heightsToRemove = append(heightsToRemove, it.elem.Height)

		log.Infof("Rolling back %d transactions from block %v height %d",
			len(b.transactions), b.Hash, b.Height)

		for i := range b.transactions {
			txHash := &b.transactions[i]

			// A record is keyed by the block of its block record. Earlier releases could also list, under a
			// block the chain had replaced, a transaction recorded for the replacement, and list a transaction
			// twice. Detach the record such a store holds at this height, and skip an entry that has none left.
			recBlock := b.Block
			recVal := existsRawTxRecord(ns, keyTxRecord(txHash, &recBlock))
			if recVal == nil {
				recBlock, recVal = txRecordAtHeight(ns, txHash, b.Height)
				if recVal == nil {
					continue
				}
			}
			var rec TxRecord
			err = readRawTxRecord(txHash, recVal, &rec)
			if err != nil {
				return err
			}

			err = deleteTxRecord(ns, txHash, &recBlock)
			if err != nil {
				return err
			}

			// A reward cannot become pending. Neither can a payment
			// that is still mined below the rollback boundary.
			kept, found, err := firstMinedBlock(ns, txHash)
			if err != nil {
				return err
			}
			stillMined := found && kept.Height < height
			if stillMined || blockchain.IsCoinBaseTx(&rec.MsgTx) {
				if stillMined {
					if err := moveDebits(ns, &rec, recBlock, kept, &minedBalance); err != nil {
						return err
					}
				}
				op := wire.OutPoint{Hash: rec.Hash}
				for i := range rec.MsgTx.TxOut {
					k, v := existsCredit(ns, &rec.Hash,
						uint32(i), &recBlock)
					if v == nil {
						continue
					}
					op.Index = uint32(i)

					if !stillMined {
						hash, ok := replay[recBlock.Height]
						replayedRewards[op] = replayedRewards[op] || (ok && hash == recBlock.Hash)
					}

					// The balance counts each credit, but sibling records share
					// a single unspent entry keyed only by outpoint.
					credit, err := readRawCreditValue(v)
					if err != nil {
						return err
					}
					if !credit.Spent {
						minedBalance -= credit.Amount
						if err := deleteRawUnspent(ns, canonicalOutPoint(&op.Hash, op.Index)); err != nil {
							return err
						}
					}
					if stillMined && credit.Spent {
						// Only the parent may be duplicated. In that case the
						// retained child never passes through moveDebits.
						spender, err := readCreditSpender(v)
						if err != nil {
							return err
						}
						if spender.block.Height < height {
							if err := bindDebit(ns, op, kept, spender, &minedBalance); err != nil {
								return err
							}
						}
					}
					if stillMined {
						if err := restoreUnspent(ns, op, kept); err != nil {
							return err
						}
					}
					err = deleteRawCredit(ns, k)
					if err != nil {
						return err
					}
				}

				continue
			}

			// A transaction listed twice has become unmined with its first record: it and its inputs are
			// recorded as unmined once.
			alreadyUnmined := existsRawUnmined(ns, txHash[:]) != nil
			if !alreadyUnmined {
				err = putRawUnmined(ns, txHash[:], recVal)
				if err != nil {
					return err
				}
			}

			// For each debit recorded for this transaction, mark
			// the credit it spends as unspent (as long as it still
			// exists) and delete the debit.  The previous output is
			// recorded in the unconfirmed store for every previous
			// output, not just debits.
			for i, input := range rec.MsgTx.TxIn {
				prevOut := &input.PreviousOutPoint
				prevOutKey := canonicalOutPoint(&prevOut.Hash,
					prevOut.Index)
				if !alreadyUnmined {
					err = putRawUnminedInput(ns, prevOutKey, rec.Hash[:])
					if err != nil {
						return err
					}
				}

				// If this input is a debit, remove the debit
				// record and mark the credit that it spent as
				// unspent, incrementing the mined balance.
				debKey, credKey, err := existsDebit(ns,
					&rec.Hash, uint32(i), &recBlock)
				if err != nil {
					return err
				}
				if debKey == nil {
					continue
				}

				// An earlier block in this rollback may already have
				// removed the credit. Zero is a valid output value.
				amt, found, err := unspendRawCredit(ns, credKey)
				if err != nil {
					return err
				}
				err = deleteRawDebit(ns, debKey)
				if err != nil {
					return err
				}

				if !found {
					continue
				}
				unspentVal, err := fetchRawCreditUnspentValue(credKey)
				if err != nil {
					return err
				}
				minedBalance += amt
				err = putRawUnspent(ns, prevOutKey, unspentVal)
				if err != nil {
					return err
				}
			}

			// For each detached non-coinbase credit, move the
			// credit output to unmined.  If the credit is marked
			// unspent, it is removed from the utxo set and the
			// mined balance is decremented.
			//
			// TODO: use a credit iterator
			for i := range rec.MsgTx.TxOut {
				k, v := existsCredit(ns, &rec.Hash, uint32(i),
					&recBlock)
				if v == nil {
					continue
				}

				cred, err := readRawCreditValue(v)
				if err != nil {
					return err
				}
				outPointKey := canonicalOutPoint(&rec.Hash, uint32(i))
				unminedCredVal := valueUnminedCredit(cred.Amount, cred.Change)
				err = putRawUnminedCredit(ns, outPointKey, unminedCredVal)
				if err != nil {
					return err
				}

				err = deleteRawCredit(ns, k)
				if err != nil {
					return err
				}

				// A missed disconnect can leave a credit at two heights.
				// Each counted toward the balance, but they share an outpoint.
				if !cred.Spent {
					minedBalance -= cred.Amount
					if err := deleteRawUnspent(ns, outPointKey); err != nil {
						return err
					}
				}
			}
		}
	}
	if it.err != nil {
		return it.err
	}

	// Delete the block records only now, since the loop above iterates the
	// blocks bucket and must not write to it.
	for _, h := range heightsToRemove {
		err = deleteBlockRecord(ns, h)
		if err != nil {
			return err
		}
	}

	for op, replayed := range replayedRewards {
		if replayed {
			continue
		}
		opKey := canonicalOutPoint(&op.Hash, op.Index)
		err = s.removeUnminedSpenders(ns, opKey, op.Hash, "Transaction %v spends a removed coinbase "+
			"output -- removing as well")
		if err != nil {
			return err
		}
	}

	return putMinedBalance(ns, minedBalance)
}

// creditOutput returns the output of rec that the credit op names, or an ErrData error, as TxDetails returns, if rec
// has no such output.
func creditOutput(rec *TxRecord, op wire.OutPoint) (*wire.TxOut, error) {
	if int(op.Index) >= len(rec.MsgTx.TxOut) {
		str := "saved credit index exceeds number of outputs"
		return nil, storeError(ErrData, str, nil)
	}
	return rec.MsgTx.TxOut[op.Index], nil
}

// fetchCredits retrieves credits from the store based on the provided filters.
// It iterates over both mined (unspent) and unmined credits.
//
// Parameters:
//   - ns: The database bucket to read from.
//   - includeSpentByUnmined: If true, credits spent by unmined transactions
//     are included.
//   - populateFullDetails: If true, all fields of the Credit struct are
//     populated. Otherwise, only OutPoint and PkScript are populated.
func (s *Store) fetchCredits(ns walletdb.ReadBucket, includeSpentByUnmined bool,
	populateFullDetails bool) ([]Credit, error) {

	var credits []Credit

	// Iterate over mined unspent credits (bucketUnspent).
	unspentBucket := ns.NestedReadBucket(bucketUnspent)
	if unspentBucket != nil {
		// The cursor groups outputs by transaction hash. Decode each transaction
		// once, keeping only its most recent block record within this read.
		var rec *TxRecord
		var lastBlock Block
		err := unspentBucket.ForEach(func(k, v []byte) error {
			var op wire.OutPoint
			err := readCanonicalOutPoint(k, &op)
			if err != nil {
				return err
			}

			// Check if spent by unmined, skip if necessary.
			if !includeSpentByUnmined {
				if existsRawUnminedInput(ns, k) != nil {
					return nil
				}
			}

			var block Block
			if err := readUnspentBlock(v, &block); err != nil {
				return err
			}
			if rec == nil || rec.Hash != op.Hash || lastBlock != block {
				var err error
				rec, err = fetchTxRecord(ns, &op.Hash, &block)
				if err != nil {
					return fmt.Errorf("unable to retrieve tx %v for mined credit: %w", op.Hash, err)
				}
				lastBlock = block
			}

			txOut, err := creditOutput(rec, op)
			if err != nil {
				return err
			}
			cred := Credit{
				OutPoint: op,
				PkScript: txOut.PkScript,
			}

			// Populate full details if requested.
			if populateFullDetails {
				blockTime, err := fetchBlockTime(
					ns, block.Height,
				)
				if err != nil {
					// Wrap the error for context.
					return fmt.Errorf("unable to fetch "+
						"block time for height %d: %w",
						block.Height, err)
				}

				cred.BlockMeta = BlockMeta{
					Block: block,
					Time:  blockTime,
				}
				cred.Amount = btcutil.Amount(txOut.Value)
				cred.Received = rec.Received
				cred.FromCoinBase = blockchain.IsCoinBaseTx(
					&rec.MsgTx,
				)
			}

			credits = append(credits, cred)
			return nil
		})
		if err != nil {
			if _, ok := errors.AsType[kindError](err); ok {
				return nil, err
			}

			return nil, fmt.Errorf("failed iterating unspent bucket: %w", err)
		}
	}

	// Iterate over unmined credits (bucketUnminedCredits).
	unminedCreditsBucket := ns.NestedReadBucket(bucketUnminedCredits)
	if unminedCreditsBucket != nil {
		var rec *TxRecord
		err := unminedCreditsBucket.ForEach(func(k, v []byte) error {
			var op wire.OutPoint
			if err := readCanonicalOutPoint(k, &op); err != nil {
				return err
			}

			// Check if spent by unmined, skip if necessary.
			if !includeSpentByUnmined {
				if existsRawUnminedInput(ns, k) != nil {
					return nil
				}
			}

			if rec == nil || rec.Hash != op.Hash {
				raw := existsRawUnmined(ns, op.Hash[:])
				if raw == nil {
					log.Warnf("Unmined credit %v points to non-existent unmined tx record %v", op, op.Hash)
					return nil
				}
				rec = new(TxRecord)
				if err := readRawTxRecord(&op.Hash, raw, rec); err != nil {
					return fmt.Errorf("unable to retrieve raw tx %v for unmined credit: %w", op.Hash, err)
				}
			}

			txOut, err := creditOutput(rec, op)
			if err != nil {
				return err
			}
			cred := Credit{
				OutPoint: op,
				PkScript: txOut.PkScript,
			}

			// Populate full details if requested.
			if populateFullDetails {
				cred.BlockMeta = BlockMeta{
					// Unmined height.
					Block: Block{Height: -1},
				}
				cred.Amount = btcutil.Amount(txOut.Value)
				cred.Received = rec.Received
				cred.FromCoinBase = blockchain.IsCoinBaseTx(
					&rec.MsgTx,
				)
			}

			credits = append(credits, cred)
			return nil
		})
		if err != nil {
			if _, ok := errors.AsType[kindError](err); ok {
				return nil, err
			}
			return nil, fmt.Errorf("failed iterating unmined credits bucket: %w", err)
		}
	}

	return credits, nil
}

// OutputsToWatch returns a list of outputs to monitor during the wallet's
// startup. The returned items are similar to UnspentOutputs, except that
// outputs spent by unmined transactions are also returned here. In addition, we
// only set the field `OutPoint` and `PkScript` for the `Credit`, as these are
// the only fields used during the rescan.
func (s *Store) OutputsToWatch(ns walletdb.ReadBucket) ([]Credit, error) {
	// OutputsToWatch needs all known outputs (mined and unmined),
	// including those spent by other unmined txs, but only requires
	// minimal details (OutPoint, PkScript).
	return s.fetchCredits(ns, true, false)
}

// UnspentOutputs returns all unspent received transaction outputs.
// The order is undefined.
func (s *Store) UnspentOutputs(ns walletdb.ReadBucket) ([]Credit, error) {
	// UnspentOutputs needs outputs that are not spent by an unmined
	// transaction. It requires full credit details.
	return s.fetchCredits(ns, false, true)
}

// SpendingCredits includes the funding outputs of pending transactions.
// Keep their reservations separate so the wallet can verify a parent without
// ever offering a reserved coin for selection.
func (s *Store) SpendingCredits(ns walletdb.ReadBucket) ([]Credit, map[wire.OutPoint][]chainhash.Hash, error) {
	credits, err := s.fetchCredits(ns, true, true)
	if err != nil {
		return nil, nil, err
	}
	reserved := make(map[wire.OutPoint][]chainhash.Hash)
	for _, c := range credits {
		key := canonicalOutPoint(&c.OutPoint.Hash, c.Index)
		if raw := existsRawUnminedInput(ns, key); raw != nil {
			if len(raw) == 0 || len(raw)%chainhash.HashSize != 0 {
				return nil, nil, fmt.Errorf("invalid reservation for %v", c.OutPoint)
			}
			reserved[c.OutPoint] = fetchUnminedInputSpendTxHashes(ns, key)
		}
	}
	return credits, reserved, nil
}
