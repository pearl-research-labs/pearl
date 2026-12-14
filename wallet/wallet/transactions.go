// Copyright (c) 2025-2026 The Pearl Research Labs
// Copyright (c) 2015-2016 The Decred developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"encoding/hex"
	"errors"
	"iter"
	"slices"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// CreditCategory describes the type of wallet transaction output.  The category
// of "sent transactions" (debits) is always "send", and is not expressed by
// this type.
//
// TODO: This is a requirement of the RPC server and should be moved.
type CreditCategory byte

// These constants define the possible credit categories.
const (
	CreditReceive CreditCategory = iota
	CreditGenerate
	CreditImmature
)

// String returns the category as a string.  This string may be used as the
// JSON string for categories as part of listtransactions and gettransaction
// RPC responses.
func (c CreditCategory) String() string {
	switch c {
	case CreditReceive:
		return "receive"
	case CreditGenerate:
		return "generate"
	case CreditImmature:
		return "immature"
	default:
		return "unknown"
	}
}

// RecvCategory returns the category of received credit outputs from a
// transaction record.  The passed block chain height is used to distinguish
// immature from mature coinbase outputs.
//
// TODO: This is intended for use by the RPC server and should be moved out of
// this package at a later time.
func RecvCategory(details *wtxmgr.TxDetails, syncHeight int32, net *chaincfg.Params) CreditCategory {
	if blockchain.IsCoinBaseTx(&details.MsgTx) {
		if hasMinConfs(
			int32(net.CoinbaseMaturity), details.Block.Height,
			syncHeight,
		) {

			return CreditGenerate
		}
		return CreditImmature
	}
	return CreditReceive
}

// IsChange reports whether a wallet credit is change: an output the wallet pays back to itself in a transaction it
// funded. A payment received on one of the wallet's change addresses is therefore not change.
func IsChange(details *wtxmgr.TxDetails, cred wtxmgr.CreditRecord) bool {
	return cred.Change && len(details.Debits) > 0
}

// transactionEntries returns the listtransactions entries for one wallet transaction, in output order. Every output
// the wallet paid out lists a send and every output paid to the wallet lists a receive, so a payment from the wallet
// to its own address lists both. Omit individual change outputs. Keep a fee-only send for a transfer entirely
// to internal addresses, so clients can still find and manage the pending transaction.
//
// TODO: This should be moved to the jsonrpc package.
func transactionEntries(tx walletdb.ReadTx, details *wtxmgr.TxDetails, addrMgr *waddrmgr.Manager, syncHeight int32,
	net *chaincfg.Params) []btcjson.ListTransactionsResult {

	addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)
	funded := len(details.Debits) > 0
	fee := listingFee(details)
	feePRL := fee.ToPRL()
	receiveCategory := RecvCategory(details, syncHeight, net).String()

	base := btcjson.ListTransactionsResult{
		TxID:            details.Hash.String(),
		Generated:       blockchain.IsCoinBaseTx(&details.MsgTx),
		Time:            details.Received.Unix(),
		TimeReceived:    details.Received.Unix(),
		WalletConflicts: []string{},
	}
	if details.Block.Height != -1 {
		base.BlockHash = details.Block.Hash.String()
		base.BlockTime = details.Block.Time.Unix()
		base.Confirmations = int64(calcConf(details.Block.Height, syncHeight))
	}

	credits := make(map[uint32]wtxmgr.CreditRecord, len(details.Credits))
	for _, cred := range details.Credits {
		credits[cred.Index] = cred
	}

	var entries []btcjson.ListTransactionsResult
	for i, output := range details.MsgTx.TxOut {
		cred, toWallet := credits[uint32(i)]
		change := toWallet && IsChange(details, cred)
		paidOut := funded && !change
		received := toWallet && !change
		if !paidOut && !received {
			continue
		}

		entry := base
		entry.Vout = uint32(i)
		_, addrs, _, _ := txscript.ExtractPkScriptAddrs(output.PkScript, net)
		if len(addrs) == 1 {
			entry.Address = addrs[0].EncodeAddress()
		}
		amount := btcutil.Amount(output.Value).ToPRL()

		if paidOut {
			send := entry
			send.Category = "send"
			send.Amount = -amount
			send.AmountGrains = -output.Value
			if len(entries) == 0 {
				send.Fee = &feePRL
				send.FeeGrains = int64(fee)
			}
			entries = append(entries, send)
		}
		if received {
			receive := entry
			receive.Category = receiveCategory
			receive.Amount = amount
			receive.AmountGrains = output.Value
			if len(addrs) == 1 {
				receive.Account = addressAccount(addrMgr, addrmgrNs, addrs[0])
			}
			entries = append(entries, receive)
		}
	}
	if funded && len(entries) == 0 {
		base.Category = "send"
		base.Fee = &feePRL
		base.FeeGrains = int64(fee)
		entries = append(entries, base)
	}
	return entries
}

// listingFee returns the fee as listtransactions reports it, negated. It is 0 unless every input is the wallet's,
// since the wallet knows only the values of its own inputs.
func listingFee(details *wtxmgr.TxDetails) btcutil.Amount {
	if len(details.Debits) != len(details.MsgTx.TxIn) {
		return 0
	}
	var in, out btcutil.Amount
	for _, debit := range details.Debits {
		in += debit.Amount
	}
	for _, output := range details.MsgTx.TxOut {
		out += btcutil.Amount(output.Value)
	}
	return out - in
}

// addressAccount names the account that owns addr. A listing shows an empty account rather than failing when the
// wallet cannot name it.
func addressAccount(addrMgr *waddrmgr.Manager, ns walletdb.ReadBucket, addr btcutil.Address) string {
	mgr, account, err := addrMgr.AddrAccount(ns, addr)
	if err != nil {
		return ""
	}
	name, err := mgr.AccountName(ns, account)
	if err != nil {
		return ""
	}
	return name
}

// ListSinceBlock returns transactions after the supplied block and the
// continuation hash at the requested depth. Verify both cursor hashes in
// the view that lists the transactions, even on a same-height reorg.
func (w *Wallet) ListSinceBlock(after *chainhash.Hash, target int64) ([]btcjson.ListTransactionsResult, chainhash.Hash, error) {
	var cursor chainhash.Hash
	var start int32
	if target < 1 {
		return nil, cursor, errors.New("target confirmations must be positive")
	}
	if after != nil && *after != (chainhash.Hash{}) {
		height, err := w.BlockHeight(after)
		if err != nil {
			return nil, cursor, err
		}
		start = height + 1
	}

	entries := []btcjson.ListTransactionsResult{}
	var tip *waddrmgr.BlockStamp
	var checkStart, lookupCursor bool
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		var err error
		tip, err = waddrmgr.FetchSyncedTo(ns)
		if err != nil {
			return err
		}
		// A missing or historically zeroed hash needs the backend. Keep
		// network calls outside the read transaction.
		hashAt := func(height int32) (chainhash.Hash, error) {
			switch height {
			case 0:
				return *w.chainParams.GenesisHash, nil
			case tip.Height:
				return tip.Hash, nil
			}
			hash, err := w.Manager.BlockHash(ns, height)
			if waddrmgr.IsError(err, waddrmgr.ErrBlockNotFound) {
				return chainhash.Hash{}, nil
			}
			if err != nil {
				return chainhash.Hash{}, err
			}
			return *hash, nil
		}
		if start > 0 {
			if start-1 > tip.Height {
				return ErrBlockNotFound
			}
			hash, err := hashAt(start - 1)
			if err != nil {
				return err
			}
			checkStart = hash == (chainhash.Hash{})
			if !checkStart && hash != *after {
				return ErrBlockNotFound
			}
		}
		if height := int64(tip.Height) + 1 - target; height >= 0 {
			cursor, err = hashAt(int32(height))
			if err != nil {
				return err
			}
			lookupCursor = cursor == (chainhash.Hash{})
		}
		return w.TxStore.RangeTransactions(tx.ReadBucket(wtxmgrNamespaceKey), start, -1, func(details []wtxmgr.TxDetails) (bool, error) {
			for i := range details {
				entries = append(entries, transactionEntries(tx, &details[i], w.Manager, tip.Height, w.chainParams)...)
			}
			return false, nil
		})
	})
	if err != nil || (!checkStart && !lookupCursor) {
		return entries, cursor, err
	}
	// For pruned history, require the backend to agree with the wallet
	// snapshot before supplying any missing hashes.
	client, err := w.requireChainClient()
	if err != nil {
		return nil, cursor, err
	}
	if checkStart {
		hash, err := client.GetBlockHash(int64(start - 1))
		if err != nil || *hash != *after {
			return nil, cursor, ErrBlockNotFound
		}
	}
	if lookupCursor {
		hash, err := client.GetBlockHash(int64(tip.Height) + 1 - target)
		if err != nil {
			return nil, cursor, err
		}
		cursor = *hash
	}
	if tip.Hash != (chainhash.Hash{}) {
		hash, err := client.GetBlockHash(int64(tip.Height))
		if err != nil {
			return nil, cursor, err
		}
		if *hash != tip.Hash {
			return nil, cursor, ErrBlockNotFound
		}
	}
	return entries, cursor, nil
}

// storedSyncHeight returns the height the wallet is synced to as dbtx holds it, which is the height the transactions
// read through dbtx were recorded at. The manager's in-memory height moves only once a write transaction has
// committed, so it need not be the height dbtx holds.
func storedSyncHeight(dbtx walletdb.ReadTx) (int32, error) {
	syncedTo, err := waddrmgr.FetchSyncedTo(dbtx.ReadBucket(waddrmgrNamespaceKey))
	if err != nil {
		return 0, err
	}
	return syncedTo.Height, nil
}

// BlockHeight returns the height of the block with the given hash in the wallet's best chain. The genesis block is at
// height 0. The wallet stores the hashes of its most recent waddrmgr.MaxReorgDepth blocks, and these are searched
// first, from the sync height down. A hash that is not among them is looked up through a connected chain backend,
// and the height the backend answers is accepted only when it is below the stored hashes or where the stored hash is
// all-zero, because elsewhere the stored hashes are the wallet's best chain. Some existing wallets hold the all-zero
// hash at a height that a disconnected block rolled them back to. ErrBlockNotFound is returned for every other hash,
// including one from a branch the wallet does not follow and one above the wallet's sync height, and when the chain
// backend cannot be asked or does not know the block.
func (w *Wallet) BlockHeight(hash *chainhash.Hash) (int32, error) {
	if *hash == *w.chainParams.GenesisHash {
		return 0, nil
	}

	// lowest ends at the lowest height of the stored hashes that run without a gap down from the sync height.
	height, lowest := int32(-1), int32(0)
	zeroHeights := make(map[int32]bool)
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		synced, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}
		lowest = synced + 1
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		for h := lowest - 1; h >= 0; h-- {
			stored, err := w.Manager.BlockHash(ns, h)
			if waddrmgr.IsError(err, waddrmgr.ErrBlockNotFound) {
				return nil
			}
			if err != nil {
				return err
			}
			lowest = h
			if *stored == (chainhash.Hash{}) {
				zeroHeights[h] = true
			}
			if *stored == *hash {
				height = h
				return nil
			}
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	if height >= 0 {
		return height, nil
	}
	if lowest == 0 && len(zeroHeights) == 0 {
		return 0, ErrBlockNotFound
	}

	chainClient, err := w.requireChainClient()
	if err != nil {
		return 0, ErrBlockNotFound
	}
	height, err = chainClient.GetBlockHeight(hash)
	if err != nil {
		log.Debugf("Unable to look up the height of block %v through the chain backend: %v", hash, err)
		return 0, ErrBlockNotFound
	}
	if height <= 0 || (height >= lowest && !zeroHeights[height]) {
		return 0, ErrBlockNotFound
	}
	return height, nil
}

// GetTransaction reports the wallet's net payment excluding known fees.
// Read the confirmation height, credits and per-output details together.
func (w *Wallet) GetTransaction(hash *chainhash.Hash) (*btcjson.GetTransactionResult, error) {
	return w.TransactionDetails(hash, false)
}

// TransactionDetails optionally includes IDs to review before manual
// rebroadcast or removal, read together with the pending transaction.
func (w *Wallet) TransactionDetails(hash *chainhash.Hash, dependencies bool) (*btcjson.GetTransactionResult, error) {
	var result *btcjson.GetTransactionResult
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		d, err := w.TxStore.TxDetails(tx.ReadBucket(wtxmgrNamespaceKey), hash)
		if err != nil || d == nil {
			return err
		}
		height, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}
		var raw bytes.Buffer
		raw.Grow(d.MsgTx.SerializeSize())
		if err := d.MsgTx.Serialize(&raw); err != nil {
			return err
		}

		// Include change so it cancels the corresponding part of the debit.
		// Keep amounts in grains until the final conversion to PRL.
		fee := listingFee(d)
		net := -fee
		for _, c := range d.Credits {
			net += c.Amount
		}
		for _, debit := range d.Debits {
			net -= debit.Amount
		}
		entries := transactionEntries(tx, d, w.Manager, height, w.chainParams)
		result = &btcjson.GetTransactionResult{
			Amount: net.ToPRL(), Fee: fee.ToPRL(),
			AmountGrains: int64(net), FeeGrains: int64(fee),
			TxID: d.Hash.String(),
			Hex:  hex.EncodeToString(raw.Bytes()),
			Time: d.Received.Unix(), TimeReceived: d.Received.Unix(),
			WalletConflicts: []string{},
			Details:         make([]btcjson.GetTransactionDetailsResult, len(entries)),
		}
		if d.Block.Height != -1 {
			result.BlockHash = d.Block.Hash.String()
			result.BlockTime = d.Block.Time.Unix()
			result.Confirmations = int64(calcConf(d.Block.Height, height))
		} else if dependencies {
			txs, err := w.TxStore.UnminedTxs(tx.ReadBucket(wtxmgrNamespaceKey))
			if err != nil {
				return err
			}
			result.Ancestors, result.Descendants = pendingRelatives(*hash, txs)
		}
		for i, entry := range entries {
			result.Details[i] = btcjson.GetTransactionDetailsResult{
				Account: entry.Account, Address: entry.Address,
				AmountGrains: entry.AmountGrains, FeeGrains: entry.FeeGrains,
				Amount: entry.Amount, Category: entry.Category, Fee: entry.Fee, Vout: entry.Vout,
			}
		}
		return nil
	})
	return result, err
}

// ListTransactions returns a slice of objects with details about a recorded transaction.  This is intended to be used
// for listtransactions RPC replies.
//
// Results are newest first. from and count are counted in transactions that list at least one entry, and one
// transaction can list several (a payment to several addresses lists one send for each), so callers paging through
// history must advance from by transactions, not entries.
func (w *Wallet) ListTransactions(from, count int) ([]btcjson.ListTransactionsResult, error) {
	entries := []btcjson.ListTransactionsResult{}
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		syncHeight, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}
		skipped, listed := 0, 0
		for details, err := range w.newestFirst(tx.ReadBucket(wtxmgrNamespaceKey)) {
			if err != nil {
				return err
			}
			if listed >= count {
				break
			}
			txEntries := transactionEntries(tx, details, w.Manager, syncHeight, w.chainParams)
			if len(txEntries) == 0 {
				continue
			}
			if skipped < from {
				skipped++
				continue
			}
			listed++
			entries = append(entries, txEntries...)
		}
		return nil
	})
	return entries, err
}

// ListAddressTransactions returns a slice of objects with details about recorded transactions that pay any address in
// a set of output scripts, oldest first. This is intended to be used for listaddresstransactions RPC replies.
func (w *Wallet) ListAddressTransactions(scripts map[string]struct{}) ([]btcjson.ListTransactionsResult, error) {
	entries := []btcjson.ListTransactionsResult{}
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		txmgrNs := tx.ReadBucket(wtxmgrNamespaceKey)
		syncHeight, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}
		return w.TxStore.RangeTransactions(txmgrNs, 0, -1, func(details []wtxmgr.TxDetails) (bool, error) {
			for i := range details {
				if !paysAnyOf(&details[i], scripts) {
					continue
				}
				entries = append(entries, transactionEntries(tx, &details[i], w.Manager, syncHeight, w.chainParams)...)
			}
			return false, nil
		})
	})
	return entries, err
}

func paysAnyOf(details *wtxmgr.TxDetails, scripts map[string]struct{}) bool {
	return slices.ContainsFunc(details.Credits, func(cred wtxmgr.CreditRecord) bool {
		_, ok := scripts[string(details.MsgTx.TxOut[cred.Index].PkScript)]
		return ok
	})
}

// ListAllTransactions returns the listtransactions entries of every wallet transaction, newest first. This is
// intended to be used for listalltransactions RPC replies.
func (w *Wallet) ListAllTransactions() ([]btcjson.ListTransactionsResult, error) {
	entries := []btcjson.ListTransactionsResult{}
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		syncHeight, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}
		for details, err := range w.newestFirst(tx.ReadBucket(wtxmgrNamespaceKey)) {
			if err != nil {
				return err
			}
			entries = append(entries, transactionEntries(tx, details, w.Manager, syncHeight, w.chainParams)...)
		}
		return nil
	})
	return entries, err
}

// newestFirst yields the wallet's transactions newest first: unmined ones in no particular order, then mined ones
// from the tip down, the last one recorded in each block first.
func (w *Wallet) newestFirst(txmgrNs walletdb.ReadBucket) iter.Seq2[*wtxmgr.TxDetails, error] {
	return func(yield func(*wtxmgr.TxDetails, error) bool) {
		err := w.TxStore.RangeTransactions(txmgrNs, -1, 0, func(details []wtxmgr.TxDetails) (bool, error) {
			for i := range slices.Backward(details) {
				if !yield(&details[i], nil) {
					return true, nil
				}
			}
			return false, nil
		})
		if err != nil {
			yield(nil, err)
		}
	}
}

// TotalReceivedForAddr iterates through a wallet's transaction history, returning the total amount received for a
// single wallet address in transactions with at least minConf confirmations. A minConf of 0 or less also counts
// unmined transactions.
func (w *Wallet) TotalReceivedForAddr(addr btcutil.Address, minConf int32) (btcutil.Amount, error) {
	if !addr.IsForNet(w.chainParams) {
		return 0, nil
	}
	script, err := txscript.PayToAddrScript(addr)
	if err != nil {
		return 0, err
	}
	var amount btcutil.Amount
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		txmgrNs := tx.ReadBucket(wtxmgrNamespaceKey)

		synced, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}

		var stopHeight int32
		if minConf > 0 {
			stopHeight = synced - minConf + 1
			// No block has minConf confirmations. A negative stop height would range over every transaction.
			if stopHeight < 0 {
				return nil
			}
		} else {
			stopHeight = -1
		}
		rangeFn := func(details []wtxmgr.TxDetails) (bool, error) {
			for i := range details {
				detail := &details[i]
				for _, cred := range detail.Credits {
					if bytes.Equal(detail.MsgTx.TxOut[cred.Index].PkScript, script) {
						amount += cred.Amount
					}
				}
			}
			return false, nil
		}
		return w.TxStore.RangeTransactions(txmgrNs, 0, stopHeight, rangeFn)
	})
	return amount, err
}
