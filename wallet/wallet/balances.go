// Copyright (c) 2025-2026 The Pearl Research Labs
// Copyright (c) 2015-2016 The Decred developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"encoding/hex"
	"fmt"
	"sort"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// ownedOutput is an unspent output that pays an address of the wallet.
type ownedOutput struct {
	wtxmgr.Credit

	Account  uint32
	Address  btcutil.Address
	Internal bool

	// Confs is the number of confirmations at the wallet's sync height: 0 for an unmined output and for an output
	// mined in a block above the sync height.
	Confs int32
}

// scriptOwner checks membership in this snapshot before consulting the
// address cache. The key in the address index omits the witness version.
func (w *Wallet) scriptOwner(ns walletdb.ReadBucket, script []byte) (waddrmgr.ManagedAddress, error) {
	_, addrs, _, err := txscript.ExtractPkScriptAddrs(script, w.chainParams)
	if err != nil || len(addrs) != 1 {
		return nil, nil
	}
	addr := addrs[0]
	_, account, err := w.Manager.AddrAccount(ns, addr)
	if waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	ma, err := w.Manager.Address(ns, addr)
	if err != nil {
		return nil, err
	}
	expected, err := txscript.PayToAddrScript(ma.Address())
	if err != nil {
		return nil, err
	}
	if ma.InternalAccount() != account || !bytes.Equal(script, expected) {
		return nil, fmt.Errorf("address index disagrees with wallet output for %v", addr)
	}
	return ma, nil
}

func (w *Wallet) ownedCredit(ns walletdb.ReadBucket, credit wtxmgr.Credit, height int32) (*ownedOutput, error) {
	ma, err := w.scriptOwner(ns, credit.PkScript)
	if err != nil || ma == nil {
		return nil, err
	}
	return &ownedOutput{Credit: credit, Account: ma.InternalAccount(), Address: ma.Address(), Internal: ma.Internal(), Confs: calcConf(credit.Height, height)}, nil
}

func (w *Wallet) mature(output *ownedOutput) bool {
	return !output.FromCoinBase || output.Confs >= int32(w.chainParams.CoinbaseMaturity)
}

// ownedUnspent returns the unspent outputs that pay an address the address manager knows, which balances,
// listunspent and coin selection all start from. An output spent by an unmined transaction is not unspent. Outputs
// to other addresses, such as those of imported keys, outputs whose script does not pay exactly one address, and
// coinbase outputs that have not reached coinbase maturity are left out. Locked outputs are included: the balances
// count them, while listunspent and coin selection leave them out.
//
// Confirmations are counted from the sync height stored in dbtx, which is the height the unspent outputs were recorded
// at. They are not counted from the chain backend's tip, which is ahead of the wallet while it catches up, nor from the
// manager's in-memory height, which moves when a write transaction commits and so need not be the height dbtx holds.
func (w *Wallet) ownedUnspent(dbtx walletdb.ReadTx) ([]ownedOutput, error) {
	addrmgrNs := dbtx.ReadBucket(waddrmgrNamespaceKey)
	syncedTo, err := waddrmgr.FetchSyncedTo(addrmgrNs)
	if err != nil {
		return nil, err
	}
	unspent, err := w.TxStore.UnspentOutputs(dbtx.ReadBucket(wtxmgrNamespaceKey))
	if err != nil {
		return nil, err
	}

	owned := make([]ownedOutput, 0, len(unspent))
	for _, credit := range unspent {
		output, err := w.ownedCredit(addrmgrNs, credit, syncedTo.Height)
		if err != nil {
			return nil, err
		}
		if output != nil && w.mature(output) {
			owned = append(owned, *output)
		}
	}
	return owned, nil
}

// balancesByAccount returns the total of the owned unspent outputs with at least minConf confirmations, by account.
// Locked outputs count, as they do in bitcoind's balances.
func (w *Wallet) balancesByAccount(dbtx walletdb.ReadTx, minConf int32) (map[uint32]btcutil.Amount, error) {
	owned, err := w.ownedUnspent(dbtx)
	if err != nil {
		return nil, err
	}
	balances := make(map[uint32]btcutil.Amount)
	for _, output := range owned {
		if output.Confs >= minConf {
			balances[output.Account] += output.Amount
		}
	}
	return balances, nil
}

// CalculateBalance returns the total of the wallet's unspent outputs with at least confirms confirmations. A confirms
// of 0 or less also counts unmined outputs.
func (w *Wallet) CalculateBalance(confirms int32) (btcutil.Amount, error) {
	var balance btcutil.Amount
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		balances, err := w.balancesByAccount(tx, confirms)
		for _, amount := range balances {
			balance += amount
		}
		return err
	})
	return balance, err
}

// CalculateAccountBalance returns the total of the unspent outputs of the given account with at least confirms
// confirmations. A confirms of 0 or less also counts unmined outputs.
func (w *Wallet) CalculateAccountBalance(account uint32, confirms int32) (btcutil.Amount, error) {
	var balance btcutil.Amount
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		balances, err := w.balancesByAccount(tx, confirms)
		balance = balances[account]
		return err
	})
	return balance, err
}

// AccountBalanceResult is a single result for the Wallet.AccountBalances method.
type AccountBalanceResult struct {
	AccountNumber  uint32
	AccountName    string
	AccountBalance btcutil.Amount
}

// AccountBalances returns all accounts in the wallet and their balances, which count the unspent outputs with at
// least requiredConfs confirmations.
func (w *Wallet) AccountBalances(requiredConfs int32) ([]AccountBalanceResult, error) {
	manager := w.Manager.ScopedKeyManager()

	var results []AccountBalanceResult
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)

		lastAcct, err := manager.LastAccount(addrmgrNs)
		if err != nil {
			return err
		}
		balances, err := w.balancesByAccount(tx, requiredConfs)
		if err != nil {
			return err
		}
		for account := range balances {
			if account > lastAcct {
				return fmt.Errorf("an output pays account %d, beyond the last account %d", account, lastAcct)
			}
		}

		results = make([]AccountBalanceResult, lastAcct+1)
		for i := range results {
			accountName, err := manager.AccountName(addrmgrNs, uint32(i))
			if err != nil {
				return err
			}
			results[i] = AccountBalanceResult{
				AccountNumber:  uint32(i),
				AccountName:    accountName,
				AccountBalance: balances[uint32(i)],
			}
		}
		return nil
	})
	return results, err
}

// creditOlder reports whether credit a is older than credit b. Credits from the same transaction are ordered by output
// index, unmined credits by the time they were received and after every mined credit, and mined credits by block
// height. Credits mined in the same block are not ordered by the order they appear in the block.
func creditOlder(a, b *wtxmgr.Credit) bool {
	switch {
	case a.OutPoint.Hash == b.OutPoint.Hash:
		return a.OutPoint.Index < b.OutPoint.Index
	case a.Height == -1 && b.Height == -1 && !a.Received.Equal(b.Received):
		return a.Received.Before(b.Received)
	case a.Height == b.Height:
		return bytes.Compare(a.OutPoint.Hash[:], b.OutPoint.Hash[:]) > 0
	case a.Height == -1:
		return false
	case b.Height == -1:
		return true
	default:
		return a.Height < b.Height
	}
}

// ListUnspent returns the wallet's unlocked unspent outputs with at least minconf and at most maxconf confirmations,
// newest first: unmined outputs, then by block height.
func (w *Wallet) ListUnspent(minconf, maxconf int32) ([]*btcjson.ListUnspentResult, error) {
	locks := w.spendingLocks()
	var results []*btcjson.ListUnspentResult
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)
		manager := w.Manager.ScopedKeyManager()

		view, err := w.spendView(tx, locks)
		if err != nil {
			return err
		}
		owned := make([]ownedOutput, 0, len(view.outputs))
		for op, out := range view.outputs {
			if _, locked := view.locked[op]; !locked && len(view.reserved[op]) == 0 && w.mature(out) {
				owned = append(owned, *out)
			}
		}
		sort.Slice(owned, func(i, j int) bool { return creditOlder(&owned[j].Credit, &owned[i].Credit) })

		results = make([]*btcjson.ListUnspentResult, 0, len(owned))
		for _, output := range owned {
			if output.Confs < minconf || output.Confs > maxconf {
				continue
			}
			accountName, err := manager.AccountName(addrmgrNs, output.Account)
			if err != nil {
				return err
			}

			results = append(results, &btcjson.ListUnspentResult{
				TxID:          output.OutPoint.Hash.String(),
				Vout:          output.OutPoint.Index,
				Address:       output.Address.EncodeAddress(),
				Account:       accountName,
				ScriptPubKey:  hex.EncodeToString(output.PkScript),
				Amount:        output.Amount.ToPRL(),
				Confirmations: int64(output.Confs),
				Spendable:     w.eligible(view, &output, minconf),
			})
		}
		return nil
	})
	return results, err
}

// LockedOutpoint returns whether an outpoint has been marked as locked and
// should not be used as an input for created transactions.
func (w *Wallet) LockedOutpoint(op wire.OutPoint) bool {
	w.pendingMu.Lock()
	defer w.pendingMu.Unlock()

	_, locked := w.lockedOutpoints[op]
	return locked
}

// LockOutpoint marks an outpoint as locked, that is, it should not be used as
// an input for newly created transactions.
func (w *Wallet) LockOutpoint(op wire.OutPoint) {
	w.pendingMu.Lock()
	defer w.pendingMu.Unlock()

	w.lockedOutpoints[op] = struct{}{}
}

// UnlockOutpoint marks an outpoint as unlocked, that is, it may be used as an
// input for newly created transactions.
func (w *Wallet) UnlockOutpoint(op wire.OutPoint) {
	w.pendingMu.Lock()
	defer w.pendingMu.Unlock()

	delete(w.lockedOutpoints, op)
}

// ResetLockedOutpoints resets the set of locked outpoints so all may be used
// as inputs for new transactions.
func (w *Wallet) ResetLockedOutpoints() {
	w.pendingMu.Lock()
	defer w.pendingMu.Unlock()

	w.lockedOutpoints = map[wire.OutPoint]struct{}{}
}

// LockedOutpoints returns a slice of currently locked outpoints.  This is
// intended to be used by marshaling the result as a JSON array for
// listlockunspent RPC results.
func (w *Wallet) LockedOutpoints() []btcjson.TransactionInput {
	w.pendingMu.Lock()
	defer w.pendingMu.Unlock()

	locked := make([]btcjson.TransactionInput, len(w.lockedOutpoints))
	i := 0
	for op := range w.lockedOutpoints {
		locked[i] = btcjson.TransactionInput{
			Txid: op.Hash.String(),
			Vout: op.Index,
		}
		i++
	}
	return locked
}

// hasMinConfs returns whether a transaction has met at least minConf
// confirmations at the current block height.
func hasMinConfs(minConf, txHeight, curHeight int32) bool {
	return calcConf(txHeight, curHeight) >= minConf
}

// calcConf returns the number of confirmations for a transaction given its
// containing block height and the current best block height. Unconfirmed
// transactions have a height of -1 and are considered to have 0 confirmations.
func calcConf(txHeight, curHeight int32) int32 {
	switch {
	// Unconfirmed transactions have 0 confirmations.
	case txHeight == -1:
		return 0

	// A transaction in a block after the current best block is considered
	// unconfirmed. This can happen during a chain reorg.
	case txHeight > curHeight:
		return 0

	// Confirmed transactions have at least one confirmation.
	default:
		return curHeight - txHeight + 1
	}
}

// BalanceSnapshot separates read-only totals from input eligibility.
// Confirmed includes locked coins and excludes reservations. Report only
// confirmed reservations so chained payments never count their inputs twice.
func (w *Wallet) BalanceSnapshot(account *uint32, minconf int32) (*btcjson.GetBalanceSnapshotResult, error) {
	if minconf < 0 {
		return nil, fmt.Errorf("negative spend confirmation depth")
	}
	progress := &chain.SyncProgress{}
	if client, err := w.requireChainClient(); err == nil {
		if current, err := client.SyncProgress(); err == nil {
			progress = current
		}
	}
	locks := w.spendingLocks()
	var v *spendView
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		var err error
		v, err = w.spendView(tx, locks)
		return err
	})
	if err != nil {
		return nil, err
	}
	result := &btcjson.GetBalanceSnapshotResult{BlockHash: v.tip.Hash.String(), Status: *syncStatus(progress, v.tip, w.ChainSynced())}
	for op, out := range v.outputs {
		if account != nil && out.Account != *account {
			continue
		}
		value := int64(out.Amount)
		if len(v.reserved[op]) != 0 {
			if out.Confs > 0 {
				result.Reserved += value
			}
			continue
		}
		if !w.mature(out) {
			result.Immature += value
			continue
		}
		if out.Confs > 0 {
			result.Confirmed += value
			if _, locked := v.locked[op]; locked {
				result.Locked += value
			}
		} else if out.Height == -1 && out.Internal && w.verifyParent(v, op.Hash, 1) != nil {
			result.VerifiedChange += value
		} else {
			result.Pending += value
		}
		if w.eligible(v, out, minconf) {
			result.Available += value
		}
	}
	return result, nil
}
