// Copyright (c) 2025-2026 The Pearl Research Labs
// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"fmt"
	"sort"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txsizes"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// makeInputSource returns an input source that adds credits from eligible, in order, until the requested target is
// reached.
func makeInputSource(eligible []wtxmgr.Credit) txauthor.InputSource {
	// Current inputs and their total value. These are closed over by the
	// returned input source and reused across multiple calls.
	currentTotal := btcutil.Amount(0)
	currentInputs := make([]*wire.TxIn, 0, len(eligible))
	currentScripts := make([][]byte, 0, len(eligible))
	currentInputValues := make([]btcutil.Amount, 0, len(eligible))

	return func(target btcutil.Amount) (btcutil.Amount, []*wire.TxIn,
		[]btcutil.Amount, [][]byte, error) {

		for currentTotal < target && len(eligible) != 0 {
			nextCredit := eligible[0]
			outpoint := nextCredit.OutPoint
			eligible = eligible[1:]

			nextInput := wire.NewTxIn(&outpoint, nil, nil)
			currentTotal += nextCredit.Amount
			currentInputs = append(currentInputs, nextInput)
			currentScripts = append(
				currentScripts, nextCredit.PkScript,
			)
			currentInputValues = append(
				currentInputValues, nextCredit.Amount,
			)
		}

		return currentTotal, currentInputs, currentInputValues,
			currentScripts, nil
	}
}

// secretSource is an implementation of txauthor.SecretsSource for the wallet's
// address manager.
type secretSource struct {
	*waddrmgr.Manager
	addrmgrNs walletdb.ReadBucket
}

func (s secretSource) GetKey(addr btcutil.Address) (*btcec.PrivateKey, bool, error) {
	ma, err := s.Address(s.addrmgrNs, addr)
	if err != nil {
		return nil, false, err
	}

	mpka, ok := ma.(waddrmgr.ManagedPubKeyAddress)
	if !ok {
		e := fmt.Errorf("managed address type for %v is `%T` but "+
			"want waddrmgr.ManagedPubKeyAddress", addr, ma)
		return nil, false, e
	}
	privKey, err := mpka.PrivKey()
	if err != nil {
		return nil, false, err
	}
	return privKey, ma.Compressed(), nil
}

// txToOutputs creates a signed transaction which includes each output from outputs. Previous outputs to redeem are
// chosen largest first from the BIP0086 UTXOs of the passed account that meet the minconf policy. An additional output
// may be added to return change to a new BIP0086 internal address of the same account. A fee is included at
// feeSatPerKb. The change address is committed to the database before returning, and the caller registers it with the
// chain backend when it records the transaction. The wallet must be unlocked to create the transaction.
func (w *Wallet) txToOutputs(outputs []*wire.TxOut, account uint32, minconf int32,
	feeSatPerKb btcutil.Amount) (*txauthor.AuthoredTx, error) {

	// A wallet without a chain client cannot send the transaction, so refuse before a change address is committed.
	if _, err := w.requireChainClient(); err != nil {
		return nil, err
	}

	// The addrMgrWithChangeSource function of the wallet creates a
	// new change address. The address manager uses OnCommit on the
	// walletdb tx to update the in-memory state of the account
	// state. But because the commit happens _after_ the account
	// manager internal lock has been released, there is a chance
	// for the address index to be accessed concurrently, even
	// though the closure in OnCommit re-acquires the lock. To avoid
	// this issue, we surround the whole address creation process
	// with a lock.
	w.newAddrMtx.Lock()
	defer w.newAddrMtx.Unlock()

	var tx *txauthor.AuthoredTx
	err := walletdb.Update(w.db, func(dbtx walletdb.ReadWriteTx) error {
		addrmgrNs, changeSource, err := w.addrMgrWithChangeSource(dbtx, account)
		if err != nil {
			return err
		}

		eligible, err := w.findEligibleOutputs(dbtx, account, minconf)
		if err != nil {
			return err
		}

		// Spend the largest outputs first.
		sort.Sort(sort.Reverse(creditsByAmount(eligible)))
		inputSource := makeInputSource(eligible)

		tx, err = txauthor.NewUnsignedTransaction(
			outputs, feeSatPerKb, inputSource, changeSource,
		)
		if err != nil {
			return err
		}

		// Randomize change position, if change exists, before signing.
		// This doesn't affect the serialize size, so the change amount
		// will still be valid.
		if tx.ChangeIndex >= 0 {
			tx.RandomizeChangePosition()
		}

		// Before committing the transaction, we'll sign our inputs.
		err = tx.AddAllInputScripts(secretSource{w.Manager, addrmgrNs})
		if err != nil {
			return err
		}

		return validateMsgTx(tx.Tx, tx.PrevScripts, tx.PrevInputValues)
	})
	if err != nil {
		return nil, err
	}

	return tx, nil
}

// findEligibleOutputs returns the unspent, unlocked outputs of the BIP0086 scope of the given account that meet the
// minconf policy and, for coinbase outputs, coinbase maturity. Confirmations are counted from the block the wallet is
// synced to, as the balance and listunspent count them, and not from the chain backend's tip, which is ahead of the
// wallet while it catches up.
func (w *Wallet) findEligibleOutputs(dbtx walletdb.ReadTx, account uint32, minconf int32) ([]wtxmgr.Credit, error) {
	addrmgrNs := dbtx.ReadBucket(waddrmgrNamespaceKey)
	txmgrNs := dbtx.ReadBucket(wtxmgrNamespaceKey)

	// Take the sync height from this database transaction, so that it is the height the unspent outputs read below
	// were recorded at. The manager's in-memory height can be ahead of the database: a write transaction that
	// advances it updates memory before it commits, and does not undo that if it fails.
	bs, err := waddrmgr.FetchSyncedTo(addrmgrNs)
	if err != nil {
		return nil, err
	}

	unspent, err := w.TxStore.UnspentOutputs(txmgrNs)
	if err != nil {
		return nil, err
	}

	// TODO: Eventually all of these filters (except perhaps output locking)
	// should be handled by the call to UnspentOutputs (or similar).
	// Because one of these filters requires matching the output script to
	// the desired account, this change depends on making wtxmgr a waddrmgr
	// dependency and requesting unspent outputs for a single account.
	eligible := make([]wtxmgr.Credit, 0, len(unspent))
	for i := range unspent {
		output := &unspent[i]

		// Only include this output if it meets the required number of
		// confirmations. Coinbase transactions must have reached
		// maturity before their outputs may be spent.
		if !hasMinConfs(minconf, output.Height, bs.Height) {
			continue
		}
		if output.FromCoinBase {
			target := int32(w.chainParams.CoinbaseMaturity)
			if !hasMinConfs(target, output.Height, bs.Height) {
				continue
			}
		}

		// Locked unspent outputs are skipped.
		if w.LockedOutpoint(output.OutPoint) {
			continue
		}

		// Only include the output if it is associated with the passed
		// account.
		//
		// TODO: Handle multisig outputs by determining if enough of the
		// addresses are controlled.
		_, addrs, _, err := txscript.ExtractPkScriptAddrs(
			output.PkScript, w.chainParams)
		if err != nil || len(addrs) != 1 {
			continue
		}
		_, addrAcct, err := w.Manager.AddrAccount(addrmgrNs, addrs[0])
		if err != nil {
			continue
		}
		if addrAcct != account {
			continue
		}
		eligible = append(eligible, *output)
	}
	return eligible, nil
}

// addrMgrWithChangeSource returns the address manager bucket and a change source that returns new BIP0086 internal
// addresses of the given account.
func (w *Wallet) addrMgrWithChangeSource(dbtx walletdb.ReadWriteTx, account uint32) (
	walletdb.ReadWriteBucket, *txauthor.ChangeSource, error) {

	// Determine the address type for change addresses of the given
	// account.
	addrType := waddrmgr.ScopeAddrMap[waddrmgr.KeyScopeBIP0086].InternalAddrType
	if addrType != waddrmgr.TaprootPubKey {
		return nil, nil, fmt.Errorf("unsupported address type: %v", addrType)
	}

	addrmgrNs := dbtx.ReadWriteBucket(waddrmgrNamespaceKey)

	newChangeScript := func() ([]byte, error) {
		// Derive the change output script.
		changeAddr, err := w.newChangeAddress(addrmgrNs, account)
		if err != nil {
			return nil, err
		}
		return txscript.PayToAddrScript(changeAddr)
	}

	return addrmgrNs, &txauthor.ChangeSource{
		ScriptSize: txsizes.P2TRPkScriptSize,
		NewScript:  newChangeScript,
	}, nil
}

// validateMsgTx verifies transaction input scripts for tx.  All previous output
// scripts from outputs redeemed by the transaction, in the same order they are
// spent, must be passed in the prevScripts slice.
func validateMsgTx(tx *wire.MsgTx, prevScripts [][]byte,
	inputValues []btcutil.Amount) error {

	inputFetcher, err := txauthor.TXPrevOutFetcher(
		tx, prevScripts, inputValues,
	)
	if err != nil {
		return err
	}

	hashCache := txscript.NewTxSigHashes(tx, inputFetcher)
	for i, prevScript := range prevScripts {
		vm, err := txscript.NewEngine(
			prevScript, tx, i, txscript.StandardVerifyFlags, nil,
			hashCache, int64(inputValues[i]), inputFetcher,
		)
		if err != nil {
			return fmt.Errorf("cannot create script engine: %w", err)
		}
		err = vm.Execute()
		if err != nil {
			return fmt.Errorf("cannot validate transaction: %w", err)
		}
	}
	return nil
}

// creditsByAmount sorts credits by ascending amount.
type creditsByAmount []wtxmgr.Credit

func (s creditsByAmount) Len() int           { return len(s) }
func (s creditsByAmount) Less(i, j int) bool { return s[i].Amount < s[j].Amount }
func (s creditsByAmount) Swap(i, j int)      { s[i], s[j] = s[j], s[i] }
