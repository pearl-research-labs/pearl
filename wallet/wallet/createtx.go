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

// findEligibleOutputs returns the unspent, unlocked outputs of the given account with at least minconf
// confirmations, which are the outputs listunspent lists for that account.
func (w *Wallet) findEligibleOutputs(dbtx walletdb.ReadTx, account uint32, minconf int32) ([]wtxmgr.Credit, error) {
	owned, err := w.ownedUnspent(dbtx)
	if err != nil {
		return nil, err
	}
	eligible := make([]wtxmgr.Credit, 0, len(owned))
	for _, output := range owned {
		if output.Account == account && output.Confs >= minconf && !w.LockedOutpoint(output.OutPoint) {
			eligible = append(eligible, output.Credit)
		}
	}
	return eligible, nil
}

// addrMgrWithChangeSource returns the address manager bucket and a change source that returns new BIP0086 internal
// addresses of the given account.
func (w *Wallet) addrMgrWithChangeSource(dbtx walletdb.ReadWriteTx, account uint32) (
	walletdb.ReadWriteBucket, *txauthor.ChangeSource, error) {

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
