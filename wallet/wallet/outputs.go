// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"fmt"

	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// ownedOutput is an unspent output that pays an address of the wallet.
type ownedOutput struct {
	wtxmgr.Credit
	waddrmgr.ManagedAddress
	signer txauthor.InputSigner // nil for outputs we can track but cannot spend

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
	ma, err := w.Manager.Address(ns, addr)
	if waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	expected, err := txscript.PayToAddrScript(ma.Address())
	if err != nil {
		return nil, err
	}
	if !bytes.Equal(script, expected) {
		return nil, fmt.Errorf("address index disagrees with wallet output for %v", addr)
	}
	return ma, nil
}

func (w *Wallet) ownedCredit(ns walletdb.ReadBucket, credit wtxmgr.Credit, height int32) (*ownedOutput, error) {
	ma, err := w.scriptOwner(ns, credit.PkScript)
	if err != nil || ma == nil {
		return nil, err
	}
	return &ownedOutput{
		Credit:         credit,
		ManagedAddress: ma,
		Confs:          calcConf(credit.Height, height),
		signer:         signerForAddress(ma),
	}, nil
}

// Bind the stored commitment now and look up the private key only when signing.
func signerForAddress(ma waddrmgr.ManagedAddress) txauthor.InputSigner {
	if tr, ok := ma.(waddrmgr.ManagedTaprootAddress); ok {
		return txauthor.TaprootSigner{Key: tr.PrivKey, Root: tr.TapscriptRoot()}
	}
	return nil
}

func (out *ownedOutput) input() txauthor.Input {
	return txauthor.Input{
		OutPoint: out.OutPoint,
		Previous: wire.TxOut{Value: int64(out.Amount), PkScript: out.PkScript},
		Signer:   out.signer,
	}
}

func (w *Wallet) mature(output *ownedOutput) bool {
	return !output.FromCoinBase || output.Confs >= int32(w.chainParams.CoinbaseMaturity)
}

// ownedUnspent is the mature, unreserved balance at this snapshot.
// It includes locked coins. Read the height and outputs from the same snapshot.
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

// changePolicy pairs the script used to price change with the account that
// will derive it. Building a payment only needs the template.
type changePolicy struct {
	account  uint32
	template []byte
}

func changeForAccount(account uint32) changePolicy {
	template := [34]byte{txscript.OP_1, txscript.OP_DATA_32}
	return changePolicy{account: account, template: template[:]}
}

func (c changePolicy) setChange(w *Wallet, tx walletdb.ReadWriteTx, a *txauthor.AuthoredTx) error {
	addr, err := w.newChangeAddress(tx.ReadWriteBucket(waddrmgrNamespaceKey), c.account)
	if err != nil {
		return err
	}
	script, err := txscript.PayToAddrScript(addr)
	if err != nil {
		return err
	}
	return a.SetChange(script)
}
