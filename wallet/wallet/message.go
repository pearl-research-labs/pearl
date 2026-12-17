// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"encoding/base64"
	"fmt"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
)

// SignMessage signs an Oyster message for a Taproot address owned by the wallet.
func (w *Wallet) SignMessage(addr *btcutil.AddressTaproot, message string) (string, error) {
	if addr == nil || !addr.IsForNet(w.chainParams) {
		return "", waddrmgr.ManagerError{ErrorCode: waddrmgr.ErrAddressNotFound, Description: "invalid address for this network"}
	}
	a, err := w.taprootAddress(addr)
	if err != nil {
		return "", err
	}
	key, err := a.PrivKey()
	if err != nil {
		return "", err
	}
	defer key.Zero()
	return signOysterMessage(key, a.TapscriptRoot(), addr, message)
}

// Oyster signatures use a legacy pair of version-2 virtual transactions.
// The message is in the spending transaction's OP_RETURN. Changing this
// layout to BIP-322 would invalidate signatures kept by existing clients.
func messageTransaction(addr *btcutil.AddressTaproot, message string) (*wire.MsgTx, *wire.TxOut, error) {
	script, err := txscript.PayToAddrScript(addr)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to create script: %w", err)
	}
	data, err := messageNullData(message)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to create message script: %w", err)
	}
	prev := wire.NewTxOut(0, script)
	funding := wire.NewMsgTx(2)
	funding.AddTxIn(wire.NewTxIn(&wire.OutPoint{Index: wire.MaxPrevOutIndex}, nil, nil))
	funding.AddTxOut(prev)
	tx := wire.NewMsgTx(2)
	tx.AddTxIn(wire.NewTxIn(&wire.OutPoint{Hash: funding.TxHash()}, nil, nil))
	tx.AddTxOut(wire.NewTxOut(0, data))
	return tx, prev, nil
}

func signOysterMessage(key *btcec.PrivateKey, root []byte, addr *btcutil.AddressTaproot,
	message string) (string, error) {

	tx, prev, err := messageTransaction(addr, message)
	if err != nil {
		return "", err
	}
	fetcher := txscript.NewCannedPrevOutputFetcher(prev.PkScript, prev.Value)
	hashes := txscript.NewTxSigHashes(tx, fetcher)
	sig, err := txscript.RawTxInTaprootSignature(
		tx, hashes, 0, prev.Value, prev.PkScript, root,
		txscript.SigHashDefault, key,
	)
	if err != nil {
		return "", err
	}
	witness, err := serializeWitnessStack(wire.TxWitness{sig})
	if err != nil {
		return "", err
	}
	return base64.StdEncoding.EncodeToString(witness), nil
}

// VerifyMessage checks an Oyster signature without access to a wallet or private key.
func VerifyMessage(addr *btcutil.AddressTaproot, signature, message string) (bool, error) {
	raw, err := base64.StdEncoding.DecodeString(signature)
	if err != nil {
		return false, fmt.Errorf("invalid base64 signature: %w", err)
	}
	witness, err := parseWitnessStack(raw)
	if err != nil {
		return false, fmt.Errorf("invalid signature format: %w", err)
	}
	tx, prev, err := messageTransaction(addr, message)
	if err != nil {
		return false, err
	}
	tx.TxIn[0].SetWitness(witness)
	fetcher := txscript.NewCannedPrevOutputFetcher(prev.PkScript, prev.Value)
	hashes := txscript.NewTxSigHashes(tx, fetcher)
	vm, err := txscript.NewEngine(prev.PkScript, tx, 0, txscript.StandardVerifyFlags, nil, hashes, prev.Value, fetcher)
	if err != nil {
		return false, nil
	}
	return vm.Execute() == nil, nil
}

// messageNullData returns the OP_RETURN script of to_sign that carries message. A message of at most 80 bytes gets
// the standard null-data script, as in every release, so its signatures stay the same. A longer one is pushed whole;
// the script is never executed or relayed, so only the script size limit applies.
func messageNullData(message string) ([]byte, error) {
	if len(message) <= txscript.MaxDataCarrierSize {
		return txscript.NullDataScript([]byte(message))
	}
	return txscript.NewScriptBuilder().AddOp(txscript.OP_RETURN).AddFullData([]byte(message)).Script()
}

// serializeWitnessStack serializes a witness stack into the Oyster message signature format.
func serializeWitnessStack(witness wire.TxWitness) ([]byte, error) {
	var buf bytes.Buffer

	// Write the number of witness items
	if err := wire.WriteVarInt(&buf, 0, uint64(len(witness))); err != nil {
		return nil, fmt.Errorf("failed to write witness count: %w", err)
	}

	// Write each witness item
	for _, witnessItem := range witness {
		if err := wire.WriteVarBytes(&buf, 0, witnessItem); err != nil {
			return nil, fmt.Errorf("failed to write witness item: %w", err)
		}
	}

	return buf.Bytes(), nil
}

// parseWitnessStack parses exactly one witness stack.
func parseWitnessStack(data []byte) (wire.TxWitness, error) {
	reader := bytes.NewReader(data)

	// Read the number of witness items
	witnessCount, err := wire.ReadVarInt(reader, 0)
	if err != nil {
		return nil, fmt.Errorf("failed to read witness count: %w", err)
	}
	if witnessCount > wire.MaxWitnessItemsPerInput {
		return nil, fmt.Errorf("too many witness items: %d, max %d", witnessCount, wire.MaxWitnessItemsPerInput)
	}

	witness := make(wire.TxWitness, witnessCount)

	// Read each witness item
	for i := range witnessCount {
		witnessItem, err := wire.ReadVarBytes(reader, 0, txscript.MaxScriptSize, "witness item")
		if err != nil {
			return nil, fmt.Errorf("failed to read witness item %d: %w", i, err)
		}
		witness[i] = witnessItem
	}

	if reader.Len() != 0 {
		return nil, fmt.Errorf("trailing data after message witness")
	}
	return witness, nil
}
