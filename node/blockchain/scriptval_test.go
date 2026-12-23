// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package blockchain

import (
	"bytes"
	"fmt"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/stretchr/testify/require"
)

// TestCheckBlockScripts ensures that validating the all of the scripts in a
// known-good block doesn't return an error.
func TestCheckBlockScripts(t *testing.T) {
	t.Skip("Test files rely on Bitcoin block format, which is no longer supported") // TODO Or: re-enable with Pearl-format test fixtures
	testBlockNum := 277647
	blockDataFile := fmt.Sprintf("%d.dat.bz2", testBlockNum)
	blocks, err := loadBlocks(blockDataFile)
	if err != nil {
		t.Errorf("Error loading file: %v\n", err)
		return
	}
	if len(blocks) > 1 {
		t.Errorf("The test block file must only have one block in it")
		return
	}
	if len(blocks) == 0 {
		t.Errorf("The test block file may not be empty")
		return
	}

	storeDataFile := fmt.Sprintf("%d.utxostore.bz2", testBlockNum)
	view, err := loadUtxoView(storeDataFile)
	if err != nil {
		t.Errorf("Error loading txstore: %v\n", err)
		return
	}

	scriptFlags := txscript.StandardVerifyFlags
	hashCache := txscript.NewHashCache(0)
	err = checkBlockScripts(blocks[0], view, scriptFlags, nil, hashCache)
	if err != nil {
		t.Errorf("Transaction script validation failed: %v\n", err)
		return
	}
}

// TestSighashSingleCostIndependentOfOutputSize checks a block whose only spend re-checks one SIGHASH_SINGLE signature
// many times. Consensus accepts OP_RETURN outputs of any size, so if each check re-hashed the paired output, a mined
// block could make every node hash output size * check count bytes.
func TestSighashSingleCostIndependentOfOutputSize(t *testing.T) {
	const (
		numChecks = 10_000
		bigOutput = 500_000
		// The output is hashed once per input, so a larger output should barely change the time; re-hashing it
		// per check made the large-output block about 17x slower.
		maxSlowdown = 3
	)

	priv, internalKey := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{7}, 32))

	// Each check is padded to 50 witness bytes, the BIP 342 budget for one signature check.
	check := append([]byte{txscript.OP_DUP, txscript.OP_DATA_32}, schnorr.SerializePubKey(internalKey)...)
	check = append(check, txscript.OP_CHECKSIGVERIFY)
	check = append(check, bytes.Repeat([]byte{txscript.OP_NOP}, 50-len(check))...)
	leafScript := append(bytes.Repeat(check, numChecks), txscript.OP_DROP, txscript.OP_1)

	tapLeaf := txscript.NewBaseTapLeaf(leafScript)
	tree := txscript.AssembleTaprootScriptTree(tapLeaf)
	root := tree.RootNode.TapHash()
	pkScript, err := txscript.PayToTaprootScript(txscript.ComputeTaprootOutputKey(internalKey, root[:]))
	require.NoError(t, err)
	cb := tree.LeafMerkleProofs[0].ToControlBlock(internalKey)
	ctrlBlock, err := cb.ToBytes()
	require.NoError(t, err)

	// validate times script checks for a block spending one output through the leaf, paired with an OP_RETURN output
	// of outputSize data bytes.
	validate := func(outputSize int) time.Duration {
		const amount = 10_000_000
		fund := wire.NewMsgTx(wire.TxVersion)
		fund.AddTxIn(&wire.TxIn{PreviousOutPoint: wire.OutPoint{Hash: chainhash.Hash{1}}})
		fund.AddTxOut(&wire.TxOut{PkScript: pkScript, Value: amount})
		view := NewUtxoViewpoint()
		view.AddTxOuts(btcutil.NewTx(fund), 1)

		spend := wire.NewMsgTx(wire.TxVersion)
		spend.AddTxIn(&wire.TxIn{PreviousOutPoint: wire.OutPoint{Hash: fund.TxHash()}, Sequence: wire.MaxTxInSequenceNum})
		spend.AddTxOut(&wire.TxOut{PkScript: append([]byte{txscript.OP_RETURN}, make([]byte, outputSize)...)})
		sigHashes := txscript.NewTxSigHashes(spend, txscript.NewCannedPrevOutputFetcher(pkScript, amount))
		sig, err := txscript.RawTxInTapscriptSignature(spend, sigHashes, 0, amount, pkScript, tapLeaf,
			txscript.SigHashSingle, priv)
		require.NoError(t, err)
		spend.TxIn[0].SetWitness(wire.TxWitness{sig, leafScript, ctrlBlock})

		coinbase := wire.NewMsgTx(wire.TxVersion)
		coinbase.AddTxIn(&wire.TxIn{PreviousOutPoint: wire.OutPoint{Index: wire.MaxPrevOutIndex}})
		coinbase.AddTxOut(&wire.TxOut{PkScript: pkScript})
		block := btcutil.NewBlock(&wire.MsgBlock{Transactions: []*wire.MsgTx{coinbase, spend}})

		start := time.Now()
		err = checkBlockScripts(block, view, 0, txscript.NewSigCache(100), txscript.NewHashCache(0))
		elapsed := time.Since(start)
		require.NoError(t, err)
		return elapsed
	}

	small := validate(0)
	big := validate(bigOutput)
	t.Logf("%d SIGHASH_SINGLE checks: %v with an empty output, %v with a %d-byte output", numChecks, small, big,
		bigOutput)
	require.Less(t, big, maxSlowdown*small, "each signature check re-hashes the SIGHASH_SINGLE output")
}
