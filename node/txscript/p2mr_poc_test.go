package txscript

import (
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/stretchr/testify/require"
)

// PoC: the wallet's spendMerkleRoot builds a SINGLE-leaf tree from one leaf
// (wallet/wallet/txauthor/author.go, spendMerkleRoot) even when the P2MR output
// has a multi-leaf tree. This test reproduces that construction and shows the
// resulting control block is rejected for the multi-leaf output, while the
// correct multi-leaf control block is accepted.
func TestP2MRPoCMultiLeafSingleLeafSpend(t *testing.T) {
	leaf1 := []byte{OP_1}
	leaf2 := []byte{OP_2}

	// Multi-leaf output (what a counterparty can create).
	tree2 := AssembleTaprootScriptTree(NewBaseTapLeaf(leaf1), NewBaseTapLeaf(leaf2))
	root2 := tree2.RootNode.TapHash()
	p2mrScript, err := payToMerkleRootScript(root2[:])
	require.NoError(t, err)

	// Witness exactly as spendMerkleRoot builds it for leaf1: a single-leaf
	// tree containing only leaf1, with leaf1's inclusion proof.
	tree1 := AssembleTaprootScriptTree(NewBaseTapLeaf(leaf1))
	cbSingle := &MerkleRootControlBlock{
		LeafVersion:    BaseLeafVersion,
		InclusionProof: tree1.LeafMerkleProofs[0].InclusionProof,
	}
	cbSingleBytes, err := cbSingle.ToBytes()
	require.NoError(t, err)

	spendTx := wire.NewMsgTx(wire.TxVersion)
	spendTx.AddTxIn(&wire.TxIn{
		PreviousOutPoint: wire.OutPoint{Hash: chainhash.Hash{}, Index: 0},
	})
	spendTx.AddTxOut(&wire.TxOut{Value: 1e8})
	spendTx.TxIn[0].SetWitness(wire.TxWitness{leaf1, cbSingleBytes})

	prevOutFetcher := NewCannedPrevOutputFetcher(p2mrScript, 1e8)
	hashCache := NewTxSigHashes(spendTx, prevOutFetcher)
	vm, err := NewEngine(p2mrScript, spendTx, 0, StandardVerifyFlags,
		nil, hashCache, 1e8, prevOutFetcher)
	require.NoError(t, err)
	require.Error(t, vm.Execute(), "single-leaf control block must NOT spend a multi-leaf P2MR output")

	// Control: the correct multi-leaf proof for leaf1 must succeed.
	cbMulti := &MerkleRootControlBlock{
		LeafVersion:    BaseLeafVersion,
		InclusionProof: tree2.LeafMerkleProofs[0].InclusionProof,
	}
	cbMultiBytes, err := cbMulti.ToBytes()
	require.NoError(t, err)

	spendTx2 := wire.NewMsgTx(wire.TxVersion)
	spendTx2.AddTxIn(&wire.TxIn{
		PreviousOutPoint: wire.OutPoint{Hash: chainhash.Hash{}, Index: 0},
	})
	spendTx2.AddTxOut(&wire.TxOut{Value: 1e8})
	spendTx2.TxIn[0].SetWitness(wire.TxWitness{leaf1, cbMultiBytes})

	prevOutFetcher2 := NewCannedPrevOutputFetcher(p2mrScript, 1e8)
	hashCache2 := NewTxSigHashes(spendTx2, prevOutFetcher2)
	vm2, err := NewEngine(p2mrScript, spendTx2, 0, StandardVerifyFlags,
		nil, hashCache2, 1e8, prevOutFetcher2)
	require.NoError(t, err)
	require.NoError(t, vm2.Execute(), "correct multi-leaf control block must spend")
}