package txauthor

import (
	"errors"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/stretchr/testify/require"
)

var errNoTree = errors.New("no script tree available")

// p2mrTestSecrets implements SecretsSource and can optionally provide the full
// script tree for an address.
type p2mrTestSecrets struct {
	key     *btcec.PrivateKey
	leaf    []byte
	tree    []txscript.TapLeaf
	hasTree bool
}

func (s *p2mrTestSecrets) GetKey(addr btcutil.Address) (*btcec.PrivateKey, bool, error) {
	return s.key, true, nil
}

func (s *p2mrTestSecrets) GetScript(addr btcutil.Address) ([]byte, error) {
	return s.leaf, nil
}

func (s *p2mrTestSecrets) ChainParams() *chaincfg.Params {
	return &chaincfg.RegressionNetParams
}

func (s *p2mrTestSecrets) GetScriptTree(addr btcutil.Address) ([]txscript.TapLeaf, error) {
	if !s.hasTree {
		return nil, errNoTree
	}
	return s.tree, nil
}

// p2mrSingleSecrets implements SecretsSource without the full tree provider,
// simulating a wallet that only knows the spent leaf.
type p2mrSingleSecrets struct {
	key  *btcec.PrivateKey
	leaf []byte
}

func (s *p2mrSingleSecrets) GetKey(addr btcutil.Address) (*btcec.PrivateKey, bool, error) {
	return s.key, true, nil
}

func (s *p2mrSingleSecrets) GetScript(addr btcutil.Address) ([]byte, error) {
	return s.leaf, nil
}

func (s *p2mrSingleSecrets) ChainParams() *chaincfg.Params {
	return &chaincfg.RegressionNetParams
}

// consumingLeaf builds a script-path leaf that consumes exactly one stack
// item (the signature), so the witness stack [sig, leaf, controlBlock] is
// valid without requiring a cryptographically checked script.
func consumingLeaf(_ *btcec.PrivateKey) []byte {
	return []byte{txscript.OP_DROP, txscript.OP_1}
}

func p2mrScriptForRoot(root []byte) []byte {
	return append([]byte{txscript.OP_2, txscript.OP_DATA_32}, root...)
}

func runP2MRSpend(t *testing.T, pkScript []byte, secrets SecretsSource) error {
	spendTx := wire.NewMsgTx(wire.TxVersion)
	spendTx.AddTxIn(&wire.TxIn{
		PreviousOutPoint: wire.OutPoint{Hash: chainhash.Hash{}, Index: 0},
	})
	spendTx.AddTxOut(&wire.TxOut{Value: 1e8})

	prevFetcher := txscript.NewCannedPrevOutputFetcher(pkScript, 1e8)
	hashCache := txscript.NewTxSigHashes(spendTx, prevFetcher)

	if err := spendMerkleRoot(
		spendTx.TxIn[0], pkScript, 1e8, &chaincfg.RegressionNetParams,
		secrets, spendTx, hashCache, 0,
	); err != nil {
		return err
	}

	vm, err := txscript.NewEngine(
		pkScript, spendTx, 0, txscript.StandardVerifyFlags,
		nil, hashCache, 1e8, prevFetcher,
	)
	if err != nil {
		return err
	}
	return vm.Execute()
}

func newTestKey(t *testing.T) *btcec.PrivateKey {
	key, err := btcec.NewPrivateKey()
	require.NoError(t, err)
	return key
}

// Regression: the wallet used to build a single-leaf tree for every P2MR spend,
// which produced an invalid (rejectable) witness for multi-leaf outputs.
func TestP2MRMultiLeafSpendUsesFullTree(t *testing.T) {
	key := newTestKey(t)
	leaf1 := consumingLeaf(key)
	leaf2 := []byte{txscript.OP_2}
	leaves := []txscript.TapLeaf{
		txscript.NewBaseTapLeaf(leaf1),
		txscript.NewBaseTapLeaf(leaf2),
	}
	tree := txscript.AssembleTaprootScriptTree(leaves...)
	root := tree.RootNode.TapHash()
	pkScript := p2mrScriptForRoot(root[:])

	secrets := &p2mrTestSecrets{
		key:     key,
		leaf:    leaf1,
		tree:    leaves,
		hasTree: true,
	}
	require.NoError(t, runP2MRSpend(t, pkScript, secrets))
}

func TestP2MRSingleLeafSpendStillWorks(t *testing.T) {
	key := newTestKey(t)
	leaf1 := consumingLeaf(key)
	tree := txscript.AssembleTaprootScriptTree(txscript.NewBaseTapLeaf(leaf1))
	root := tree.RootNode.TapHash()
	pkScript := p2mrScriptForRoot(root[:])

	secrets := &p2mrSingleSecrets{key: key, leaf: leaf1}
	require.NoError(t, runP2MRSpend(t, pkScript, secrets))
}

// Without the full tree, a multi-leaf output must fail with a clear error
// rather than emit an invalid witness that nodes reject.
func TestP2MRMultiLeafWithoutFullTreeFailsClosed(t *testing.T) {
	key := newTestKey(t)
	leaf1 := consumingLeaf(key)
	leaf2 := []byte{txscript.OP_2}
	tree := txscript.AssembleTaprootScriptTree(
		txscript.NewBaseTapLeaf(leaf1),
		txscript.NewBaseTapLeaf(leaf2),
	)
	root := tree.RootNode.TapHash()
	pkScript := p2mrScriptForRoot(root[:])

	secrets := &p2mrSingleSecrets{key: key, leaf: leaf1}
	err := runP2MRSpend(t, pkScript, secrets)
	require.Error(t, err)
	require.ErrorContains(t, err, "multi-leaf")
}

// A full tree that contains the spent leaf but whose root does not match the
// output must fail closed; otherwise the proof could be accepted locally and
// produce a control block nodes reject.
func TestP2MRMultiLeafFullTreeRootMismatchFailsClosed(t *testing.T) {
	key := newTestKey(t)
	leaf1 := consumingLeaf(key)
	leaf2 := []byte{txscript.OP_2}
	leaf3 := []byte{txscript.OP_3}

	outputTree := txscript.AssembleTaprootScriptTree(
		txscript.NewBaseTapLeaf(leaf1),
		txscript.NewBaseTapLeaf(leaf2),
	)
	outputRoot := outputTree.RootNode.TapHash()
	pkScript := p2mrScriptForRoot(outputRoot[:])

	// Provider returns a different (larger) tree that still contains leaf1.
	secrets := &p2mrTestSecrets{
		key:  key,
		leaf: leaf1,
		tree: []txscript.TapLeaf{
			txscript.NewBaseTapLeaf(leaf1),
			txscript.NewBaseTapLeaf(leaf2),
			txscript.NewBaseTapLeaf(leaf3),
		},
		hasTree: true,
	}
	err := runP2MRSpend(t, pkScript, secrets)
	require.Error(t, err)
	require.ErrorContains(t, err, "does not match the output merkle root")
}
