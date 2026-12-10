// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// staleTipChainClient serves the canonical branch of the mocked reorg up to tip. Its block at forkHeight pays the
// wallet: FilterBlocks reports that payment when it is asked about that block. The rescan start is recorded.
type staleTipChainClient struct {
	mockChainClient

	tip     int32
	payment *wire.MsgTx

	rescanStart chainhash.Hash
}

func (c *staleTipChainClient) GetBestBlock() (*chainhash.Hash, int32, error) {
	hash := branchHash(canonicalBranch, c.tip)
	return &hash, c.tip, nil
}

func (c *staleTipChainClient) GetBlockHash(height int64) (*chainhash.Hash, error) {
	hash := branchHash(canonicalBranch, int32(height))
	return &hash, nil
}

func (c *staleTipChainClient) GetBlockHeader(hash *chainhash.Hash) (*wire.BlockHeader, error) {
	return (&reorgChainConn{branch: canonicalBranch}).GetBlockHeader(hash)
}

func (c *staleTipChainClient) FilterBlocks(req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
	paid := blockMeta(canonicalBranch, forkHeight)
	for i, block := range req.Blocks {
		if block.Block != paid.Block {
			continue
		}

		return &chain.FilterBlocksResponse{
			BatchIndex:         uint32(i),
			BlockMeta:          block,
			FoundExternalAddrs: map[uint32]struct{}{0: {}},
			RelevantTxns:       []*wire.MsgTx{c.payment},
		}, nil
	}

	return nil, nil
}

func (c *staleTipChainClient) Rescan(start *chainhash.Hash, _ []btcutil.Address,
	_ map[wire.OutPoint]btcutil.Address) error {

	c.rescanStart = *start
	return nil
}

// TestSyncFindsPaymentInReplacedTip starts a wallet whose tip, block forkHeight, was replaced while it was closed:
// the node now has another block at that height, which pays the wallet, and one block above it. The wallet held no
// transaction in its old tip, so only the address manager's hashes record it. The sync at start must either rescan
// from below the replaced block or have its recovery pass, which every opened wallet runs, find the payment.
func TestSyncFindsPaymentInReplacedTip(t *testing.T) {
	for _, window := range []uint32{0, recoveryWindow} {
		w := testWalletWithParams(t, &chaincfg.SimNetParams)
		w.recoveryWindow = window

		addr, err := w.CurrentAddress(0)
		require.NoError(t, err)
		pkScript, err := txscript.PayToAddrScript(addr)
		require.NoError(t, err)
		payment := &wire.MsgTx{
			TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Index: 7}}},
			TxOut: []*wire.TxOut{wire.NewTxOut(100_000, pkScript)},
		}

		// Closed at block forkHeight of the branch the node has since replaced.
		syncManagerTo(t, w, orphanedBranch, forkHeight-2, forkHeight)
		setBirthdayBlock(t, w)

		client := &staleTipChainClient{tip: forkHeight + 1, payment: payment}
		w.chainClient = client
		require.NoError(t, w.syncWithChain(testBirthdayStamp()))

		rescanHeight := int32(-1)
		for h := forkHeight - 2; h <= forkHeight+1; h++ {
			if branchHash(canonicalBranch, h) == client.rescanStart {
				rescanHeight = h
			}
		}
		require.NotEqual(t, int32(-1), rescanHeight, "window %d: the rescan starts at a block the node lacks", window)
		if rescanHeight < forkHeight {
			// The rescan covers the replacement block.
			continue
		}

		assert.True(t, hasStoredCredit(t, w, wire.OutPoint{Hash: payment.TxHash(), Index: 0}),
			"window %d: the rescan starts above the replaced block and the payment in its replacement was not found",
			window)
	}
}
