package wallet

import (
	"context"
	"errors"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
)

type mockChainClient struct {
	progress           *chain.SyncProgress
	getBestBlockHeight int32
	getBlockHashFunc   func() (*chainhash.Hash, error)
	getBlockHeader     *wire.BlockHeader
}

var _ chain.Interface = (*mockChainClient)(nil)

func (m *mockChainClient) Start(_ context.Context) error {
	return nil
}

func (m *mockChainClient) Stop() {
}

func (m *mockChainClient) WaitForShutdown() {}

func (m *mockChainClient) GetBestBlock() (*chainhash.Hash, int32, error) {
	return nil, m.getBestBlockHeight, nil
}

func (m *mockChainClient) GetBlock(*chainhash.Hash) (*wire.MsgBlock, error) {
	return nil, nil
}

func (m *mockChainClient) GetBlockHash(int64) (*chainhash.Hash, error) {
	if m.getBlockHashFunc != nil {
		return m.getBlockHashFunc()
	}
	return nil, nil
}

func (m *mockChainClient) GetBlockHeader(*chainhash.Hash) (*wire.BlockHeader,
	error) {
	return m.getBlockHeader, nil
}

func (m *mockChainClient) GetBlockHeight(*chainhash.Hash) (int32, error) {
	return 0, errors.New("not implemented")
}

func (m *mockChainClient) IsCurrent() bool {
	return true
}

func (m *mockChainClient) FilterBlocks(*chain.FilterBlocksRequest) (
	*chain.FilterBlocksResponse, error) {
	return nil, nil
}

func (m *mockChainClient) SendRawTransaction(*wire.MsgTx) (
	*chainhash.Hash, error) {
	return nil, nil
}

func (m *mockChainClient) Rescan(*chainhash.Hash, []btcutil.Address,
	map[wire.OutPoint]btcutil.Address) error {
	return nil
}

func (m *mockChainClient) NotifyReceived([]btcutil.Address) error {
	return nil
}

func (m *mockChainClient) NotifyBlocks() error {
	return nil
}

func (m *mockChainClient) Notifications() <-chan interface{} {
	return nil
}

func (m *mockChainClient) SyncProgress() (*chain.SyncProgress, error) {
	if m.progress != nil {
		return m.progress, nil
	}
	return readyAt(testBlockHeight, *testBlockHash), nil
}

func readyAt(height int32, hash chainhash.Hash) *chain.SyncProgress {
	return &chain.SyncProgress{HeaderHeight: height, FilterHeaderHeight: height, BestPeerHeight: height, TipHash: hash, Connections: 1, RelayPeers: 1, Current: true}
}
