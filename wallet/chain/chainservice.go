package chain

import (
	"context"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	neutrino "github.com/pearl-research-labs/pearl/spv"
	"github.com/pearl-research-labs/pearl/spv/headerfs"
)

// NeutrinoChainService is the part of a *neutrino.ChainService that NeutrinoClient uses.
type NeutrinoChainService interface {
	Start(ctx context.Context) error
	Stop() error
	GetBlock(chainhash.Hash, ...neutrino.QueryOption) (*btcutil.Block, error)
	GetBlockHeight(*chainhash.Hash) (int32, error)
	BestBlock() (*headerfs.BlockStamp, error)
	BlockHeaderTip() (headerfs.BlockStamp, error)
	FilterHeaderTipHeight() (int32, error)
	PeerStatus(headerfs.BlockStamp) neutrino.PeerStatus
	GetBlockHash(int64) (*chainhash.Hash, error)
	GetBlockHeader(*chainhash.Hash) (*wire.BlockHeader, error)
	IsCurrent() bool
	SendTransaction(*wire.MsgTx) error
	GetCFilter(chainhash.Hash, wire.FilterType,
		...neutrino.QueryOption) (*gcs.Filter, error)
}

var _ NeutrinoChainService = (*neutrino.ChainService)(nil)
