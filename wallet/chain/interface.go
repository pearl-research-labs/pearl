package chain

import (
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// SyncProgress contains SPV chain backend sync state.
type SyncProgress struct {
	Exclusive          bool
	HeaderHeight       int32
	FilterHeaderHeight int32
	BestPeerHeight     int32
	Connections        int32
	RelayPeers         int32
	Incompatible       bool
	Current            bool
	TipHash            chainhash.Hash
}

// Interface is the chain access required by a wallet.
type Interface interface {
	Stop()
	WaitForShutdown()
	GetBestBlock() (*chainhash.Hash, int32, error)
	GetBlockHash(int64) (*chainhash.Hash, error)
	GetBlockHeader(*chainhash.Hash) (*wire.BlockHeader, error)
	GetBlockHeight(*chainhash.Hash) (int32, error)
	IsCurrent() bool
	FilterBlocks(*FilterBlocksRequest) (*FilterBlocksResponse, error)
	SendRawTransaction(*wire.MsgTx) (*chainhash.Hash, error)
	Rescan(*chainhash.Hash, []btcutil.Address, map[wire.OutPoint]btcutil.Address) error
	NotifyReceived([]btcutil.Address) error
	Notifications() <-chan interface{}
	SyncProgress() (*SyncProgress, error)
}

// Notification types.  These are defined here and processed from from reading
// a notificationChan to avoid handling these notifications directly in
// rpcclient callbacks, which isn't very Go-like and doesn't allow
// blocking client calls.
type (
	// ClientConnected is a notification for when a client connection is
	// opened or reestablished to the chain server.
	ClientConnected struct{}

	// FilteredBlockConnected carries every block, including empty matches.
	FilteredBlockConnected struct {
		PrevHash    chainhash.Hash
		Block       *wtxmgr.BlockMeta
		RelevantTxs []*wtxmgr.TxRecord
	}

	// Scripts contains complete output scripts, including the witness
	// version. Derivation paths and account ownership stay in the wallet.
	FilterBlocksRequest struct {
		Blocks           []wtxmgr.BlockMeta
		Scripts          map[string]struct{}
		WatchedOutPoints map[wire.OutPoint][]byte
	}

	// Return the first relevant block in full. Discovery of an address can
	// expand the watch list within this block without another network fetch.
	FilterBlocksResponse struct {
		BatchIndex uint32
		Block      *wire.MsgBlock
	}

	// BlockDisconnected is a notifcation that the block described by the
	// BlockStamp was reorganized out of the best chain.
	BlockDisconnected wtxmgr.BlockMeta

	// RescanFinished is a notification that a previous rescan request
	// has finished.
	RescanFinished struct {
		Hash   *chainhash.Hash
		Height int32
		Time   time.Time
	}
)
