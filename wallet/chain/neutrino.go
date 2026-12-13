package chain

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/rpcclient"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	neutrino "github.com/pearl-research-labs/pearl/spv"
	"github.com/pearl-research-labs/pearl/spv/headerfs"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// NeutrinoClient is an implementation of the wallet's chain.Interface interface.
type NeutrinoClient struct {
	CS NeutrinoChainService

	chainParams *chaincfg.Params

	// We currently support only one rescan/notification goroutine per client.
	// Therefore there can only be one instance of the rescan object and
	// the rescanMtx synchronizes its access.  Calls to the NotifyReceived
	// and Rescan methods of the client must hold the rescan mutex lock for
	// the length of their execution to ensure that all operations that
	// affect the rescan object are atomic.
	rescan    rescanner
	newRescan newRescanFunc
	rescanMtx sync.Mutex

	enqueueNotification chan interface{}
	dequeueNotification chan interface{}
	startTime           time.Time

	quit       chan struct{}
	rescanQuit chan struct{}

	wg       sync.WaitGroup
	started  bool
	scanning bool
	finished bool

	clientMtx sync.Mutex
}

// A compile-time check to ensure that NeutrinoClient satisfies the chain.Interface
// interface.
var _ Interface = (*NeutrinoClient)(nil)

// NewNeutrinoClient creates a new NeutrinoClient struct with a backing
// ChainService.
func NewNeutrinoClient(chainParams *chaincfg.Params,
	chainService *neutrino.ChainService) *NeutrinoClient {

	chainSource := &neutrino.RescanChainSource{
		ChainService: chainService,
	}

	// Adapt the neutrino.NewRescan constructor to satisfy the
	// newRescanFunc type by closing over the chainSource and
	// passing in the rescan options.
	newRescan := func(ropts ...neutrino.RescanOption) rescanner {
		return neutrino.NewRescan(chainSource, ropts...)
	}

	return &NeutrinoClient{
		CS:          chainService,
		chainParams: chainParams,
		newRescan:   newRescan,
	}
}

// Start replicates the RPC client's Start method.
func (s *NeutrinoClient) Start(ctx context.Context) error {
	err := s.CS.Start(ctx)
	if err != nil {
		return fmt.Errorf("error starting chain service: %w", err)
	}

	s.clientMtx.Lock()
	defer s.clientMtx.Unlock()
	if !s.started {
		// Reset the client state.
		s.enqueueNotification = make(chan interface{})
		s.dequeueNotification = make(chan interface{})
		s.quit = make(chan struct{})
		s.started = true

		// Go place a ClientConnected notification onto the queue.
		s.wg.Add(1)
		go func() {
			defer s.wg.Done()

			select {
			case s.enqueueNotification <- ClientConnected{}:
			case <-s.quit:
			}
		}()

		// Go launch the notification handler.
		s.wg.Add(1)
		go s.notificationHandler()
	}
	return nil
}

// Stop also interrupts any Update blocked on the rescan goroutine. Do
// not take rescanMtx here: the blocked Update holds it.
func (s *NeutrinoClient) Stop() {
	s.clientMtx.Lock()
	defer s.clientMtx.Unlock()
	if !s.started {
		return
	}
	close(s.quit)
	s.started = false
	if s.scanning {
		select {
		case <-s.rescanQuit: // Rescan is already replacing this scan.
		default:
			close(s.rescanQuit)
		}
		s.scanning = false
	}
}

// WaitForShutdown joins the scan before the chain service closes its database.
func (s *NeutrinoClient) WaitForShutdown() {
	s.wg.Wait()
	s.rescanMtx.Lock()
	defer s.rescanMtx.Unlock()
	if s.rescan != nil {
		s.rescan.WaitForShutdown()
	}
}

// GetBlock replicates the RPC client's GetBlock command.
func (s *NeutrinoClient) GetBlock(hash *chainhash.Hash) (*wire.MsgBlock, error) {
	// TODO(roasbeef): add a block cache?
	//  * which evication strategy? depends on use case
	//  Should the block cache be INSIDE neutrino instead of in the wallet?
	block, err := s.CS.GetBlock(*hash)
	if err != nil {
		return nil, err
	}
	return block.MsgBlock(), nil
}

// GetBestBlock replicates the RPC client's GetBestBlock command.
func (s *NeutrinoClient) GetBestBlock() (*chainhash.Hash, int32, error) {
	chainTip, err := s.CS.BestBlock()
	if err != nil {
		return nil, 0, err
	}

	return &chainTip.Hash, chainTip.Height, nil
}

// SyncProgress returns the current SPV sync state.
func (s *NeutrinoClient) SyncProgress() (*SyncProgress, error) {
	headerHeight, err := s.CS.BlockHeaderTipHeight()
	if err != nil {
		return nil, err
	}
	filterHeight, err := s.CS.FilterHeaderTipHeight()
	if err != nil {
		return nil, err
	}
	peers := s.CS.PeerStatus()
	progress := &SyncProgress{
		HeaderHeight: headerHeight, FilterHeaderHeight: filterHeight, BestPeerHeight: peers.BestHeight,
		Connections: peers.Connections, RelayPeers: peers.RelayPeers, Incompatible: peers.Incompatible, Exclusive: peers.Exclusive,
	}
	if peers.Connections > 0 && headerHeight == filterHeight && s.CS.IsCurrent() {
		tip, err := s.CS.BestBlock()
		if err != nil {
			return nil, err
		}
		progress.Current = tip.Height == headerHeight
		progress.TipHash = tip.Hash
	}
	return progress, nil
}

// GetBlockHash returns the block hash for the given height, or an error if the
// client has been shut down or the hash at the block height doesn't exist or
// is unknown.
func (s *NeutrinoClient) GetBlockHash(height int64) (*chainhash.Hash, error) {
	return s.CS.GetBlockHash(height)
}

// GetBlockHeader returns the block header for the given block hash, or an error
// if the client has been shut down or the hash doesn't exist or is unknown.
func (s *NeutrinoClient) GetBlockHeader(
	blockHash *chainhash.Hash) (*wire.BlockHeader, error) {
	return s.CS.GetBlockHeader(blockHash)
}

// GetBlockHeight returns the height of the block with the given hash in the chain service's header chain, or an error
// if the header is unknown.
func (s *NeutrinoClient) GetBlockHeight(blockHash *chainhash.Hash) (int32, error) {
	return s.CS.GetBlockHeight(blockHash)
}

// IsCurrent returns whether the chain backend considers its view of the network
// as "current".
func (s *NeutrinoClient) IsCurrent() bool {
	return s.CS.IsCurrent()
}

// SendRawTransaction replicates the RPC client's SendRawTransaction command. A peer verdict of not relayed, already
// in mempool or already confirmed wraps ErrTxNotRelayed, ErrTxAlreadyInMempool or ErrTxAlreadyConfirmed; any other
// error is the chain service's own.
func (s *NeutrinoClient) SendRawTransaction(tx *wire.MsgTx) (*chainhash.Hash, error) {
	err := s.CS.SendTransaction(tx)
	if err != nil {
		return nil, mapSPVError(err)
	}
	hash := tx.TxHash()
	return &hash, nil
}

// FilterBlocks scans the requested blocks for addresses and outpoints of interest, using the SPV chain service's
// compact filters and blocks. See filterBlocks for the matching rules and the response.
func (s *NeutrinoClient) FilterBlocks(
	req *FilterBlocksRequest) (*FilterBlocksResponse, error) {

	// TODO(wilmer): Investigate why polling it still necessary here. While testing, I ran into a few instances where
	// the filter was not retrieved, leading to a panic. This should not happen in most cases thanks to the query logic
	// revamp within Neutrino, but it seems there's still an uncovered edge case.
	//
	// TODO(conner): can optimize bandwidth by only fetching stripped blocks
	return filterBlocks(req, s.pollCFilter, s.GetBlock)
}

// pollCFilter attempts to fetch a CFilter from the neutrino client. This is
// used to get around the fact that the filter headers may lag behind the
// highest known block header.
func (s *NeutrinoClient) pollCFilter(hash *chainhash.Hash) (*gcs.Filter, error) {
	var (
		filter *gcs.Filter
		err    error
		count  int
	)

	const maxFilterRetries = 50
	for count < maxFilterRetries {
		if count > 0 {
			select {
			case <-time.After(100 * time.Millisecond):
			case <-s.quit:
				return nil, neutrino.ErrRescanExit
			}
		}

		filter, err = s.CS.GetCFilter(
			*hash, wire.GCSFilterRegular, neutrino.OptimisticBatch(),
		)
		if err != nil {
			count++
			continue
		}

		return filter, nil
	}

	return nil, err
}

// Rescan replicates the RPC client's Rescan command.
func (s *NeutrinoClient) Rescan(startHash *chainhash.Hash, addrs []btcutil.Address,
	outPoints map[wire.OutPoint]btcutil.Address) error {

	// Obtain and hold the rescan mutex lock for the duration of the call.
	s.rescanMtx.Lock()
	defer s.rescanMtx.Unlock()

	s.clientMtx.Lock()
	if !s.started {
		s.clientMtx.Unlock()
		return fmt.Errorf("can't do a rescan when the chain client " +
			"is not started")
	}
	if s.scanning {
		// Restart the rescan by killing the existing rescan.
		close(s.rescanQuit)
		rescan := s.rescan
		s.clientMtx.Unlock()
		rescan.WaitForShutdown()
		s.clientMtx.Lock()
		s.rescan = nil

		if !s.started {
			s.clientMtx.Unlock()
			return neutrino.ErrRescanExit
		}
	}
	s.rescanQuit = make(chan struct{})
	s.scanning = true
	s.finished = false

	s.clientMtx.Unlock()

	// A rescan that fails before its goroutine is started must not leave the client marked as scanning. The next
	// Rescan or NotifyReceived call would use the rescan object, and there is none.
	started := false
	defer func() {
		if !started {
			s.clientMtx.Lock()
			s.scanning = false
			s.clientMtx.Unlock()
		}
	}()

	bestBlock, err := s.CS.BestBlock()
	if err != nil {
		return fmt.Errorf("can't get chain service's best block: %w", err)
	}
	header, err := s.CS.GetBlockHeader(&bestBlock.Hash)
	if err != nil {
		return fmt.Errorf("can't get block header for hash %v: %w",
			bestBlock.Hash, err)
	}

	caughtUp := header.BlockHash() == *startHash

	inputsToWatch := make([]neutrino.InputWithScript, 0, len(outPoints))
	for op, addr := range outPoints {
		addrScript, err := txscript.PayToAddrScript(addr)
		if err != nil {
			return err
		}

		inputsToWatch = append(inputsToWatch, neutrino.InputWithScript{
			OutPoint: op,
			PkScript: addrScript,
		})
	}

	s.clientMtx.Lock()
	if !s.started {
		s.clientMtx.Unlock()
		return neutrino.ErrRescanExit
	}
	newRescan := s.newRescan(
		neutrino.NotificationHandlers(rpcclient.NotificationHandlers{

			OnFilteredBlockConnected: s.onFilteredBlockConnected,
			OnBlockDisconnected:      s.onBlockDisconnected,
		}),
		neutrino.StartBlock(&headerfs.BlockStamp{Hash: *startHash}),
		neutrino.StartTime(s.startTime),
		neutrino.QuitChan(s.rescanQuit),
		neutrino.WatchAddrs(addrs...),
		neutrino.WatchInputs(inputsToWatch...),
	)
	s.rescan = newRescan
	s.finished = caughtUp
	cancel := s.rescanQuit
	s.startScan()
	started = true
	s.clientMtx.Unlock()
	if caughtUp {
		select {
		case s.enqueueNotification <- &RescanFinished{Hash: startHash, Height: bestBlock.Height, Time: header.Timestamp}:
		case <-s.quit:
		case <-cancel:
		}
	}

	return nil
}

// NotifyReceived replicates the RPC client's NotifyReceived command.
func (s *NeutrinoClient) NotifyReceived(addrs []btcutil.Address) error {
	// Obtain and hold the rescan mutex lock for the duration of the call.
	s.rescanMtx.Lock()
	defer s.rescanMtx.Unlock()

	s.clientMtx.Lock()
	if !s.started {
		s.clientMtx.Unlock()
		return neutrino.ErrRescanExit
	}

	// If we have a rescan running, we just need to add the appropriate
	// addresses to the watch list.
	if s.scanning {
		s.clientMtx.Unlock()
		return s.rescan.Update(neutrino.AddAddrs(addrs...))
	}

	s.rescanQuit = make(chan struct{})
	s.scanning = true

	// Watch updates do not complete wallet recovery.
	s.finished = true

	// Rescan with just the specified addresses.
	newRescan := s.newRescan(
		neutrino.NotificationHandlers(rpcclient.NotificationHandlers{

			OnFilteredBlockConnected: s.onFilteredBlockConnected,
			OnBlockDisconnected:      s.onBlockDisconnected,
		}),
		neutrino.StartTime(s.startTime),
		neutrino.QuitChan(s.rescanQuit),
		neutrino.WatchAddrs(addrs...),
	)
	s.rescan = newRescan
	s.startScan()
	s.clientMtx.Unlock()
	return nil
}

// Notifications replicates the RPC client's Notifications method.
func (s *NeutrinoClient) Notifications() <-chan interface{} {
	return s.dequeueNotification
}

// SetStartTime is a non-interface method to set the birthday of the wallet
// using this object. Since only a single rescan at a time is currently
// supported, only one birthday needs to be set. This does not fully restart a
// running rescan, so should not be used to update a rescan while it is running.
// TODO: When factoring out to multiple rescans per Neutrino client, add a
// birthday per client.
func (s *NeutrinoClient) SetStartTime(startTime time.Time) {
	s.clientMtx.Lock()
	defer s.clientMtx.Unlock()

	s.startTime = startTime
}

// onFilteredBlockConnected sends appropriate notifications to the notification
// channel.
func (s *NeutrinoClient) onFilteredBlockConnected(height int32,
	header *wire.BlockHeader, relevantTxs []*btcutil.Tx) {
	ntfn := FilteredBlockConnected{
		PrevHash: header.PrevBlock,
		Block: &wtxmgr.BlockMeta{
			Block: wtxmgr.Block{
				Hash:   header.BlockHash(),
				Height: height,
			},
			Time: header.Timestamp,
		},
	}
	for _, tx := range relevantTxs {
		rec, err := wtxmgr.NewTxRecordFromMsgTx(tx.MsgTx(),
			header.Timestamp)
		if err != nil {
			select {
			case s.enqueueNotification <- err:
			case <-s.quit:
			case <-s.rescanQuit:
			}
			return
		}
		ntfn.RelevantTxs = append(ntfn.RelevantTxs, rec)
	}

	select {
	case s.enqueueNotification <- ntfn:
	case <-s.quit:
		return
	case <-s.rescanQuit:
		return
	}

	s.clientMtx.Lock()
	finished := s.finished
	s.clientMtx.Unlock()
	if finished {
		return
	}
	best, err := s.CS.BestBlock()
	if err != nil || best.Hash != ntfn.Block.Hash {
		return
	}
	s.clientMtx.Lock()
	s.finished = true
	s.clientMtx.Unlock()
	select {
	case s.enqueueNotification <- &RescanFinished{Hash: &best.Hash, Height: best.Height, Time: header.Timestamp}:
	case <-s.quit:
	case <-s.rescanQuit:
	}
}

// onBlockDisconnected sends appropriate notifications to the notification
// channel.
func (s *NeutrinoClient) onBlockDisconnected(hash *chainhash.Hash, height int32,
	t time.Time) {
	select {
	case s.enqueueNotification <- BlockDisconnected{
		Block: wtxmgr.Block{
			Hash:   *hash,
			Height: height,
		},
		Time: t,
	}:
	case <-s.quit:
	case <-s.rescanQuit:
	}
}

// startScan starts a scan under clientMtx. Forward a failed scan to the
// wallet for recovery from its committed checkpoint. A replacement cancels
// the previous scan and its error listener.
func (s *NeutrinoClient) startScan() {
	done, cancel := s.rescan.Start(), s.rescanQuit
	s.wg.Go(func() {
		select {
		case err := <-done:
			if err == nil {
				return
			}
			select {
			case <-cancel:
				return
			default:
			}
			select {
			case s.enqueueNotification <- err:
			case <-cancel:
			}
		case <-cancel:
		}
	})
}

func (s *NeutrinoClient) notificationHandler() {
	runNotificationQueue(s.enqueueNotification, s.dequeueNotification, s.quit)
	s.Stop()
	close(s.dequeueNotification)
	s.wg.Done()
}
