package neutrino

import (
	"errors"
	"os"
	"runtime/pprof"
	"sync"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs/builder"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/rpcclient"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/spv/blockntfns"
	"github.com/pearl-research-labs/pearl/spv/headerfs"
	"github.com/pearl-research-labs/pearl/spv/query"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mockChainSource is a mock implementation of the ChainSource interface that
// aims to ease testing the behavior of the Rescan struct.
type mockChainSource struct {
	ntfnChan chan blockntfns.BlockNtfn

	// filtersQueried and blocksQueried report filter and block queries made by the rescan. Tests must drain these
	// channels, as the sends block until received.
	filtersQueried chan chainhash.Hash
	blocksQueried  chan chainhash.Hash

	mu                    sync.Mutex // all fields below are protected
	bestBlock             headerfs.BlockStamp
	blockHeightIndex      map[chainhash.Hash]uint32
	blockHashesByHeight   map[uint32]*chainhash.Hash
	blockHeaders          map[chainhash.Hash]*wire.BlockHeader
	blocks                map[chainhash.Hash]*btcutil.Block
	failGetBlock          bool // if true, returns nil block in GetBlock
	failGetFilter         bool // if true, returns nil filter in GetCFilter
	getBlockErr           func() error
	getFilterErr          func() error
	filters               map[chainhash.Hash]*gcs.Filter
	filterHeadersByHeight map[uint32]*chainhash.Hash
	subscribeOverride     func(uint32) (*blockntfns.Subscription, error)
}

var _ ChainSource = (*mockChainSource)(nil)

// newMockChainSource creates a new mock chain backed by numBlocks.
func newMockChainSource(numBlocks int) *mockChainSource {
	chain := &mockChainSource{
		ntfnChan:       make(chan blockntfns.BlockNtfn),
		filtersQueried: make(chan chainhash.Hash),
		blocksQueried:  make(chan chainhash.Hash),

		blockHeightIndex:      make(map[chainhash.Hash]uint32),
		blockHashesByHeight:   make(map[uint32]*chainhash.Hash),
		blockHeaders:          make(map[chainhash.Hash]*wire.BlockHeader),
		blocks:                make(map[chainhash.Hash]*btcutil.Block),
		filterHeadersByHeight: make(map[uint32]*chainhash.Hash),
		filters:               make(map[chainhash.Hash]*gcs.Filter),
	}

	genesisHash := chain.ChainParams().GenesisHash
	genesisBlock := chain.ChainParams().GenesisBlock

	chain.blockHeightIndex[*genesisHash] = 0
	chain.blockHashesByHeight[0] = genesisHash
	chain.blockHeaders[*genesisHash] = genesisBlock.BlockHeader()
	chain.blocks[*genesisHash] = btcutil.NewBlock(genesisBlock)

	filter, _ := gcs.FromBytes(0, builder.DefaultP, builder.DefaultM, nil)
	chain.filters[*genesisHash] = filter

	filterHeader, _ := builder.MakeHeaderForFilter(filter, chainhash.Hash{})
	chain.filterHeadersByHeight[0] = &filterHeader

	chain.bestBlock = headerfs.BlockStamp{
		Height:    0,
		Hash:      *genesisHash,
		Timestamp: genesisBlock.BlockHeader().Timestamp,
	}

	for i := 0; i < numBlocks-1; i++ {
		chain.addNewBlock(false)
	}

	return chain
}

// addNewBlock advances the chain by one block. The notify boolean can be used
// to notify the new block.
func (c *mockChainSource) addNewBlock(notify bool) headerfs.BlockStamp {
	return c.addNewBlockWithHeader(c.nextHeader(), notify)
}

// addNewBlockMatching advances the chain by one block whose filter matches the given script, such that the rescan
// must fetch the block to process it. The notify boolean can be used to notify the new block.
func (c *mockChainSource) addNewBlockMatching(script []byte, notify bool) headerfs.BlockStamp {
	return c.addNewBlockWithHeaderAndScript(c.nextHeader(), script, notify)
}

// nextHeader returns a header for the block that would follow the current best block.
func (c *mockChainSource) nextHeader() *wire.BlockHeader {
	c.mu.Lock()
	newHeight := uint32(c.bestBlock.Height + 1)
	prevHash := c.bestBlock.Hash
	c.mu.Unlock()

	genesisTimestamp := c.ChainParams().GenesisBlock.BlockHeader().Timestamp
	return &wire.BlockHeader{
		PrevBlock: prevHash,
		Timestamp: genesisTimestamp.Add(
			time.Duration(newHeight) * 10 * time.Minute,
		),
	}
}

// addNewBlock advances the chain by one block with the given header. The notify
// boolean can be used to notify the new block.
//
// NOTE: The header's PrevBlock should properly point to the best block in the
// chain.
func (c *mockChainSource) addNewBlockWithHeader(header *wire.BlockHeader,
	notify bool) headerfs.BlockStamp {

	return c.addNewBlockWithHeaderAndScript(header, nil, notify)
}

// addNewBlockWithHeaderAndScript advances the chain by one block with the given header. If a script is provided, the
// block's filter is built to match it, otherwise the filter is empty. The notify boolean can be used to notify the
// new block.
//
// NOTE: The header's PrevBlock should properly point to the best block in the chain.
func (c *mockChainSource) addNewBlockWithHeaderAndScript(header *wire.BlockHeader, script []byte,
	notify bool) headerfs.BlockStamp {

	c.mu.Lock()
	newHeight := uint32(c.bestBlock.Height + 1)
	newHash := header.BlockHash()
	c.blockHeightIndex[newHash] = newHeight
	c.blockHashesByHeight[newHeight] = &newHash
	c.blockHeaders[newHash] = header
	c.blocks[newHash] = btcutil.NewBlock(wire.NewMsgBlock(header))

	var newFilter *gcs.Filter
	if script != nil {
		newFilter, _ = builder.WithKeyHash(&newHash).AddEntry(script).Build()
	} else {
		newFilter, _ = gcs.FromBytes(0, builder.DefaultP, builder.DefaultM, nil)
	}
	c.filters[newHash] = newFilter

	newFilterHeader, _ := builder.MakeHeaderForFilter(
		newFilter, *c.filterHeadersByHeight[newHeight-1],
	)
	c.filterHeadersByHeight[newHeight] = &newFilterHeader

	c.bestBlock.Height++
	c.bestBlock.Hash = newHash
	c.bestBlock.Timestamp = header.Timestamp
	bestBlock := c.bestBlock
	c.mu.Unlock()

	if notify {
		c.ntfnChan <- blockntfns.NewBlockConnected(*header, newHeight)
	}

	return bestBlock
}

// rollback rolls back the chain by one block. The notify boolean can be used to
// notify the stale block.
func (c *mockChainSource) rollback(notify bool) headerfs.BlockStamp {
	c.mu.Lock()
	curHeight := uint32(c.bestBlock.Height)
	curHeader := c.blockHeaders[c.bestBlock.Hash]
	prevHeader := c.blockHeaders[curHeader.PrevBlock]

	delete(c.blockHeightIndex, c.bestBlock.Hash)
	delete(c.blockHashesByHeight, curHeight)
	delete(c.blockHeaders, c.bestBlock.Hash)
	delete(c.blocks, c.bestBlock.Hash)

	delete(c.filterHeadersByHeight, curHeight)
	delete(c.filters, c.bestBlock.Hash)

	c.bestBlock.Height--
	c.bestBlock.Hash = curHeader.PrevBlock
	c.bestBlock.Timestamp = prevHeader.Timestamp
	bestBlock := c.bestBlock
	c.mu.Unlock()

	if notify {
		c.ntfnChan <- blockntfns.NewBlockDisconnected(
			*curHeader, curHeight, *prevHeader,
		)
	}

	return bestBlock
}

// rollbackToHeight rolls back the chain to the specified height. The notify
// boolean can be used to notify all stale blocks.
func (c *mockChainSource) rollbackToHeight(height int32, notify bool) {
	c.mu.Lock()
	bestBlock := c.bestBlock
	c.mu.Unlock()

	for bestBlock.Height > height {
		bestBlock = c.rollback(notify)
	}
}

// ChainParams returns the parameters of the current chain.
func (c *mockChainSource) ChainParams() chaincfg.Params {
	return chaincfg.MainNetParams
}

// BestBlock retrieves the most recent block's height and hash where we have
// both the header and filter header ready.
func (c *mockChainSource) BestBlock() (*headerfs.BlockStamp, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	// Return a copy to prevent mutating internal state.
	return &headerfs.BlockStamp{
		Height:    c.bestBlock.Height,
		Hash:      c.bestBlock.Hash,
		Timestamp: c.bestBlock.Timestamp,
	}, nil
}

// GetBlockHeaderByHeight returns the header of the block with the given height.
func (c *mockChainSource) GetBlockHeaderByHeight(
	height uint32) (*wire.BlockHeader, error) {

	c.mu.Lock()
	defer c.mu.Unlock()

	blockHash, ok := c.blockHashesByHeight[height]
	if !ok {
		return nil, errors.New("block height not found")
	}
	blockHeader, ok := c.blockHeaders[*blockHash]
	if !ok {
		return nil, errors.New("block header not found")
	}
	return blockHeader, nil
}

// GetBlockHeader returns the header of the block with the given hash.
func (c *mockChainSource) GetBlockHeader(
	hash *chainhash.Hash) (*wire.BlockHeader, uint32, error) {

	c.mu.Lock()
	defer c.mu.Unlock()

	blockHeader, ok := c.blockHeaders[*hash]
	if !ok {
		return nil, 0, errors.New("block header not found")
	}
	blockHeight, ok := c.blockHeightIndex[*hash]
	if !ok {
		return nil, 0, errors.New("block height not found")
	}
	return blockHeader, blockHeight, nil
}

// GetBlock returns the block with the given hash.
func (c *mockChainSource) GetBlock(hash chainhash.Hash,
	_ ...QueryOption) (*btcutil.Block, error) {

	defer func() {
		c.blocksQueried <- hash
	}()

	c.mu.Lock()
	defer c.mu.Unlock()

	if c.getBlockErr != nil {
		if err := c.getBlockErr(); err != nil {
			return nil, err
		}
	}
	if c.failGetBlock {
		return nil, errors.New("failed block")
	}

	block, ok := c.blocks[hash]
	if !ok {
		return nil, errors.New("block not found")
	}
	return block, nil
}

// GetFilterHeaderByHeight returns the filter header of the block with the given
// height.
func (c *mockChainSource) GetFilterHeaderByHeight(
	height uint32) (*chainhash.Hash, error) {

	c.mu.Lock()
	defer c.mu.Unlock()

	filterHeader, ok := c.filterHeadersByHeight[height]
	if !ok {
		return nil, errors.New("filter header not found")
	}
	return filterHeader, nil
}

// setFailGetBlock sets the failGetBlock flag.
func (c *mockChainSource) setFailGetBlock(b bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.failGetBlock = b
}

// setFailGetFilter determines whether we should fail to retrieve for a block.
func (c *mockChainSource) setFailGetFilter(b bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.failGetFilter = b
}

func (c *mockChainSource) setGetBlockErr(fn func() error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.getBlockErr = fn
}

func (c *mockChainSource) setGetFilterErr(fn func() error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.getFilterErr = fn
}

// IsCurrent returns true if the backend chain thinks that its view of
// the network is current.
func (c *mockChainSource) IsCurrent() bool {
	return true
}

// GetCFilter returns the filter of the given type for the block with the given
// hash.
func (c *mockChainSource) GetCFilter(hash chainhash.Hash,
	filterType wire.FilterType, options ...QueryOption) (*gcs.Filter, error) {

	defer func() {
		c.filtersQueried <- hash
	}()

	c.mu.Lock()
	defer c.mu.Unlock()

	if c.getFilterErr != nil {
		if err := c.getFilterErr(); err != nil {
			return nil, err
		}
	}
	if c.failGetFilter {
		return nil, errors.New("failed filter")
	}

	filter, ok := c.filters[hash]
	if !ok {
		return nil, errors.New("filter not found")
	}
	return filter, nil
}

// overrideSubscribe allows us to override the mockChainSource's Subscribe
// method implementation to ease testing.
func (c *mockChainSource) overrideSubscribe(
	f func(uint32) (*blockntfns.Subscription, error)) {

	c.mu.Lock()
	defer c.mu.Unlock()
	c.subscribeOverride = f
}

// Subscribe returns a block subscription that delivers block notifications in
// order. The bestHeight parameter can be used to signal that a backlog of
// notifications should be delivered from this height. When providing a
// bestHeight of 0, a backlog will not be delivered.
func (c *mockChainSource) Subscribe(
	bestHeight uint32) (*blockntfns.Subscription, error) {

	c.mu.Lock()
	defer c.mu.Unlock()

	if c.subscribeOverride != nil {
		return c.subscribeOverride(bestHeight)
	}

	for i := bestHeight + 1; i <= uint32(c.bestBlock.Height); i++ {
		hash := c.blockHashesByHeight[i]
		header := c.blockHeaders[*hash]
		c.ntfnChan <- blockntfns.NewBlockConnected(*header, i)
	}

	return &blockntfns.Subscription{
		Notifications: c.ntfnChan,
		Cancel:        func() {},
	}, nil
}

// rescanTestContext serves as a harness to aid testing the Rescan struct.
type rescanTestContext struct {
	t                  *testing.T
	chain              *mockChainSource
	blocksConnected    chan headerfs.BlockStamp
	blocksDisconnected chan headerfs.BlockStamp
	rescan             *Rescan
	errChan            <-chan error
	quit               chan struct{}
}

// newRescanTestContext creates a new test harness for the Rescan struct backed
// by a chain of numBlocks.
func newRescanTestContext(t *testing.T, numBlocks int, // nolint:unparam
	options ...RescanOption) *rescanTestContext {

	blocksConnected := make(chan headerfs.BlockStamp)
	blocksDisconnected := make(chan headerfs.BlockStamp)
	ntfnHandlers := rpcclient.NotificationHandlers{
		OnFilteredBlockConnected: func(height int32,
			header *wire.BlockHeader, _ []*btcutil.Tx) {

			blocksConnected <- headerfs.BlockStamp{
				Hash:      header.BlockHash(),
				Height:    height,
				Timestamp: header.Timestamp,
			}
		},
		OnFilteredBlockDisconnected: func(height int32,
			header *wire.BlockHeader) {

			blocksDisconnected <- headerfs.BlockStamp{
				Hash:      header.BlockHash(),
				Height:    height,
				Timestamp: header.Timestamp,
			}
		},
	}
	quit := make(chan struct{})

	chain := newMockChainSource(numBlocks)
	rescanOptions := []RescanOption{
		NotificationHandlers(ntfnHandlers), QuitChan(quit),
	}
	rescanOptions = append(rescanOptions, options...)
	rescan := NewRescan(chain, rescanOptions...)

	return &rescanTestContext{
		t:                  t,
		chain:              chain,
		blocksConnected:    blocksConnected,
		blocksDisconnected: blocksDisconnected,
		rescan:             rescan,
		quit:               quit,
	}
}

// start starts the backing rescan.
func (ctx *rescanTestContext) start(waitUntilSynced bool) { // nolint:unparam
	if !waitUntilSynced {
		ctx.errChan = ctx.rescan.Start()
		return
	}

	// Override the mock chain subscribe implementation so that it delivers
	// a signal once synced.
	signal := make(chan struct{})
	deliverSyncSignal := func(bestHeight uint32) (*blockntfns.Subscription, error) {
		if bestHeight == uint32(ctx.chain.bestBlock.Height) {
			close(signal)
		}
		return &blockntfns.Subscription{
			Notifications: ctx.chain.ntfnChan,
			Cancel:        func() {},
		}, nil
	}
	ctx.chain.overrideSubscribe(deliverSyncSignal)

	// Start the rescan and wait for the signal to be delivered.
	ctx.errChan = ctx.rescan.Start()

	select {
	case <-signal:
	case <-time.After(5 * time.Second):
		require.FailNow(ctx.t, "expected to receive synced signal")
	}

	// Once done, we can revert to our original subscribe implementation.
	ctx.chain.overrideSubscribe(nil)
}

// stop stops the rescan test harness and ensures it exits cleanly.
func (ctx *rescanTestContext) stop() {
	close(ctx.quit)

	select {
	case err := <-ctx.errChan:
		require.Equal(ctx.t, ErrRescanExit, err, "expected ErrRescanExit upon shutdown")

	case <-time.After(time.Second):
		pprof.Lookup("goroutine").WriteTo(os.Stdout, 1)
		require.FailNow(ctx.t, "rescan did not exit cleanly")
	}

	select {
	case <-ctx.blocksConnected:
		require.FailNow(ctx.t, "received unexpected block connected after shutdown")
	case <-ctx.blocksDisconnected:
		require.FailNow(ctx.t, "received unexpected block disconnected after shutdown")
	case <-ctx.chain.filtersQueried:
		require.FailNow(ctx.t, "received unexpected filter query after shutdown")
	case <-ctx.chain.blocksQueried:
		require.FailNow(ctx.t, "received unexpected block query after shutdown")
	default:
	}
}

// recvBlockConnected is a helper method used to expect a block connected
// notification being delivered.
func (ctx *rescanTestContext) recvBlockConnected(block headerfs.BlockStamp) {
	ctx.t.Helper()

	select {
	case recvBlock := <-ctx.blocksConnected:
		require.Equal(ctx.t, block, recvBlock, "unexpected block connected notification")
	case <-time.After(time.Second):
		require.FailNowf(ctx.t, "missing notification", "expected block connected notification for %v", block)
	}
}

// assertFilterQueried asserts that a filter for the given block hash was
// queried for.
func (ctx *rescanTestContext) assertFilterQueried(hash chainhash.Hash) {
	ctx.t.Helper()

	select {
	case hashQueried := <-ctx.chain.filtersQueried:
		require.Equal(ctx.t, hash, hashQueried, "unexpected filter queried")
	case <-time.After(time.Second):
		require.FailNow(ctx.t, "expected rescan to query for filter")
	}
}

// assertBlockQueried asserts that the block with the given hash was queried for.
func (ctx *rescanTestContext) assertBlockQueried(hash chainhash.Hash) {
	ctx.t.Helper()

	select {
	case hashQueried := <-ctx.chain.blocksQueried:
		require.Equal(ctx.t, hash, hashQueried, "unexpected block queried")
	case <-time.After(time.Second):
		require.FailNow(ctx.t, "expected rescan to query for block")
	}
}

// assertRunning asserts that the rescan has not exited.
func (ctx *rescanTestContext) assertRunning() {
	ctx.t.Helper()

	select {
	case err := <-ctx.errChan:
		require.FailNowf(ctx.t, "rescan exited", "rescan exited unexpectedly: %v", err)
	default:
	}
}

// updateWhileRetrying sends an update to the rescan while it is retrying the block with the given hash. Any filter or
// block queries issued by the rescan in the meantime are serviced so that the update is guaranteed to be delivered
// without deadlocking the mock chain.
func (ctx *rescanTestContext) updateWhileRetrying(hash chainhash.Hash, options ...UpdateOption) {
	ctx.t.Helper()

	updateErr := make(chan error, 1)
	go func() {
		updateErr <- ctx.rescan.Update(options...)
	}()

	timeout := time.After(time.Second)
	for {
		select {
		case err := <-updateErr:
			require.NoError(ctx.t, err, "unable to update rescan while retrying block")
			return

		case hashQueried := <-ctx.chain.filtersQueried:
			require.Equal(ctx.t, hash, hashQueried, "unexpected filter queried")

		case hashQueried := <-ctx.chain.blocksQueried:
			require.Equal(ctx.t, hash, hashQueried, "unexpected block queried")

		case <-timeout:
			require.FailNow(ctx.t, "expected update to be applied while retrying block")
		}
	}
}

// recvBlockConnectedAfterRetries expects a block connected notification for the given block, servicing any filter or
// block queries the rescan issues for it in the meantime. This is useful once a previously failing fetch has been
// allowed to succeed, as the exact number of retries in flight is not deterministic.
func (ctx *rescanTestContext) recvBlockConnectedAfterRetries(block headerfs.BlockStamp) {
	ctx.t.Helper()

	timeout := time.After(time.Second)
	for {
		select {
		case recvBlock := <-ctx.blocksConnected:
			require.Equal(ctx.t, block, recvBlock, "unexpected block connected notification")
			return

		case hashQueried := <-ctx.chain.filtersQueried:
			require.Equal(ctx.t, block.Hash, hashQueried, "unexpected filter queried")

		case hashQueried := <-ctx.chain.blocksQueried:
			require.Equal(ctx.t, block.Hash, hashQueried, "unexpected block queried")

		case <-timeout:
			require.FailNowf(ctx.t, "missing notification", "expected block connected notification for %v", block)
		}
	}
}

// TestRescanNewBlockAfterRetry ensures that the rescan can properly queue
// blocks for which we are missing a filter for.
func TestRescanNewBlockAfterRetry(t *testing.T) {
	t.Parallel()

	// Dummy options to allow the Rescan to fetch block filters.
	ctx := newRescanTestContext(t, 10, []RescanOption{
		StartTime(time.Time{}),
		WatchInputs(InputWithScript{}),
	}...)
	ctx.start(true)
	defer ctx.stop()

	// Modify the mocked chain such that it fails to retrieve block filters.
	ctx.chain.setFailGetFilter(true)

	// Adding multiple new blocks to the chain should result in the first
	// retry block being queried until successful.
	block1 := ctx.chain.addNewBlock(true)
	ctx.assertFilterQueried(block1.Hash)
	block2 := ctx.chain.addNewBlock(true)
	ctx.assertFilterQueried(block1.Hash)

	// Revert the mocked chain so that block filters can be retrieved
	// successfully.
	ctx.chain.setFailGetFilter(false)

	// The blocks should now be notified in their expected order.
	ctx.assertFilterQueried(block1.Hash)
	ctx.recvBlockConnected(block1)
	ctx.assertFilterQueried(block2.Hash)
	ctx.recvBlockConnected(block2)
}

// TestRescanReorgAllButFirstRetryBlocks ensures the rescan stops retrying
// blocks for which it has received disconnected notifications for.
func TestRescanReorgAllButFirstRetryBlocks(t *testing.T) {
	t.Parallel()

	// Dummy options to allow the Rescan to fetch block filters.
	ctx := newRescanTestContext(t, 10, []RescanOption{
		StartTime(time.Time{}),
		WatchInputs(InputWithScript{}),
	}...)
	ctx.start(true)
	defer ctx.stop()

	// Modify the mocked chain such that it fails to retrieve block filters.
	ctx.chain.setFailGetFilter(true)

	// Adding multiple new blocks to the chain should result in the first
	// retry block being queried until successful.
	block := ctx.chain.addNewBlock(true)
	ctx.assertFilterQueried(block.Hash)
	ctx.chain.addNewBlock(true)
	ctx.assertFilterQueried(block.Hash)
	ctx.chain.addNewBlock(true)
	ctx.assertFilterQueried(block.Hash)

	// We'll then reorg back to the first retry block. This should cause us
	// to stop retrying the following reorged blocks.
	ctx.chain.rollbackToHeight(block.Height, true)

	// Revert the mocked chain so that block filters can be retrieved
	// successfully.
	ctx.chain.setFailGetFilter(false)

	// Since the first block wasn't reorged, we should expect a notification
	// for it.
	ctx.assertFilterQueried(block.Hash)
	ctx.recvBlockConnected(block)
}

// TestRescanReorgAllRetryBlocks ensures the rescan stops retrying blocks for
// which it has received disconnected notifications for and queries for blocks
// of the new chain instead.
func TestRescanReorgAllRetryBlocks(t *testing.T) {
	t.Parallel()

	// Dummy options to allow the Rescan to fetch block filters.
	ctx := newRescanTestContext(t, 10, []RescanOption{
		StartTime(time.Time{}),
		WatchInputs(InputWithScript{}),
	}...)
	ctx.start(true)
	defer ctx.stop()

	// Note the block which we'll revert back to.
	bestBlock, err := ctx.chain.BestBlock()
	require.NoError(t, err, "unable to retrieve best block")

	// Modify the mocked chain such that it fails to retrieve block filters.
	ctx.chain.setFailGetFilter(true)

	// Adding multiple new blocks to the chain should result in the first
	// retry block being queried until successful.
	block1 := ctx.chain.addNewBlock(true)
	ctx.assertFilterQueried(block1.Hash)
	block2 := ctx.chain.addNewBlock(true)
	ctx.assertFilterQueried(block1.Hash)

	// We'll then reorg back to a height where the new blocks we've added
	// and retried are stale, causing us to no longer retry them. The rescan
	// won't deliver any disconnected notifications to its caller since it
	// never delivered connected notifications for them.
	ctx.chain.rollbackToHeight(bestBlock.Height, true)

	// Revert the mocked chain so that block filters can be retrieved
	// successfully.
	ctx.chain.setFailGetFilter(false)

	// We'll then add two new blocks from a different chain to ensure the
	// rescan can properly follow it.
	newBlock1 := ctx.chain.addNewBlockWithHeader(
		&wire.BlockHeader{PrevBlock: bestBlock.Hash}, true,
	)
	require.NotEqual(t, block1.Hash, newBlock1.Hash, "expected different hashes for blocks on different chains")
	ctx.assertFilterQueried(newBlock1.Hash)
	ctx.recvBlockConnected(newBlock1)

	newBlock2 := ctx.chain.addNewBlock(true)
	require.NotEqual(t, block2.Hash, newBlock2.Hash, "expected different hashes for blocks on different chains")
	ctx.assertFilterQueried(newBlock2.Hash)
	ctx.recvBlockConnected(newBlock2)
}

// TestRescanRetryBlocksAfterCatchingUp ensures the rescan stops retrying blocks
// after catching up with the chain. Catching up assumes that we already have an
// accurate representation of the chain.
func TestRescanRetryBlocksAfterCatchingUp(t *testing.T) {
	t.Parallel()

	// Dummy options to allow the Rescan to fetch block filters.
	ctx := newRescanTestContext(t, 10, []RescanOption{
		StartTime(time.Time{}),
		WatchInputs(InputWithScript{}),
	}...)
	ctx.start(true)
	defer ctx.stop()

	// Modify the mocked chain such that it fails to retrieve block filters.
	ctx.chain.setFailGetFilter(true)

	// Adding multiple new blocks to the chain should result in the first
	// retry block being queried until successful.
	block1 := ctx.chain.addNewBlock(true)
	ctx.assertFilterQueried(block1.Hash)

	// We'll prevent notifying new blocks and instead notify an invalid
	// block which should prompt the rescan to catch up with the chain
	// manually.
	block2 := ctx.chain.addNewBlock(false)
	block3 := ctx.chain.addNewBlock(false)
	ctx.chain.ntfnChan <- blockntfns.NewBlockConnected(wire.BlockHeader{}, 0)

	// Revert the mocked chain so that block filters can be retrieved
	// successfully.
	ctx.chain.setFailGetFilter(false)

	// The notifications for all the blocks added above should now be
	// delivered as part of catching up.
	ctx.assertFilterQueried(block1.Hash)
	ctx.recvBlockConnected(block1)
	ctx.assertFilterQueried(block2.Hash)
	ctx.recvBlockConnected(block2)
	ctx.assertFilterQueried(block3.Hash)
	ctx.recvBlockConnected(block3)
}

// testWatchScript is a script watched by the rescan in tests that need blocks whose filters match, forcing the rescan
// to fetch the block itself.
var testWatchScript = []byte{0x51} // OP_TRUE

// TestRescanRetryBlockFetchWhenCurrent ensures that a failure to fetch a matching block while the rescan is current
// with the chain results in the block being retried rather than the rescan terminating.
func TestRescanRetryBlockFetchWhenCurrent(t *testing.T) {
	t.Parallel()

	ctx := newRescanTestContext(t, 10, []RescanOption{
		StartTime(time.Time{}),
		WatchInputs(InputWithScript{PkScript: testWatchScript}),
	}...)
	ctx.start(true)
	defer ctx.stop()

	// Modify the mocked chain such that it fails to retrieve blocks.
	ctx.chain.setFailGetBlock(true)

	// A new block matching our watch list should have its filter and then its block queried. As the block fetch
	// fails, the rescan should keep retrying the block.
	block := ctx.chain.addNewBlockMatching(testWatchScript, true)
	ctx.assertFilterQueried(block.Hash)
	ctx.assertBlockQueried(block.Hash)
	ctx.assertFilterQueried(block.Hash)
	ctx.assertBlockQueried(block.Hash)
	ctx.assertRunning()

	// Updates must still be applied while the block is being retried, as wallets rely on this to register new
	// addresses.
	ctx.updateWhileRetrying(block.Hash, AddInputs(InputWithScript{}))

	// Revert the mocked chain so that blocks can be retrieved successfully. The block should then be notified.
	ctx.chain.setFailGetBlock(false)
	ctx.recvBlockConnectedAfterRetries(block)

	// Subsequent blocks should be processed as usual.
	block2 := ctx.chain.addNewBlock(true)
	ctx.assertFilterQueried(block2.Hash)
	ctx.recvBlockConnected(block2)

	ctx.assertRunning()
	require.NoError(t, ctx.rescan.Update(AddInputs(InputWithScript{})), "unable to update rescan")
}

// TestRescanRetryBlockFetchWhileCatchingUp ensures that a failure to fetch a matching block while the rescan is
// catching up with the chain results in the block being retried rather than the rescan terminating.
func TestRescanRetryBlockFetchWhileCatchingUp(t *testing.T) {
	t.Parallel()

	ctx := newRescanTestContext(t, 10, []RescanOption{
		StartTime(time.Time{}),
		WatchInputs(InputWithScript{PkScript: testWatchScript}),
	}...)
	ctx.start(true)
	defer ctx.stop()

	// Modify the mocked chain such that it fails to retrieve blocks.
	ctx.chain.setFailGetBlock(true)

	// We'll add a matching block without notifying it and instead notify an invalid block, which should prompt the
	// rescan to catch up with the chain manually.
	block := ctx.chain.addNewBlockMatching(testWatchScript, false)
	ctx.chain.ntfnChan <- blockntfns.NewBlockConnected(wire.BlockHeader{}, 0)

	// While catching up, the block's filter and then the block itself should be queried. As the block fetch fails, the
	// rescan should keep retrying the block.
	ctx.assertFilterQueried(block.Hash)
	ctx.assertBlockQueried(block.Hash)
	ctx.assertFilterQueried(block.Hash)
	ctx.assertBlockQueried(block.Hash)
	ctx.assertRunning()

	// Updates must still be applied while the block is being retried, as wallets rely on this to register new
	// addresses.
	ctx.updateWhileRetrying(block.Hash, AddInputs(InputWithScript{}))

	// Revert the mocked chain so that blocks can be retrieved successfully. The block should then be notified.
	ctx.chain.setFailGetBlock(false)
	ctx.recvBlockConnectedAfterRetries(block)

	ctx.assertRunning()
	require.NoError(t, ctx.rescan.Update(AddInputs(InputWithScript{})), "unable to update rescan")
}

// TestRescanRetryFilterFetchWhileCatchingUp ensures that a failure to fetch a block's filter while the rescan is
// catching up with the chain results in the block being retried rather than the rescan terminating.
func TestRescanRetryFilterFetchWhileCatchingUp(t *testing.T) {
	t.Parallel()

	ctx := newRescanTestContext(t, 10, []RescanOption{
		StartTime(time.Time{}),
		WatchInputs(InputWithScript{}),
	}...)
	ctx.start(true)
	defer ctx.stop()

	// Modify the mocked chain such that it fails to retrieve block filters.
	ctx.chain.setFailGetFilter(true)

	// We'll add a block without notifying it and instead notify an invalid block, which should prompt the rescan to
	// catch up with the chain manually.
	block := ctx.chain.addNewBlock(false)
	ctx.chain.ntfnChan <- blockntfns.NewBlockConnected(wire.BlockHeader{}, 0)

	// While catching up, the block's filter should be queried until it succeeds.
	ctx.assertFilterQueried(block.Hash)
	ctx.assertFilterQueried(block.Hash)
	ctx.assertRunning()

	// Revert the mocked chain so that block filters can be retrieved successfully. The block should then be notified.
	ctx.chain.setFailGetFilter(false)
	ctx.recvBlockConnectedAfterRetries(block)

	ctx.assertRunning()
	require.NoError(t, ctx.rescan.Update(AddInputs(InputWithScript{})), "unable to update rescan")
}

// TestWaitForRetryShutdown ensures a retry wait does not delay shutdown.
func TestWaitForRetryShutdown(t *testing.T) {
	quit := make(chan struct{})
	close(quit)
	rs := &rescanState{opts: &rescanOptions{quit: quit}}
	require.ErrorIs(t, rs.waitForRetry(time.Hour), ErrRescanExit)
}

// TestRescanShutdownErrorsExit tests both shutdown errors because ChainService.Stop stops workManager before s.quit.
func TestRescanShutdownErrorsExit(t *testing.T) {
	t.Parallel()

	type rescanMode int
	const (
		modeCurrent rescanMode = iota
		modeCurrentRetry
		modeCatchUp
	)

	testCases := []struct {
		name        string
		mode        rescanMode
		failBlock   bool
		shutdownErr error
	}{
		{
			name:        "current_filter_shutting_down",
			mode:        modeCurrent,
			shutdownErr: ErrShuttingDown,
		},
		{
			name:        "current_filter_work_manager_shutting_down",
			mode:        modeCurrent,
			shutdownErr: query.ErrWorkManagerShuttingDown,
		},
		{
			name:        "current_block_shutting_down",
			mode:        modeCurrent,
			failBlock:   true,
			shutdownErr: ErrShuttingDown,
		},
		{
			name:        "current_block_work_manager_shutting_down",
			mode:        modeCurrent,
			failBlock:   true,
			shutdownErr: query.ErrWorkManagerShuttingDown,
		},
		{
			name:        "current_retry_filter_shutting_down",
			mode:        modeCurrentRetry,
			shutdownErr: ErrShuttingDown,
		},
		{
			name:        "current_retry_filter_work_manager_shutting_down",
			mode:        modeCurrentRetry,
			shutdownErr: query.ErrWorkManagerShuttingDown,
		},
		{
			name:        "current_retry_block_shutting_down",
			mode:        modeCurrentRetry,
			failBlock:   true,
			shutdownErr: ErrShuttingDown,
		},
		{
			name:        "current_retry_block_work_manager_shutting_down",
			mode:        modeCurrentRetry,
			failBlock:   true,
			shutdownErr: query.ErrWorkManagerShuttingDown,
		},
		{
			name:        "catchup_filter_shutting_down",
			mode:        modeCatchUp,
			shutdownErr: ErrShuttingDown,
		},
		{
			name:        "catchup_filter_work_manager_shutting_down",
			mode:        modeCatchUp,
			shutdownErr: query.ErrWorkManagerShuttingDown,
		},
		{
			name:        "catchup_block_shutting_down",
			mode:        modeCatchUp,
			failBlock:   true,
			shutdownErr: ErrShuttingDown,
		},
		{
			name:        "catchup_block_work_manager_shutting_down",
			mode:        modeCatchUp,
			failBlock:   true,
			shutdownErr: query.ErrWorkManagerShuttingDown,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			ctx := newRescanTestContext(t, 10, []RescanOption{
				StartTime(time.Time{}),
				WatchInputs(InputWithScript{PkScript: testWatchScript}),
			}...)
			ctx.start(true)
			defer func() {
				close(ctx.quit)

				timeout := time.After(time.Second)
				for {
					select {
					case <-ctx.rescan.running:
						ctx.rescan.WaitForShutdown()
						return
					case <-ctx.blocksConnected:
					case <-ctx.blocksDisconnected:
					case <-ctx.chain.filtersQueried:
					case <-ctx.chain.blocksQueried:
					case <-timeout:
						pprof.Lookup("goroutine").WriteTo(os.Stdout, 1)
						assert.Fail(t, "rescan did not exit cleanly")
						return
					}
				}
			}()

			setErrFn := func(fn func() error) {
				if tc.failBlock {
					ctx.chain.setGetBlockErr(fn)
				} else {
					ctx.chain.setGetFilterErr(fn)
				}
			}

			addBlock := func(notify bool) headerfs.BlockStamp {
				if tc.failBlock {
					return ctx.chain.addNewBlockMatching(testWatchScript, notify)
				}
				return ctx.chain.addNewBlock(notify)
			}

			assertQueried := func(hash chainhash.Hash) {
				ctx.assertFilterQueried(hash)
				if tc.failBlock {
					ctx.assertBlockQueried(hash)
				}
			}

			switch tc.mode {
			case modeCurrent:
				setErrFn(func() error { return tc.shutdownErr })
				block := addBlock(true)
				assertQueried(block.Hash)

			case modeCurrentRetry:
				attempt := 0
				setErrFn(func() error {
					attempt++
					if attempt == 1 {
						return errors.New("transient fetch failure")
					}
					return tc.shutdownErr
				})
				block := addBlock(true)
				assertQueried(block.Hash)
				assertQueried(block.Hash)

			case modeCatchUp:
				setErrFn(func() error { return tc.shutdownErr })
				block := addBlock(false)
				ctx.chain.ntfnChan <- blockntfns.NewBlockConnected(wire.BlockHeader{}, 0)
				assertQueried(block.Hash)
			}

			select {
			case err := <-ctx.errChan:
				require.ErrorIs(t, err, tc.shutdownErr)
			case <-ctx.blocksConnected:
				require.FailNowf(t, "unexpected block connected", "expected rescan to exit on %v", tc.shutdownErr)
			case <-ctx.blocksDisconnected:
				require.FailNowf(t, "unexpected block disconnected", "expected rescan to exit on %v", tc.shutdownErr)
			case <-ctx.chain.filtersQueried:
				require.FailNowf(t, "rescan retried filter query", "expected rescan to exit on %v", tc.shutdownErr)
			case <-ctx.chain.blocksQueried:
				require.FailNowf(t, "rescan retried block query", "expected rescan to exit on %v", tc.shutdownErr)
			case <-time.After(time.Second):
				require.FailNowf(t, "rescan did not exit", "expected rescan to exit on %v", tc.shutdownErr)
			}

			ctx.rescan.WaitForShutdown()
		})
	}
}

func TestReceiveScripts(t *testing.T) {
	ro := &rescanOptions{receiveScripts: make(map[string]struct{})}
	addr, err := btcutil.NewAddressTaproot(make([]byte, 32), &chaincfg.SimNetParams)
	require.NoError(t, err)
	require.NoError(t, ro.addAddresses([]btcutil.Address{addr, addr}))
	require.Len(t, ro.watchList, 1)
	script, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)
	other := append([]byte{txscript.OP_0}, script[1:]...)
	tx := wire.NewMsgTx(2)
	tx.AddTxOut(wire.NewTxOut(1, other))
	tx.AddTxOut(wire.NewTxOut(2, script))
	require.True(t, ro.paysWatchedAddr(btcutil.NewTx(tx)))
	require.Len(t, ro.watchInputs, 1)
	require.Equal(t, wire.OutPoint{Hash: tx.TxHash(), Index: 1}, ro.watchInputs[0].OutPoint)
	require.Len(t, ro.watchList, 1)
}
