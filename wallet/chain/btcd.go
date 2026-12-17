// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package chain

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs/builder"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/rpcclient"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// RPCClient represents a persistent client connection to a pearld RPC server
// for information regarding the current best block chain.
type RPCClient struct {
	*rpcclient.Client
	chainParams *chaincfg.Params

	enqueueNotification chan interface{}
	dequeueNotification chan interface{}

	quit    chan struct{}
	wg      sync.WaitGroup
	started bool
	quitMtx sync.Mutex
}

// A compile-time check to ensure that RPCClient satisfies the chain.Interface
// interface.
var _ Interface = (*RPCClient)(nil)

// NewRPCClient creates a client connection to the server described by the
// connect string.  If disableTLS is false, the remote RPC certificate must be
// provided in the certs slice.  The connection is not established immediately,
// but must be done using the Start method.  If the remote server does not
// operate on the same network as described by the passed chain
// parameters, the connection will be disconnected.
func NewRPCClient(chainParams *chaincfg.Params, connect, user, pass string, certs []byte,
	disableTLS bool) (*RPCClient, error) {

	connConfig := &rpcclient.ConnConfig{
		Host:                     connect,
		Endpoint:                 "ws",
		User:                     user,
		Pass:                     pass,
		Certificates:             certs,
		DisableTransactionReplay: true,
		DisableConnectOnNew:      true,
		DisableTLS:               disableTLS,
	}
	client := &RPCClient{
		chainParams:         chainParams,
		enqueueNotification: make(chan interface{}),
		dequeueNotification: make(chan interface{}),
		quit:                make(chan struct{}),
	}
	ntfnCallbacks := &rpcclient.NotificationHandlers{
		OnClientConnected:   client.onClientConnect,
		OnBlockConnected:    client.onBlockConnected,
		OnBlockDisconnected: client.onBlockDisconnected,
		OnRecvTx:            client.onRecvTx,
		OnRedeemingTx:       client.onRedeemingTx,
		OnRescanFinished:    client.onRescanFinished,
		OnRescanProgress:    client.onRescanProgress,
	}
	rpcClient, err := rpcclient.New(connConfig, ntfnCallbacks)
	if err != nil {
		return nil, err
	}
	client.Client = rpcClient
	return client, nil
}

// BackEnd returns the name of the driver.
func (c *RPCClient) BackEnd() string {
	return "pearld"
}

// GetBlockHeight returns the height of the block with the given hash in pearld's best chain. pearld answers with an
// error for a block it does not know or that is not in its best chain.
func (c *RPCClient) GetBlockHeight(blockHash *chainhash.Hash) (int32, error) {
	header, err := c.GetBlockHeaderVerbose(blockHash)
	if err != nil {
		return 0, err
	}
	return header.Height, nil
}

// SyncProgress is only available in SPV mode.
func (c *RPCClient) SyncProgress() (*SyncProgress, error) {
	return nil, errors.New("sync progress tracking is only available in SPV mode")
}

// Start establishes a client connection with the remote server, retrying with a growing backoff (at most one minute)
// until it succeeds, so it blocks for as long as the server cannot be reached. Once connected, it checks that the
// server runs on the client's network and starts the goroutine that queues the notifications the server sends. When
// the check fails the client is stopped, so it does not reconnect, and it cannot be started again.
func (c *RPCClient) Start(_ context.Context) error {
	err := c.Connect(0)
	if err != nil {
		return err
	}

	// Verify that the server is running on the expected network.
	net, err := c.GetCurrentNet()
	if err != nil {
		c.Stop()
		return err
	}
	if net != c.chainParams.Net {
		c.Stop()
		return errors.New("mismatched networks")
	}

	c.quitMtx.Lock()
	c.started = true
	c.quitMtx.Unlock()

	c.wg.Add(1)
	go c.handler()
	return nil
}

// Stop disconnects the client and signals the shutdown of all goroutines
// started by Start.
func (c *RPCClient) Stop() {
	c.quitMtx.Lock()
	select {
	case <-c.quit:
	default:
		close(c.quit)
		c.Client.Shutdown()
		c.Client.WaitForShutdown()

		if !c.started {
			close(c.dequeueNotification)
		}
	}
	c.quitMtx.Unlock()
}

// IsCurrent returns whether the chain backend considers its view of the network
// as "current".
func (c *RPCClient) IsCurrent() bool {
	bestHash, _, err := c.GetBestBlock()
	if err != nil {
		return false
	}
	bestHeader, err := c.GetBlockHeader(bestHash)
	if err != nil {
		return false
	}
	return bestHeader.Timestamp.After(time.Now().Add(-isCurrentDelta))
}

// Rescan wraps the normal Rescan command with an additional parameter that
// allows us to map an outpoint to the address in the chain that it pays to.
// This is useful when using BIP 158 filters as they include the prev pkScript
// rather than the full outpoint.
func (c *RPCClient) Rescan(startHash *chainhash.Hash, addrs []btcutil.Address,
	outPoints map[wire.OutPoint]btcutil.Address) error {

	flatOutpoints := make([]*wire.OutPoint, 0, len(outPoints))
	for ops := range outPoints {
		ops := ops

		flatOutpoints = append(flatOutpoints, &ops)
	}

	return c.Client.Rescan(startHash, addrs, flatOutpoints) // nolint:staticcheck
}

// WaitForShutdown blocks until both the client has finished disconnecting
// and all handlers have exited.
func (c *RPCClient) WaitForShutdown() {
	c.Client.WaitForShutdown()
	c.wg.Wait()
}

// Notifications returns a channel of parsed notifications sent by the remote
// pearld RPC server.  This channel must be continually read or the process
// may abort for running out memory, as unread notifications are queued for
// later reads.
func (c *RPCClient) Notifications() <-chan interface{} {
	return c.dequeueNotification
}

// FilterBlocks scans the requested blocks for addresses and outpoints of interest, using pearld's compact filters and
// blocks. See filterBlocks for the matching rules and the response.
func (c *RPCClient) FilterBlocks(
	req *FilterBlocksRequest) (*FilterBlocksResponse, error) {

	fetchFilter := func(hash *chainhash.Hash) (*gcs.Filter, error) {
		rawFilter, err := c.GetCFilter(hash, wire.GCSFilterRegular)
		if err != nil {
			return nil, err
		}
		return filterFromNBytes(rawFilter.Data)
	}
	return filterBlocks(req, fetchFilter, c.GetBlock)
}

// filterFromNBytes deserializes a regular compact filter as pearld serves it. pearld answers with no data at all for a
// block its filter index lacks, such as one that has left its best chain, which is an error: skipping the block could
// miss a transaction. Other data too short to hold a filter yields a nil filter and no error, so the block is skipped.
func filterFromNBytes(data []byte) (*gcs.Filter, error) {
	if len(data) == 0 {
		return nil, errNoFilter
	}
	if len(data) < 4 {
		return nil, nil
	}
	return gcs.FromNBytes(builder.DefaultP, builder.DefaultM, data)
}

// errNoFilter is returned by the pearld client's FilterBlocks for a block pearld has no filter for.
var errNoFilter = errors.New("pearld has no filter for the block")

// parseBlock parses a btcws definition of the block a tx is mined it to the
// Block structure of the wtxmgr package, and the block index.  This is done
// here since rpcclient doesn't parse this nicely for us.
func parseBlock(block *btcjson.BlockDetails) (*wtxmgr.BlockMeta, error) {
	if block == nil {
		return nil, nil
	}
	blkHash, err := chainhash.NewHashFromStr(block.Hash)
	if err != nil {
		return nil, err
	}
	blk := &wtxmgr.BlockMeta{
		Block: wtxmgr.Block{
			Height: block.Height,
			Hash:   *blkHash,
		},
		Time: time.Unix(block.Time, 0),
	}
	return blk, nil
}

func (c *RPCClient) onClientConnect() {
	select {
	case c.enqueueNotification <- ClientConnected{}:
	case <-c.quit:
	}
}

func (c *RPCClient) onBlockConnected(hash *chainhash.Hash, height int32, time time.Time) {
	select {
	case c.enqueueNotification <- BlockConnected{
		Block: wtxmgr.Block{
			Hash:   *hash,
			Height: height,
		},
		Time: time,
	}:
	case <-c.quit:
	}
}

func (c *RPCClient) onBlockDisconnected(hash *chainhash.Hash, height int32, time time.Time) {
	select {
	case c.enqueueNotification <- BlockDisconnected{
		Block: wtxmgr.Block{
			Hash:   *hash,
			Height: height,
		},
		Time: time,
	}:
	case <-c.quit:
	}
}

func (c *RPCClient) onRecvTx(tx *btcutil.Tx, block *btcjson.BlockDetails) {
	blk, err := parseBlock(block)
	if err != nil {
		// Log and drop improper notification.
		log.Errorf("recvtx notification bad block: %v", err)
		return
	}

	rec, err := wtxmgr.NewTxRecordFromMsgTx(tx.MsgTx(), time.Now())
	if err != nil {
		log.Errorf("Cannot create transaction record for relevant "+
			"tx: %v", err)
		return
	}
	select {
	case c.enqueueNotification <- RelevantTx{rec, blk}:
	case <-c.quit:
	}
}

func (c *RPCClient) onRedeemingTx(tx *btcutil.Tx, block *btcjson.BlockDetails) {
	// Handled exactly like recvtx notifications.
	c.onRecvTx(tx, block)
}

func (c *RPCClient) onRescanProgress(hash *chainhash.Hash, height int32, blkTime time.Time) {
	select {
	case c.enqueueNotification <- &RescanProgress{*hash, height, blkTime}:
	case <-c.quit:
	}
}

func (c *RPCClient) onRescanFinished(hash *chainhash.Hash, height int32, blkTime time.Time) {
	select {
	case c.enqueueNotification <- &RescanFinished{hash, height, blkTime}:
	case <-c.quit:
	}

}

// handler runs the client's notification queue until Stop is called, then closes the notification channel.
func (c *RPCClient) handler() {
	runNotificationQueue(c.enqueueNotification, c.dequeueNotification, c.quit, nil)

	c.Stop()
	close(c.dequeueNotification)
	c.wg.Done()
}

// SendRawTransaction sends a raw transaction via pearld, with rpcclient's default maximum fee rate. A rejection pearld
// reports as a duplicate wraps ErrTxAlreadyInMempool or ErrTxAlreadyConfirmed; any other error is pearld's own.
func (c *RPCClient) SendRawTransaction(tx *wire.MsgTx) (*chainhash.Hash, error) {
	txid, err := c.Client.SendRawTransaction(tx, false)
	if err != nil {
		return nil, mapPearldError(err)
	}

	return txid, nil
}
