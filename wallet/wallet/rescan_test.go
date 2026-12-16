package wallet

import (
	"bytes"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/btcsuite/btclog"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	// rescanTestTip is the height of the chain the rescan tests serve.
	rescanTestTip = 10

	// rescanTestSyncedHeight is where the rescan test wallets start, so that a rescan request starting at the
	// manager's sync tip is distinguishable from one starting at genesis or at the chain tip.
	rescanTestSyncedHeight = 3

	// rescanTestFundingHeight is the block holding the wallet's confirmed credit.
	rescanTestFundingHeight = 2

	// rescanTestTimeout bounds every wait, so a broken behaviour fails the test instead of hanging it. It is never
	// used to let something happen.
	rescanTestTimeout = 10 * time.Second
)

var (
	errRescanTest         = errors.New("rescan test failure")
	errRescanTestShutdown = errors.New("rescan test client shut down")
)

// testLogSink receives the package log for the whole test binary. The level stays off unless a test captures it,
// so tests read the log without replacing the package logger while other goroutines may be using it.
var (
	testLogSink   = &switchWriter{}
	testLogger    = btclog.NewBackend(testLogSink).Logger("WLLT")
	testLogTarget *syncBuffer
)

func init() {
	testLogger.SetLevel(btclog.LevelOff)
	log = testLogger
}

// switchWriter forwards writes to the current capture buffer, if any.
type switchWriter struct {
	mu     sync.Mutex
	target *syncBuffer
}

func (s *switchWriter) Write(p []byte) (int, error) {
	s.mu.Lock()
	target := s.target
	s.mu.Unlock()
	if target != nil {
		return target.Write(p)
	}
	return len(p), nil
}

// syncBuffer is a bytes.Buffer safe for concurrent use.
type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// captureLog collects the package log at debug level until the test ends.
func captureLog(t *testing.T) *syncBuffer {
	t.Helper()
	return captureLogAt(t, btclog.LevelDebug)
}

// captureWarnings collects the package log at warning level until the test ends.
func captureWarnings(t *testing.T) *syncBuffer {
	t.Helper()
	return captureLogAt(t, btclog.LevelWarn)
}

// captureLogAt collects the package log at level until the test ends. The logger is shared, so a test that calls it
// must not run in parallel with another that does.
func captureLogAt(t *testing.T, level btclog.Level) *syncBuffer {
	t.Helper()

	buf := &syncBuffer{}
	testLogSink.mu.Lock()
	testLogSink.target = buf
	testLogSink.mu.Unlock()
	testLogger.SetLevel(level)

	t.Cleanup(func() {
		testLogger.SetLevel(btclog.LevelOff)
		testLogSink.mu.Lock()
		testLogSink.target = nil
		testLogSink.mu.Unlock()
	})

	return buf
}

// rescanTestHash is the hash of the test chain's block at the given height. Every rescan test client serves the
// same chain, whose genesis block is the network's.
func rescanTestHash(params *chaincfg.Params, height int32) chainhash.Hash {
	if height == 0 {
		return *params.GenesisHash
	}
	return chainhash.DoubleHashH([]byte(fmt.Sprintf("rescan test block %d", height)))
}

func rescanTestStamp(params *chaincfg.Params, height int32) waddrmgr.BlockStamp {
	return waddrmgr.BlockStamp{
		Height:    height,
		Hash:      rescanTestHash(params, height),
		Timestamp: time.Unix(1_700_000_000+int64(height)*600, 0),
	}
}

// rescanCall is one Rescan request as the chain client received it.
type rescanCall struct {
	start     chainhash.Hash
	addrs     []btcutil.Address
	outpoints map[wire.OutPoint]btcutil.Address
}

// rescanChainClient is the plain mock backend extended with a fixed chain, a notification channel the test drives,
// and a Rescan that reports each request and blocks until the test supplies its result. Stop makes a blocked Rescan
// return an error, as a pearld client's shutdown does to its pending requests.
type rescanChainClient struct {
	mockChainClient

	params  *chaincfg.Params
	backEnd string
	heights map[chainhash.Hash]int32

	// ntfns is unbuffered: a send completes only once handleChainNotifications has finished with the previous
	// notification and received this one.
	ntfns chan interface{}

	rescans       chan rescanCall
	rescanResults chan error
	sent          chan chainhash.Hash
	backEndCalls  chan struct{}

	mu     sync.Mutex
	events []string

	stopOnce sync.Once
	stopped  chan struct{}
}

var _ chain.Interface = (*rescanChainClient)(nil)

func newRescanChainClient(params *chaincfg.Params, backEnd string) *rescanChainClient {
	c := &rescanChainClient{
		params:        params,
		backEnd:       backEnd,
		heights:       make(map[chainhash.Hash]int32),
		ntfns:         make(chan interface{}),
		rescans:       make(chan rescanCall, 16),
		rescanResults: make(chan error, 16),
		sent:          make(chan chainhash.Hash, 16),
		backEndCalls:  make(chan struct{}, 64),
		stopped:       make(chan struct{}),
	}
	for h := int32(0); h <= rescanTestTip; h++ {
		c.heights[rescanTestHash(params, h)] = h
	}
	return c
}

func (c *rescanChainClient) record(event string) {
	c.mu.Lock()
	c.events = append(c.events, event)
	c.mu.Unlock()
}

func (c *rescanChainClient) eventLog() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return slices.Clone(c.events)
}

func (c *rescanChainClient) Stop() {
	c.stopOnce.Do(func() { close(c.stopped) })
}

func (c *rescanChainClient) GetBestBlock() (*chainhash.Hash, int32, error) {
	hash := rescanTestHash(c.params, rescanTestTip)
	return &hash, rescanTestTip, nil
}

func (c *rescanChainClient) GetBlockHash(height int64) (*chainhash.Hash, error) {
	if height < 0 || height > rescanTestTip {
		return nil, fmt.Errorf("no block at height %d", height)
	}
	c.record(fmt.Sprintf("hash %d", height))
	hash := rescanTestHash(c.params, int32(height))
	return &hash, nil
}

func (c *rescanChainClient) GetBlockHeader(hash *chainhash.Hash) (*wire.BlockHeader, error) {
	height, ok := c.heights[*hash]
	if !ok {
		return nil, fmt.Errorf("unknown block %v", hash)
	}
	return &wire.BlockHeader{PrevBlock: rescanTestHash(c.params, height-1), Timestamp: rescanTestStamp(c.params, height).Timestamp}, nil
}

func (c *rescanChainClient) Rescan(start *chainhash.Hash, addrs []btcutil.Address,
	outpoints map[wire.OutPoint]btcutil.Address) error {

	c.record("rescan start")
	c.rescans <- rescanCall{start: *start, addrs: addrs, outpoints: outpoints}

	var err error
	select {
	case err = <-c.rescanResults:
	case <-c.stopped:
		err = errRescanTestShutdown
	}
	c.record("rescan return")
	return err
}

func (c *rescanChainClient) Notifications() <-chan interface{} {
	return c.ntfns
}

func (c *rescanChainClient) SendRawTransaction(tx *wire.MsgTx) (*chainhash.Hash, error) {
	hash := tx.TxHash()
	c.sent <- hash
	return &hash, nil
}

func (c *rescanChainClient) BackEnd() string {
	c.backEndCalls <- struct{}{}
	return c.backEnd
}

// notify hands n to handleChainNotifications. Since ntfns is unbuffered, the notification sent before n has been
// fully processed when notify returns.
func (c *rescanChainClient) notify(t *testing.T, n interface{}) {
	t.Helper()
	select {
	case c.ntfns <- n:
	case <-time.After(rescanTestTimeout):
		require.FailNow(t, "handleChainNotifications did not take the notification", "%T", n)
	}
}

// rescanBarrier is a notification handleChainNotifications ignores. Sending one waits for the notification before
// it to be processed.
type rescanBarrier struct{}

func (c *rescanChainClient) barrier(t *testing.T) {
	t.Helper()
	c.notify(t, rescanBarrier{})
}

func receive[T any](t *testing.T, ch <-chan T, what string) T {
	t.Helper()
	select {
	case v := <-ch:
		return v
	case <-time.After(rescanTestTimeout):
		require.FailNow(t, "timed out waiting for "+what)
	}
	panic("unreachable")
}

// rescanTestWallet is a simnet wallet synced to rescanTestSyncedHeight of the test chain, with one confirmed
// credit and one unmined transaction, and with no chain client attached.
type rescanTestWallet struct {
	*Wallet

	fundingAddr btcutil.Address
	fundingOp   wire.OutPoint
	unminedTx   chainhash.Hash
}

func newRescanTestWallet(t *testing.T) *rescanTestWallet {
	t.Helper()

	// Simnet skips waiting for the backend to consider itself current.
	w := testWalletWithParams(t, &chaincfg.SimNetParams)
	params := w.ChainParams()

	// Derive the funding address while testWallet's placeholder chain client is attached, then detach it so the
	// test can hand its own client to SynchronizeRPC.
	addr, err := w.CurrentAddress(0)
	require.NoError(t, err)
	w.chainClientLock.Lock()
	w.chainClient = nil
	w.chainClientLock.Unlock()

	// No recovery pass: the rescan is the only scan these tests drive.
	w.recoveryWindow = 0

	pkScript, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)
	fundingTx := &wire.MsgTx{
		TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Index: 1}}},
		TxOut: []*wire.TxOut{wire.NewTxOut(100_000, pkScript)},
	}
	unminedTx := &wire.MsgTx{
		TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Index: 2}}},
		TxOut: []*wire.TxOut{wire.NewTxOut(50_000, pkScript)},
	}

	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		addrmgrNs := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		txmgrNs := tx.ReadWriteBucket(wtxmgrNamespaceKey)

		genesis := rescanTestStamp(params, 0)
		if err := w.Manager.SetSyncedTo(addrmgrNs, &genesis); err != nil {
			return err
		}
		if err := w.Manager.SetBirthdayBlock(addrmgrNs, genesis, true); err != nil {
			return err
		}
		for h := int32(1); h <= rescanTestSyncedHeight; h++ {
			stamp := rescanTestStamp(params, h)
			if err := w.Manager.SetSyncedTo(addrmgrNs, &stamp); err != nil {
				return err
			}
		}

		fundingStamp := rescanTestStamp(params, rescanTestFundingHeight)
		block := &wtxmgr.BlockMeta{
			Block: wtxmgr.Block{Hash: fundingStamp.Hash, Height: fundingStamp.Height},
			Time:  fundingStamp.Timestamp,
		}
		rec, err := wtxmgr.NewTxRecordFromMsgTx(fundingTx, time.Now())
		if err != nil {
			return err
		}
		if err := w.TxStore.InsertTx(txmgrNs, rec, block); err != nil {
			return err
		}
		if err := w.TxStore.AddCredit(txmgrNs, rec, block, 0, false); err != nil {
			return err
		}

		rec, err = wtxmgr.NewTxRecordFromMsgTx(unminedTx, time.Now())
		if err != nil {
			return err
		}
		return w.TxStore.InsertTx(txmgrNs, rec, nil)
	})
	require.NoError(t, err)

	t.Cleanup(func() {
		w.Stop()
		waitForShutdown(t, w)
	})

	return &rescanTestWallet{
		Wallet:      w,
		fundingAddr: addr,
		fundingOp:   wire.OutPoint{Hash: fundingTx.TxHash(), Index: 0},
		unminedTx:   unminedTx.TxHash(),
	}
}

func waitForShutdown(t *testing.T, w *Wallet) {
	t.Helper()
	done := make(chan struct{})
	go func() {
		w.WaitForShutdown()
		close(done)
	}()
	receive(t, done, "WaitForShutdown to return")
}

func (w *rescanTestWallet) syncedTo() waddrmgr.BlockStamp {
	return w.Manager.SyncedTo()
}

// startSync attaches c and delivers ClientConnected, then waits for the rescan request it leads to.
func (w *rescanTestWallet) startSync(t *testing.T, c *rescanChainClient) rescanCall {
	t.Helper()
	w.SynchronizeRPC(c)
	c.notify(t, chain.ClientConnected{})
	return receive(t, c.rescans, "the rescan request")
}

// syncFully runs a whole sync: the rescan returns nil and its RescanFinished notification is processed.
func (w *rescanTestWallet) syncFully(t *testing.T, c *rescanChainClient) {
	t.Helper()
	w.startSync(t, c)
	c.rescanResults <- nil
	c.notify(t, &chain.RescanFinished{
		Hash: ptrTo(rescanTestHash(w.ChainParams(), rescanTestTip)), Height: rescanTestTip,
	})
	c.barrier(t)
}

func ptrTo[T any](v T) *T {
	return &v
}

// relevantActiveAddresses lists what the wallet should ask a rescan to watch.
func relevantActiveAddresses(t *testing.T, w *Wallet) []string {
	t.Helper()
	var addrs []string
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		return w.Manager.ForEachActiveAddress(ns, func(addr btcutil.Address) error {
			addrs = append(addrs, addr.EncodeAddress())
			return nil
		})
	})
	require.NoError(t, err)
	slices.Sort(addrs)
	return addrs
}

func encodeAddrs(addrs []btcutil.Address) []string {
	s := make([]string, 0, len(addrs))
	for _, addr := range addrs {
		s = append(s, addr.EncodeAddress())
	}
	slices.Sort(s)
	return s
}

// TestSyncWithChainRescanRequest checks the one rescan request a sync makes: it starts at the manager's sync tip and
// watches the active addresses and the unspent outputs, each mapped to the address it pays.
func TestSyncWithChainRescanRequest(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams(), "pearld")
	w.chainClientLock.Lock()
	w.chainClient = c
	w.chainClientLock.Unlock()

	birthday := rescanTestStamp(w.ChainParams(), 0)
	c.rescanResults <- nil
	require.NoError(t, w.syncWithChain(&birthday))

	call := receive(t, c.rescans, "the rescan request")
	assert.Empty(t, c.rescans, "syncWithChain made more than one rescan request")
	assert.Equal(t, rescanTestHash(w.ChainParams(), rescanTestSyncedHeight), call.start)

	wantAddrs := relevantActiveAddresses(t, w.Wallet)
	assert.Contains(t, wantAddrs, w.fundingAddr.EncodeAddress())
	assert.Equal(t, wantAddrs, encodeAddrs(call.addrs))

	require.Len(t, call.outpoints, 1)
	require.Contains(t, call.outpoints, w.fundingOp)
	assert.Equal(t, w.fundingAddr.EncodeAddress(), call.outpoints[w.fundingOp].EncodeAddress())

	// The request returned before syncWithChain did.
	assert.Equal(t, "rescan return", c.eventLog()[len(c.eventLog())-1])
}

// TestSyncRetriesAfterRescanError checks that the notification loop retries a sync whose rescan request failed, with
// the same request.
func TestSyncRetriesAfterRescanError(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams(), "pearld")

	first := w.startSync(t, c)
	c.rescanResults <- errRescanTest

	second := receive(t, c.rescans, "the retried rescan request")
	assert.Equal(t, first.start, second.start)
	assert.Equal(t, encodeAddrs(first.addrs), encodeAddrs(second.addrs))
	assert.Equal(t, first.outpoints, second.outpoints)
	c.rescanResults <- nil

	// The loop is back to reading notifications.
	c.barrier(t)
	assert.Empty(t, c.rescans)
}

// TestQuitDuringRescan closes the wallet's quit channel while a rescan request is in flight, without stopping the
// chain client. The request is not abandoned: shutdown completes once it returns, and the failed sync is not retried
// but ends the notification loop with ErrWalletShuttingDown.
func TestQuitDuringRescan(t *testing.T) {
	logs := captureLog(t)
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams(), "pearld")
	w.startSync(t, c)

	w.quitMu.Lock()
	close(w.quit)
	w.quitMu.Unlock()

	done := make(chan struct{})
	go func() {
		w.WaitForShutdown()
		close(done)
	}()

	c.rescanResults <- errRescanTest
	receive(t, done, "WaitForShutdown to return")

	assert.Empty(t, c.rescans, "the sync was retried after quit")
	assert.Equal(t, "rescan return", c.eventLog()[len(c.eventLog())-1])
	assert.Contains(t, logs.String(), "Stopped waiting for wallet sync due to error: "+ErrWalletShuttingDown.Error())
}

// TestStopDuringRescan stops the wallet while a rescan request is in flight. Stopping the chain client fails the
// request, and WaitForShutdown returns with every wallet goroutine done.
func TestStopDuringRescan(t *testing.T) {
	logs := captureLog(t)
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams(), "pearld")
	w.startSync(t, c)

	w.Stop()
	waitForShutdown(t, w.Wallet)

	assert.Equal(t, "rescan return", c.eventLog()[len(c.eventLog())-1])
	assert.Empty(t, c.rescans, "the sync was retried after Stop")
	assert.Contains(t, logs.String(), "Stopped waiting for wallet sync due to error: "+ErrWalletShuttingDown.Error())
}

// TestRescanProgressNotification checks that RescanProgress records the block hashes up to its height and leaves the
// wallet marked as not synced.
func TestRescanProgressNotification(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams(), "pearld")
	w.startSync(t, c)
	c.rescanResults <- nil

	c.notify(t, &chain.RescanProgress{Hash: rescanTestHash(w.ChainParams(), 6), Height: 6})
	c.barrier(t)

	assert.Equal(t, rescanTestStamp(w.ChainParams(), 6), w.syncedTo())
	assert.False(t, w.ChainSynced())
}

// TestRescanFinishedNotification checks that RescanFinished records the block hashes up to its height, marks the
// wallet synced, and resends unmined transactions to a full node but not to an SPV backend.
func TestRescanFinishedNotification(t *testing.T) {
	for _, backEnd := range []string{"pearld", "neutrino"} {
		t.Run(backEnd, func(t *testing.T) {
			w := newRescanTestWallet(t)
			c := newRescanChainClient(w.ChainParams(), backEnd)
			w.startSync(t, c)
			// syncWithChain asks for the backend once, to decide on a Neutrino recovery.
			receive(t, c.backEndCalls, "syncWithChain's backend check")
			c.rescanResults <- nil
			assert.False(t, w.ChainSynced())

			c.notify(t, &chain.RescanFinished{
				Hash: ptrTo(rescanTestHash(w.ChainParams(), rescanTestTip)), Height: rescanTestTip,
			})
			c.barrier(t)

			assert.Equal(t, rescanTestStamp(w.ChainParams(), rescanTestTip), w.syncedTo())
			assert.True(t, w.ChainSynced())

			if backEnd == "neutrino" {
				// The resend checks the backend and stops there.
				receive(t, c.backEndCalls, "the resend's backend check")
				assert.Empty(t, c.sent, "unmined transactions were resent to an SPV backend")
				return
			}
			assert.Equal(t, w.unminedTx, receive(t, c.sent, "the resent unmined transaction"))
		})
	}
}

// TestRescanFinishedWithoutRescan sends a second RescanFinished after the sync's rescan has finished, as pearld would
// for a rescan requested through the RPC passthrough. It is handled like the first: block hashes are recorded, the
// wallet stays synced, and unmined transactions are resent again.
func TestRescanFinishedWithoutRescan(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams(), "pearld")
	w.syncFully(t, c)
	assert.Equal(t, w.unminedTx, receive(t, c.sent, "the first resend"))

	c.notify(t, &chain.RescanFinished{
		Hash: ptrTo(rescanTestHash(w.ChainParams(), rescanTestTip)), Height: rescanTestTip,
	})
	c.barrier(t)

	assert.True(t, w.ChainSynced())
	assert.Equal(t, w.unminedTx, receive(t, c.sent, "the second resend"))
	assert.Empty(t, c.rescans)
}

// TestRescanNotificationsWaitForRescan queues notifications while the rescan request is in flight. They are handled
// only after the request returns, in the order they were sent, and a BlockConnected ahead of the recorded hashes
// before RescanFinished is skipped as a block seen while rescanning.
func TestRescanNotificationsWaitForRescan(t *testing.T) {
	logs := captureLog(t)
	w := newRescanTestWallet(t)
	params := w.ChainParams()
	c := newRescanChainClient(params, "neutrino")
	w.startSync(t, c)

	ntfns := []interface{}{
		&chain.RescanProgress{Hash: rescanTestHash(params, 5), Height: 5},
		chain.BlockConnected{
			Block: wtxmgr.Block{Hash: rescanTestHash(params, 8), Height: 8},
			Time:  rescanTestStamp(params, 8).Timestamp,
		},
		&chain.RescanFinished{Hash: ptrTo(rescanTestHash(params, rescanTestTip)), Height: rescanTestTip},
		rescanBarrier{},
	}
	sent := make(chan struct{})
	go func() {
		defer close(sent)
		for _, n := range ntfns {
			select {
			case c.ntfns <- n:
			case <-time.After(rescanTestTimeout):
				return
			}
		}
	}()

	c.rescanResults <- nil
	receive(t, sent, "the queued notifications to be taken")

	// Every hash the catch-up fetched was fetched after the rescan request returned.
	events := c.eventLog()
	returned := slices.Index(events, "rescan return")
	require.NotEqual(t, -1, returned)
	for i, event := range events {
		if strings.HasPrefix(event, "hash ") && i < returned {
			height := strings.TrimPrefix(event, "hash ")
			if height != "0" && height != fmt.Sprint(rescanTestSyncedHeight) &&
				height != fmt.Sprint(rescanTestFundingHeight) {

				assert.Fail(t, "block hash fetched before the rescan request returned", "height %s: %v", height, events)
			}
		}
	}

	assert.Equal(t, rescanTestStamp(params, rescanTestTip), w.syncedTo())
	assert.True(t, w.ChainSynced())

	out := logs.String()
	progress := strings.Index(out, "Rescanned through block ")
	skipped := strings.Index(out, "Received block connected notification for height 8 while rescanning")
	finished := strings.Index(out, "Finished rescan (synced to block ")
	require.NotEqual(t, -1, progress, out)
	require.NotEqual(t, -1, skipped, out)
	require.NotEqual(t, -1, finished, out)
	assert.Less(t, progress, skipped)
	assert.Less(t, skipped, finished)
	assert.NotContains(t, out, "Unable to process chain backend block connected notification")
}

// TestStopStartResync stops and restarts the wallet as the daemon does when its chain client goes away, then attaches
// a new client. Its ClientConnected starts a new sync whose rescan request goes to the new client.
func TestStopStartResync(t *testing.T) {
	w := newRescanTestWallet(t)
	first := newRescanChainClient(w.ChainParams(), "pearld")
	w.syncFully(t, first)

	w.SetChainSynced(false)
	w.Stop()
	waitForShutdown(t, w.Wallet)
	w.Start()

	second := newRescanChainClient(w.ChainParams(), "pearld")
	call := w.startSync(t, second)
	assert.Equal(t, rescanTestHash(w.ChainParams(), rescanTestTip), call.start)
	second.rescanResults <- nil
	second.notify(t, &chain.RescanFinished{
		Hash: ptrTo(rescanTestHash(w.ChainParams(), rescanTestTip)), Height: rescanTestTip,
	})
	second.barrier(t)

	assert.True(t, w.ChainSynced())
	assert.Empty(t, first.rescans, "the old client received a rescan request after the restart")
}

func TestReconnectClearsSynced(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams(), "pearld")
	w.startSync(t, c)
	c.rescanResults <- nil
	c.notify(t, &chain.RescanFinished{Hash: ptrTo(rescanTestHash(w.ChainParams(), rescanTestTip)), Height: rescanTestTip})
	c.barrier(t)
	require.True(t, w.ChainSynced())
	c.notify(t, chain.ClientConnected{})
	receive(t, c.rescans, "second rescan")
	require.False(t, w.ChainSynced(), "rescan in progress")
}

type stalledRecoveryClient struct {
	*rescanChainClient
	entered chan struct{}
	release chan struct{}
}

func (c *stalledRecoveryClient) GetBlockHash(h int64) (*chainhash.Hash, error) {
	if h == rescanTestSyncedHeight+1 {
		close(c.entered)
		select {
		case <-c.release:
		case <-c.stopped:
		}
		return nil, errRescanTestShutdown
	}
	return c.rescanChainClient.GetBlockHash(h)
}

func TestStopInterruptsRecoveryRPC(t *testing.T) {
	w := newRescanTestWallet(t)
	w.recoveryWindow = 1
	c := &stalledRecoveryClient{newRescanChainClient(w.ChainParams(), "pearld"), make(chan struct{}), make(chan struct{})}
	w.SynchronizeRPC(c)
	c.notify(t, chain.ClientConnected{})
	receive(t, c.entered, "backend request")
	// A timed unlock must be able to expire while a backend request is
	// stalled. Only stopping the wallet needs to interrupt recovery.
	locked := make(chan struct{})
	go func() { w.Lock(); close(locked) }()
	select {
	case <-locked:
		require.True(t, w.Locked())
	case <-time.After(time.Second):
		t.Error("wallet lock waited for a recovery RPC")
	}
	stopped := make(chan struct{})
	go func() { w.Stop(); close(stopped) }()
	select {
	case <-stopped:
	case <-time.After(500 * time.Millisecond):
		t.Errorf("Stop did not reach client.Stop while recovery was waiting on its response")
		close(c.release)
		receive(t, stopped, "Stop")
	}
}
