package wallet

import (
	"bytes"
	"errors"
	"fmt"
	"slices"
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
	testLogSink = &switchWriter{}
	testLogger  = btclog.NewBackend(testLogSink).Logger("WLLT")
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
	outpoints map[wire.OutPoint][]byte
	returned  chan error
}

// rescanChainClient is the plain mock backend extended with a fixed chain, a notification channel the test drives,
// and a Rescan that reports each request and blocks until the test supplies its result. Stop makes a blocked Rescan
// return an error.
type rescanChainClient struct {
	mockChainClient

	params *chaincfg.Params

	heights map[chainhash.Hash]int32

	// ntfns is unbuffered: a send completes only once handleChainNotifications has finished with the previous
	// notification and received this one.
	ntfns chan any

	rescans       chan rescanCall
	rescanResults chan error
	sent          chan chainhash.Hash

	stopOnce sync.Once
	stopped  chan struct{}
}

var _ chain.Interface = (*rescanChainClient)(nil)

func newRescanChainClient(params *chaincfg.Params) *rescanChainClient {
	c := &rescanChainClient{
		params: params,

		heights:       make(map[chainhash.Hash]int32),
		ntfns:         make(chan any),
		rescans:       make(chan rescanCall, 16),
		rescanResults: make(chan error, 16),
		sent:          make(chan chainhash.Hash, 16),

		stopped: make(chan struct{}),
	}
	for h := int32(0); h <= rescanTestTip; h++ {
		c.heights[rescanTestHash(params, h)] = h
	}
	return c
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
	hash := rescanTestHash(c.params, int32(height))
	return &hash, nil
}

func (c *rescanChainClient) GetBlockHeader(hash *chainhash.Hash) (*wire.BlockHeader, error) {
	height, ok := c.heights[*hash]
	if !ok {
		return nil, fmt.Errorf("unknown block %v", hash)
	}
	return &wire.BlockHeader{
		PrevBlock: rescanTestHash(c.params, height-1),
		Timestamp: rescanTestStamp(c.params, height).Timestamp,
	}, nil
}

func (c *rescanChainClient) Rescan(start *chainhash.Hash, addrs []btcutil.Address,
	outpoints map[wire.OutPoint][]byte) error {

	returned := make(chan error, 1)
	c.rescans <- rescanCall{start: *start, addrs: addrs, outpoints: outpoints, returned: returned}

	var err error
	select {
	case err = <-c.rescanResults:
	case <-c.stopped:
		err = errRescanTestShutdown
	}
	returned <- err
	return err
}

func (c *rescanChainClient) Notifications() <-chan any {
	return c.ntfns
}

func (c *rescanChainClient) SendRawTransaction(tx *wire.MsgTx) (*chainhash.Hash, error) {
	hash := tx.TxHash()
	c.sent <- hash
	return &hash, nil
}

// notify hands n to handleChainNotifications. Since ntfns is unbuffered, the notification sent before n has been
// fully processed when notify returns.
func (c *rescanChainClient) notify(t *testing.T, n any) {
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

	w := testWalletWithParams(t, &chaincfg.SimNetParams)
	params := w.ChainParams()

	// Derive the funding address while testWallet's placeholder chain client is attached, then detach it so the
	// test can hand its own client to Synchronize.
	addr, err := receiveAddress(w, 0)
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
	w.Synchronize(c)
	c.notify(t, chain.ClientConnected{})
	return receive(t, c.rescans, "the rescan request")
}

func (c *rescanChainClient) connect(t *testing.T, height int32) {
	t.Helper()
	stamp := rescanTestStamp(c.params, height)
	c.notify(t, chain.FilteredBlockConnected{
		PrevHash: rescanTestHash(c.params, height-1),
		Block: &wtxmgr.BlockMeta{
			Block: wtxmgr.Block{Height: height, Hash: stamp.Hash},
			Time:  stamp.Timestamp,
		},
	})
}

// syncFully drives the rescan through processing its completion notification.
func (w *rescanTestWallet) syncFully(t *testing.T, c *rescanChainClient) {
	t.Helper()
	w.startSync(t, c)
	c.rescanResults <- nil
	for h := int32(rescanTestSyncedHeight + 1); h <= rescanTestTip; h++ {
		c.connect(t, h)
	}
	c.notify(t, &chain.RescanFinished{
		Hash: new(rescanTestHash(w.ChainParams(), rescanTestTip)), Height: rescanTestTip,
	})
	c.barrier(t)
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
	c := newRescanChainClient(w.ChainParams())
	w.chainClientLock.Lock()
	w.chainClient = c
	w.chainClientLock.Unlock()

	birthday := rescanTestStamp(w.ChainParams(), 0)
	c.rescanResults <- nil
	require.NoError(t, w.syncWithChain(&birthday, nil))

	call := receive(t, c.rescans, "the rescan request")
	assert.Empty(t, c.rescans, "syncWithChain made more than one rescan request")
	assert.Equal(t, rescanTestHash(w.ChainParams(), rescanTestSyncedHeight), call.start)

	wantAddrs := relevantActiveAddresses(t, w.Wallet)
	assert.Contains(t, wantAddrs, w.fundingAddr.EncodeAddress())
	assert.Equal(t, wantAddrs, encodeAddrs(call.addrs))

	require.Len(t, call.outpoints, 1)
	require.Contains(t, call.outpoints, w.fundingOp)
	script, err := txscript.PayToAddrScript(w.fundingAddr)
	require.NoError(t, err)
	assert.Equal(t, script, call.outpoints[w.fundingOp])

	// The request returned before syncWithChain did.
	require.Len(t, call.returned, 1)
	require.NoError(t, <-call.returned)
}

type liveRecoveryClient struct {
	*rescanChainClient
	tip    int32
	blocks map[int32]*wire.MsgBlock
}

func (c *liveRecoveryClient) GetBestBlock() (*chainhash.Hash, int32, error) {
	return new(rescanTestHash(c.params, c.tip)), c.tip, nil
}

func (c *liveRecoveryClient) SyncProgress() (*chain.SyncProgress, error) {
	return readyAt(c.tip, rescanTestHash(c.params, c.tip)), nil
}

func (c *liveRecoveryClient) FilterBlocks(req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
	for i, b := range req.Blocks {
		if block := c.blocks[b.Height]; block != nil && req.Matches(block.Transactions[0]) {
			return &chain.FilterBlocksResponse{BatchIndex: uint32(i), Block: block}, nil
		}
	}
	return nil, nil
}

type liveWindowCase struct {
	name                     string
	issued, first, other     uint32
	earlier, reopen, pending bool
}

func TestLiveRecoveryWindow(t *testing.T) {
	for _, tc := range []liveWindowCase{
		{name: "restored"},
		{name: "issued after sync", issued: 1},
		{name: "issued beyond window", issued: 3},
		{name: "earlier receipt", issued: 1, earlier: true},
		{name: "unissued match after issuance", issued: 1, first: 2, other: 3, earlier: true},
		{name: "unissued match after restart", issued: 1, first: 2, other: 3, earlier: true, reopen: true},
		{name: "pending payment", issued: 1, earlier: true, pending: true},
		{name: "pending after restart", issued: 1, earlier: true, reopen: true, pending: true},
		{name: "pending beyond window", issued: 3, earlier: true, pending: true},
		{name: "restart between blocks", issued: 1, earlier: true, reopen: true},
	} {
		t.Run(tc.name, func(t *testing.T) { testLiveRecoveryWindow(t, tc) })
	}
}

func testLiveRecoveryWindow(t *testing.T, tc liveWindowCase) {
	w := newRescanTestWallet(t)
	w.recoveryWindow = 2
	index := max(tc.first, tc.issued)
	if index == 0 {
		index = w.recoveryWindow
	}
	nextIndex := tc.other
	if nextIndex == 0 {
		nextIndex = index + w.recoveryWindow
	}
	w.Lock()
	var first, next btcutil.Address
	require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		for i, to := range map[uint32]*btcutil.Address{index: &first, nextIndex: &next} {
			addr, err := w.Manager.ScopedKeyManager().DeriveFromKeyPath(ns, waddrmgr.DerivationPath{Index: i})
			if err != nil {
				return err
			}
			*to = addr.Address()
		}
		return nil
	}))
	payment := recoveryTransaction(t, first)
	later := recoveryTransaction(t, next)
	later.TxIn[0].PreviousOutPoint.Index++
	txs := []*wire.MsgTx{payment, later}
	c := &liveRecoveryClient{newRescanChainClient(w.ChainParams()), rescanTestSyncedHeight,
		map[int32]*wire.MsgBlock{rescanTestSyncedHeight + 1: {Transactions: txs}}}
	w.Synchronize(c)
	c.rescanResults <- nil
	c.notify(t, chain.ClientConnected{})
	c.barrier(t)
	initial := receive(t, c.rescans, "initial live watches")
	require.Equal(t, index <= w.recoveryWindow, slices.Contains(encodeAddrs(initial.addrs), first.EncodeAddress()))
	require.NotContains(t, encodeAddrs(initial.addrs), next.EncodeAddress())
	_, err := w.AddressInfo(first)
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound))
	for i := range tc.issued {
		fresh, err := w.NewAddress(0)
		require.NoError(t, err)
		if i+1 == index {
			require.Equal(t, first.EncodeAddress(), fresh.EncodeAddress())
		}
	}
	// The old filter matches only the payment to first. The other receipt
	// can be in the same block or hidden in an already committed block.
	if tc.earlier {
		c.tip++
		c.blocks[c.tip] = &wire.MsgBlock{Transactions: txs[1:]}
		c.blocks[c.tip+1] = &wire.MsgBlock{Transactions: txs[:1]}
		c.connect(t, c.tip)
		c.barrier(t)
		require.Equal(t, c.tip, w.SyncedTo().Height)
	}
	if tc.pending {
		// Local change and self-payments mark an address used before
		// confirmation. Its first block can still expose an earlier receipt.
		rec, err := wtxmgr.NewTxRecordFromMsgTx(payment, time.Now())
		require.NoError(t, err)
		require.NoError(t, walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			_, err := w.addRelevantTx(tx, rec, nil, nil)
			return err
		}))
	}
	c.tip++
	if tc.reopen {
		reopened := reopenSnapshot(t, w.Wallet)
		reopened.recoveryWindow = w.recoveryWindow
		reopened.chainClient = c
		c.rescanResults <- nil
		birthday := rescanTestStamp(c.params, 0)
		require.NoError(t, reopened.syncWithChain(&birthday, nil))
		require.Equal(t, c.tip, reopened.SyncedTo().Height)
		for _, tx := range txs {
			require.True(t, hasStoredCredit(t, reopened, wire.OutPoint{Hash: tx.TxHash()}))
		}
		return
	}
	b := rescanTestStamp(c.params, c.tip)
	rec, err := wtxmgr.NewTxRecordFromMsgTx(payment, b.Timestamp)
	require.NoError(t, err)
	c.rescanResults <- nil
	c.notify(t, chain.FilteredBlockConnected{PrevHash: rescanTestHash(c.params, c.tip-1),
		Block:       &wtxmgr.BlockMeta{Block: wtxmgr.Block{Height: b.Height, Hash: b.Hash}, Time: b.Timestamp},
		RelevantTxs: []*wtxmgr.TxRecord{rec}})
	c.barrier(t)
	updated := receive(t, c.rescans, "expanded watches")
	require.Equal(t, b.Hash, updated.start)
	require.True(t, w.Locked())
	for _, tx := range txs {
		op := wire.OutPoint{Hash: tx.TxHash()}
		require.Contains(t, updated.outpoints, op)
		require.True(t, hasStoredCredit(t, w.Wallet, op))
	}
	if tc.issued > 0 {
		reopened := reopenSnapshot(t, w.Wallet)
		for _, tx := range txs {
			require.True(t, hasStoredCredit(t, reopened, wire.OutPoint{Hash: tx.TxHash()}))
		}
		return
	}

	// Detached receipts become pending. On reattachment, recheck their
	// history just as for a pending self-payment, without relaying them.
	c.tip--
	c.rescanResults <- nil
	meta := wtxmgr.BlockMeta{Block: wtxmgr.Block{Height: b.Height, Hash: b.Hash}, Time: b.Timestamp}
	c.notify(t, chain.BlockDisconnected(meta))
	c.barrier(t)
	back := receive(t, c.rescans, "watches after rollback")
	require.Equal(t, initial.start, back.start)
	require.Contains(t, encodeAddrs(back.addrs), next.EncodeAddress())
	c.tip++
	c.rescanResults <- nil
	second, err := wtxmgr.NewTxRecordFromMsgTx(later, b.Timestamp)
	require.NoError(t, err)
	c.notify(t, chain.FilteredBlockConnected{PrevHash: initial.start, Block: &meta,
		RelevantTxs: []*wtxmgr.TxRecord{rec, second}})
	c.barrier(t)
	reattached := receive(t, c.rescans, "watches after reattachment")
	require.Equal(t, b.Hash, reattached.start)
	require.Equal(t, b.Hash, w.SyncedTo().Hash)
	require.Equal(t, b.Height, txDetails(t, w.Wallet, second.Hash).Block.Height)
	require.Empty(t, c.rescans)
	require.Empty(t, c.sent)

	// A fresh process must be able to sign with both discovered keys.
	reopened := reopenSnapshot(t, w.Wallet)
	require.NoError(t, reopened.Unlock([]byte("world"), 0))
	spend, err := reopened.createTx(externalTaprootOutput(t, 250_000), 1)
	require.NoError(t, err)
	var spent []wire.OutPoint
	for _, input := range spend.Tx.TxIn {
		require.NotEmpty(t, input.DecodeWitness())
		spent = append(spent, input.PreviousOutPoint)
	}
	require.Contains(t, spent, wire.OutPoint{Hash: payment.TxHash()})
	require.Contains(t, spent, wire.OutPoint{Hash: later.TxHash()})
}

// TestSyncRetriesAfterRescanError checks that the notification loop retries a sync whose rescan request failed, with
// the same request.
func TestSyncRetriesAfterRescanError(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams())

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

func TestRetryResumesFirstSync(t *testing.T) {
	w := testWalletWithParams(t, &chaincfg.SimNetParams)
	t.Cleanup(func() {
		w.Stop()
		waitForShutdown(t, w)
	})
	w.chainClient = nil
	w.recoveryWindow = 0
	c := newRescanChainClient(w.ChainParams())
	w.Synchronize(c)
	c.notify(t, chain.ClientConnected{})
	first := receive(t, c.rescans, "first rescan")
	require.Greater(t, c.heights[first.start], int32(1))
	c.rescanResults <- errRescanTest
	retry := receive(t, c.rescans, "retry from persisted birthday checkpoint")
	require.Equal(t, first.start, retry.start)
	c.rescanResults <- nil
	c.barrier(t)
}

// Quitting without stopping the client waits for the in-flight request and skips retries.
func TestQuitDuringRescan(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams())
	call := w.startSync(t, c)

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
	require.Len(t, call.returned, 1)
	require.ErrorIs(t, <-call.returned, errRescanTest)
}

// TestStopDuringRescan stops the wallet while a rescan request is in flight. Stopping the chain client fails the
// request, and WaitForShutdown returns with every wallet goroutine done.
func TestStopDuringRescan(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams())
	call := w.startSync(t, c)

	w.Stop()
	waitForShutdown(t, w.Wallet)

	require.Len(t, call.returned, 1)
	require.ErrorIs(t, <-call.returned, errRescanTestShutdown)
	assert.Empty(t, c.rescans, "the sync was retried after Stop")
}

func TestRescanNeverPublishes(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams())
	w.syncFully(t, c)
	c.notify(t, &chain.RescanFinished{Hash: new(rescanTestHash(w.ChainParams(), rescanTestTip)), Height: rescanTestTip})
	c.barrier(t)
	assert.True(t, w.ChainSynced())
	assert.Empty(t, c.sent)
	assert.Empty(t, c.rescans)
}

// TestStopStartResync stops and restarts the wallet as the daemon does when its chain client goes away, then attaches
// a new client. Its ClientConnected starts a new sync whose rescan request goes to the new client.
func TestStopStartResync(t *testing.T) {
	w := newRescanTestWallet(t)
	first := newRescanChainClient(w.ChainParams())
	w.syncFully(t, first)

	w.SetChainSynced(false)
	w.Stop()
	waitForShutdown(t, w.Wallet)
	w.Start()

	second := newRescanChainClient(w.ChainParams())
	call := w.startSync(t, second)
	assert.Equal(t, rescanTestHash(w.ChainParams(), rescanTestTip), call.start)
	second.rescanResults <- nil
	second.notify(t, &chain.RescanFinished{
		Hash: new(rescanTestHash(w.ChainParams(), rescanTestTip)), Height: rescanTestTip,
	})
	second.barrier(t)

	assert.True(t, w.ChainSynced())
	assert.Empty(t, first.rescans, "the old client received a rescan request after the restart")
}

func TestDisconnectRestoresSpentWatch(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams())
	w.syncFully(t, c)
	spend := &wire.MsgTx{
		TxIn:  []*wire.TxIn{{PreviousOutPoint: w.fundingOp}},
		TxOut: []*wire.TxOut{wire.NewTxOut(99_000, []byte{txscript.OP_TRUE})},
	}
	rec, err := wtxmgr.NewTxRecordFromMsgTx(spend, time.Now())
	require.NoError(t, err)
	tip := w.syncedTo()
	block := wtxmgr.BlockMeta{Block: wtxmgr.Block{Height: tip.Height + 1, Hash: chainhash.Hash{42}}}
	c.notify(t, chain.FilteredBlockConnected{PrevHash: tip.Hash, Block: &block, RelevantTxs: []*wtxmgr.TxRecord{rec}})
	c.barrier(t)
	require.Equal(t, block.Hash, w.syncedTo().Hash)
	c.notify(t, chain.BlockDisconnected(block))
	watch := receive(t, c.rescans, "replacement scan after disconnect")
	require.False(t, w.ChainSynced())
	require.Equal(t, tip.Hash, watch.start)
	require.Contains(t, watch.outpoints, w.fundingOp)
	c.rescanResults <- nil
	c.barrier(t)
	require.Empty(t, c.sent)
}

func TestReconnectClearsSynced(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams())
	w.startSync(t, c)
	c.rescanResults <- nil
	for h := int32(rescanTestSyncedHeight + 1); h <= rescanTestTip; h++ {
		c.connect(t, h)
	}
	c.notify(t, &chain.RescanFinished{Hash: new(rescanTestHash(w.ChainParams(), rescanTestTip)), Height: rescanTestTip})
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

func TestStopInterruptsRecoveryRequest(t *testing.T) {
	w := newRescanTestWallet(t)
	w.recoveryWindow = 1
	c := &stalledRecoveryClient{newRescanChainClient(w.ChainParams()), make(chan struct{}), make(chan struct{})}
	w.Synchronize(c)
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
		assert.Fail(t, "wallet lock waited for a recovery request")
	}
	stopped := make(chan struct{})
	go func() { w.Stop(); close(stopped) }()
	select {
	case <-stopped:
	case <-time.After(500 * time.Millisecond):
		assert.Fail(t, "Stop did not interrupt the pending recovery request")
		close(c.release)
		receive(t, stopped, "Stop")
	}
}
