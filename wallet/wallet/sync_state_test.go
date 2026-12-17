package wallet

import (
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

// heldCommitTx is a write transaction whose commit callbacks are held until the test runs them.
type heldCommitTx struct {
	walletdb.ReadWriteTx
	callbacks []func()
}

func (tx *heldCommitTx) OnCommit(f func()) {
	tx.callbacks = append(tx.callbacks, f)
}

// heldCommitBucket is a bucket whose transaction holds its commit callbacks.
type heldCommitBucket struct {
	walletdb.ReadWriteBucket
	tx *heldCommitTx
}

func (b heldCommitBucket) Tx() walletdb.ReadWriteTx {
	return b.tx
}

// setSyncedToHeld commits bs as the manager's sync block with the commit callbacks of the manager held, and returns a
// function that runs them. Until it is called, the wallet is in the state between a commit and its callbacks: the
// database holds bs, and the manager's memory still holds the block it was synced to.
func setSyncedToHeld(t *testing.T, w *Wallet, bs waddrmgr.BlockStamp) (release func()) {
	t.Helper()

	held := &heldCommitTx{}
	require.NoError(t, walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		held.ReadWriteTx = tx
		return w.Manager.SetSyncedTo(heldCommitBucket{tx.ReadWriteBucket(waddrmgrNamespaceKey), held}, &bs)
	}))
	return func() {
		for _, f := range held.callbacks {
			f()
		}
	}
}

// failingHashChainClient is the rescan test backend with GetBlockHash failing once at each of the heights in failAt,
// as a timed out pearld request does.
type failingHashChainClient struct {
	*rescanChainClient

	mu     sync.Mutex
	failAt map[int64]bool
}

func (c *failingHashChainClient) GetBlockHash(height int64) (*chainhash.Hash, error) {
	c.mu.Lock()
	fail := c.failAt[height]
	delete(c.failAt, height)
	c.mu.Unlock()
	if fail {
		return nil, fmt.Errorf("injected GetBlockHash failure at height %d", height)
	}
	return c.rescanChainClient.GetBlockHash(height)
}

// requireSyncedHeight checks that the manager is synced to the given height of the test chain, both in memory and in
// the database.
func (w *rescanTestWallet) requireSyncedHeight(t *testing.T, height int32, stage string) {
	t.Helper()

	want := rescanTestHash(w.ChainParams(), height)
	require.Equal(t, height, w.syncedTo().Height, "%s: height in memory", stage)
	require.Equal(t, want, w.syncedTo().Hash, "%s: hash in memory", stage)

	var stored *waddrmgr.BlockStamp
	require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		var err error
		stored, err = waddrmgr.FetchSyncedTo(tx.ReadBucket(waddrmgrNamespaceKey))
		return err
	}))
	require.Equal(t, height, stored.Height, "%s: height in the database", stage)
	require.Equal(t, want, stored.Hash, "%s: hash in the database", stage)
}

// startSync attaches c and delivers ClientConnected, then waits for the rescan request it leads to.
func (c *failingHashChainClient) startSync(t *testing.T, w *rescanTestWallet) {
	t.Helper()
	w.SynchronizeRPC(c)
	c.notify(t, chain.ClientConnected{})
	receive(t, c.rescans, "the rescan request")
}

// connectTestBlock delivers a BlockConnected notification for a new block at height rescanTestTip+1 and waits for it
// to be processed.
func (w *rescanTestWallet) connectTestBlock(t *testing.T, c *rescanChainClient) {
	t.Helper()

	params := w.ChainParams()
	stamp := rescanTestStamp(params, rescanTestTip+1)
	c.heights[stamp.Hash] = stamp.Height
	block := wtxmgr.Block{Hash: stamp.Hash, Height: stamp.Height}
	c.notify(t, chain.BlockConnected{Block: block, Time: stamp.Timestamp})
	c.barrier(t)
}

// TestRescanCatchUpFailure checks a catch-up of the block hashes after a rescan notification that fails partway: the
// manager stays synced to the block it was synced to, in memory and in the database, the wallet is not marked synced
// to the chain by the notification, and the next catch-up and the next block are recorded.
func TestRescanCatchUpFailure(t *testing.T) {
	t.Run("rescan progress", func(t *testing.T) {
		logs := captureLog(t)
		w := newRescanTestWallet(t)
		params := w.ChainParams()

		// The catch-up to height 8 records heights 4 and 5, then fails at 6 and rolls back.
		c := &failingHashChainClient{
			rescanChainClient: newRescanChainClient(params, "pearld"), failAt: map[int64]bool{6: true},
		}
		c.startSync(t, w)
		c.rescanResults <- nil
		c.notify(t, &chain.RescanProgress{Hash: rescanTestHash(params, 8), Height: 8})
		c.barrier(t)

		w.requireSyncedHeight(t, rescanTestSyncedHeight, "after the failed catch-up")
		require.False(t, w.ChainSynced(), "synced after the failed catch-up")
		require.Contains(t, logs.String(), "Unable to process chain backend rescan progress notification")

		c.notify(t, &chain.RescanFinished{Hash: ptrTo(rescanTestHash(params, rescanTestTip)), Height: rescanTestTip})
		c.barrier(t)
		w.requireSyncedHeight(t, rescanTestTip, "after the rescan finished")
		require.True(t, w.ChainSynced(), "not synced after the rescan finished")

		w.connectTestBlock(t, c.rescanChainClient)
		w.requireSyncedHeight(t, rescanTestTip+1, "after the next block")
	})

	t.Run("rescan finished", func(t *testing.T) {
		logs := captureLog(t)
		w := newRescanTestWallet(t)
		params := w.ChainParams()

		c := &failingHashChainClient{
			rescanChainClient: newRescanChainClient(params, "pearld"), failAt: map[int64]bool{6: true},
		}
		c.startSync(t, w)
		c.rescanResults <- nil
		c.notify(t, &chain.RescanFinished{Hash: ptrTo(rescanTestHash(params, rescanTestTip)), Height: rescanTestTip})

		// After a pause the wallet syncs again by itself, and waits in its second rescan request.
		rescan := receive(t, c.rescans, "the second rescan request")
		w.requireSyncedHeight(t, rescanTestSyncedHeight, "after the failed catch-up")
		require.False(t, w.ChainSynced(), "synced after the failed catch-up")
		require.Contains(t, logs.String(), "Unable to process chain backend rescan finished notification")
		require.NotContains(t, logs.String(), "Finished rescan")
		require.NotContains(t, logs.String(), "Done catching up block hashes")

		require.Empty(t, c.sent, "a failed catch-up must not resend payments")

		// The second sync catches up and the next block is recorded.
		require.Equal(t, rescanTestHash(params, rescanTestSyncedHeight), rescan.start)
		c.rescanResults <- nil
		c.notify(t, &chain.RescanFinished{Hash: ptrTo(rescanTestHash(params, rescanTestTip)), Height: rescanTestTip})
		c.barrier(t)
		w.requireSyncedHeight(t, rescanTestTip, "after the second rescan finished")
		require.True(t, w.ChainSynced(), "not synced after the second rescan finished")
		require.Equal(t, w.unminedTx, receive(t, c.sent, "resend after catch-up"))
		require.Contains(t, logs.String(), "Finished rescan")

		w.connectTestBlock(t, c.rescanChainClient)
		w.requireSyncedHeight(t, rescanTestTip+1, "after the next block")
	})
}

// TestReadersUseCommittedSyncHeight checks that the listings, TotalReceivedForAddr and BlockHeight take the wallet's
// sync height from the database transaction they read, as the balance paths do. The manager's in-memory height moves
// only once a write has committed, so for a moment it is one block behind the rows. A reader that counted from it
// would show one confirmation too few and would not find the newest block.
func TestReadersUseCommittedSyncHeight(t *testing.T) {
	t.Parallel()

	f := newUnspentFixture(t)
	w := f.w
	const nextHeight = unspentFixtureSynced + 1
	next := waddrmgr.BlockStamp{Height: nextHeight, Hash: blockHashAt(nextHeight), Timestamp: time.Unix(1387737310, 0)}
	var tip *fixtureOutput
	for _, out := range f.outputs {
		if out.label == "tip" {
			tip = out
		}
	}
	require.NotNil(t, tip)
	_, addrs, _, err := txscript.ExtractPkScriptAddrs(tip.script, w.chainParams)
	require.NoError(t, err)
	require.Len(t, addrs, 1)

	type answers struct {
		all, page, byAddr []btcjson.ListTransactionsResult
		received          btcutil.Amount
		height            int32
	}
	read := func(t *testing.T) answers {
		t.Helper()

		var a answers
		var err error
		a.all, err = w.ListAllTransactions()
		require.NoError(t, err)
		a.page, err = w.ListTransactions(0, 100)
		require.NoError(t, err)
		a.byAddr, err = w.ListAddressTransactions(map[string]struct{}{string(tip.script): {}})
		require.NoError(t, err)
		// The output mined at the old sync height has two confirmations once the new block is recorded.
		a.received, err = w.TotalReceivedForAddr(addrs[0], 2)
		require.NoError(t, err)
		_, height, err := w.BalanceAndHeight(1)
		require.NoError(t, err)
		require.Equal(t, next.Height, height)
		a.height, err = w.BlockHeight(&next.Hash)
		require.NoError(t, err)
		return a
	}

	// What each reader answers once memory and the database agree on the new block.
	setSyncedTip(t, w, next.Height)
	want := read(t)
	require.Equal(t, tip.amount, want.received)
	require.Equal(t, next.Height, want.height)
	require.NotEmpty(t, want.byAddr)

	// Back to the old block, then the new block again with the commit callbacks held: the database has it and memory
	// does not yet.
	setSyncedTip(t, w, unspentFixtureSynced)
	release := setSyncedToHeld(t, w, next)
	require.Equal(t, int32(unspentFixtureSynced), w.Manager.SyncedTo().Height, "memory is behind the database")
	require.Equal(t, want, read(t))

	release()
	require.Equal(t, next.Height, w.Manager.SyncedTo().Height)
	require.Equal(t, want, read(t))
}

// TestReplacedBlockTransactionResyncs delivers a transaction mined in a block that replaced one the wallet holds,
// with no disconnect before it, as a reorganization during a rescan does. The transaction store refuses to list it
// under the block it holds, and the wallet must sync again by itself: the sync rolls the replaced block back and
// rescans, and the transaction is then recorded in its own block.
func TestReplacedBlockTransactionResyncs(t *testing.T) {
	logs := captureLog(t)
	w := newRescanTestWallet(t)
	params := w.ChainParams()
	const height = rescanTestSyncedHeight + 2

	pkScript, err := txscript.PayToAddrScript(w.fundingAddr)
	require.NoError(t, err)
	newRecord := func(prevIndex uint32) *wtxmgr.TxRecord {
		rec, err := wtxmgr.NewTxRecordFromMsgTx(&wire.MsgTx{
			TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Index: prevIndex}}},
			TxOut: []*wire.TxOut{wire.NewTxOut(70_000, pkScript)},
		}, time.Now())
		require.NoError(t, err)

		return rec
	}

	c := newRescanChainClient(params, "pearld")
	w.SynchronizeRPC(c)
	c.notify(t, chain.ClientConnected{})
	receive(t, c.rescans, "the rescan request")

	// Once the sync has compared the wallet with the chain, the wallet comes to hold a block at this height that
	// is not on the chain, with one transaction.
	replaced := newRecord(7)
	stamp := rescanTestStamp(params, height)
	replacedBlock := &wtxmgr.BlockMeta{
		Block: wtxmgr.Block{Hash: chainhash.Hash{0xde, 0xad}, Height: height}, Time: stamp.Timestamp,
	}
	require.NoError(t, walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.TxStore.InsertTx(tx.ReadWriteBucket(wtxmgrNamespaceKey), replaced, replacedBlock)
	}))
	c.rescanResults <- nil

	// The rescan reports a transaction of the chain's block at that height.
	found := newRecord(8)
	block := &wtxmgr.BlockMeta{Block: wtxmgr.Block{Hash: stamp.Hash, Height: height}, Time: stamp.Timestamp}
	c.notify(t, chain.RelevantTx{TxRecord: found, Block: block})

	// The wallet syncs again by itself and waits in its second rescan request, the replaced block rolled back.
	rescan := receive(t, c.rescans, "the second rescan request")
	require.Contains(t, logs.String(), "Unable to process chain backend relevant transaction notification")
	require.Equal(t, rescanTestHash(params, rescanTestSyncedHeight), rescan.start)
	require.Equal(t, int32(-1), txDetails(t, w.Wallet, replaced.Hash).Block.Height)
	c.rescanResults <- nil

	// The second rescan reports the transaction again, and it is recorded in its block.
	c.notify(t, chain.RelevantTx{TxRecord: found, Block: block})
	c.barrier(t)
	require.Equal(t, block.Block, txDetails(t, w.Wallet, found.Hash).Block.Block)
}
