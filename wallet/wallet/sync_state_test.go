package wallet

import (
	"fmt"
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

type failBlockWrite struct {
	walletdb.DB
	fail bool
}

func (db *failBlockWrite) Update(f func(walletdb.ReadWriteTx) error, reset func()) error {
	return db.DB.Update(func(tx walletdb.ReadWriteTx) error {
		if err := f(tx); err != nil {
			return err
		}
		if db.fail {
			db.fail = false
			return fmt.Errorf("injected block commit failure")
		}
		return nil
	}, reset)
}

func TestFailedBlockCannotBeSkipped(t *testing.T) {
	w := newRescanTestWallet(t)
	c := newRescanChainClient(w.ChainParams())
	db := &failBlockWrite{DB: w.db}
	w.db = db
	w.startSync(t, c)
	c.rescanResults <- nil
	c.barrier(t)
	db.fail = true
	h := int32(rescanTestSyncedHeight + 1)
	c.connect(t, h)
	retry := receive(t, c.rescans, "retry after commit failure")
	require.Equal(t, rescanTestHash(c.params, h-1), retry.start)
	c.rescanResults <- nil
	c.notify(t, &chain.RescanFinished{Hash: new(rescanTestHash(c.params, h)), Height: h})
	retry = receive(t, c.rescans, "retry after stale completion")
	require.Equal(t, rescanTestHash(c.params, h-1), retry.start)
	require.False(t, w.ChainSynced())
	c.rescanResults <- nil
	c.connect(t, h)
	c.connect(t, h)
	c.barrier(t)
	require.Equal(t, h, w.SyncedTo().Height)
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
	_, addrs, _, err := txscript.ExtractPkScriptAddrs(f.tipScript, w.chainParams)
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
		a.byAddr, err = w.ListAddressTransactions(map[string]struct{}{string(f.tipScript): {}})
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
	committed := read(t)
	require.Equal(t, btcutil.Amount(tipValue), committed.received)
	require.Equal(t, next.Height, committed.height)
	require.NotEmpty(t, committed.byAddr)

	// Back to the old block, then the new block again with the commit callbacks held: the database has it and memory
	// does not yet.
	setSyncedTip(t, w, unspentFixtureSynced)
	release := setSyncedToHeld(t, w, next)
	require.Equal(t, int32(unspentFixtureSynced), w.Manager.SyncedTo().Height, "memory is behind the database")
	require.Equal(t, committed, read(t))

	release()
	require.Equal(t, next.Height, w.Manager.SyncedTo().Height)
	require.Equal(t, committed, read(t))
}

// TestReplacedBlockTransactionResyncs delivers a transaction mined in a block that replaced one the wallet holds,
// with no disconnect before it, as a reorganization during a rescan does. The transaction store refuses to list it
// under the block it holds, and the wallet must sync again by itself: the sync rolls the replaced block back and
// rescans, and the transaction is then recorded in its own block.
func TestReplacedBlockTransactionResyncs(t *testing.T) {
	logs := captureLog(t)
	w := newRescanTestWallet(t)
	params := w.ChainParams()
	const height = rescanTestSyncedHeight + 1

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

	c := newRescanChainClient(params)
	w.Synchronize(c)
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
	c.notify(t, chain.FilteredBlockConnected{
		PrevHash:    rescanTestHash(params, height-1),
		RelevantTxs: []*wtxmgr.TxRecord{found},
		Block:       block,
	})

	// The wallet syncs again by itself and waits in its second rescan request, the replaced block rolled back.
	rescan := receive(t, c.rescans, "the second rescan request")
	require.Contains(t, logs.String(), "Unable to process chain backend filtered block connected notification")
	require.Equal(t, rescanTestHash(params, rescanTestSyncedHeight), rescan.start)
	require.Equal(t, int32(-1), txDetails(t, w.Wallet, replaced.Hash).Block.Height)
	c.rescanResults <- nil

	// The second rescan reports the transaction again, and it is recorded in its block.
	c.notify(t, chain.FilteredBlockConnected{
		PrevHash:    rescanTestHash(params, height-1),
		RelevantTxs: []*wtxmgr.TxRecord{found},
		Block:       block,
	})
	c.barrier(t)
	require.Equal(t, block.Block, txDetails(t, w.Wallet, found.Hash).Block.Block)
}

func TestSendReadiness(t *testing.T) {
	tip := waddrmgr.BlockStamp{Height: testBlockHeight, Hash: *testBlockHash}
	ready := func() *chain.SyncProgress { return readyAt(tip.Height, tip.Hash) }
	require.Empty(t, syncStatus(ready(), tip, true).SendUnavailable)
	require.False(t, syncStatus(ready(), tip, false).Synced)

	t.Run("peer estimate alone cannot block a verified tip", func(t *testing.T) {
		p := ready()
		p.BestPeerHeight += 1000
		require.Empty(t, syncStatus(p, tip, true).SendUnavailable)
	})
	t.Run("synced without relay", func(t *testing.T) {
		p := ready()
		p.RelayPeers = 0
		status := syncStatus(p, tip, true)
		require.True(t, status.Synced)
		require.Contains(t, status.SendUnavailable, "relay")
	})
	for _, tc := range []struct {
		name   string
		change func(*chain.SyncProgress)
		reason string
	}{
		{"disconnected", func(p *chain.SyncProgress) { p.Connections = 0 }, "no connected peers"},
		{"incompatible", func(p *chain.SyncProgress) { p.Incompatible = true }, "compact filters"},
		{"no acknowledged tip", func(p *chain.SyncProgress) { p.Current = false }, "headers"},
		{"filters behind", func(p *chain.SyncProgress) { p.FilterHeaderHeight-- }, "headers"},
		{"different tip", func(p *chain.SyncProgress) { p.TipHash[0] ^= 1 }, "wallet history"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := ready()
			tc.change(p)
			status := syncStatus(p, tip, true)
			require.False(t, status.Synced)
			require.Contains(t, status.SendUnavailable, tc.reason)
		})
	}
}
