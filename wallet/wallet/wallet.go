// Copyright (c) 2025-2026 The Pearl Research Labs
// Copyright (c) 2015-2016 The Decred developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"encoding/hex"
	"errors"
	"fmt"
	"iter"
	"slices"
	"sort"
	"sync"
	"time"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txrules"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

const (
	// InsecurePubPassphrase is the default outer encryption passphrase used
	// for public data (everything but private keys).  Using a non-default
	// public passphrase can prevent an attacker without the public
	// passphrase from discovering all past and future wallet addresses if
	// they gain access to the wallet database.
	//
	// NOTE: at time of writing, public encryption only applies to public
	// data in the waddrmgr namespace.  Transactions are not yet encrypted.
	InsecurePubPassphrase = "public"

	// recoveryBatchSize is the number of blocks that will be scanned
	// successively by the recovery manager.
	recoveryBatchSize = 2000

	// recoveryWindow is the number of addresses past the last used one on each branch that recovery looks for.
	recoveryWindow = 250

	// defaultSyncRetryInterval is the default amount of time to wait
	// between re-tries on errors during initial sync.
	defaultSyncRetryInterval = 5 * time.Second
)

var (
	// ErrWalletShuttingDown is an error returned when we attempt to make a
	// request to the wallet but it is in the process of or has already shut
	// down.
	ErrWalletShuttingDown = errors.New("wallet shutting down")

	// ErrNoTx is returned when a transaction can not be found.
	ErrNoTx = errors.New("can not find transaction")

	// ErrBlockNotFound is returned by BlockHeight for a block that is not in the wallet's best chain, or that the
	// wallet cannot place in it.
	ErrBlockNotFound = errors.New("block not found")

	// Namespace bucket keys.
	waddrmgrNamespaceKey = []byte("waddrmgr")
	wtxmgrNamespaceKey   = []byte("wtxmgr")
)

// Wallet is a structure containing all the components for a
// complete wallet.  It contains the Armory-style key store
// addresses and keys),
type Wallet struct {
	publicPassphrase []byte

	// Data stores
	db      walletdb.DB
	Manager *waddrmgr.Manager
	TxStore *wtxmgr.Store

	chainClient        chain.Interface
	chainClientLock    sync.Mutex
	chainClientSynced  bool
	chainClientSyncMtx sync.Mutex

	newAddrMtx sync.Mutex

	// A newly created payment reserves inputs immediately but can still
	// fail before acceptance. Protect its first attempt from competing relay,
	// removal and child spends. Never hold pendingMu across backend calls.
	pendingMu  sync.Mutex
	submitting map[chainhash.Hash]bool

	lockedOutpoints    map[wire.OutPoint]struct{}
	lockedOutpointsMtx sync.Mutex

	// recoveryWindow is the recovery look-ahead, the constant of the same name.  Tests set it to 0 to sync without
	// recovery.
	recoveryWindow uint32

	// lockStateMu serializes the changes to the address manager's locked state made by Unlock, Lock, Stop, the relock
	// timer and ChangePrivatePassphrase with transaction creation, which holds it from coin selection until the
	// transaction is signed, and for a send recorded, so that the wallet is not locked in between. Holding it across a
	// whole creation also serializes creations, so that a send's outputs are recorded as spent before the next
	// creation selects outputs.
	lockStateMu sync.Mutex

	// relockTimer locks the wallet when a timed unlock expires at relockAt. relockGen changes whenever an unlock or a
	// lock replaces the pending relock, and a timer callback acts only if relockGen still has the value it had when the
	// timer was set. All three are guarded by lockStateMu.
	relockTimer *time.Timer
	relockAt    time.Time
	relockGen   uint64

	chainParams *chaincfg.Params
	wg          sync.WaitGroup

	// Serialize restarts without holding quitMu while waiting for the
	// previous notification handler to observe shutdown.
	lifecycleMu sync.Mutex
	quit        chan struct{}
	quitMu      sync.Mutex

	// syncRetryInterval is the amount of time to wait between re-tries on
	// errors during initial sync.
	syncRetryInterval time.Duration
}

// Start makes a stopped wallet available for a new chain connection.
func (w *Wallet) Start() {
	w.lifecycleMu.Lock()
	defer w.lifecycleMu.Unlock()
	if !w.ShuttingDown() {
		return
	}
	w.WaitForShutdown()
	w.quitMu.Lock()
	w.quit = make(chan struct{})
	w.quitMu.Unlock()
}

// SynchronizeRPC associates the wallet with the consensus RPC client,
// synchronizes the wallet with the latest changes to the blockchain, and
// continuously updates the wallet through RPC notifications.
//
// This method is unstable and will be removed when all syncing logic is moved
// outside of the wallet package.
func (w *Wallet) SynchronizeRPC(chainClient chain.Interface) {
	// Hold quitMu until the notification handler is counted in wg, so Stop cannot close quit, and WaitForShutdown
	// cannot wait on wg, between the check and the wg.Add.
	w.quitMu.Lock()
	defer w.quitMu.Unlock()
	select {
	case <-w.quit:
		return
	default:
	}

	// TODO: a client is kept once set, so a caller that passes a replacement, as after a disconnect, has it
	// ignored.
	w.chainClientLock.Lock()
	if w.chainClient != nil {
		w.chainClientLock.Unlock()
		return
	}
	w.chainClient = chainClient

	// If the chain client is a NeutrinoClient instance, set a birthday so
	// we don't download all the filters as we go.
	if neutrinoClient, ok := chainClient.(*chain.NeutrinoClient); ok {
		neutrinoClient.SetStartTime(w.Manager.Birthday())
	}

	w.chainClientLock.Unlock()

	// TODO: It would be preferable to run this goroutine separately from the wallet (use wallet mutator functions to
	// make changes from the RPC client) and not have to stop and restart it each time the client disconnects and
	// reconnects.
	w.wg.Add(1)
	go w.handleChainNotifications()
}

// requireChainClient marks that a wallet method can only be completed when the
// consensus RPC server is set.  This function and all functions that call it
// are unstable and will need to be moved when the syncing code is moved out of
// the wallet.
func (w *Wallet) requireChainClient() (chain.Interface, error) {
	w.chainClientLock.Lock()
	chainClient := w.chainClient
	w.chainClientLock.Unlock()
	if chainClient == nil {
		return nil, errChainNotConnected
	}
	return chainClient, nil
}

// errChainNotConnected is returned to a caller that needs the chain backend while the wallet has none, or has a
// pearld client whose connection is down.
var errChainNotConnected = errors.New("wallet is not connected to a chain backend")

// requireConnectedChainClient is requireChainClient for work done on behalf of a user request. A pearld client whose
// connection is down queues requests until it reconnects, which would leave the caller waiting for as long as
// pearld is away, so such a client is refused here. The connection can still drop after this check.
func (w *Wallet) requireConnectedChainClient() (chain.Interface, error) {
	chainClient, err := w.requireChainClient()
	if err != nil {
		return nil, err
	}
	if chainClientDisconnected(chainClient) {
		return nil, errChainNotConnected
	}
	return chainClient, nil
}

// chainClientDisconnected reports whether chainClient is a pearld client whose connection is down.
func chainClientDisconnected(chainClient chain.Interface) bool {
	rpcClient, ok := chainClient.(*chain.RPCClient)
	return ok && rpcClient.Disconnected()
}

// ChainClient returns the optional consensus RPC client associated with the
// wallet.
//
// This function is unstable and will be removed once sync logic is moved out of
// the wallet.
func (w *Wallet) ChainClient() chain.Interface {
	w.chainClientLock.Lock()
	chainClient := w.chainClient
	w.chainClientLock.Unlock()
	return chainClient
}

// quitChan atomically reads the quit channel.
func (w *Wallet) quitChan() <-chan struct{} {
	w.quitMu.Lock()
	c := w.quit
	w.quitMu.Unlock()
	return c
}

// Stop signals all wallet goroutines to shutdown and locks the wallet.
func (w *Wallet) Stop() {
	w.lifecycleMu.Lock()
	defer w.lifecycleMu.Unlock()

	// Close quit under quitMu, so that SynchronizeRPC either counts its handler in wg first or sees quit closed.
	w.quitMu.Lock()
	quit := w.quit
	stopping := false
	select {
	case <-quit:
	default:
		close(quit)
		stopping = true
	}
	w.quitMu.Unlock()

	if stopping {
		w.chainClientLock.Lock()
		client := w.chainClient
		w.chainClient = nil
		w.chainClientLock.Unlock()
		if client != nil {
			// Interrupt any recovery RPC. WaitForShutdown joins the
			// notification handler that runs recovery.
			client.Stop()
		}
	}

	w.SetChainSynced(false)

	// Lock the wallet once a transaction creation in progress has finished, and cancel any relock timeout. Unlock
	// refuses to unlock a wallet whose quit channel is closed, so the wallet stays locked until it is started again.
	w.lockStateMu.Lock()
	if w.Manager.IsLocked() {
		w.cancelRelock()
	} else {
		w.lockManager()
	}
	w.lockStateMu.Unlock()
}

// ShuttingDown returns whether the wallet is currently in the process of
// shutting down or not.
func (w *Wallet) ShuttingDown() bool {
	select {
	case <-w.quitChan():
		return true
	default:
		return false
	}
}

// WaitForShutdown blocks until all wallet goroutines have finished executing.
func (w *Wallet) WaitForShutdown() {
	if client := w.ChainClient(); client != nil {
		client.WaitForShutdown()
	}
	w.wg.Wait()
}

// ChainSynced returns whether the wallet has been attached to a chain server
// and synced up to the best block on the main chain.
func (w *Wallet) ChainSynced() bool {
	w.chainClientSyncMtx.Lock()
	synced := w.chainClientSynced
	w.chainClientSyncMtx.Unlock()
	return synced
}

// SetChainSynced marks whether the wallet is connected to and currently in sync
// with the latest block notified by the chain server.
//
// NOTE: Due to an API limitation with rpcclient, this may return true after
// the client disconnected (and is attempting a reconnect).  This will be unknown
// until the reconnect notification is received, at which point the wallet can be
// marked out of sync again until after the next rescan completes.
func (w *Wallet) SetChainSynced(synced bool) {
	w.chainClientSyncMtx.Lock()
	w.chainClientSynced = synced
	w.chainClientSyncMtx.Unlock()
}

// activeData returns the addresses and outputs to watch during a rescan.
func (w *Wallet) activeData(dbtx walletdb.ReadTx) ([]btcutil.Address, []wtxmgr.Credit, error) {
	addrmgrNs := dbtx.ReadBucket(waddrmgrNamespaceKey)
	txmgrNs := dbtx.ReadBucket(wtxmgrNamespaceKey)

	var addrs []btcutil.Address
	err := w.Manager.ForEachActiveAddress(
		addrmgrNs, func(addr btcutil.Address) error {
			addrs = append(addrs, addr)
			return nil
		},
	)
	if err != nil {
		return nil, nil, err
	}

	scripts := make(map[string]struct{}, len(addrs))
	for _, addr := range addrs {
		script, err := txscript.PayToAddrScript(addr)
		if err != nil {
			return nil, nil, err
		}
		scripts[string(script)] = struct{}{}
	}
	unspent, err := w.TxStore.OutputsToWatch(txmgrNs)
	if err != nil {
		return nil, nil, err
	}
	unspent = slices.DeleteFunc(unspent, func(c wtxmgr.Credit) bool {
		_, known := scripts[string(c.PkScript)]
		return !known
	})
	return addrs, unspent, nil
}

// syncWithChain brings the wallet up to date with the current chain server
// connection. It creates a rescan request and blocks until the rescan has
// finished. The birthday block can be passed in, if set, to ensure we can
// properly detect if it gets rolled back.
func (w *Wallet) syncWithChain(birthdayStamp *waddrmgr.BlockStamp) error {
	chainClient, err := w.requireChainClient()
	if err != nil {
		return err
	}

	// Neutrino relies on the information given to it by the cfheader server
	// so it knows exactly whether it's synced up to the server's state or
	// not, even on dev chains. To recover a Neutrino wallet, we need to
	// make sure it's synced before we start scanning for addresses,
	// otherwise we might miss some if we only scan up to its current sync
	// point.
	neutrinoRecovery := chainClient.BackEnd() == "neutrino" &&
		w.recoveryWindow > 0

	// We'll wait until the backend is synced to ensure we get the latest
	// MaxReorgDepth blocks to store. We don't do this for development
	// environments as we can't guarantee a lively chain, except for
	// Neutrino, where the cfheader server tells us what it believes the
	// chain tip is.
	if !w.isDevEnv() || neutrinoRecovery {
		log.Debug("Waiting for chain backend to sync to tip")
		if err := w.waitUntilBackendSynced(chainClient); err != nil {
			return err
		}
		log.Debug("Chain backend synced to tip!")
	}

	// If we've yet to find our birthday block, we'll do so now.
	if birthdayStamp == nil {
		var err error
		birthdayStamp, err = locateBirthdayBlock(
			chainClient, w.Manager.Birthday(),
		)
		if err != nil {
			return fmt.Errorf("unable to locate birthday block: %w",
				err)
		}

		// We'll also determine our initial sync starting height. This
		// is needed as the wallet can now begin storing blocks from an
		// arbitrary height, rather than all the blocks from genesis, so
		// we persist this height to ensure we don't store any blocks
		// before it.
		startHeight := birthdayStamp.Height

		// With the starting height obtained, get the remaining block
		// details required by the wallet.
		startHash, err := chainClient.GetBlockHash(int64(startHeight))
		if err != nil {
			return err
		}
		startHeader, err := chainClient.GetBlockHeader(startHash)
		if err != nil {
			return err
		}

		err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
			ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
			err := w.Manager.SetSyncedTo(ns, &waddrmgr.BlockStamp{
				Hash:      *startHash,
				Height:    startHeight,
				Timestamp: startHeader.Timestamp,
			})
			if err != nil {
				return err
			}
			return w.Manager.SetBirthdayBlock(ns, *birthdayStamp, true)
		})
		if err != nil {
			return fmt.Errorf("unable to persist initial sync data: %w", err)
		}
	}

	// Compare previously-seen blocks against the current chain and roll back the ones it no longer has. This comes
	// before recovery, which scans upward from the wallet's tip and relies on that tip still being on the chain.
	if err := w.rollbackToChain(chainClient); err != nil {
		return err
	}

	// Recover the wallet's addresses and funds from the chain.  Every wallet Open returns does; only tests turn it off.
	if w.recoveryWindow > 0 {
		if err := w.recovery(chainClient, birthdayStamp); err != nil {
			return fmt.Errorf("unable to perform wallet recovery: %w", err)
		}
	}

	// Request notifications for connected and disconnected blocks.
	//
	// TODO(jrick): Either request this notification only once, or when
	// rpcclient is modified to allow some notification request to not
	// automatically resent on reconnect, include the notifyblocks request
	// as well.  I am leaning towards allowing off all rpcclient
	// notification re-registrations, in which case the code here should be
	// left as is.
	if err := chainClient.NotifyBlocks(); err != nil {
		return err
	}

	// Neutrino replaces its entire watch set. Keep it in sync with
	// address issuance without blocking issuance during a node RPC rescan.
	if chainClient.BackEnd() == "neutrino" {
		w.newAddrMtx.Lock()
		defer w.newAddrMtx.Unlock()
	}

	// Finally, we'll trigger a wallet rescan and request notifications for
	// transactions sending to all wallet addresses and spending all wallet
	// UTXOs.
	var (
		addrs   []btcutil.Address
		unspent []wtxmgr.Credit
	)
	err = walletdb.View(w.db, func(dbtx walletdb.ReadTx) error {
		addrs, unspent, err = w.activeData(dbtx)
		return err
	})
	if err != nil {
		return err
	}

	outpoints := make(map[wire.OutPoint]btcutil.Address, len(unspent))
	for _, output := range unspent {
		_, outputAddrs, _, err := txscript.ExtractPkScriptAddrs(output.PkScript, w.chainParams)
		if err != nil {
			return err
		}

		if len(outputAddrs) != 1 {
			return fmt.Errorf("expected one address for watched output %v", output.OutPoint)
		}
		outpoints[output.OutPoint] = outputAddrs[0]
	}

	// The rescan starts at the manager's sync tip. The RescanProgress and RescanFinished notifications it produces
	// are handled by handleChainNotifications once this call returns.
	startStamp := w.Manager.SyncedTo()
	log.Infof("Started rescan from block %v (height %d) for %d addrs, %d outpoints", startStamp.Hash,
		startStamp.Height, len(addrs), len(outpoints))

	err = chainClient.Rescan(&startStamp.Hash, addrs, outpoints)
	if err != nil {
		log.Errorf("Rescan for %d addrs, %d outpoints failed: %v", len(addrs), len(outpoints), err)
	}
	return err
}

// rollbackToChain compares the blocks the wallet has previously seen against
// the current chain and rolls back the ones that are no longer part of it, so
// that the rescan which follows re-applies the canonical chain.
func (w *Wallet) rollbackToChain(chainClient chainConn) error {
	// The address manager's hash history is overwritten with canonical
	// hashes as blocks are connected, so a reorg the wallet never applied
	// survives only in the transaction store.
	blocks, err := w.recordedBlocks()
	if err != nil {
		return fmt.Errorf("unable to read the wallet's recorded blocks: %w", err)
	}

	// Verify those blocks with no database transaction held, as this
	// queries the backend once per recorded block.
	_, bestHeight, err := chainClient.GetBestBlock()
	if err != nil {
		return err
	}
	staleHeight, err := lowestStaleBlockHeight(chainClient, blocks, bestHeight)
	if err != nil {
		return fmt.Errorf("unable to verify the wallet's %d recorded blocks against the chain: %w", len(blocks), err)
	}

	syncedTo := w.Manager.SyncedTo()

	var target waddrmgr.BlockStamp
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		var err error
		target, err = w.forkPoint(tx.ReadBucket(waddrmgrNamespaceKey), chainClient, min(syncedTo.Height, bestHeight))
		return err
	})
	if err != nil {
		return err
	}

	// A shorter matching prefix can just be a lagging peer or cache.
	// Detaching a coinbase deletes its pending spenders, so wait for a
	// divergent header before rolling back.
	if bestHeight < syncedTo.Height && target.Height == bestHeight {
		return fmt.Errorf("%w: waiting for headers beyond height %d", wtxmgr.ErrBlockReplaced, bestHeight)
	}

	// A stale block at or below the fork point has to be detached
	// as well, so rewind under it and let the rescan replay those
	// heights from the canonical chain.
	if staleHeight > 0 && staleHeight <= target.Height {
		target, err = canonicalStampAt(chainClient, staleHeight-1)
		if err != nil {
			return fmt.Errorf("unable to fetch the parent of stale block at height %d: %w", staleHeight, err)
		}
	}

	// Nothing diverged, so there is nothing to detach.
	if target.Height == syncedTo.Height && staleHeight == 0 {
		return nil
	}

	return w.rewindTo(chainClient, syncedTo, target, blocks, bestHeight)
}

func (w *Wallet) recordedBlocks() ([]wtxmgr.Block, error) {
	var blocks []wtxmgr.Block
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		var err error
		blocks, err = w.TxStore.Blocks(tx.ReadBucket(wtxmgrNamespaceKey))
		return err
	})
	return blocks, err
}

func (w *Wallet) rewindTo(chainClient chainConn, syncedTo, target waddrmgr.BlockStamp,
	blocks []wtxmgr.Block, bestHeight int32) error {

	// Repair can rewind below a reward that is still canonical. Replaying
	// that reward must not discard its signed spenders. Resolve these hashes
	// before opening the write transaction, only when a rewind is needed.
	replay := make(map[int32]chainhash.Hash)
	for _, block := range blocks {
		if block.Height <= target.Height || block.Height > bestHeight {
			continue
		}
		hash, err := chainClient.GetBlockHash(int64(block.Height))
		if err != nil {
			return err
		}
		replay[block.Height] = *hash
	}

	return walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		addrmgrNs := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		txmgrNs := tx.ReadWriteBucket(wtxmgrNamespaceKey)
		current, err := waddrmgr.FetchSyncedTo(addrmgrNs)
		if err != nil {
			return err
		}
		if current.Hash != syncedTo.Hash {
			return wtxmgr.ErrBlockReplaced
		}
		if err := w.Manager.Rollback(addrmgrNs, &target); err != nil {
			return fmt.Errorf("unable to roll back the address manager to height %d: %w", target.Height, err)
		}

		// Rollback unconfirms transactions at and beyond the height it
		// is given, so start one above the wallet's new tip to leave
		// that block's transactions confirmed.
		if err := w.TxStore.RollbackForRescan(txmgrNs, target.Height+1, replay); err != nil {
			return fmt.Errorf("unable to roll back the transaction store to height %d: %w", target.Height+1, err)
		}

		return nil
	})
}

// forkPoint returns the highest block at or below the given height that both
// the address manager and the chain have recorded.
func (w *Wallet) forkPoint(ns walletdb.ReadBucket, chainClient chainConn, height int32) (waddrmgr.BlockStamp, error) {
	for {
		hash, err := w.Manager.BlockHash(ns, height)
		if err != nil {
			return waddrmgr.BlockStamp{}, err
		}

		stamp, err := canonicalStampAt(chainClient, height)
		if err != nil {
			return waddrmgr.BlockStamp{}, fmt.Errorf(
				"unable to fetch the chain's block at height %d while finding the fork point: %w", height, err)
		}

		if *hash == stamp.Hash {
			return stamp, nil
		}

		height--
	}
}

// nextBlock checks the link even at the first height of a new batch. A
// branch may have changed since rollbackToChain selected the starting tip.
func nextBlock(client chainConn, prev waddrmgr.BlockStamp) (waddrmgr.BlockStamp, error) {
	height := prev.Height + 1
	hash, err := client.GetBlockHash(int64(height))
	if err != nil {
		return waddrmgr.BlockStamp{}, err
	}
	header, err := client.GetBlockHeader(hash)
	if err != nil {
		return waddrmgr.BlockStamp{}, err
	}
	if header.PrevBlock != prev.Hash {
		return waddrmgr.BlockStamp{}, fmt.Errorf("%w: block %d does not extend %v", wtxmgr.ErrBlockReplaced, height, prev.Hash)
	}
	return waddrmgr.BlockStamp{Height: height, Hash: *hash, Timestamp: header.Timestamp}, nil
}

// canonicalStampAt returns the block stamp the chain has at the given height.
func canonicalStampAt(chainClient chainConn, height int32) (waddrmgr.BlockStamp, error) {
	hash, err := chainClient.GetBlockHash(int64(height))
	if err != nil {
		return waddrmgr.BlockStamp{}, err
	}
	header, err := chainClient.GetBlockHeader(hash)
	if err != nil {
		return waddrmgr.BlockStamp{}, err
	}

	return waddrmgr.BlockStamp{
		Hash:      *hash,
		Height:    height,
		Timestamp: header.Timestamp,
	}, nil
}

// lowestStaleBlockHeight returns the height of the lowest given block that the
// chain no longer has, or zero when the chain still has all of them. The
// blocks must be ordered by ascending height.
func lowestStaleBlockHeight(chainClient chainConn, blocks []wtxmgr.Block, bestHeight int32) (int32, error) {

	started := time.Now()
	for _, b := range blocks {
		// Genesis cannot be reorged out, and skipping it keeps the
		// parent of a stale block a real height.
		if b.Height <= 0 {
			continue
		}

		if b.Height <= bestHeight {
			hash, err := chainClient.GetBlockHash(int64(b.Height))
			if err != nil {
				return 0, err
			}
			if *hash == b.Hash {
				continue
			}
		}

		log.Warnf("Block %v at height %d is no longer on the chain, rolling back a reorg that was never applied",
			b.Hash, b.Height)

		return b.Height, nil
	}

	log.Infof("Verified the wallet's %d recorded blocks against the chain in %v", len(blocks), time.Since(started))

	return 0, nil
}

// isDevEnv determines whether the wallet is currently under a local developer
// environment, e.g. simnet or regtest.
func (w *Wallet) isDevEnv() bool {
	switch uint32(w.ChainParams().Net) {
	case uint32(chaincfg.RegressionNetParams.Net):
	case uint32(chaincfg.SimNetParams.Net):
	default:
		return false
	}
	return true
}

// waitUntilBackendSynced blocks until the chain backend considers itself
// "current".
func (w *Wallet) waitUntilBackendSynced(chainClient chain.Interface) error {
	// We'll poll every second to determine if our chain considers itself
	// "current".
	t := time.NewTicker(time.Second)
	defer t.Stop()

	for {
		select {
		case <-t.C:
			if chainClient.IsCurrent() {
				return nil
			}
		case <-w.quitChan():
			return ErrWalletShuttingDown
		}
	}
}

// locateBirthdayBlock returns a block that meets the given birthday timestamp
// by a margin of +/-2 hours. This is safe to do as the timestamp is already 2
// days in the past of the actual timestamp.
func locateBirthdayBlock(chainClient chainConn, birthday time.Time) (*waddrmgr.BlockStamp, error) {
	// Retrieve the lookup range for our block.
	startHeight := int32(0)
	_, bestHeight, err := chainClient.GetBestBlock()
	if err != nil {
		return nil, err
	}

	log.Debugf("Locating suitable block for birthday %v between blocks %v-%v", birthday, startHeight, bestHeight)

	var (
		birthdayBlock *waddrmgr.BlockStamp
		left, right   = startHeight, bestHeight
	)

	// Binary search for a block that meets the birthday timestamp by a
	// margin of +/-2 hours.
	for {
		// Retrieve the timestamp for the block halfway through our
		// range.
		mid := left + (right-left)/2
		hash, err := chainClient.GetBlockHash(int64(mid))
		if err != nil {
			return nil, err
		}
		header, err := chainClient.GetBlockHeader(hash)
		if err != nil {
			return nil, err
		}

		log.Debugf("Checking candidate block: height=%v, hash=%v, timestamp=%v", mid, hash, header.Timestamp)

		// If the search happened to reach either of our range extremes,
		// then we'll just use that as there's nothing left to search.
		if mid == startHeight || mid == bestHeight || mid == left {
			birthdayBlock = &waddrmgr.BlockStamp{
				Hash:      *hash,
				Height:    mid,
				Timestamp: header.Timestamp,
			}
			break
		}

		// The block's timestamp is more than 2 hours after the
		// birthday, so look for a lower block.
		if header.Timestamp.Sub(birthday) > birthdayBlockDelta {
			right = mid
			continue
		}

		// The birthday is more than 2 hours before the block's
		// timestamp, so look for a higher block.
		if header.Timestamp.Sub(birthday) < -birthdayBlockDelta {
			left = mid
			continue
		}

		birthdayBlock = &waddrmgr.BlockStamp{
			Hash:      *hash,
			Height:    mid,
			Timestamp: header.Timestamp,
		}
		break
	}

	log.Debugf("Found birthday block: height=%d, hash=%v, timestamp=%v",
		birthdayBlock.Height, birthdayBlock.Hash,
		birthdayBlock.Timestamp)

	return birthdayBlock, nil
}

// createTx creates a new signed transaction spending unspent Taproot outputs of the given account with at least
// minconf confirmations to the given outputs. Inputs are selected largest first, and change to a new BIP0086 internal
// address of the account and a fee at satPerKb are included as needed. All transaction creation through this function
// is serialized, and the wallet cannot be locked until the transaction is signed. If commit is not nil, it is called
// with the new transaction before the next creation can start; a caller that spends the transaction records it there,
// so that the next creation does not select the same outputs. An error from commit is returned with a nil
// transaction.
func (w *Wallet) createTx(outputs []*wire.TxOut, account uint32, minconf int32, satPerKb btcutil.Amount,
	commit func(*txauthor.AuthoredTx) error) (*txauthor.AuthoredTx, error) {

	w.lockStateMu.Lock()
	defer w.lockStateMu.Unlock()

	// A timed unlock that expired while another creation held the mutex locks the wallet before this creation can
	// start, even if this call took the mutex before the relock timer's callback.
	if !w.relockAt.IsZero() && !time.Now().Before(w.relockAt) {
		w.lockManager()
	}
	if w.Manager.IsLocked() {
		// TODO(davec): This should be defined and exported from
		// waddrmgr.
		return nil, waddrmgr.ManagerError{
			ErrorCode:   waddrmgr.ErrLocked,
			Description: "address manager is locked",
		}
	}

	tx, err := w.txToOutputs(outputs, account, minconf, satPerKb)
	if err != nil {
		return nil, err
	}
	if commit != nil {
		if err := commit(tx); err != nil {
			return nil, err
		}
	}
	return tx, nil
}

// Unlock unlocks the wallet's address manager and relocks it after timeout has expired. A timeout of 0 keeps the
// wallet unlocked until it is locked explicitly or the wallet is stopped, and a negative timeout is refused. If the
// wallet is already unlocked and the new passphrase is correct, the current timeout is replaced with the new one. The
// wallet will be locked if the passphrase is incorrect or any other error occurs during the unlock, and a pending
// timeout then stays as it was. A wallet that is stopping or stopped, and not yet started again, is not unlocked:
// ErrWalletShuttingDown is returned.
func (w *Wallet) Unlock(passphrase []byte, timeout time.Duration) error {
	if timeout < 0 {
		return fmt.Errorf("%w: %v", errNegativeUnlockTimeout, timeout)
	}

	w.lockStateMu.Lock()
	defer w.lockStateMu.Unlock()

	// Stop closes the quit channel before it takes lockStateMu to lock the wallet, so an unlock that sees the
	// channel open is undone by that Stop.
	if w.ShuttingDown() {
		return ErrWalletShuttingDown
	}

	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)
		return w.Manager.Unlock(addrmgrNs, passphrase)
	})
	if err != nil {
		return err
	}

	w.cancelRelock()
	if timeout == 0 {
		log.Info("The wallet has been unlocked without a time limit")
		return nil
	}
	gen := w.relockGen
	w.relockAt = time.Now().Add(timeout)
	w.relockTimer = time.AfterFunc(timeout, func() { w.relockAfterTimeout(gen) })
	log.Info("The wallet has been temporarily unlocked")
	return nil
}

// errNegativeUnlockTimeout is returned by Unlock for a negative timeout.
var errNegativeUnlockTimeout = errors.New("unlock timeout must not be negative")

// relockAfterTimeout locks the wallet when the timed unlock that set relockGen to gen expires. It does nothing if a
// later unlock or lock has replaced that timeout.
func (w *Wallet) relockAfterTimeout(gen uint64) {
	w.lockStateMu.Lock()
	defer w.lockStateMu.Unlock()

	if gen != w.relockGen {
		return
	}
	w.lockManager()
}

// cancelRelock stops the pending relock, if any, so that its timer callback does nothing even if it has already
// started. It must be called with lockStateMu held.
func (w *Wallet) cancelRelock() {
	w.relockGen++
	if w.relockTimer != nil {
		w.relockTimer.Stop()
		w.relockTimer = nil
	}
	w.relockAt = time.Time{}
}

// lockManager cancels any pending relock and locks the address manager, which zeroes its private key material. It
// must be called with lockStateMu held.
func (w *Wallet) lockManager() {
	w.cancelRelock()

	// Recovery derives addresses from account public keys and continues
	// while locked. Never wait for the network to clear private keys.
	err := w.Manager.Lock()
	if err != nil && !waddrmgr.IsError(err, waddrmgr.ErrLocked) {
		log.Errorf("Could not lock wallet: %v", err)
	} else {
		log.Info("The wallet has been locked")
	}
}

// Lock locks the wallet's address manager and cancels any pending relock timeout.
func (w *Wallet) Lock() {
	w.lockStateMu.Lock()
	defer w.lockStateMu.Unlock()

	w.lockManager()
}

// Locked returns whether the account manager for a wallet is locked.
func (w *Wallet) Locked() bool {
	return w.Manager.IsLocked()
}

// ChangePrivatePassphrase attempts to change the passphrase for a wallet from
// old to new.  Changing the passphrase is synchronized with all other address
// manager locking and unlocking.  The lock state will be the same as it was
// before the password change.
func (w *Wallet) ChangePrivatePassphrase(old, new []byte) error {
	w.lockStateMu.Lock()
	defer w.lockStateMu.Unlock()

	return walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		addrmgrNs := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		return w.Manager.ChangePassphrase(
			addrmgrNs, old, new, &waddrmgr.DefaultScryptOptions,
		)
	})
}

// AccountAddresses returns the addresses for every created address for an
// account.
func (w *Wallet) AccountAddresses(account uint32) (addrs []btcutil.Address, err error) {
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)
		return w.Manager.ForEachAccountAddress(addrmgrNs, account, func(maddr waddrmgr.ManagedAddress) error {
			addrs = append(addrs, maddr.Address())
			return nil
		})
	})
	return
}

// ownedOutput is an unspent output that pays an address of the wallet.
type ownedOutput struct {
	wtxmgr.Credit

	Account uint32
	Address btcutil.Address

	// Confs is the number of confirmations at the wallet's sync height: 0 for an unmined output and for an output
	// mined in a block above the sync height.
	Confs int32
}

// ownedUnspent returns the unspent outputs that pay an address the address manager knows, which balances,
// listunspent and coin selection all start from. An output spent by an unmined transaction is not unspent. Outputs
// to other addresses, such as those of imported keys, outputs whose script does not pay exactly one address, and
// coinbase outputs that have not reached coinbase maturity are left out. Locked outputs are included: the balances
// count them, while listunspent and coin selection leave them out.
//
// Confirmations are counted from the sync height stored in dbtx, which is the height the unspent outputs were recorded
// at. They are not counted from the chain backend's tip, which is ahead of the wallet while it catches up, nor from the
// manager's in-memory height, which moves when a write transaction commits and so need not be the height dbtx holds.
func (w *Wallet) ownedUnspent(dbtx walletdb.ReadTx) ([]ownedOutput, error) {
	addrmgrNs := dbtx.ReadBucket(waddrmgrNamespaceKey)
	syncedTo, err := waddrmgr.FetchSyncedTo(addrmgrNs)
	if err != nil {
		return nil, err
	}
	unspent, err := w.TxStore.UnspentOutputs(dbtx.ReadBucket(wtxmgrNamespaceKey))
	if err != nil {
		return nil, err
	}

	coinbaseMaturity := int32(w.chainParams.CoinbaseMaturity)
	owned := make([]ownedOutput, 0, len(unspent))
	for _, credit := range unspent {
		confs := calcConf(credit.Height, syncedTo.Height)
		if credit.FromCoinBase && confs < coinbaseMaturity {
			continue
		}

		// The wallet records only outputs to its own taproot addresses, whose scripts pay exactly one address.
		_, addrs, _, err := txscript.ExtractPkScriptAddrs(credit.PkScript, w.chainParams)
		if err != nil || len(addrs) != 1 {
			continue
		}
		_, account, err := w.Manager.AddrAccount(addrmgrNs, addrs[0])
		if waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound) {
			continue
		}
		if err != nil {
			return nil, err
		}

		owned = append(owned, ownedOutput{Credit: credit, Account: account, Address: addrs[0], Confs: confs})
	}
	return owned, nil
}

// balancesByAccount returns the total of the owned unspent outputs with at least minConf confirmations, by account.
// Locked outputs count, as they do in bitcoind's balances.
func (w *Wallet) balancesByAccount(dbtx walletdb.ReadTx, minConf int32) (map[uint32]btcutil.Amount, error) {
	owned, err := w.ownedUnspent(dbtx)
	if err != nil {
		return nil, err
	}
	balances := make(map[uint32]btcutil.Amount)
	for _, output := range owned {
		if output.Confs >= minConf {
			balances[output.Account] += output.Amount
		}
	}
	return balances, nil
}

// CalculateBalance returns the total of the wallet's unspent outputs with at least confirms confirmations. A confirms
// of 0 or less also counts unmined outputs.
func (w *Wallet) CalculateBalance(confirms int32) (btcutil.Amount, error) {
	balance, _, err := w.BalanceAndHeight(confirms)
	return balance, err
}

// BalanceAndHeight reads the balance and its confirmation height together.
func (w *Wallet) BalanceAndHeight(confirms int32) (btcutil.Amount, int32, error) {
	var balance btcutil.Amount
	var height int32
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		balances, err := w.balancesByAccount(tx, confirms)
		if err != nil {
			return err
		}
		for _, amount := range balances {
			balance += amount
		}
		height, err = storedSyncHeight(tx)
		return err
	})
	return balance, height, err
}

// CalculateAccountBalance returns the total of the unspent outputs of the given account with at least confirms
// confirmations. A confirms of 0 or less also counts unmined outputs.
func (w *Wallet) CalculateAccountBalance(account uint32, confirms int32) (btcutil.Amount, error) {
	var balance btcutil.Amount
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		balances, err := w.balancesByAccount(tx, confirms)
		balance = balances[account]
		return err
	})
	return balance, err
}

// CurrentAddress reuses the last external address if it is an unused
// BIP86 address. Otherwise it issues and watches a new address.
func (w *Wallet) CurrentAddress(account uint32) (btcutil.Address, error) {
	chainClient, err := w.requireChainClient()
	if err != nil {
		return nil, err
	}

	manager := w.Manager.ScopedKeyManager()

	// The address manager uses OnCommit on the walletdb tx to update the
	// in-memory state of the account state. But because the commit happens
	// _after_ the account manager internal lock has been released, there
	// is a chance for the address index to be accessed concurrently, even
	// though the closure in OnCommit re-acquires the lock. To avoid this
	// issue, we surround the whole address creation process with a lock.
	w.newAddrMtx.Lock()
	defer w.newAddrMtx.Unlock()

	var (
		addr    btcutil.Address
		created bool
	)
	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		addrmgrNs := tx.ReadWriteBucket(waddrmgrNamespaceKey)

		// An existing address is returned without the chain backend. A new one has to be watched by it, so it is
		// not created while a pearld client's connection is down: the request to watch it would wait for pearld.
		create := func() error {
			if chainClientDisconnected(chainClient) {
				return errChainNotConnected
			}
			created = true
			var err error
			addr, err = w.newAddress(addrmgrNs, account)
			return err
		}

		maddr, err := manager.LastExternalAddress(addrmgrNs, account)
		if err != nil {
			if waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound) {
				return create()
			}
			return err
		}

		// Get next chained address if the last one has already been
		// used.
		if maddr.Used(addrmgrNs) {
			return create()
		}

		addr = maddr.Address()
		return nil
	})
	if err != nil {
		return nil, err
	}

	// If a new address had to be created to satisfy the query, have the chain backend watch it.
	if created {
		err = chainClient.NotifyReceived([]btcutil.Address{addr})
		if err != nil {
			return nil, err
		}
	}

	return addr, nil
}

func (w *Wallet) taprootAddress(addr btcutil.Address) (waddrmgr.ManagedTaprootAddress, error) {
	ma, err := w.AddressInfo(addr)
	if err != nil {
		return nil, err
	}
	tr, ok := ma.(waddrmgr.ManagedTaprootAddress)
	if !ok {
		return nil, waddrmgr.ManagerError{ErrorCode: waddrmgr.ErrUnsupportedAddressType, Description: "expected a Taproot address"}
	}
	return tr, nil
}

// TaprootKey returns a fresh internal private key and the script commitment
// needed to sign for this output. Plain BIP86 outputs have no script root.
func (w *Wallet) TaprootKey(a btcutil.Address) (*btcec.PrivateKey, []byte, error) {
	addr, err := w.taprootAddress(a)
	if err != nil {
		return nil, nil, err
	}
	key, err := addr.PrivKey()
	if err != nil {
		return nil, nil, err
	}
	return key, addr.TapscriptRoot(), nil
}

// AccountOfAddress finds the account that an address is associated with.
func (w *Wallet) AccountOfAddress(a btcutil.Address) (uint32, error) {
	var account uint32
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)
		var err error
		_, account, err = w.Manager.AddrAccount(addrmgrNs, a)
		return err
	})
	return account, err
}

// AddressInfo returns detailed information regarding a wallet address.
func (w *Wallet) AddressInfo(a btcutil.Address) (waddrmgr.ManagedAddress, error) {
	var managedAddress waddrmgr.ManagedAddress
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)
		var err error
		managedAddress, err = w.Manager.Address(addrmgrNs, a)
		return err
	})
	return managedAddress, err
}

// AccountNumber returns the account number for an account name.
func (w *Wallet) AccountNumber(accountName string) (uint32, error) {
	manager := w.Manager.ScopedKeyManager()

	var account uint32
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)
		var err error
		account, err = manager.LookupAccount(addrmgrNs, accountName)
		return err
	})
	return account, err
}

// AccountName returns the name of an account.
func (w *Wallet) AccountName(accountNumber uint32) (string, error) {
	manager := w.Manager.ScopedKeyManager()

	var accountName string
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)
		var err error
		accountName, err = manager.AccountName(addrmgrNs, accountNumber)
		return err
	})
	return accountName, err
}

// RenameAccount sets the name for an account number to newName.
func (w *Wallet) RenameAccount(account uint32, newName string) error {
	manager := w.Manager.ScopedKeyManager()

	return walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		addrmgrNs := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		return manager.RenameAccount(addrmgrNs, account, newName)
	})
}

// NextAccount creates the next account and returns its account number.  The
// name must be unique to the account.  In order to support automatic seed
// restoring, new accounts may not be created when all of the previous 100
// accounts have no transaction history (this is a deviation from the BIP0044
// spec, which allows no unused account gaps).
func (w *Wallet) NextAccount(name string) (uint32, error) {
	manager := w.Manager.ScopedKeyManager()

	var account uint32
	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		addrmgrNs := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		var err error
		account, err = manager.NewAccount(addrmgrNs, name)
		return err
	})
	return account, err
}

// CreditCategory describes the type of wallet transaction output.  The category
// of "sent transactions" (debits) is always "send", and is not expressed by
// this type.
//
// TODO: This is a requirement of the RPC server and should be moved.
type CreditCategory byte

// These constants define the possible credit categories.
const (
	CreditReceive CreditCategory = iota
	CreditGenerate
	CreditImmature
)

// String returns the category as a string.  This string may be used as the
// JSON string for categories as part of listtransactions and gettransaction
// RPC responses.
func (c CreditCategory) String() string {
	switch c {
	case CreditReceive:
		return "receive"
	case CreditGenerate:
		return "generate"
	case CreditImmature:
		return "immature"
	default:
		return "unknown"
	}
}

// RecvCategory returns the category of received credit outputs from a
// transaction record.  The passed block chain height is used to distinguish
// immature from mature coinbase outputs.
//
// TODO: This is intended for use by the RPC server and should be moved out of
// this package at a later time.
func RecvCategory(details *wtxmgr.TxDetails, syncHeight int32, net *chaincfg.Params) CreditCategory {
	if blockchain.IsCoinBaseTx(&details.MsgTx) {
		if hasMinConfs(
			int32(net.CoinbaseMaturity), details.Block.Height,
			syncHeight,
		) {

			return CreditGenerate
		}
		return CreditImmature
	}
	return CreditReceive
}

// IsChange reports whether a wallet credit is change: an output the wallet pays back to itself in a transaction it
// funded. A payment received on one of the wallet's change addresses is therefore not change.
func IsChange(details *wtxmgr.TxDetails, cred wtxmgr.CreditRecord) bool {
	return cred.Change && len(details.Debits) > 0
}

// transactionEntries returns the listtransactions entries for one wallet transaction, in output order. Every output
// the wallet paid out lists a send and every output paid to the wallet lists a receive, so a payment from the wallet
// to its own address lists both. Change lists nothing, and neither does spending a received output: the spend is
// listed once, on the transaction that makes it.
//
// TODO: This should be moved to the jsonrpc package.
func transactionEntries(tx walletdb.ReadTx, details *wtxmgr.TxDetails, addrMgr *waddrmgr.Manager, syncHeight int32,
	net *chaincfg.Params) []btcjson.ListTransactionsResult {

	addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)
	funded := len(details.Debits) > 0
	fee := listingFee(details).ToPRL()
	receiveCategory := RecvCategory(details, syncHeight, net).String()

	base := btcjson.ListTransactionsResult{
		TxID:            details.Hash.String(),
		Generated:       blockchain.IsCoinBaseTx(&details.MsgTx),
		Time:            details.Received.Unix(),
		TimeReceived:    details.Received.Unix(),
		WalletConflicts: []string{},
	}
	if details.Block.Height != -1 {
		base.BlockHash = details.Block.Hash.String()
		base.BlockTime = details.Block.Time.Unix()
		base.Confirmations = int64(calcConf(details.Block.Height, syncHeight))
	}

	credits := make(map[uint32]wtxmgr.CreditRecord, len(details.Credits))
	for _, cred := range details.Credits {
		credits[cred.Index] = cred
	}

	var entries []btcjson.ListTransactionsResult
	for i, output := range details.MsgTx.TxOut {
		cred, toWallet := credits[uint32(i)]
		change := toWallet && IsChange(details, cred)
		paidOut := funded && !change
		received := toWallet && !change
		if !paidOut && !received {
			continue
		}

		entry := base
		entry.Vout = uint32(i)
		_, addrs, _, _ := txscript.ExtractPkScriptAddrs(output.PkScript, net)
		if len(addrs) == 1 {
			entry.Address = addrs[0].EncodeAddress()
		}
		amount := btcutil.Amount(output.Value).ToPRL()

		if paidOut {
			send := entry
			send.Category = "send"
			send.Amount = -amount
			send.Fee = &fee
			entries = append(entries, send)
		}
		if received {
			receive := entry
			receive.Category = receiveCategory
			receive.Amount = amount
			if len(addrs) == 1 {
				receive.Account = addressAccount(addrMgr, addrmgrNs, addrs[0])
			}
			entries = append(entries, receive)
		}
	}
	return entries
}

// listingFee returns the fee as listtransactions reports it, negated. It is 0 unless every input is the wallet's,
// since the wallet knows only the values of its own inputs.
func listingFee(details *wtxmgr.TxDetails) btcutil.Amount {
	if len(details.Debits) != len(details.MsgTx.TxIn) {
		return 0
	}
	var in, out btcutil.Amount
	for _, debit := range details.Debits {
		in += debit.Amount
	}
	for _, output := range details.MsgTx.TxOut {
		out += btcutil.Amount(output.Value)
	}
	return out - in
}

// addressAccount names the account that owns addr. A listing shows an empty account rather than failing when the
// wallet cannot name it.
func addressAccount(addrMgr *waddrmgr.Manager, ns walletdb.ReadBucket, addr btcutil.Address) string {
	mgr, account, err := addrMgr.AddrAccount(ns, addr)
	if err != nil {
		return ""
	}
	name, err := mgr.AccountName(ns, account)
	if err != nil {
		return ""
	}
	return name
}

// ListSinceBlock returns transactions after the supplied block and the
// continuation hash at the requested depth. Verify both cursor hashes in
// the view that lists the transactions, even on a same-height reorg.
func (w *Wallet) ListSinceBlock(after *chainhash.Hash, target int64) ([]btcjson.ListTransactionsResult, chainhash.Hash, error) {
	var cursor chainhash.Hash
	var start int32
	if target < 1 {
		return nil, cursor, errors.New("target confirmations must be positive")
	}
	if after != nil && *after != (chainhash.Hash{}) {
		height, err := w.BlockHeight(after)
		if err != nil {
			return nil, cursor, err
		}
		start = height + 1
	}

	entries := []btcjson.ListTransactionsResult{}
	var tip *waddrmgr.BlockStamp
	var checkStart, lookupCursor bool
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		var err error
		tip, err = waddrmgr.FetchSyncedTo(ns)
		if err != nil {
			return err
		}
		// Older disconnected wallets may have a height without a tip
		// hash. No backend can prove it agrees with that history.
		if tip.Height > 0 && tip.Hash == (chainhash.Hash{}) {
			return ErrBlockNotFound
		}
		hashAt := func(height int32) (chainhash.Hash, error) {
			switch height {
			case 0:
				return *w.chainParams.GenesisHash, nil
			case tip.Height:
				return tip.Hash, nil
			}
			hash, err := w.Manager.BlockHash(ns, height)
			if waddrmgr.IsError(err, waddrmgr.ErrBlockNotFound) {
				return chainhash.Hash{}, nil
			}
			if err != nil {
				return chainhash.Hash{}, err
			}
			return *hash, nil
		}
		if start > 0 {
			if start-1 > tip.Height {
				return ErrBlockNotFound
			}
			hash, err := hashAt(start - 1)
			if err != nil {
				return err
			}
			checkStart = hash == (chainhash.Hash{})
			if !checkStart && hash != *after {
				return ErrBlockNotFound
			}
		}
		if height := int64(tip.Height) + 1 - target; height >= 0 {
			cursor, err = hashAt(int32(height))
			if err != nil {
				return err
			}
			lookupCursor = cursor == (chainhash.Hash{})
		}
		return w.TxStore.RangeTransactions(tx.ReadBucket(wtxmgrNamespaceKey), start, -1, func(details []wtxmgr.TxDetails) (bool, error) {
			for i := range details {
				entries = append(entries, transactionEntries(tx, &details[i], w.Manager, tip.Height, w.chainParams)...)
			}
			return false, nil
		})
	})
	if err != nil || (!checkStart && !lookupCursor) {
		return entries, cursor, err
	}
	// For pruned history, require the backend to agree with the wallet
	// snapshot before supplying any missing hashes.
	client, err := w.requireConnectedChainClient()
	if err != nil {
		return nil, cursor, err
	}
	checkTip := func() error {
		hash, err := client.GetBlockHash(int64(tip.Height))
		if err != nil {
			return err
		}
		if *hash != tip.Hash {
			return ErrBlockNotFound
		}
		return nil
	}
	if err := checkTip(); err != nil {
		return nil, cursor, err
	}
	if checkStart {
		hash, err := client.GetBlockHash(int64(start - 1))
		if err != nil || *hash != *after {
			return nil, cursor, ErrBlockNotFound
		}
	}
	if lookupCursor {
		hash, err := client.GetBlockHash(int64(tip.Height) + 1 - target)
		if err != nil {
			return nil, cursor, err
		}
		cursor = *hash
	}
	if err := checkTip(); err != nil {
		return nil, cursor, err
	}
	return entries, cursor, nil
}

// storedSyncHeight returns the height the wallet is synced to as dbtx holds it, which is the height the transactions
// read through dbtx were recorded at. The manager's in-memory height moves only once a write transaction has
// committed, so it need not be the height dbtx holds.
func storedSyncHeight(dbtx walletdb.ReadTx) (int32, error) {
	syncedTo, err := waddrmgr.FetchSyncedTo(dbtx.ReadBucket(waddrmgrNamespaceKey))
	if err != nil {
		return 0, err
	}
	return syncedTo.Height, nil
}

// BlockHeight returns the height of the block with the given hash in the wallet's best chain. The genesis block is at
// height 0. The wallet stores the hashes of its most recent waddrmgr.MaxReorgDepth blocks, and these are searched
// first, from the sync height down. A hash that is not among them is looked up through a connected chain backend,
// and the height the backend answers is accepted only when it is below the stored hashes or where the stored hash is
// all-zero, because elsewhere the stored hashes are the wallet's best chain. Some existing wallets hold the all-zero
// hash at a height that a disconnected block rolled them back to. ErrBlockNotFound is returned for every other hash,
// including one from a branch the wallet does not follow and one above the wallet's sync height, and when the chain
// backend cannot be asked or does not know the block.
func (w *Wallet) BlockHeight(hash *chainhash.Hash) (int32, error) {
	if *hash == *w.chainParams.GenesisHash {
		return 0, nil
	}

	// lowest ends at the lowest height of the stored hashes that run without a gap down from the sync height.
	height, lowest := int32(-1), int32(0)
	zeroHeights := make(map[int32]bool)
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		synced, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}
		lowest = synced + 1
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		for h := lowest - 1; h >= 0; h-- {
			stored, err := w.Manager.BlockHash(ns, h)
			if waddrmgr.IsError(err, waddrmgr.ErrBlockNotFound) {
				return nil
			}
			if err != nil {
				return err
			}
			lowest = h
			if *stored == (chainhash.Hash{}) {
				zeroHeights[h] = true
			}
			if *stored == *hash {
				height = h
				return nil
			}
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	if height >= 0 {
		return height, nil
	}
	if lowest == 0 && len(zeroHeights) == 0 {
		return 0, ErrBlockNotFound
	}

	chainClient, err := w.requireConnectedChainClient()
	if err != nil {
		return 0, ErrBlockNotFound
	}
	height, err = chainClient.GetBlockHeight(hash)
	if err != nil {
		log.Debugf("Unable to look up the height of block %v through the chain backend: %v", hash, err)
		return 0, ErrBlockNotFound
	}
	if height <= 0 || (height >= lowest && !zeroHeights[height]) {
		return 0, ErrBlockNotFound
	}
	return height, nil
}

// GetTransaction reports the wallet's net payment excluding known fees.
// Read the confirmation height, credits and per-output details together.
func (w *Wallet) GetTransaction(hash *chainhash.Hash) (*btcjson.GetTransactionResult, error) {
	// Keep the signed bytes private while failed watch registration
	// can still cancel the reservation.
	w.pendingMu.Lock()
	defer w.pendingMu.Unlock()
	if w.submitting[*hash] {
		return nil, errSubmitting
	}
	var result *btcjson.GetTransactionResult
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		d, err := w.TxStore.TxDetails(tx.ReadBucket(wtxmgrNamespaceKey), hash)
		if err != nil || d == nil {
			return err
		}
		height, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}
		var raw bytes.Buffer
		raw.Grow(d.MsgTx.SerializeSize())
		if err := d.MsgTx.Serialize(&raw); err != nil {
			return err
		}

		// Include change so it cancels the corresponding part of the debit.
		// Keep amounts in grains until the final conversion to PRL.
		fee := listingFee(d)
		net := -fee
		for _, c := range d.Credits {
			net += c.Amount
		}
		for _, debit := range d.Debits {
			net -= debit.Amount
		}
		entries := transactionEntries(tx, d, w.Manager, height, w.chainParams)
		result = &btcjson.GetTransactionResult{
			Amount: net.ToPRL(), Fee: fee.ToPRL(),
			TxID: d.Hash.String(),
			Hex:  hex.EncodeToString(raw.Bytes()),
			Time: d.Received.Unix(), TimeReceived: d.Received.Unix(),
			WalletConflicts: []string{},
			Details:         make([]btcjson.GetTransactionDetailsResult, len(entries)),
		}
		if d.Block.Height != -1 {
			result.BlockHash = d.Block.Hash.String()
			result.BlockTime = d.Block.Time.Unix()
			result.Confirmations = int64(calcConf(d.Block.Height, height))
		}
		for i, entry := range entries {
			result.Details[i] = btcjson.GetTransactionDetailsResult{
				Account: entry.Account, Address: entry.Address,
				Amount: entry.Amount, Category: entry.Category, Fee: entry.Fee, Vout: entry.Vout,
			}
		}
		return nil
	})
	return result, err
}

// ListTransactions returns a slice of objects with details about a recorded transaction.  This is intended to be used
// for listtransactions RPC replies.
//
// Results are newest first. from and count are counted in transactions that list at least one entry, and one
// transaction can list several (a payment to several addresses lists one send for each), so callers paging through
// history must advance from by transactions, not entries.
func (w *Wallet) ListTransactions(from, count int) ([]btcjson.ListTransactionsResult, error) {
	entries := []btcjson.ListTransactionsResult{}
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		syncHeight, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}
		skipped, listed := 0, 0
		for details, err := range w.newestFirst(tx.ReadBucket(wtxmgrNamespaceKey)) {
			if err != nil {
				return err
			}
			if listed >= count {
				break
			}
			txEntries := transactionEntries(tx, details, w.Manager, syncHeight, w.chainParams)
			// A transfer to the wallet's own change lists nothing and must not count, or pages would drift from what
			// callers were shown.
			if len(txEntries) == 0 {
				continue
			}
			if skipped < from {
				skipped++
				continue
			}
			listed++
			entries = append(entries, txEntries...)
		}
		return nil
	})
	return entries, err
}

// ListAddressTransactions returns a slice of objects with details about recorded transactions that pay any address in
// a set of output scripts, oldest first. This is intended to be used for listaddresstransactions RPC replies.
func (w *Wallet) ListAddressTransactions(scripts map[string]struct{}) ([]btcjson.ListTransactionsResult, error) {
	entries := []btcjson.ListTransactionsResult{}
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		txmgrNs := tx.ReadBucket(wtxmgrNamespaceKey)
		syncHeight, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}
		return w.TxStore.RangeTransactions(txmgrNs, 0, -1, func(details []wtxmgr.TxDetails) (bool, error) {
			for i := range details {
				if !paysAnyOf(&details[i], scripts) {
					continue
				}
				entries = append(entries, transactionEntries(tx, &details[i], w.Manager, syncHeight, w.chainParams)...)
			}
			return false, nil
		})
	})
	return entries, err
}

func paysAnyOf(details *wtxmgr.TxDetails, scripts map[string]struct{}) bool {
	return slices.ContainsFunc(details.Credits, func(cred wtxmgr.CreditRecord) bool {
		_, ok := scripts[string(details.MsgTx.TxOut[cred.Index].PkScript)]
		return ok
	})
}

// ListAllTransactions returns the listtransactions entries of every wallet transaction, newest first. This is
// intended to be used for listalltransactions RPC replies.
func (w *Wallet) ListAllTransactions() ([]btcjson.ListTransactionsResult, error) {
	entries := []btcjson.ListTransactionsResult{}
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		syncHeight, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}
		for details, err := range w.newestFirst(tx.ReadBucket(wtxmgrNamespaceKey)) {
			if err != nil {
				return err
			}
			entries = append(entries, transactionEntries(tx, details, w.Manager, syncHeight, w.chainParams)...)
		}
		return nil
	})
	return entries, err
}

// newestFirst yields the wallet's transactions newest first: unmined ones in no particular order, then mined ones
// from the tip down, the last one recorded in each block first.
func (w *Wallet) newestFirst(txmgrNs walletdb.ReadBucket) iter.Seq2[*wtxmgr.TxDetails, error] {
	return func(yield func(*wtxmgr.TxDetails, error) bool) {
		err := w.TxStore.RangeTransactions(txmgrNs, -1, 0, func(details []wtxmgr.TxDetails) (bool, error) {
			for i := range slices.Backward(details) {
				if !yield(&details[i], nil) {
					return true, nil
				}
			}
			return false, nil
		})
		if err != nil {
			yield(nil, err)
		}
	}
}

// AccountBalanceResult is a single result for the Wallet.AccountBalances method.
type AccountBalanceResult struct {
	AccountNumber  uint32
	AccountName    string
	AccountBalance btcutil.Amount
}

// AccountBalances returns all accounts in the wallet and their balances, which count the unspent outputs with at
// least requiredConfs confirmations.
func (w *Wallet) AccountBalances(requiredConfs int32) ([]AccountBalanceResult, error) {
	manager := w.Manager.ScopedKeyManager()

	var results []AccountBalanceResult
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)

		lastAcct, err := manager.LastAccount(addrmgrNs)
		if err != nil {
			return err
		}
		balances, err := w.balancesByAccount(tx, requiredConfs)
		if err != nil {
			return err
		}
		for account := range balances {
			if account > lastAcct {
				return fmt.Errorf("an output pays account %d, beyond the last account %d", account, lastAcct)
			}
		}

		results = make([]AccountBalanceResult, lastAcct+1)
		for i := range results {
			accountName, err := manager.AccountName(addrmgrNs, uint32(i))
			if err != nil {
				return err
			}
			results[i] = AccountBalanceResult{
				AccountNumber:  uint32(i),
				AccountName:    accountName,
				AccountBalance: balances[uint32(i)],
			}
		}
		return nil
	})
	return results, err
}

// creditOlder reports whether credit a is older than credit b. Credits from the same transaction are ordered by output
// index, unmined credits by the time they were received and after every mined credit, and mined credits by block
// height. Credits mined in the same block are not ordered by the order they appear in the block.
func creditOlder(a, b *wtxmgr.Credit) bool {
	switch {
	case a.OutPoint.Hash == b.OutPoint.Hash:
		return a.OutPoint.Index < b.OutPoint.Index
	case a.Height == -1 && b.Height == -1:
		return a.Received.Before(b.Received)
	case a.Height == -1:
		return false
	case b.Height == -1:
		return true
	default:
		return a.Height < b.Height
	}
}

// ListUnspent returns the wallet's unlocked unspent outputs with at least minconf and at most maxconf confirmations,
// newest first: unmined outputs, then by block height.
func (w *Wallet) ListUnspent(minconf, maxconf int32) ([]*btcjson.ListUnspentResult, error) {
	var results []*btcjson.ListUnspentResult
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		addrmgrNs := tx.ReadBucket(waddrmgrNamespaceKey)
		manager := w.Manager.ScopedKeyManager()

		owned, err := w.ownedUnspent(tx)
		if err != nil {
			return err
		}
		sort.Slice(owned, func(i, j int) bool { return creditOlder(&owned[j].Credit, &owned[i].Credit) })

		results = make([]*btcjson.ListUnspentResult, 0, len(owned))
		for _, output := range owned {
			if output.Confs < minconf || output.Confs > maxconf || w.LockedOutpoint(output.OutPoint) {
				continue
			}
			accountName, err := manager.AccountName(addrmgrNs, output.Account)
			if err != nil {
				return err
			}

			results = append(results, &btcjson.ListUnspentResult{
				TxID:          output.OutPoint.Hash.String(),
				Vout:          output.OutPoint.Index,
				Address:       output.Address.EncodeAddress(),
				Account:       accountName,
				ScriptPubKey:  hex.EncodeToString(output.PkScript),
				Amount:        output.Amount.ToPRL(),
				Confirmations: int64(output.Confs),
				// The wallet holds the private key of every address it knows, so its taproot outputs are spendable.
				Spendable: txscript.GetScriptClass(output.PkScript) == txscript.WitnessV1TaprootTy,
			})
		}
		return nil
	})
	return results, err
}

// DumpWIFPrivateKey returns the WIF encoded private key for a
// single wallet address.
func (w *Wallet) DumpWIFPrivateKey(addr btcutil.Address) (string, error) {
	maddr, err := w.taprootAddress(addr)
	if err != nil {
		return "", err
	}

	wif, err := maddr.ExportPrivKey()
	if err != nil {
		return "", err
	}
	return wif.String(), nil
}

// LockedOutpoint returns whether an outpoint has been marked as locked and
// should not be used as an input for created transactions.
func (w *Wallet) LockedOutpoint(op wire.OutPoint) bool {
	w.lockedOutpointsMtx.Lock()
	defer w.lockedOutpointsMtx.Unlock()

	_, locked := w.lockedOutpoints[op]
	return locked
}

// LockOutpoint marks an outpoint as locked, that is, it should not be used as
// an input for newly created transactions.
func (w *Wallet) LockOutpoint(op wire.OutPoint) {
	w.lockedOutpointsMtx.Lock()
	defer w.lockedOutpointsMtx.Unlock()

	w.lockedOutpoints[op] = struct{}{}
}

// UnlockOutpoint marks an outpoint as unlocked, that is, it may be used as an
// input for newly created transactions.
func (w *Wallet) UnlockOutpoint(op wire.OutPoint) {
	w.lockedOutpointsMtx.Lock()
	defer w.lockedOutpointsMtx.Unlock()

	delete(w.lockedOutpoints, op)
}

// ResetLockedOutpoints resets the set of locked outpoints so all may be used
// as inputs for new transactions.
func (w *Wallet) ResetLockedOutpoints() {
	w.lockedOutpointsMtx.Lock()
	defer w.lockedOutpointsMtx.Unlock()

	w.lockedOutpoints = map[wire.OutPoint]struct{}{}
}

// LockedOutpoints returns a slice of currently locked outpoints.  This is
// intended to be used by marshaling the result as a JSON array for
// listlockunspent RPC results.
func (w *Wallet) LockedOutpoints() []btcjson.TransactionInput {
	w.lockedOutpointsMtx.Lock()
	defer w.lockedOutpointsMtx.Unlock()

	locked := make([]btcjson.TransactionInput, len(w.lockedOutpoints))
	i := 0
	for op := range w.lockedOutpoints {
		locked[i] = btcjson.TransactionInput{
			Txid: op.Hash.String(),
			Vout: op.Index,
		}
		i++
	}
	return locked
}

// resendUnminedTxsAfterRescan refills a full node's mempool, which forgets pending transactions across restarts. Under
// SPV there is no mempool to refill and every announcement is the user's explicit call (rebroadcasttransaction), so
// nothing is resent there.
func (w *Wallet) resendUnminedTxsAfterRescan() {
	chainClient := w.ChainClient()
	if chainClient == nil || chainClient.BackEnd() == "neutrino" {
		return
	}

	txs, err := w.paymentsToRelay(nil)
	if err != nil {
		log.Errorf("Unable to retrieve unconfirmed transactions to resend: %v", err)
		return
	}

	// A resend cannot undo a previous publication. Only a chain event or
	// explicit removal can free the inputs of an exposed transaction.
	for _, tx := range txs {
		if err := relayTransaction(chainClient, tx); err != nil {
			log.Warnf("Retaining pending transaction %v after resend: %v", tx.TxHash(), err)
		}
	}
}

// NewAddress returns the next external chained address for a wallet.
func (w *Wallet) NewAddress(account uint32) (btcutil.Address, error) {
	chainClient, err := w.requireConnectedChainClient()
	if err != nil {
		return nil, err
	}

	// The address manager uses OnCommit on the walletdb tx to update the
	// in-memory state of the account state. But because the commit happens
	// _after_ the account manager internal lock has been released, there
	// is a chance for the address index to be accessed concurrently, even
	// though the closure in OnCommit re-acquires the lock. To avoid this
	// issue, we surround the whole address creation process with a lock.
	w.newAddrMtx.Lock()
	defer w.newAddrMtx.Unlock()

	var addr btcutil.Address
	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		addrmgrNs := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		var err error
		addr, err = w.newAddress(addrmgrNs, account)
		return err
	})
	if err != nil {
		return nil, err
	}

	// Notify the rpc server about the newly created address.
	err = chainClient.NotifyReceived([]btcutil.Address{addr})
	if err != nil {
		return nil, err
	}

	return addr, nil
}

// newAddress returns the next external chained address of the account.
//
// NOTE: This method requires the caller to use the backend's NotifyReceived
// method in order to detect when an on-chain transaction pays to the address
// being created.
func (w *Wallet) newAddress(addrmgrNs walletdb.ReadWriteBucket, account uint32) (btcutil.Address, error) {
	addrs, err := w.Manager.ScopedKeyManager().NextExternalAddresses(addrmgrNs, account, 1)
	if err != nil {
		return nil, err
	}

	return addrs[0].Address(), nil
}

// NewChangeAddress returns a new change address for a wallet.
func (w *Wallet) NewChangeAddress(account uint32) (btcutil.Address, error) {
	chainClient, err := w.requireConnectedChainClient()
	if err != nil {
		return nil, err
	}

	// The address manager uses OnCommit on the walletdb tx to update the
	// in-memory state of the account state. But because the commit happens
	// _after_ the account manager internal lock has been released, there
	// is a chance for the address index to be accessed concurrently, even
	// though the closure in OnCommit re-acquires the lock. To avoid this
	// issue, we surround the whole address creation process with a lock.
	w.newAddrMtx.Lock()
	defer w.newAddrMtx.Unlock()

	var addr btcutil.Address
	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		addrmgrNs := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		var err error
		addr, err = w.newChangeAddress(addrmgrNs, account)
		return err
	})
	if err != nil {
		return nil, err
	}

	// Notify the rpc server about the newly created address.
	err = chainClient.NotifyReceived([]btcutil.Address{addr})
	if err != nil {
		return nil, err
	}

	return addr, nil
}

// newChangeAddress returns a new change address for the wallet.
//
// NOTE: This method requires the caller to use the backend's NotifyReceived
// method in order to detect when an on-chain transaction pays to the address
// being created.
func (w *Wallet) newChangeAddress(addrmgrNs walletdb.ReadWriteBucket, account uint32) (btcutil.Address, error) {
	addrs, err := w.Manager.ScopedKeyManager().NextInternalAddresses(addrmgrNs, account, 1)
	if err != nil {
		return nil, err
	}

	return addrs[0].Address(), nil
}

// hasMinConfs returns whether a transaction has met at least minConf
// confirmations at the current block height.
func hasMinConfs(minConf, txHeight, curHeight int32) bool {
	return calcConf(txHeight, curHeight) >= minConf
}

// calcConf returns the number of confirmations for a transaction given its
// containing block height and the current best block height. Unconfirmed
// transactions have a height of -1 and are considered to have 0 confirmations.
func calcConf(txHeight, curHeight int32) int32 {
	switch {
	// Unconfirmed transactions have 0 confirmations.
	case txHeight == -1:
		return 0

	// A transaction in a block after the current best block is considered
	// unconfirmed. This can happen during a chain reorg.
	case txHeight > curHeight:
		return 0

	// Confirmed transactions have at least one confirmation.
	default:
		return curHeight - txHeight + 1
	}
}

// TotalReceivedForAddr iterates through a wallet's transaction history, returning the total amount received for a
// single wallet address in transactions with at least minConf confirmations. A minConf of 0 or less also counts
// unmined transactions.
func (w *Wallet) TotalReceivedForAddr(addr btcutil.Address, minConf int32) (btcutil.Amount, error) {
	var amount btcutil.Amount
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		txmgrNs := tx.ReadBucket(wtxmgrNamespaceKey)

		synced, err := storedSyncHeight(tx)
		if err != nil {
			return err
		}

		var (
			addrStr    = addr.EncodeAddress()
			stopHeight int32
		)

		if minConf > 0 {
			stopHeight = synced - minConf + 1
			// No block has minConf confirmations. A negative stop height would range over every transaction.
			if stopHeight < 0 {
				return nil
			}
		} else {
			stopHeight = -1
		}
		rangeFn := func(details []wtxmgr.TxDetails) (bool, error) {
			for i := range details {
				detail := &details[i]
				for _, cred := range detail.Credits {
					pkScript := detail.MsgTx.TxOut[cred.Index].PkScript
					_, addrs, _, err := txscript.ExtractPkScriptAddrs(pkScript,
						w.chainParams)
					// An error creating addresses from the output script only
					// indicates a non-standard script, so ignore this credit.
					if err != nil {
						continue
					}
					for _, a := range addrs {
						if addrStr == a.EncodeAddress() {
							amount += cred.Amount
							break
						}
					}
				}
			}
			return false, nil
		}
		return w.TxStore.RangeTransactions(txmgrNs, 0, stopHeight, rangeFn)
	})
	return amount, err
}

// A supplied transaction may spend external inputs. Both kinds of wallet
// send must still own all selected credits when they are recorded. Only a
// first full-node send can be cancelled on a definite rejection.
// SendOutputs creates and sends payment transactions. Coin selection is performed by the wallet, choosing inputs
// largest first from the Taproot UTXOs of the given account. It returns the transaction upon success. Under SPV,
// success means the payment is retained as pending, even if peers reject it. Rebroadcast that transaction by txid
// instead of creating a retry.
func (w *Wallet) SendOutputs(outputs []*wire.TxOut, account uint32, minconf int32,
	satPerKb btcutil.Amount) (*wire.MsgTx, error) {

	if len(outputs) == 0 {
		return nil, txauthor.ErrNoOutputs
	}

	// Ensure the outputs to be created adhere to the network's consensus rules.
	for _, output := range outputs {
		err := txrules.CheckOutput(output, txrules.DefaultRelayFeePerKb)
		if err != nil {
			return nil, err
		}
	}

	// Create the transaction and persist it before broadcasting. Under SPV, pending transactions are rebroadcast
	// explicitly by txid.
	chainClient, err := w.requireConnectedChainClient()
	if err != nil {
		return nil, err
	}
	if chainClient.BackEnd() == "neutrino" {
		// Fail an offline send before signing or exposing any transaction. Peers can disconnect after this
		// check, so a later relay failure must still leave the stored payment pending.
		progress, err := chainClient.SyncProgress()
		if err != nil {
			return nil, fmt.Errorf("unable to check SPV peer connections: %w", err)
		}
		if progress.Connections == 0 {
			return nil, fmt.Errorf("%w: no connected peers", chain.ErrTxNotRelayed)
		}
	}

	// Reserve the selected inputs before another send can select them.
	var ourAddrs []btcutil.Address
	created, err := w.createTx(outputs, account, minconf, satPerKb, func(tx *txauthor.AuthoredTx) error {
		if chainClient, err = w.requireConnectedChainClient(); err != nil {
			return err
		}
		ourAddrs, err = w.recordTransaction(tx.Tx, true)
		return err
	})
	if err != nil {
		return nil, err
	}
	if err := w.publishPayment(chainClient, created.Tx, ourAddrs, true); err != nil {
		return nil, err
	}
	return created.Tx, nil
}

// PublishTransaction records and relays a signed transaction supplied by a
// caller. Its bytes may already have been broadcast elsewhere.
func (w *Wallet) PublishTransaction(tx *wire.MsgTx) error {
	client, err := w.requireConnectedChainClient()
	if err != nil {
		return err
	}
	addrs, err := w.recordTransaction(tx, false)
	if err != nil {
		return err
	}
	return w.publishPayment(client, tx, addrs, false)
}

// recordTransaction stores a local payment. Unlike a transaction received
// from the backend, a local proposal cannot replace another pending spend.
func (w *Wallet) recordTransaction(tx *wire.MsgTx, firstAttempt bool) ([]btcutil.Address, error) {
	rec, err := wtxmgr.NewTxRecordFromMsgTx(tx, time.Now())
	if err != nil {
		return nil, err
	}
	w.pendingMu.Lock()
	defer w.pendingMu.Unlock()
	if w.submitting[rec.Hash] {
		return nil, errSubmitting
	}
	for _, in := range tx.TxIn {
		if w.submitting[in.PreviousOutPoint.Hash] {
			return nil, errSubmitting
		}
	}
	var addrs []btcutil.Address
	err = walletdb.Update(w.db, func(dbtx walletdb.ReadWriteTx) error {
		ns := dbtx.ReadBucket(wtxmgrNamespaceKey)
		if err := w.TxStore.CheckLocalSpend(ns, rec, firstAttempt); err != nil {
			return err
		}
		var err error
		addrs, err = w.addRelevantTx(dbtx, rec, nil)
		return err
	})
	if err != nil {
		return nil, err
	}
	if firstAttempt {
		if w.submitting == nil {
			w.submitting = make(map[chainhash.Hash]bool)
		}
		w.submitting[rec.Hash] = true
	}
	return addrs, nil
}

// relayTransaction normalizes duplicate replies without touching the store.
// Even an "already confirmed" response lacks the block needed to move the
// transaction to mined history and preserve spends of its change.
func relayTransaction(client chain.Interface, tx *wire.MsgTx) error {
	_, err := client.SendRawTransaction(tx)
	if duplicateReply(err) {
		return nil
	}
	return err
}

func duplicateReply(err error) bool {
	return errors.Is(err, chain.ErrTxAlreadyInMempool) || errors.Is(err, chain.ErrTxAlreadyConfirmed)
}

func (w *Wallet) publishPayment(client chain.Interface, tx *wire.MsgTx, addrs []btcutil.Address, firstAttempt bool) error {
	id := tx.TxHash()
	if firstAttempt {
		defer func() {
			w.pendingMu.Lock()
			delete(w.submitting, id)
			w.pendingMu.Unlock()
		}()
	}
	if err := client.NotifyReceived(addrs); err != nil {
		if firstAttempt && client.BackEnd() != "neutrino" {
			return w.cancelSubmission(id, err)
		}
		log.Warnf("Unable to watch pending transaction %v: %v", id, err)
	}
	_, err := client.SendRawTransaction(tx)
	if err == nil || (client.BackEnd() != "neutrino" && duplicateReply(err)) {
		return nil
	}
	// Only a definite rejection of our first pearld attempt establishes
	// failure. SPV relay results and lost replies leave the payment pending.
	var nodeErr *btcjson.RPCError
	if client.BackEnd() != "neutrino" && errors.As(err, &nodeErr) {
		if firstAttempt {
			return w.cancelSubmission(id, err)
		}
		return err
	}
	log.Warnf("Retaining pending transaction %v after broadcast: %q", id, err)
	return nil
}

// Report a failed send only after its reservation is gone. A concurrent
// confirmation or a failed database update must not invite a second payment.
func (w *Wallet) cancelSubmission(id chainhash.Hash, cause error) error {
	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(wtxmgrNamespaceKey)
		details, err := w.pendingTxDetails(ns, id)
		if err != nil {
			return err
		}
		return w.TxStore.RemoveUnminedTx(ns, &details.TxRecord)
	})
	if err != nil && !errors.Is(err, ErrNoTx) {
		log.Warnf("Retaining transaction %v after %v: %v", id, cause, err)
		return nil
	}
	return cause
}

// ChainParams returns the network parameters for the blockchain the wallet
// belongs to.
func (w *Wallet) ChainParams() *chaincfg.Params {
	return w.chainParams
}

// SyncedTo calls the `SyncedTo` method on the wallet's manager.
func (w *Wallet) SyncedTo() waddrmgr.BlockStamp {
	return w.Manager.SyncedTo()
}

// Create creates an new wallet, writing it to an empty database.  If the passed
// root key is non-nil, it is used.  Otherwise, a secure random seed of the
// recommended length is generated.
func Create(db walletdb.DB, pubPass, privPass []byte,
	rootKey *hdkeychain.ExtendedKey, params *chaincfg.Params,
	birthday time.Time) error {

	// If no root key was provided, we create one now from a random seed.
	if rootKey == nil {
		hdSeed, err := hdkeychain.GenerateSeed(
			hdkeychain.RecommendedSeedLen,
		)
		if err != nil {
			return err
		}

		// Derive the master extended key from the seed.
		rootKey, err = hdkeychain.NewMaster(hdSeed, params)
		if err != nil {
			return fmt.Errorf("failed to derive master extended " +
				"key")
		}
	}

	// The wallet derives its keys from the root key, so it must be private.
	if !rootKey.IsPrivate() {
		return errors.New("need an extended private key to create a wallet")
	}

	return walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		addrmgrNs, err := tx.CreateTopLevelBucket(waddrmgrNamespaceKey)
		if err != nil {
			return err
		}
		txmgrNs, err := tx.CreateTopLevelBucket(wtxmgrNamespaceKey)
		if err != nil {
			return err
		}

		err = waddrmgr.Create(
			addrmgrNs, rootKey, pubPass, privPass, params, nil,
			birthday,
		)
		if err != nil {
			return err
		}

		return wtxmgr.Create(txmgrNs)
	})
}

// Open loads an already-created wallet from the passed database and namespaces.  The wallet syncs with address
// recovery, looking recoveryWindow addresses past the last used one on each branch.
func Open(db walletdb.DB, pubPass []byte, params *chaincfg.Params) (*Wallet, error) {
	var (
		addrMgr *waddrmgr.Manager
		txMgr   *wtxmgr.Store
	)

	// Create our references to the address and transaction managers, as they are backed by the database. Each store
	// refuses to open unless its stored version is the only one any release has written, so opening only reads the
	// database.
	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		addrMgrBucket := tx.ReadBucket(waddrmgrNamespaceKey)
		if addrMgrBucket == nil {
			return errors.New("missing address manager namespace")
		}
		txMgrBucket := tx.ReadBucket(wtxmgrNamespaceKey)
		if txMgrBucket == nil {
			return errors.New("missing transaction manager namespace")
		}

		var err error
		addrMgr, err = waddrmgr.Open(addrMgrBucket, pubPass, params)
		if err != nil {
			return err
		}
		txMgr, err = wtxmgr.Open(txMgrBucket, params)
		if err != nil {
			return err
		}

		return nil
	})
	if err != nil {
		return nil, err
	}

	log.Infof("Opened wallet") // TODO: log balance? last sync height?

	w := &Wallet{
		publicPassphrase:  pubPass,
		db:                db,
		Manager:           addrMgr,
		TxStore:           txMgr,
		lockedOutpoints:   map[wire.OutPoint]struct{}{},
		recoveryWindow:    recoveryWindow,
		chainParams:       params,
		quit:              make(chan struct{}),
		syncRetryInterval: defaultSyncRetryInterval,
	}

	return w, nil
}
