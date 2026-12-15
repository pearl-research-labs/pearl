// Copyright (c) 2025-2026 The Pearl Research Labs
// Copyright (c) 2015-2016 The Decred developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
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

	// newAddrMtx serializes address issuance through the database commit
	// and its callbacks, which advance the cached index after the manager
	// releases its lock. Receive watches and rescan setup share this lock
	// so a new address cannot fall between watch sets.
	newAddrMtx    sync.Mutex
	failedWatches map[uint32]btcutil.Address // guarded by newAddrMtx

	// Serialize changes to input locks and in-flight payments with local
	// recording and removal. Never hold this lock across network calls.
	pendingMu       sync.Mutex
	submitting      map[chainhash.Hash]bool
	lockedOutpoints map[wire.OutPoint]struct{}

	// recoveryWindow is the recovery look-ahead, the constant of the same name.  Tests set it to 0 to sync without
	// recovery.
	recoveryWindow uint32

	// The chain notification loop owns this set. A hit on a still unissued
	// script hands the block back to discovery before advancing the checkpoint.
	liveLookahead map[string]struct{}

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

// Synchronize attaches the chain service and starts processing block notifications.
func (w *Wallet) Synchronize(chainClient chain.Interface) {
	// Hold quitMu until the notification handler is counted in wg, so Stop cannot close quit, and WaitForShutdown
	// cannot wait on wg, between the check and the wg.Add.
	w.quitMu.Lock()
	defer w.quitMu.Unlock()
	select {
	case <-w.quit:
		return
	default:
	}

	w.chainClientLock.Lock()
	if w.chainClient != nil {
		w.chainClientLock.Unlock()
		return
	}
	w.chainClient = chainClient

	w.chainClientLock.Unlock()

	w.wg.Add(1)
	go w.handleChainNotifications()
}

// requireChainClient checks for an attached chain client. It does not check peer or sync status.
func (w *Wallet) requireChainClient() (chain.Interface, error) {
	chainClient := w.ChainClient()
	if chainClient == nil {
		return nil, errChainNotConnected
	}
	return chainClient, nil
}

var errChainNotConnected = errors.New("wallet is not connected to a chain backend")

// ChainClient returns the current chain connection.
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

	// Close quit under quitMu, so that Synchronize either counts its handler in wg first or sees quit closed.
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
			// Interrupt pending recovery requests before the wallet waits
			// for the notification handler to exit.
			client.Stop()
			client.WaitForShutdown()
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

// ChainSynced reports completion of the last recovery scan. SyncProgress
// also checks connectivity and the current tips before permitting a send.
func (w *Wallet) ChainSynced() bool {
	w.chainClientSyncMtx.Lock()
	synced := w.chainClientSynced
	w.chainClientSyncMtx.Unlock()
	return synced
}

func (w *Wallet) SetChainSynced(synced bool) {
	w.chainClientSyncMtx.Lock()
	w.chainClientSynced = synced
	w.chainClientSyncMtx.Unlock()
}

// withUnlocked serializes preparation, signing and recording. Network
// publication happens after releasing the signing lock.
func (w *Wallet) withUnlocked(f func() error) error {
	w.lockStateMu.Lock()
	defer w.lockStateMu.Unlock()

	// A timed unlock that expired while another creation held the mutex locks the wallet before this creation can
	// start, even if this call took the mutex before the relock timer's callback.
	if !w.relockAt.IsZero() && !time.Now().Before(w.relockAt) {
		w.lockManager()
	}
	if w.Manager.IsLocked() {
		return waddrmgr.ManagerError{
			ErrorCode:   waddrmgr.ErrLocked,
			Description: "address manager is locked",
		}
	}

	return f()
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

// ChangePrivatePassphrase serializes passphrase changes with locking and
// unlocking and preserves the wallet's lock state.
func (w *Wallet) ChangePrivatePassphrase(oldPass, newPass []byte) error {
	w.lockStateMu.Lock()
	defer w.lockStateMu.Unlock()

	return walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		addrmgrNs := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		return w.Manager.ChangePassphrase(
			addrmgrNs, oldPass, newPass, &waddrmgr.DefaultScryptOptions,
		)
	})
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

// Create creates a new wallet, writing it to an empty database.  If the passed
// root key is non-nil, it is used.  Otherwise, a secure random seed of the
// recommended length is generated.
func Create(db walletdb.DB, pubPass, privPass []byte,
	rootKey *hdkeychain.ExtendedKey, params *chaincfg.Params,
	birthday time.Time) error {
	return createWalletDB(db, pubPass, privPass, rootKey, params, birthday, 1)
}

func createWalletDB(db walletdb.DB, pubPass, privPass []byte, rootKey *hdkeychain.ExtendedKey,
	params *chaincfg.Params, birthday time.Time, count uint32) error {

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

		err = waddrmgr.CreateWithAccounts(
			addrmgrNs, rootKey, pubPass, privPass, params, nil,
			birthday, count,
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

	log.Info("Opened wallet")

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
