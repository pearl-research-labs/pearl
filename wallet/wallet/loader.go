// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

const (
	// WalletDBName specified the database filename for the wallet.
	WalletDBName = "wallet.db"

	// DefaultDBTimeout is the default timeout value when opening the wallet
	// database.
	DefaultDBTimeout = 60 * time.Second
)

var (
	// ErrLoaded describes the error condition of attempting to load or
	// create a wallet when the loader has already done so.
	ErrLoaded = errors.New("wallet already loaded")

	// ErrNotLoaded describes the error condition of attempting to close a
	// loaded wallet when a wallet has not been loaded.
	ErrNotLoaded = errors.New("wallet is not loaded")

	// ErrExists describes the error condition of attempting to create a new
	// wallet when one exists already.
	ErrExists = errors.New("wallet already exists")
)

// Loader implements the creating of new and opening of existing wallets.
//
// Loader is safe for concurrent access.
type Loader struct {
	chainParams *chaincfg.Params
	dbDirPath   string
	timeout     time.Duration
	wallet      *Wallet
	db          walletdb.DB
	mu          sync.Mutex

	// syncRetryInterval is the wait between attempts of the initial sync of a wallet the loader opens.  Tests
	// shorten it.
	syncRetryInterval time.Duration
}

// NewLoader constructs a Loader for the wallet database in dbDirPath.  timeout bounds the wait for the database's
// file lock.  The database is opened without freelist sync, and the wallet syncs with address recovery (see Open).
func NewLoader(chainParams *chaincfg.Params, dbDirPath string, timeout time.Duration) *Loader {
	return &Loader{
		chainParams:       chainParams,
		dbDirPath:         dbDirPath,
		timeout:           timeout,
		syncRetryInterval: defaultSyncRetryInterval,
	}
}

// CreateNewWallet creates a new wallet using the provided public and private
// passphrases.  The seed is optional.  If non-nil, addresses are derived from
// this seed.  If nil, a secure random seed is generated.
func (l *Loader) CreateNewWallet(pubPassphrase, privPassphrase, seed []byte,
	bday time.Time) (*Wallet, error) {
	return l.CreateWithAccounts(pubPassphrase, privPassphrase, seed, bday, 1)
}

// CreateWithAccounts initializes all requested accounts atomically. Count
// includes the default account. Additional accounts require a supplied seed.
func (l *Loader) CreateWithAccounts(pubPassphrase, privPassphrase, seed []byte,
	bday time.Time, count uint32) (*Wallet, error) {

	if count == 0 || count > waddrmgr.MaxAccountNum+1 || (seed == nil && count > 1) {
		return nil, fmt.Errorf("invalid account count %d", count)
	}

	var (
		rootKey *hdkeychain.ExtendedKey
		err     error
	)

	// If a seed was specified, we check its length now. If no seed is
	// passed, the wallet will create a new random one.
	if seed != nil {
		if len(seed) < hdkeychain.MinSeedBytes ||
			len(seed) > hdkeychain.MaxSeedBytes {

			return nil, hdkeychain.ErrInvalidSeedLen
		}

		// Derive the master extended key from the seed.
		rootKey, err = hdkeychain.NewMaster(seed, l.chainParams)
		if err != nil {
			return nil, fmt.Errorf("failed to derive master " +
				"extended key")
		}
	}

	defer l.mu.Unlock()
	l.mu.Lock()

	if l.wallet != nil {
		return nil, ErrLoaded
	}

	exists, err := l.WalletExists()
	if err != nil {
		return nil, err
	}
	if exists {
		return nil, ErrExists
	}

	dbPath := filepath.Join(l.dbDirPath, WalletDBName)

	// Create the wallet database backed by bolt db.
	err = os.MkdirAll(l.dbDirPath, 0700)
	if err != nil {
		return nil, err
	}
	db, err := walletdb.Create("bdb", dbPath, true, l.timeout, false)
	if err != nil {
		return nil, err
	}

	// Close the file on every failed create or open so a retry can acquire it.
	defer func() {
		if l.wallet == nil {
			_ = db.Close()
		}
	}()

	// Initialize the newly created database for the wallet before opening.
	err = createWalletDB(
		db, pubPassphrase, privPassphrase, rootKey, l.chainParams, bday, count,
	)
	if err != nil {
		return nil, err
	}

	// Open the newly-created wallet.
	w, err := Open(db, pubPassphrase, l.chainParams)
	if err != nil {
		return nil, err
	}
	w.syncRetryInterval = l.syncRetryInterval
	w.Start()

	l.db = db
	l.wallet = w
	return w, nil
}

// OpenExistingWallet opens the wallet from the loader's wallet database path
// and the public passphrase.
func (l *Loader) OpenExistingWallet(pubPassphrase []byte) (*Wallet, error) {
	defer l.mu.Unlock()
	l.mu.Lock()

	if l.wallet != nil {
		return nil, ErrLoaded
	}

	// Ensure that the network directory exists.
	err := checkCreateDir(l.dbDirPath)
	if err != nil {
		return nil, err
	}

	// Open the database using the boltdb backend.
	dbPath := filepath.Join(l.dbDirPath, WalletDBName)
	l.db, err = walletdb.Open("bdb", dbPath, true, l.timeout, false)
	if err != nil {
		log.Errorf("Failed to open database: %v", err)
		return nil, err
	}

	w, err := Open(l.db, pubPassphrase, l.chainParams)
	if err != nil {
		// If opening the wallet fails (e.g. because of wrong
		// passphrase), we must close the backing database to
		// allow future calls to walletdb.Open().
		e := l.db.Close()
		if e != nil {
			log.Warnf("Error closing database: %v", e)
		}

		return nil, err
	}
	w.syncRetryInterval = l.syncRetryInterval
	w.Start()

	l.wallet = w
	return w, nil
}

// WalletExists returns whether a file exists at the loader's database path.
// This may return an error for unexpected I/O failures.
func (l *Loader) WalletExists() (bool, error) {
	dbPath := filepath.Join(l.dbDirPath, WalletDBName)
	return fileExists(dbPath)
}

// LoadedWallet returns the loaded wallet, if any, and a bool for whether the
// wallet has been loaded or not.  If true, the wallet pointer should be safe to
// dereference.
func (l *Loader) LoadedWallet() (*Wallet, bool) {
	l.mu.Lock()
	w := l.wallet
	l.mu.Unlock()
	return w, w != nil
}

// UnloadWallet stops the loaded wallet, if any, and closes the wallet database.
// This returns ErrNotLoaded if the wallet has not been loaded with
// CreateNewWallet or LoadExistingWallet.  The Loader may be reused if this
// function returns without error.
func (l *Loader) UnloadWallet() error {
	defer l.mu.Unlock()
	l.mu.Lock()

	if l.wallet == nil {
		return ErrNotLoaded
	}

	l.wallet.Stop()
	l.wallet.WaitForShutdown()
	l.wallet.Manager.Close()
	err := l.db.Close()
	if err != nil {
		return err
	}

	l.wallet = nil
	l.db = nil
	return nil
}

func fileExists(filePath string) (bool, error) {
	_, err := os.Stat(filePath)
	if err != nil {
		if os.IsNotExist(err) {
			return false, nil
		}
		return false, err
	}
	return true, nil
}
