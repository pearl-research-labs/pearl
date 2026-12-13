// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

const (
	// birthdayBlockDelta is the maximum time delta allowed between our
	// birthday timestamp and our birthday block's timestamp when searching
	// for a better birthday block candidate (if possible).
	birthdayBlockDelta = 2 * time.Hour
)

func (w *Wallet) handleChainNotifications() {
	defer w.wg.Done()

	chainClient, err := w.requireChainClient()
	if err != nil {
		log.Errorf("handleChainNotifications called without RPC client")
		return
	}

	waitForSync := func(birthdayBlock *waddrmgr.BlockStamp) error {
		// We start with a retry delay of 0 to execute the first attempt
		// immediately.
		var retryDelay time.Duration
		for {
			select {
			case <-time.After(retryDelay):
				// Set the delay to the configured value in case
				// we actually need to re-try.
				retryDelay = w.syncRetryInterval

				err = w.syncWithChain(birthdayBlock)
				if err != nil {
					if w.ShuttingDown() {
						return ErrWalletShuttingDown
					}

					log.Errorf("Unable to synchronize wallet to chain, trying again in %s: %v",
						w.syncRetryInterval, err)

					continue
				}

				return nil

			case <-w.quitChan():
				return ErrWalletShuttingDown
			}
		}
	}

	// resync checks the birthday block, so that the sync does not miss relevant events, and then syncs with the backend.
	resync := func() error {
		w.SetChainSynced(false)
		birthdayStore := &walletBirthdayStore{
			db:      w.db,
			manager: w.Manager,
		}
		birthdayBlock, err := birthdaySanityCheck(chainClient, birthdayStore)
		if err != nil && !waddrmgr.IsError(err, waddrmgr.ErrBirthdayBlockNotSet) {
			log.Errorf("Unable to sanity check wallet birthday block: %v", err)
		}

		return waitForSync(birthdayBlock)
	}

	for {
		select {
		case n, ok := <-chainClient.Notifications():
			if !ok {
				return
			}

			var notificationName string
			var err error
			switch n := n.(type) {
			case chain.ClientConnected:
				if err := resync(); err != nil {
					log.Infof("Stopped waiting for wallet sync due to error: %v", err)

					return
				}

			case chain.BlockDisconnected:
				notificationName = "block disconnected"
				err = w.disconnectBlock(wtxmgr.BlockMeta(n))
			case chain.FilteredBlockConnected:
				notificationName = "filtered block connected"
				err = w.applyBlock(n)
			case *chain.RescanFinished:
				notificationName = "rescan finished"
				tip := w.Manager.SyncedTo()
				if n.Hash == nil || tip.Hash != *n.Hash || tip.Height != n.Height {
					err = wtxmgr.ErrBlockReplaced
				} else {
					w.SetChainSynced(true)
					log.Infof("Finished rescan (synced to block %s, height %d)", n.Hash, n.Height)
				}
			case error:
				notificationName = "rescan"
				err = n
			}
			if err == nil {
				continue
			}
			w.SetChainSynced(false)
			log.Errorf("Unable to process chain backend %v notification: %v", notificationName, err)
			select {
			case <-time.After(w.syncRetryInterval):
			case <-w.quitChan():
				return
			}
			if err := resync(); err != nil {
				return
			}
		case <-w.quit:
			return
		}
	}
}

// applyBlock is the sole live path for advancing the checkpoint. Progress
// and completion cannot fill a gap left by an unsuccessful transaction.
func (w *Wallet) applyBlock(n chain.FilteredBlockConnected) error {
	b := n.Block
	if b == nil {
		return wtxmgr.ErrBlockReplaced
	}
	return walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		prev, err := waddrmgr.FetchSyncedTo(ns)
		if err != nil {
			return err
		}
		if b.Height <= prev.Height {
			h, err := w.Manager.BlockHash(ns, b.Height)
			if err == nil && *h == b.Hash {
				return nil
			}
			return wtxmgr.ErrBlockReplaced
		}
		if b.Height != prev.Height+1 || n.PrevHash != prev.Hash {
			return wtxmgr.ErrBlockReplaced
		}
		for _, rec := range n.RelevantTxs {
			if _, err := w.addRelevantTx(tx, rec, b); err != nil {
				return err
			}
		}
		return w.connectBlock(tx, *b)
	})
}

// connectBlock handles a chain server notification by marking a wallet
// that's currently in-sync with the chain server as being synced up to
// the passed block.
func (w *Wallet) connectBlock(dbtx walletdb.ReadWriteTx, b wtxmgr.BlockMeta) error {
	addrmgrNs := dbtx.ReadWriteBucket(waddrmgrNamespaceKey)

	bs := waddrmgr.BlockStamp{
		Height:    b.Height,
		Hash:      b.Hash,
		Timestamp: b.Time,
	}
	return w.Manager.SetSyncedTo(addrmgrNs, &bs)
}

// Resolve the parent outside the writer and roll back both stores together.
func (w *Wallet) disconnectBlock(b wtxmgr.BlockMeta) error {
	if w.ShuttingDown() || b.Height > w.Manager.SyncedTo().Height {
		return nil
	}
	var parent *chainhash.Hash
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		hash, err := w.Manager.BlockHash(ns, b.Height)
		if err != nil || *hash != b.Hash {
			return err
		}
		parent, err = w.Manager.BlockHash(ns, b.Height-1)
		return err
	})
	if err != nil || parent == nil {
		return err
	}
	client, err := w.requireChainClient()
	if err != nil {
		return err
	}
	header, err := client.GetBlockHeader(parent)
	if err != nil {
		return err
	}
	target := waddrmgr.BlockStamp{Hash: *parent, Height: b.Height - 1, Timestamp: header.Timestamp}
	return walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		hash, err := w.Manager.BlockHash(ns, b.Height)
		if err != nil || *hash != b.Hash {
			return err
		}
		if err := w.Manager.Rollback(ns, &target); err != nil {
			return err
		}
		return w.TxStore.Rollback(tx.ReadWriteBucket(wtxmgrNamespaceKey), b.Height)
	})
}

// addRelevantTx records a transaction and returns the wallet destinations
// to watch. Use the same ownership decision for the credit and the watch.
func (w *Wallet) addRelevantTx(dbtx walletdb.ReadWriteTx, rec *wtxmgr.TxRecord,
	block *wtxmgr.BlockMeta) ([]btcutil.Address, error) {

	addrNs := dbtx.ReadWriteBucket(waddrmgrNamespaceKey)
	txNs := dbtx.ReadWriteBucket(wtxmgrNamespaceKey)
	_, err := w.TxStore.InsertTxCheckIfExists(txNs, rec, block)
	if err != nil {
		return nil, err
	}

	var owned []btcutil.Address
	for i, output := range rec.MsgTx.TxOut {
		_, addrs, _, err := txscript.ExtractPkScriptAddrs(output.PkScript, w.chainParams)
		if err != nil {
			continue
		}
		for _, addr := range addrs {
			ma, err := w.Manager.Address(addrNs, addr)
			if waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound) {
				continue
			}
			if err != nil {
				return nil, err
			}
			owned = append(owned, addr)
			// An account discovered during recovery may own another
			// output of an existing transaction. AddCredit is idempotent.
			if err := w.TxStore.AddCredit(txNs, rec, block, uint32(i), ma.Internal()); err != nil {
				return nil, err
			}
			if err := w.Manager.MarkUsed(addrNs, addr); err != nil {
				return nil, err
			}
		}
	}
	return owned, nil
}

// chainConn is an interface that abstracts the chain connection logic required
// to perform a wallet's birthday block sanity check.
type chainConn interface {
	// GetBestBlock returns the hash and height of the best block known to
	// the backend.
	GetBestBlock() (*chainhash.Hash, int32, error)

	// GetBlockHash returns the hash of the block with the given height.
	GetBlockHash(int64) (*chainhash.Hash, error)

	// GetBlockHeader returns the header for the block with the given hash.
	GetBlockHeader(*chainhash.Hash) (*wire.BlockHeader, error)
}

// birthdayStore is an interface that abstracts the wallet's sync-related
// information required to perform a birthday block sanity check.
type birthdayStore interface {
	// Birthday returns the birthday timestamp of the wallet.
	Birthday() time.Time

	// BirthdayBlock returns the birthday block of the wallet. The boolean
	// returned should signal whether the wallet has already verified the
	// correctness of its birthday block.
	BirthdayBlock() (waddrmgr.BlockStamp, bool, error)

	// SetBirthdayBlock updates the birthday block of the wallet to the
	// given block. The boolean can be used to signal whether this block
	// should be sanity checked the next time the wallet starts.
	//
	// NOTE: This should also set the wallet's synced tip to reflect the new
	// birthday block. This will allow the wallet to rescan from this point
	// to detect any potentially missed events.
	SetBirthdayBlock(waddrmgr.BlockStamp) error
}

// walletBirthdayStore is a wrapper around the wallet's database and address
// manager that satisfies the birthdayStore interface.
type walletBirthdayStore struct {
	db      walletdb.DB
	manager *waddrmgr.Manager
}

var _ birthdayStore = (*walletBirthdayStore)(nil)

// Birthday returns the birthday timestamp of the wallet.
func (s *walletBirthdayStore) Birthday() time.Time {
	return s.manager.Birthday()
}

// BirthdayBlock returns the birthday block of the wallet.
func (s *walletBirthdayStore) BirthdayBlock() (waddrmgr.BlockStamp, bool, error) {
	var (
		birthdayBlock         waddrmgr.BlockStamp
		birthdayBlockVerified bool
	)

	err := walletdb.View(s.db, func(tx walletdb.ReadTx) error {
		var err error
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		birthdayBlock, birthdayBlockVerified, err = s.manager.BirthdayBlock(ns)
		return err
	})

	return birthdayBlock, birthdayBlockVerified, err
}

// SetBirthdayBlock updates the birthday block of the wallet to the
// given block. The boolean can be used to signal whether this block
// should be sanity checked the next time the wallet starts.
//
// NOTE: This should also set the wallet's synced tip to reflect the new
// birthday block. This will allow the wallet to rescan from this point
// to detect any potentially missed events.
func (s *walletBirthdayStore) SetBirthdayBlock(block waddrmgr.BlockStamp) error {
	return walletdb.Update(s.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		err := s.manager.SetBirthdayBlock(ns, block, true)
		if err != nil {
			return err
		}
		return s.manager.SetSyncedTo(ns, &block)
	})
}

// birthdaySanityCheck is a helper function that ensures a birthday block
// correctly reflects the birthday timestamp within a reasonable timestamp
// delta. It's intended to be run after the wallet establishes its connection
// with the backend, but before it begins syncing. This is done to populate the
// birthday block to ensure we do not miss any relevant events throughout
// rescans.
// waddrmgr.ErrBirthdayBlockNotSet is returned if the birthday block has not
// been set yet.
func birthdaySanityCheck(chainConn chainConn, birthdayStore birthdayStore) (*waddrmgr.BlockStamp, error) {
	// We'll start by fetching our wallet's birthday timestamp and block.
	birthdayTimestamp := birthdayStore.Birthday()
	birthdayBlock, birthdayBlockVerified, err := birthdayStore.BirthdayBlock()
	if err != nil {
		return nil, err
	}

	// If the birthday block has already been verified to be correct, we can
	// exit our sanity check to prevent potentially fetching a better
	// candidate.
	if birthdayBlockVerified {
		log.Debugf("Birthday block has already been verified: height=%d, hash=%v", birthdayBlock.Height,
			birthdayBlock.Hash)

		return &birthdayBlock, nil
	}

	// Otherwise, we'll attempt to locate a better one now that we have
	// access to the chain.
	newBirthdayBlock, err := locateBirthdayBlock(chainConn, birthdayTimestamp)
	if err != nil {
		return nil, err
	}

	if err := birthdayStore.SetBirthdayBlock(*newBirthdayBlock); err != nil {
		return nil, err
	}

	return newBirthdayBlock, nil
}
