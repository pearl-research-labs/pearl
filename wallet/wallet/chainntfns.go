// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"errors"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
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

var errDiscoverAddress = errors.New("live block matches the recovery window")

func (w *Wallet) handleChainNotifications() {
	defer w.wg.Done()

	chainClient, err := w.requireChainClient()
	if err != nil {
		log.Errorf("handleChainNotifications called without a chain client")
		return
	}

	// A failed attempt may already have committed the birthday block and
	// several recovery batches. Resume from the database on every retry.
	resync := func(detached *chain.BlockDisconnected) error {
		w.SetChainSynced(false)
		store := &walletBirthdayStore{db: w.db, manager: w.Manager}
		for !w.ShuttingDown() {
			birthday, err := birthdaySanityCheck(chainClient, store)
			if err == nil || waddrmgr.IsError(err, waddrmgr.ErrBirthdayBlockNotSet) {
				err = w.syncWithChain(birthday, detached)
			}
			if err == nil {
				return nil
			}
			log.Errorf("Unable to synchronize wallet, retrying in %s: %v", w.syncRetryInterval, err)
			select {
			case <-time.After(w.syncRetryInterval):
			case <-w.quitChan():
				return ErrWalletShuttingDown
			}
		}
		return ErrWalletShuttingDown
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
			// Rollback can restore spent outputs missing from the live
			// watch set. Reconcile both stores and rebuild watches before
			// accepting replacement blocks.
			case chain.ClientConnected, chain.BlockDisconnected:
				var detached *chain.BlockDisconnected
				if block, ok := n.(chain.BlockDisconnected); ok {
					detached = &block
				}
				if err := resync(detached); err != nil {
					log.Infof("Stopped waiting for wallet sync due to error: %v", err)

					return
				}
			case chain.FilteredBlockConnected:
				notificationName = "filtered block connected"
				err = w.applyBlock(n)
				if errors.Is(err, errDiscoverAddress) {
					// Replay the full block to discover same-block receipts and
					// spends, then replace the scan with the expanded window.
					if err := resync(nil); err != nil {
						return
					}
					continue
				}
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
			if err := resync(nil); err != nil {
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
			if _, err := w.addRelevantTx(tx, rec, b, nil); err != nil {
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

// addRelevantTx records a transaction and returns the wallet destinations
// to watch. Use the same ownership decision for the credit and the watch.
func (w *Wallet) addRelevantTx(dbtx walletdb.ReadWriteTx, rec *wtxmgr.TxRecord,
	block *wtxmgr.BlockMeta, watched map[wire.OutPoint][]byte) ([]btcutil.Address, error) {

	addrNs := dbtx.ReadWriteBucket(waddrmgrNamespaceKey)
	txNs := dbtx.ReadWriteBucket(wtxmgrNamespaceKey)
	live := block != nil && watched == nil && w.liveLookahead != nil
	if live {
		// A pending payment can mark newly issued change used before its
		// first confirmation. Check before insertion consumes that record.
		pending, err := w.TxStore.UniqueTxDetails(txNs, &rec.Hash, nil)
		if err != nil {
			return nil, err
		}
		if pending != nil && len(pending.Credits) != 0 {
			return nil, errDiscoverAddress
		}
	}
	_, err := w.TxStore.InsertTxCheckIfExists(txNs, rec, block)
	if err != nil {
		return nil, err
	}

	var owned []btcutil.Address
	for i, output := range rec.MsgTx.TxOut {
		ma, err := w.scriptOwner(addrNs, output.PkScript)
		if err != nil {
			return nil, err
		}
		// NewAddress can register a script beyond the original lookahead.
		// Its first receipt also needs a full block and a fresh window.
		if live {
			_, match := w.liveLookahead[string(output.PkScript)]
			if match || (ma != nil && !ma.Used(addrNs)) {
				return nil, errDiscoverAddress
			}
		}
		if ma == nil {
			continue
		}
		// If concurrent issuance made another output ours, restart
		// discovery with that script before crediting an unchecked spend.
		if watched != nil {
			if _, ok := watched[wire.OutPoint{Hash: rec.Hash, Index: uint32(i)}]; !ok {
				return nil, errors.New("wallet addresses changed during recovery")
			}
		}
		owned = append(owned, ma.Address())
		// Recovery may discover another credit on an existing transaction.
		if err := w.TxStore.AddCredit(txNs, rec, block, uint32(i), ma.Internal()); err != nil {
			return nil, err
		}
		if err := w.Manager.MarkUsed(addrNs, ma.Address()); err != nil {
			return nil, err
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

	// SetBirthdayBlock stores the given block as the wallet's verified
	// birthday block.
	//
	// NOTE: If the wallet's synced tip is below the block, this should also
	// move the tip to it, so the wallet syncs from its birthday on. A tip at
	// or above the block stays where it is: the wallet has already scanned
	// those blocks.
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

// SetBirthdayBlock stores the given block as the wallet's verified birthday
// block, and moves the synced tip up to it if the tip is below it. The tip and
// the birthday block are written in one transaction.
func (s *walletBirthdayStore) SetBirthdayBlock(block waddrmgr.BlockStamp) error {
	return walletdb.Update(s.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		syncedTo, err := waddrmgr.FetchSyncedTo(ns)
		if err != nil {
			return err
		}

		// A wallet synced to or past the block has already scanned it, and
		// rewinding would need block hashes it may have pruned, so the tip
		// stays.
		if block.Height > syncedTo.Height {
			// The tip moves forward over blocks the wallet has not seen, so
			// the hash below the new tip is not stored. As initializeBirthday
			// does, write the tip while no birthday block is stored: the
			// manager checks for that hash only once a birthday block is set.
			if err := waddrmgr.DeleteBirthdayBlock(ns); err != nil {
				return err
			}
			if err := s.manager.SetSyncedTo(ns, &block); err != nil {
				return err
			}
		}

		return s.manager.SetBirthdayBlock(ns, block, true)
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
