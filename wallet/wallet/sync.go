// Copyright (c) 2025-2026 The Pearl Research Labs
// Copyright (c) 2015-2016 The Decred developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"fmt"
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

// activeData builds the common watch set for recovery and live rescans.
// The store can also contain credits for unsupported historical addresses.
func (scan *recoveryScan) activeData(w *Wallet, dbtx walletdb.ReadTx) ([]btcutil.Address, error) {
	ns := dbtx.ReadBucket(waddrmgrNamespaceKey)
	manager := w.Manager.ScopedKeyManager()
	scan.request.Scripts = make(map[string]struct{})
	// Change and self-payments mark an address used at signing. Its first
	// confirmation must still check the history exposed by issuance.
	pending := make(map[string]bool)
	if scan.paths != nil {
		txs, err := w.TxStore.UnminedTxs(dbtx.ReadBucket(wtxmgrNamespaceKey))
		if err != nil {
			return nil, err
		}
		for _, tx := range txs {
			for _, out := range tx.TxOut {
				pending[string(out.PkScript)] = true
			}
		}
	}
	var addrs []btcutil.Address
	err := manager.ForEachAccount(ns, func(account uint32) error {
		props, err := manager.AccountProperties(ns, account)
		if err != nil {
			return err
		}
		var branches [2]*recoveryBranch
		for branch, count := range []uint32{props.ExternalKeyCount, props.InternalKeyCount} {
			b := &recoveryBranch{
				manager: manager, account: account, branch: uint32(branch),
				stored: count, next: count, horizon: count,
			}
			branches[branch] = b
			scan.branches = append(scan.branches, b)
		}
		return manager.ForEachAccountAddress(ns, account, func(ma waddrmgr.ManagedAddress) error {
			script, err := txscript.PayToAddrScript(ma.Address())
			if err != nil {
				return err
			}
			scan.request.Scripts[string(script)] = struct{}{}
			addrs = append(addrs, ma.Address())
			if scan.paths != nil && (pending[string(script)] || !ma.Used(ns)) {
				branch := waddrmgr.ExternalBranch
				if ma.Internal() {
					branch = waddrmgr.InternalBranch
				}
				_, path := ma.DerivationInfo()
				b := branches[branch]
				b.checkHistory = true
				scan.paths[string(script)] = recoveryPath{b, path.Index}
			}
			return nil
		})
	})
	if err != nil {
		return nil, err
	}
	return addrs, w.watchCredits(dbtx, &scan.request)
}

// Include reserved inputs so even a payment without change can be
// recognized when it confirms offline.
func (w *Wallet) watchCredits(dbtx walletdb.ReadTx, filter *chain.FilterBlocksRequest) error {
	credits, err := w.TxStore.OutputsToWatch(dbtx.ReadBucket(wtxmgrNamespaceKey))
	if err != nil {
		return err
	}
	filter.WatchedOutPoints = make(map[wire.OutPoint][]byte, len(credits))
	for _, credit := range credits {
		if _, ok := filter.Scripts[string(credit.PkScript)]; ok {
			filter.WatchedOutPoints[credit.OutPoint] = credit.PkScript
		}
	}
	return nil
}

// initializeBirthday saves the birthday and the starting checkpoint together.
// Recovery scans after the checkpoint, so start one block before the birthday.
func (w *Wallet) initializeBirthday(c chain.Interface) (*waddrmgr.BlockStamp, error) {
	birthday, err := locateBirthdayBlock(c, w.Manager.Birthday())
	if err != nil {
		return nil, fmt.Errorf("unable to locate birthday block: %w", err)
	}
	height := max(0, birthday.Height-1)
	hash, err := c.GetBlockHash(int64(height))
	if err != nil {
		return nil, err
	}
	header, err := c.GetBlockHeader(hash)
	if err != nil {
		return nil, err
	}
	start := waddrmgr.BlockStamp{Hash: *hash, Height: height, Timestamp: header.Timestamp}
	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		if err := w.Manager.SetSyncedTo(ns, &start); err != nil {
			return err
		}
		return w.Manager.SetBirthdayBlock(ns, *birthday, true)
	})
	if err != nil {
		return nil, fmt.Errorf("unable to persist initial sync data: %w", err)
	}
	return birthday, nil
}

// syncWithChain reconciles the wallet checkpoint, recovers addresses and starts a rescan.
// The notification handler verifies RescanFinished against the committed tip after this call returns.
func (w *Wallet) syncWithChain(birthdayStamp *waddrmgr.BlockStamp, detached *chain.BlockDisconnected) error {
	chainClient, err := w.requireChainClient()
	if err != nil {
		return err
	}

	if err := w.waitUntilBackendSynced(chainClient); err != nil {
		return err
	}

	if birthdayStamp == nil {
		birthdayStamp, err = w.initializeBirthday(chainClient)
		if err != nil {
			return err
		}
	}

	// Compare previously-seen blocks against the current chain and roll back the ones it no longer has. This comes
	// before recovery, which scans upward from the wallet's tip and relies on that tip still being on the chain.
	if err := w.rollbackToChain(chainClient, detached); err != nil {
		return err
	}

	if w.recoveryWindow > 0 {
		if err := w.recovery(chainClient, birthdayStamp); err != nil {
			return fmt.Errorf("unable to perform wallet recovery: %w", err)
		}
	}

	// Serialize watch installation with receive address issuance.
	w.newAddrMtx.Lock()
	defer w.newAddrMtx.Unlock()

	// Finally, we'll trigger a wallet rescan and request notifications for
	// transactions sending to all wallet addresses and spending all wallet
	// UTXOs.
	var addrs []btcutil.Address
	var scan recoveryScan
	err = walletdb.View(w.db, func(dbtx walletdb.ReadTx) error {
		addrs, err = scan.activeData(w, dbtx)
		if err != nil || w.recoveryWindow == 0 {
			return err
		}
		ns := dbtx.ReadBucket(waddrmgrNamespaceKey)
		w.liveLookahead = make(map[string]struct{})
		return w.expandWindow(ns, scan.branches, func(_ recoveryPath, addr btcutil.Address, script string) {
			addrs = append(addrs, addr)
			w.liveLookahead[script] = struct{}{}
		})
	})
	if err != nil {
		return err
	}

	outpoints := scan.request.WatchedOutPoints
	startStamp := w.Manager.SyncedTo()
	log.Infof("Started rescan from block %v (height %d) for %d addrs, %d outpoints", startStamp.Hash,
		startStamp.Height, len(addrs), len(outpoints))

	err = chainClient.Rescan(&startStamp.Hash, addrs, outpoints)
	if err != nil {
		return fmt.Errorf("rescan for %d addresses and %d outpoints: %w", len(addrs), len(outpoints), err)
	}
	// A block arriving during watch installation still belongs to
	// discovery. Retry before consuming any live notifications.
	if w.recoveryWindow > 0 {
		p, err := chainClient.SyncProgress()
		if err != nil {
			return err
		}
		if !syncStatus(p, startStamp, true).Synced {
			return wtxmgr.ErrBlockReplaced
		}
	}
	return nil
}

// rollbackToChain compares the blocks the wallet has previously seen against
// the current chain and rolls back the ones that are no longer part of it, so
// that the rescan which follows re-applies the canonical chain.
func (w *Wallet) rollbackToChain(chainClient chainConn, detached *chain.BlockDisconnected) error {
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
	// divergent header or a live disconnection of the stored tip.
	if bestHeight < syncedTo.Height && target.Height == bestHeight &&
		(detached == nil || detached.Hash != syncedTo.Hash || detached.Height != bestHeight+1) {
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
		return waddrmgr.BlockStamp{}, fmt.Errorf(
			"%w: block %d does not extend %v", wtxmgr.ErrBlockReplaced, height, prev.Hash,
		)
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

// waitUntilBackendSynced waits for a compatible peer and both header chains.
func (w *Wallet) waitUntilBackendSynced(chainClient chain.Interface) error {
	// We'll poll every second to determine if our chain considers itself
	// "current".
	t := time.NewTicker(time.Second)
	defer t.Stop()

	for {
		p, err := chainClient.SyncProgress()
		if err != nil {
			return err
		}
		if backendSyncReason(p) == "" {
			return nil
		}
		select {
		case <-t.C:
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
