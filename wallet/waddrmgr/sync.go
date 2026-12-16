// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

// BlockStamp defines a block (by height and a unique hash) and is used to mark
// a point in the blockchain that an address manager element is
// synced to.
type BlockStamp struct {
	Height    int32
	Hash      chainhash.Hash
	Timestamp time.Time
}

// SetSyncedTo marks the address manager to be in sync with the recently-seen
// block described by the blockstamp.  When the provided blockstamp is nil, the
// start block of the manager is used.  This effectively allows the manager to be
// marked as unsynced back to the first block that can be safely used to start a
// rescan.
func (m *Manager) SetSyncedTo(ns walletdb.ReadWriteBucket, bs *BlockStamp) error {
	m.syncStateMtx.Lock()
	defer m.syncStateMtx.Unlock()

	// Use the stored start blockstamp and reset recent hashes and height
	// when the provided blockstamp is nil.
	if bs == nil {
		bs = &m.startBlock
	}

	// Update the database.
	err := PutSyncedTo(ns, bs)
	if err != nil {
		return err
	}

	m.setSyncedToOnCommit(ns, *bs)
	return nil
}

// Rollback rewinds the manager to the given block, discarding the hashes it
// recorded above it along with the branch they belonged to. A birthday block
// that is no longer part of that chain is moved back to the same block, so the
// next sync locates a new one.
//
// Unlike SetSyncedTo, the preceding block's hash is not required to be known.
// A rollback may legitimately target a height whose ancestors the manager has
// already pruned, which is not the discontinuity that check guards against.
func (m *Manager) Rollback(ns walletdb.ReadWriteBucket, bs *BlockStamp) error {
	m.syncStateMtx.Lock()
	defer m.syncStateMtx.Unlock()

	if err := deleteBlockHashesFrom(ns, bs.Height+1); err != nil {
		return err
	}
	if err := addBlockHash(ns, bs.Height, bs.Hash); err != nil {
		return err
	}
	if err := updateSyncedTo(ns, bs); err != nil {
		return err
	}

	if err := m.rollbackBirthday(ns, bs); err != nil {
		return err
	}

	m.setSyncedToOnCommit(ns, *bs)

	return nil
}

// setSyncedToOnCommit sets the block the manager is synced to in memory to bs once the transaction of ns commits, so
// that it never holds a block the database does not. Until then SyncedTo returns the last committed block, and the
// transaction reads the block it wrote with FetchSyncedTo. The caller holds syncStateMtx.
func (m *Manager) setSyncedToOnCommit(ns walletdb.ReadWriteBucket, bs BlockStamp) {
	// Write transactions run one at a time, so the order of these calls is the order of the writes the database
	// keeps. The callbacks of a transaction run after the database lets the next transaction start, so they can run
	// after those of a later transaction; the sequence number keeps the stamp of the latest write either way.
	m.syncedToSeq++
	seq := m.syncedToSeq
	ns.Tx().OnCommit(func() {
		m.syncStateMtx.Lock()
		defer m.syncStateMtx.Unlock()

		if seq > m.syncedToCommittedSeq {
			m.syncedTo = bs
			m.syncedToCommittedSeq = seq
		}
	})
}

// rollbackBirthday moves a birthday block that is no longer part of the chain
// back to the given block, so that the next sync locates a new one.
func (m *Manager) rollbackBirthday(ns walletdb.ReadWriteBucket, bs *BlockStamp) error {
	birthday, err := FetchBirthdayBlock(ns)
	if IsError(err, ErrBirthdayBlockNotSet) {
		return nil
	}
	if err != nil {
		return err
	}

	if bs.Height > birthday.Height || bs.Hash == birthday.Hash {
		return nil
	}

	return m.SetBirthdayBlock(ns, *bs, true)
}

// SyncedTo returns details about the block height and hash that the address
// manager is synced through at the very least.  The intention is that callers
// can use this information for intelligently initiating rescans to sync back to
// the best chain from the last known good block. It is the block set by the last
// committed transaction; a transaction that sets one reads it with FetchSyncedTo.
func (m *Manager) SyncedTo() BlockStamp {
	m.syncStateMtx.RLock()
	defer m.syncStateMtx.RUnlock()

	return m.syncedTo
}

// BlockHash returns the block hash at a particular block height. This
// information is useful for comparing against the chain back-end to see if a
// reorg is taking place and how far back it goes.
func (m *Manager) BlockHash(ns walletdb.ReadBucket, height int32) (
	*chainhash.Hash, error) {

	return fetchBlockHash(ns, height)
}

// Birthday returns the birthday, or earliest time a key could have been used,
// for the manager.
func (m *Manager) Birthday() time.Time {
	m.mtx.RLock()
	defer m.mtx.RUnlock()

	return m.birthday
}

// BirthdayBlock returns the birthday block, or earliest block a key could have
// been used, for the manager. A boolean is also returned to indicate whether
// the birthday block has been verified as correct.
func (m *Manager) BirthdayBlock(ns walletdb.ReadBucket) (BlockStamp, bool, error) {
	birthdayBlock, err := FetchBirthdayBlock(ns)
	if err != nil {
		return BlockStamp{}, false, err
	}

	return birthdayBlock, fetchBirthdayBlockVerification(ns), nil
}

// SetBirthdayBlock sets the birthday block, or earliest time a key could have
// been used, for the manager. The verified boolean can be used to specify
// whether this birthday block should be sanity checked to determine if there
// exists a better candidate to prevent less block fetching.
func (m *Manager) SetBirthdayBlock(ns walletdb.ReadWriteBucket,
	block BlockStamp, verified bool) error {

	if err := PutBirthdayBlock(ns, block); err != nil {
		return err
	}
	return putBirthdayBlockVerification(ns, verified)
}

// ResetSync clears derived chain state in an offline wallet. The next open
// locates the birthday again using the original timestamp.
func ResetSync(ns walletdb.ReadWriteBucket) error {
	start, err := FetchStartBlock(ns)
	if err != nil {
		return err
	}
	if err := deleteBlockHashesFrom(ns, 0); err != nil {
		return err
	}
	if err := DeleteBirthdayBlock(ns); err != nil {
		return err
	}
	if err := putBirthdayBlockVerification(ns, false); err != nil {
		return err
	}
	return PutSyncedTo(ns, start)
}
