package wallet

import (
	"errors"
	"fmt"
	"maps"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// Each branch has an independent look-ahead of valid child indices. Its
// manager identifies the key scope. No account or path information crosses
// the chain interface.
type recoveryBranch struct {
	manager         *waddrmgr.ScopedKeyManager
	account, branch uint32
	stored          uint32   // number already derived in the database
	next            uint32   // first index beyond the highest known or discovered address
	horizon         uint32   // next derivation attempt
	lookahead       []uint32 // valid indices at or above next
}

type recoveryPath struct {
	branch *recoveryBranch
	index  uint32
}

type recoveryScan struct {
	branches []*recoveryBranch
	paths    map[string]recoveryPath
	request  chain.FilterBlocksRequest
	added    map[string]struct{} // scripts newly exposed by this batch

	// Scripts with no earlier receipt through checkedThrough. This cache
	// lasts only for one recovery pass on the same chain.
	checked        map[string]struct{}
	checkedThrough int32
}

func (w *Wallet) newRecoveryScan() (*recoveryScan, error) {
	scan := &recoveryScan{paths: make(map[string]recoveryPath)}
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		var err error
		_, scan.request, err = w.activeData(tx)
		if err != nil {
			return err
		}
		scan.branches, err = w.recoveryBranches(tx.ReadBucket(waddrmgrNamespaceKey))
		return err
	})
	return scan, err
}

func (w *Wallet) recoveryBranches(ns walletdb.ReadBucket) ([]*recoveryBranch, error) {
	var branches []*recoveryBranch
	manager := w.Manager.ScopedKeyManager()
	err := manager.ForEachAccount(ns, func(account uint32) error {
		props, err := manager.AccountProperties(ns, account)
		if err != nil {
			return err
		}
		for branch, count := range []uint32{props.ExternalKeyCount, props.InternalKeyCount} {
			branches = append(branches, &recoveryBranch{
				manager: manager,
				account: account,
				branch:  uint32(branch),
				stored:  count,
				next:    count,
				horizon: count,
			})
		}
		return nil
	})
	return branches, err
}

// expandWindow derives candidates without advancing the stored account indices.
// Historical discovery and the live watch set must cover the same valid children.
func (w *Wallet) expandWindow(ns walletdb.ReadBucket, branches []*recoveryBranch,
	visit func(recoveryPath, btcutil.Address, string)) error {

	for _, b := range branches {
		for uint32(len(b.lookahead)) < w.recoveryWindow {
			index := b.horizon
			if index >= hdkeychain.HardenedKeyStart {
				break
			}
			b.horizon++
			addr, err := b.manager.DeriveFromKeyPath(ns, waddrmgr.DerivationPath{
				InternalAccount: b.account, Account: b.account, Branch: b.branch, Index: index,
			})
			if errors.Is(err, hdkeychain.ErrInvalidChild) {
				continue
			}
			if err != nil {
				return err
			}
			script, err := txscript.PayToAddrScript(addr.Address())
			if err != nil {
				return err
			}
			b.lookahead = append(b.lookahead, index)
			visit(recoveryPath{b, index}, addr.Address(), string(script))
		}
	}
	return nil
}

func (scan *recoveryScan) expand(w *Wallet) error {
	return walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		return w.expandWindow(ns, scan.branches, func(path recoveryPath, _ btcutil.Address, key string) {
			scan.paths[key] = path
			scan.request.Scripts[key] = struct{}{}
			if scan.added != nil {
				scan.added[key] = struct{}{}
			}
		})
	})
}

// discover repeats the in-memory block scan until no branch needs more
// addresses. Only then can we process transactions once, in block order,
// including spends of outputs discovered earlier in the same block.
func (scan *recoveryScan) discover(w *Wallet, block *wire.MsgBlock) error {
	for {
		changed := false
		for _, tx := range block.Transactions {
			for _, out := range tx.TxOut {
				path, ok := scan.paths[string(out.PkScript)]
				if !ok || path.index < path.branch.next {
					continue
				}
				b := path.branch
				b.next = path.index + 1
				for len(b.lookahead) > 0 && b.lookahead[0] < b.next {
					b.lookahead = b.lookahead[1:]
				}
				changed = true
			}
		}
		if !changed {
			return nil
		}
		if err := scan.expand(w); err != nil {
			return err
		}
	}
}

type recoveredTx struct {
	rec   *wtxmgr.TxRecord
	block wtxmgr.BlockMeta
}

// filterBatch performs all network reads outside the wallet's write
// transaction. The scan is discarded on any failure and rebuilt on retry.
func (scan *recoveryScan) filterBatch(w *Wallet, client chain.Interface,
	blocks []wtxmgr.BlockMeta) ([]recoveredTx, error) {

	if scan.added == nil {
		scan.added = make(map[string]struct{})
		// Issuing an address can move the stored index past the live
		// filter. The first batch must also check earlier blocks for
		// scripts that entered the window before this scan started.
		if w.liveLookahead != nil {
			for script := range scan.paths {
				if _, watched := w.liveLookahead[script]; !watched {
					scan.added[script] = struct{}{}
				}
			}
		}
	} else {
		clear(scan.added)
	}
	if len(blocks) == 0 {
		return nil, nil
	}
	for {
		var found []recoveredTx
		retry := false
		remaining := blocks
		for len(remaining) > 0 {
			if w.ShuttingDown() {
				return nil, ErrWalletShuttingDown
			}
			scan.request.Blocks = remaining
			response, err := client.FilterBlocks(&scan.request)
			if err != nil {
				return nil, err
			}
			if response == nil {
				break
			}
			meta := remaining[response.BatchIndex]
			before := len(scan.added)
			if err := scan.discover(w, response.Block); err != nil {
				return nil, err
			}
			// A later discovery can expose a receipt in a block that had
			// no matches at all. Replay in order, including intervening spends.
			if len(scan.added) > before && meta.Height > blocks[0].Height {
				retry = true
			}
			for _, tx := range response.Block.Transactions {
				if !scan.request.Matches(tx) {
					continue
				}
				rec, err := wtxmgr.NewTxRecordFromMsgTx(tx, meta.Time)
				if err != nil {
					return nil, err
				}
				for index, out := range tx.TxOut {
					if _, ok := scan.request.Scripts[string(out.PkScript)]; ok {
						op := wire.OutPoint{Hash: rec.Hash, Index: uint32(index)}
						scan.request.WatchedOutPoints[op] = out.PkScript
					}
				}
				found = append(found, recoveredTx{rec, meta})
			}
			remaining = remaining[response.BatchIndex+1:]
		}
		if !retry {
			return found, nil
		}
	}
}

// When a branch grows, check the next window of scripts together. This
// avoids downloading the same historical filters for every new address.
// The copies never extend the real lookahead or advance a stored index.
func (scan *recoveryScan) prepareHistoryCheck(w *Wallet, first int32) error {
	for script := range scan.added {
		if _, ok := scan.checked[script]; ok {
			continue
		}
		ahead := recoveryScan{paths: make(map[string]recoveryPath)}
		ahead.request.Scripts = maps.Clone(scan.added)
		for _, branch := range scan.branches {
			if branch.next > branch.stored {
				b := *branch
				b.lookahead = nil
				ahead.branches = append(ahead.branches, &b)
			}
		}
		if err := ahead.expand(w); err != nil {
			return err
		}
		scan.checked = ahead.request.Scripts
		scan.checkedThrough = first - 1
		break
	}
	return nil
}

// replayTarget finds the first receipt exposed in already committed blocks.
// Its spend may also precede the current batch, so replay in order.
func (scan *recoveryScan) replayTarget(w *Wallet, client chain.Interface,
	birthday, through int32) (*waddrmgr.BlockStamp, error) {

	first := max(1, birthday)
	if len(scan.added) == 0 || through < first {
		return nil, nil
	}
	if err := scan.prepareHistoryCheck(w, first); err != nil {
		return nil, err
	}
	req := chain.FilterBlocksRequest{Scripts: scan.checked}
	for h := scan.checkedThrough + 1; h <= through; h++ {
		if w.ShuttingDown() {
			return nil, ErrWalletShuttingDown
		}
		hash, err := client.GetBlockHash(int64(h))
		if err != nil {
			return nil, err
		}
		req.Blocks = append(req.Blocks, wtxmgr.BlockMeta{Block: wtxmgr.Block{Height: h, Hash: *hash}})
		if len(req.Blocks) < recoveryBatchSize && h < through {
			continue
		}
		match, err := client.FilterBlocks(&req)
		if err != nil {
			return nil, err
		}
		if match != nil && scan.checked != nil {
			// The hit may lie beyond the actual discovery window. Discard
			// the cache and check this batch and the rest with exact scripts.
			scan.checked = nil
			req.Scripts = scan.added
			match, err = client.FilterBlocks(&req)
			if err != nil {
				return nil, err
			}
		}
		if match != nil {
			target, err := canonicalStampAt(client, req.Blocks[match.BatchIndex].Height-1)
			return &target, err
		}
		req.Blocks = req.Blocks[:0]
	}
	scan.checkedThrough = through
	for script := range scan.added {
		delete(scan.checked, script)
	}
	return nil, nil
}

func (scan *recoveryScan) commit(w *Wallet, found []recoveredTx, stamps []waddrmgr.BlockStamp) error {
	return walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		for _, b := range scan.branches {
			if b.next <= b.stored {
				continue
			}
			extend := b.manager.ExtendExternalAddresses
			if b.branch == waddrmgr.InternalBranch {
				extend = b.manager.ExtendInternalAddresses
			}
			if err := extend(ns, b.account, b.next-1); err != nil {
				return err
			}
			b.stored = b.next
		}
		for _, match := range found {
			if _, err := w.addRelevantTx(tx, match.rec, &match.block, scan.request.WatchedOutPoints); err != nil {
				return err
			}
		}
		for i := range stamps {
			if err := w.Manager.SetSyncedTo(ns, &stamps[i]); err != nil {
				return err
			}
		}
		return nil
	})
}

// recovery discovers payments through the backend's current tip. The live
// rescan then starts at the last atomically committed batch.
func (w *Wallet) recovery(client chain.Interface, birthday *waddrmgr.BlockStamp) error {
	for {
		_, best, err := client.GetBestBlock()
		if err != nil {
			return err
		}
		prev := w.Manager.SyncedTo()
		switch {
		case prev.Height == best:
			return nil
		case prev.Height > best:
			return wtxmgr.ErrBlockReplaced
		}
		if err := w.recoverThrough(client, birthday.Height, prev, best); err != nil {
			return err
		}
	}
}

// Fix the target before reading the account and address set. If the tip
// advances during recovery, the next pass includes newly issued addresses.
func (w *Wallet) recoverThrough(client chain.Interface, birthday int32, prev waddrmgr.BlockStamp, best int32) error {
	scan, err := w.newRecoveryScan()
	if err != nil {
		return err
	}
	if err := scan.expand(w); err != nil {
		return err
	}
	stamps := make([]waddrmgr.BlockStamp, 0, recoveryBatchSize)
	blocks := make([]wtxmgr.BlockMeta, 0, recoveryBatchSize)
	for prev.Height < best {
		if w.ShuttingDown() {
			return ErrWalletShuttingDown
		}
		stamp, err := nextBlock(client, prev)
		if err != nil {
			return err
		}
		prev = stamp
		stamps = append(stamps, stamp)
		if stamp.Height >= birthday {
			blocks = append(blocks, wtxmgr.BlockMeta{
				Block: wtxmgr.Block{Hash: stamp.Hash, Height: stamp.Height}, Time: stamp.Timestamp,
			})
		}
		if len(stamps) < recoveryBatchSize && stamp.Height < best {
			continue
		}
		found, err := scan.filterBatch(w, client, blocks)
		if err != nil {
			return err
		}
		target, err := scan.replayTarget(w, client, birthday, stamps[0].Height-1)
		if err != nil {
			return err
		}
		// Validate the tip after resolving the rewind point so a reorg
		// cannot splice an unchecked predecessor into our saved history.
		hash, err := client.GetBlockHash(int64(stamp.Height))
		if err != nil {
			return err
		}
		if *hash != stamp.Hash {
			return fmt.Errorf("%w: recovery tip at height %d", wtxmgr.ErrBlockReplaced, stamp.Height)
		}
		if target != nil {
			recorded, err := w.recordedBlocks()
			if err != nil {
				return err
			}
			if err = w.rewindTo(client, w.Manager.SyncedTo(), *target, recorded, best); err != nil {
				return err
			}
			// Keep the expanded scripts, but reload credits. A spend that
			// was confirmed before this scan may now be pending again.
			if err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
				return w.watchCredits(tx, &scan.request)
			}); err != nil {
				return err
			}
			prev = *target
			stamps, blocks = stamps[:0], blocks[:0]
			continue
		}
		if err := scan.commit(w, found, stamps); err != nil {
			return err
		}
		log.Infof("Recovered blocks %d-%d", stamps[0].Height, stamp.Height)
		stamps, blocks = stamps[:0], blocks[:0]
	}
	return nil
}
