package wallet

import (
	"errors"
	"fmt"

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
}

func (w *Wallet) newRecoveryScan() (*recoveryScan, error) {
	scan := &recoveryScan{
		paths: make(map[string]recoveryPath),
		request: chain.FilterBlocksRequest{
			Scripts:          make(map[string]struct{}),
			WatchedOutPoints: make(map[wire.OutPoint][]byte),
		},
	}
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		// Include outputs reserved by pending payments. A payment that
		// confirms offline may have no change output for us to recognize.
		addresses, credits, err := w.activeData(tx)
		if err != nil {
			return err
		}
		for _, credit := range credits {
			scan.request.WatchedOutPoints[credit.OutPoint] = credit.PkScript
		}
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		manager := w.Manager.ScopedKeyManager()
		// Watch recorded outputs as they are. Only derive the lookahead
		// beyond each branch's stored addresses.
		for _, addr := range addresses {
			script, err := txscript.PayToAddrScript(addr)
			if err != nil {
				return err
			}
			scan.request.Scripts[string(script)] = struct{}{}
		}
		return manager.ForEachAccount(ns, func(account uint32) error {
			props, err := manager.AccountProperties(ns, account)
			if err != nil {
				return err
			}
			for branch, count := range []uint32{props.ExternalKeyCount, props.InternalKeyCount} {
				scan.branches = append(scan.branches, &recoveryBranch{
					manager: manager, account: account, branch: uint32(branch), stored: count, next: count, horizon: count,
				})
			}
			return nil
		})
	})
	return scan, err
}

func (scan *recoveryScan) expand(w *Wallet) error {
	return walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		for _, b := range scan.branches {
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
				key := string(script)
				scan.paths[key] = recoveryPath{b, index}
				scan.request.Scripts[key] = struct{}{}
			}
		}
		return nil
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
func (scan *recoveryScan) filterBatch(w *Wallet, client chain.Interface, blocks []wtxmgr.BlockMeta) ([]recoveredTx, error) {
	for {
		found, err := scan.filterPass(w, client, blocks)
		if err != nil {
			return nil, err
		}

		// A later block can extend the window over another output of
		// an earlier match. Revisit the batch before crediting it, so
		// we also find any intervening spend. Each retry adds a watch.
		retry := false
		for _, match := range found {
			if scan.watchOutputs(match.rec) {
				retry = true
			}
		}
		if !retry {
			return found, nil
		}
	}
}

func (scan *recoveryScan) watchOutputs(rec *wtxmgr.TxRecord) bool {
	added := false
	for i, out := range rec.MsgTx.TxOut {
		if _, ok := scan.request.Scripts[string(out.PkScript)]; !ok {
			continue
		}
		op := wire.OutPoint{Hash: rec.Hash, Index: uint32(i)}
		if _, ok := scan.request.WatchedOutPoints[op]; !ok {
			scan.request.WatchedOutPoints[op] = out.PkScript
			added = true
		}
	}
	return added
}

func (scan *recoveryScan) filterPass(w *Wallet, client chain.Interface, blocks []wtxmgr.BlockMeta) ([]recoveredTx, error) {
	var found []recoveredTx
	for len(blocks) > 0 {
		if w.ShuttingDown() {
			return nil, ErrWalletShuttingDown
		}
		scan.request.Blocks = blocks
		response, err := client.FilterBlocks(&scan.request)
		if err != nil {
			return nil, err
		}
		if response == nil {
			break
		}
		meta := blocks[response.BatchIndex]
		if err := scan.discover(w, response.Block); err != nil {
			return nil, err
		}
		for _, tx := range response.Block.Transactions {
			if !scan.request.Matches(tx) {
				continue
			}
			rec, err := wtxmgr.NewTxRecordFromMsgTx(tx, meta.Time)
			if err != nil {
				return nil, err
			}
			scan.watchOutputs(rec)
			found = append(found, recoveredTx{rec, meta})
		}
		blocks = blocks[response.BatchIndex+1:]
	}
	return found, nil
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
		// A reorg while fetching filters invalidates the whole batch.
		hash, err := client.GetBlockHash(int64(stamp.Height))
		if err != nil {
			return err
		}
		if *hash != stamp.Hash {
			return fmt.Errorf("%w: recovery tip at height %d", wtxmgr.ErrBlockReplaced, stamp.Height)
		}
		if err := scan.commit(w, found, stamps); err != nil {
			return err
		}
		log.Infof("Recovered blocks %d-%d", stamps[0].Height, stamp.Height)
		stamps, blocks = stamps[:0], blocks[:0]
	}
	return nil
}
