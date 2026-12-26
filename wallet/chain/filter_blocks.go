package chain

import (
	"slices"

	"github.com/pearl-research-labs/pearl/node/btcutil/gcs"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs/builder"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
)

// Matches reports whether a transaction pays a watched script or spends
// a watched outpoint. A matching compact filter alone is insufficient.
func (r *FilterBlocksRequest) Matches(tx *wire.MsgTx) bool {
	for _, in := range tx.TxIn {
		if _, ok := r.WatchedOutPoints[in.PreviousOutPoint]; ok {
			return true
		}
	}
	for _, out := range tx.TxOut {
		if _, ok := r.Scripts[string(out.PkScript)]; ok {
			return true
		}
	}
	return false
}

// filterBlocks fetches full blocks only on a compact filter match, skipping
// false positives until it finds the first relevant block.
func filterBlocks(req *FilterBlocksRequest,
	fetchFilter func(*chainhash.Hash) (*gcs.Filter, error),
	fetchBlock func(*chainhash.Hash) (*wire.MsgBlock, error)) (*FilterBlocksResponse, error) {

	watch := make([][]byte, 0, len(req.Scripts)+len(req.WatchedOutPoints))
	for script := range req.Scripts {
		watch = append(watch, []byte(script))
	}
	for _, script := range req.WatchedOutPoints {
		if _, known := req.Scripts[string(script)]; !known {
			watch = append(watch, script)
		}
	}

	for i, blk := range req.Blocks {
		filter, err := fetchFilter(&blk.Hash)
		if err != nil {
			return nil, err
		}
		if filter == nil || filter.N() == 0 {
			continue
		}
		matched, err := filter.MatchAny(builder.DeriveKey(&blk.Hash), watch)
		if err != nil {
			return nil, err
		}
		if !matched {
			continue
		}
		block, err := fetchBlock(&blk.Hash)
		if err != nil {
			return nil, err
		}
		if slices.ContainsFunc(block.Transactions, req.Matches) {
			return &FilterBlocksResponse{BatchIndex: uint32(i), Block: block}, nil
		}
	}
	return nil, nil
}
