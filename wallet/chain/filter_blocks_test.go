package chain

import (
	"errors"
	"io"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs/builder"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

// spendTx returns a transaction spending op to script.
func spendTx(op wire.OutPoint, script []byte) *wire.MsgTx {
	tx := wire.NewMsgTx(wire.TxVersion)
	tx.AddTxIn(wire.NewTxIn(&op, nil, nil))
	tx.AddTxOut(wire.NewTxOut(1, script))
	return tx
}

// testBlock returns a block holding txs.
func testBlock(txs ...*wire.MsgTx) *wire.MsgBlock {
	return &wire.MsgBlock{Transactions: txs}
}

// fakeFetchers serves compact filters and blocks by hash and records which were requested.
type fakeFetchers struct {
	filters   map[chainhash.Hash]*gcs.Filter
	filterErr map[chainhash.Hash]error
	blocks    map[chainhash.Hash]*wire.MsgBlock
	blockErr  map[chainhash.Hash]error

	filterCalls []chainhash.Hash
	blockCalls  []chainhash.Hash
}

func newFakeFetchers() *fakeFetchers {
	return &fakeFetchers{
		filters:   make(map[chainhash.Hash]*gcs.Filter),
		filterErr: make(map[chainhash.Hash]error),
		blocks:    make(map[chainhash.Hash]*wire.MsgBlock),
		blockErr:  make(map[chainhash.Hash]error),
	}
}

func (f *fakeFetchers) fetchFilter(hash *chainhash.Hash) (*gcs.Filter, error) {
	f.filterCalls = append(f.filterCalls, *hash)
	if err := f.filterErr[*hash]; err != nil {
		return nil, err
	}
	return f.filters[*hash], nil
}

func (f *fakeFetchers) fetchBlock(hash *chainhash.Hash) (*wire.MsgBlock, error) {
	f.blockCalls = append(f.blockCalls, *hash)
	if err := f.blockErr[*hash]; err != nil {
		return nil, err
	}
	block, ok := f.blocks[*hash]
	if !ok {
		return nil, errors.New("unexpected block fetch")
	}
	return block, nil
}

func (f *fakeFetchers) run(req *FilterBlocksRequest) (*FilterBlocksResponse, error) {
	return filterBlocks(&chaincfg.SimNetParams, req, f.fetchFilter, f.fetchBlock)
}

// hashes returns the hashes of the given test blocks.
func hashes(metas ...wtxmgr.BlockMeta) []chainhash.Hash {
	out := make([]chainhash.Hash, 0, len(metas))
	for _, m := range metas {
		out = append(out, m.Hash)
	}
	return out
}

// filterBlocksFixture is a request watching one external address, one internal address and one outpoint, with the
// scripts and scoped indexes needed to build matching filters and blocks.
type filterBlocksFixture struct {
	req *FilterBlocksRequest

	extScript, intScript, opScript, otherScript []byte
	extIndex, intIndex                          waddrmgr.ScopedIndex
	watchedOp                                   wire.OutPoint
	opAddr                                      btcutil.Address
}

func newFilterBlocksFixture(t *testing.T, numBlocks int) *filterBlocksFixture {
	t.Helper()

	extAddr, intAddr := testTaprootAddr(t, 1), testTaprootAddr(t, 2)
	opAddr := testTaprootAddr(t, 3)
	fx := &filterBlocksFixture{
		extScript:   testPkScript(t, extAddr),
		intScript:   testPkScript(t, intAddr),
		opScript:    testPkScript(t, opAddr),
		otherScript: testPkScript(t, testTaprootAddr(t, 9)),
		extIndex:    waddrmgr.ScopedIndex{Scope: waddrmgr.KeyScopeBIP0086, Index: 7},
		intIndex:    waddrmgr.ScopedIndex{Scope: waddrmgr.KeyScopeBIP0086, Index: 11},
		watchedOp:   wire.OutPoint{Hash: chainhash.Hash{0xaa}, Index: 3},
		opAddr:      opAddr,
	}
	fx.req = &FilterBlocksRequest{
		ExternalAddrs:    map[waddrmgr.ScopedIndex]btcutil.Address{fx.extIndex: extAddr},
		InternalAddrs:    map[waddrmgr.ScopedIndex]btcutil.Address{fx.intIndex: intAddr},
		WatchedOutPoints: map[wire.OutPoint]btcutil.Address{fx.watchedOp: opAddr},
	}
	for i := range numBlocks {
		fx.req.Blocks = append(fx.req.Blocks, testBlockMeta(i))
	}
	return fx
}

// TestFilterBlocksNoMatch checks that blocks whose filters match nothing are never fetched and that the scan then
// reports no response and no error.
func TestFilterBlocksNoMatch(t *testing.T) {
	t.Parallel()

	fx := newFilterBlocksFixture(t, 3)
	f := newFakeFetchers()
	for _, blk := range fx.req.Blocks {
		f.filters[blk.Hash] = testFilter(t, blk.Hash, fx.otherScript)
	}

	resp, err := f.run(fx.req)
	require.NoError(t, err)
	require.Nil(t, resp)
	require.Equal(t, hashes(fx.req.Blocks...), f.filterCalls)
	require.Empty(t, f.blockCalls)
}

// TestFilterBlocksEmptyRequest checks that a request without blocks fetches nothing.
func TestFilterBlocksEmptyRequest(t *testing.T) {
	t.Parallel()

	fx := newFilterBlocksFixture(t, 0)
	f := newFakeFetchers()

	resp, err := f.run(fx.req)
	require.NoError(t, err)
	require.Nil(t, resp)
	require.Empty(t, f.filterCalls)
	require.Empty(t, f.blockCalls)
}

// TestFilterBlocksSkipsMissingAndEmptyFilters checks that a nil filter and an N() == 0 filter skip their block without
// fetching it, and that the scan goes on to the next block.
func TestFilterBlocksSkipsMissingAndEmptyFilters(t *testing.T) {
	t.Parallel()

	fx := newFilterBlocksFixture(t, 3)
	f := newFakeFetchers()
	b0, b1, b2 := fx.req.Blocks[0], fx.req.Blocks[1], fx.req.Blocks[2]
	f.filters[b1.Hash] = emptyMatchingFilter(t)
	f.filters[b2.Hash] = testFilter(t, b2.Hash, fx.extScript)
	f.blocks[b2.Hash] = testBlock(payTx(fx.extScript, 5))

	resp, err := f.run(fx.req)
	require.NoError(t, err)
	require.NotNil(t, resp)
	require.Equal(t, uint32(2), resp.BatchIndex)
	require.Equal(t, b2, resp.BlockMeta)
	require.Equal(t, hashes(b0, b1, b2), f.filterCalls)
	require.Equal(t, hashes(b2), f.blockCalls)
}

// TestFilterBlocksReturnsFirstRelevantBlock checks the response for the first block with relevant transactions, and
// that the blocks after it are neither filtered nor fetched.
func TestFilterBlocksReturnsFirstRelevantBlock(t *testing.T) {
	t.Parallel()

	fx := newFilterBlocksFixture(t, 4)
	f := newFakeFetchers()
	b0, b1, b2, b3 := fx.req.Blocks[0], fx.req.Blocks[1], fx.req.Blocks[2], fx.req.Blocks[3]
	f.filters[b0.Hash] = testFilter(t, b0.Hash, fx.otherScript)

	extTx := payTx(fx.extScript, 10)
	intTx := payTx(fx.intScript, 20)
	opTx := spendTx(fx.watchedOp, fx.otherScript)
	f.filters[b1.Hash] = testFilter(t, b1.Hash, fx.extScript, fx.intScript, fx.opScript, fx.otherScript)
	f.blocks[b1.Hash] = testBlock(payTx(fx.otherScript, 1), extTx, intTx, opTx)

	// A later block that would also match must not be reached.
	f.filters[b2.Hash] = testFilter(t, b2.Hash, fx.extScript)
	f.blocks[b2.Hash] = testBlock(payTx(fx.extScript, 30))

	resp, err := f.run(fx.req)
	require.NoError(t, err)
	require.NotNil(t, resp)

	want := &FilterBlocksResponse{
		BatchIndex: 1,
		BlockMeta:  b1,
		FoundExternalAddrs: map[waddrmgr.KeyScope]map[uint32]struct{}{
			fx.extIndex.Scope: {fx.extIndex.Index: {}},
		},
		FoundInternalAddrs: map[waddrmgr.KeyScope]map[uint32]struct{}{
			fx.intIndex.Scope: {fx.intIndex.Index: {}},
		},
		FoundOutPoints: map[wire.OutPoint]btcutil.Address{
			{Hash: extTx.TxHash(), Index: 0}: fx.req.ExternalAddrs[fx.extIndex],
			{Hash: intTx.TxHash(), Index: 0}: fx.req.InternalAddrs[fx.intIndex],
		},
		RelevantTxns: []*wire.MsgTx{extTx, intTx, opTx},
	}
	require.Equal(t, want, resp)
	require.Equal(t, hashes(b0, b1), f.filterCalls)
	require.Equal(t, hashes(b1), f.blockCalls)
	require.NotContains(t, f.filterCalls, b3.Hash)
}

// TestFilterBlocksContinuesPastIrrelevantBlock checks that a block whose filter matches but which holds nothing
// relevant, as with a filter false positive, is fetched and then passed over for the next block.
func TestFilterBlocksContinuesPastIrrelevantBlock(t *testing.T) {
	t.Parallel()

	fx := newFilterBlocksFixture(t, 2)
	f := newFakeFetchers()
	b0, b1 := fx.req.Blocks[0], fx.req.Blocks[1]
	f.filters[b0.Hash] = testFilter(t, b0.Hash, fx.extScript)
	f.blocks[b0.Hash] = testBlock(payTx(fx.otherScript, 1))
	intTx := payTx(fx.intScript, 2)
	f.filters[b1.Hash] = testFilter(t, b1.Hash, fx.intScript)
	f.blocks[b1.Hash] = testBlock(intTx)

	resp, err := f.run(fx.req)
	require.NoError(t, err)
	require.NotNil(t, resp)
	require.Equal(t, uint32(1), resp.BatchIndex)
	require.Equal(t, b1, resp.BlockMeta)
	require.Equal(t, []*wire.MsgTx{intTx}, resp.RelevantTxns)
	require.Empty(t, resp.FoundExternalAddrs)
	require.Equal(t, hashes(b0, b1), f.blockCalls)
}

// TestFilterBlocksIrrelevantBlocksOnly checks that matched blocks with nothing relevant end in no response.
func TestFilterBlocksIrrelevantBlocksOnly(t *testing.T) {
	t.Parallel()

	fx := newFilterBlocksFixture(t, 2)
	f := newFakeFetchers()
	for _, blk := range fx.req.Blocks {
		f.filters[blk.Hash] = testFilter(t, blk.Hash, fx.extScript)
		f.blocks[blk.Hash] = testBlock(payTx(fx.otherScript, 1))
	}

	resp, err := f.run(fx.req)
	require.NoError(t, err)
	require.Nil(t, resp)
	require.Equal(t, hashes(fx.req.Blocks...), f.blockCalls)
}

// TestFilterBlocksFetchErrors checks that an error from either fetcher is returned unchanged and stops the scan.
func TestFilterBlocksFetchErrors(t *testing.T) {
	t.Parallel()

	errFetch := errors.New("fetch failed")

	t.Run("filter", func(t *testing.T) {
		t.Parallel()

		fx := newFilterBlocksFixture(t, 3)
		f := newFakeFetchers()
		b0, b1, b2 := fx.req.Blocks[0], fx.req.Blocks[1], fx.req.Blocks[2]
		f.filters[b0.Hash] = testFilter(t, b0.Hash, fx.otherScript)
		f.filterErr[b1.Hash] = errFetch
		f.filters[b2.Hash] = testFilter(t, b2.Hash, fx.extScript)
		f.blocks[b2.Hash] = testBlock(payTx(fx.extScript, 1))

		resp, err := f.run(fx.req)
		require.Nil(t, resp)
		require.Same(t, errFetch, err)
		require.Equal(t, hashes(b0, b1), f.filterCalls)
		require.Empty(t, f.blockCalls)
	})

	t.Run("block", func(t *testing.T) {
		t.Parallel()

		fx := newFilterBlocksFixture(t, 2)
		f := newFakeFetchers()
		b0, b1 := fx.req.Blocks[0], fx.req.Blocks[1]
		f.filters[b0.Hash] = testFilter(t, b0.Hash, fx.extScript)
		f.blockErr[b0.Hash] = errFetch
		f.filters[b1.Hash] = testFilter(t, b1.Hash, fx.extScript)
		f.blocks[b1.Hash] = testBlock(payTx(fx.extScript, 1))

		resp, err := f.run(fx.req)
		require.Nil(t, resp)
		require.Same(t, errFetch, err)
		require.Equal(t, hashes(b0), f.filterCalls)
		require.Equal(t, hashes(b0), f.blockCalls)
	})
}

// TestFilterBlocksWatchListMembers checks that each kind of watched item on its own makes a block's filter match.
func TestFilterBlocksWatchListMembers(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		script func(fx *filterBlocksFixture) []byte
		tx     func(fx *filterBlocksFixture) *wire.MsgTx
	}{
		{
			name:   "external address",
			script: func(fx *filterBlocksFixture) []byte { return fx.extScript },
			tx:     func(fx *filterBlocksFixture) *wire.MsgTx { return payTx(fx.extScript, 1) },
		},
		{
			name:   "internal address",
			script: func(fx *filterBlocksFixture) []byte { return fx.intScript },
			tx:     func(fx *filterBlocksFixture) *wire.MsgTx { return payTx(fx.intScript, 1) },
		},
		{
			// A full node's filter holds the script of each spent output, which is the watched outpoint's address.
			name:   "watched outpoint",
			script: func(fx *filterBlocksFixture) []byte { return fx.opScript },
			tx:     func(fx *filterBlocksFixture) *wire.MsgTx { return spendTx(fx.watchedOp, fx.otherScript) },
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			fx := newFilterBlocksFixture(t, 1)
			f := newFakeFetchers()
			b0 := fx.req.Blocks[0]
			tx := tt.tx(fx)
			f.filters[b0.Hash] = testFilter(t, b0.Hash, tt.script(fx), fx.otherScript)
			f.blocks[b0.Hash] = testBlock(tx)

			resp, err := f.run(fx.req)
			require.NoError(t, err)
			require.NotNil(t, resp)
			require.Equal(t, []*wire.MsgTx{tx}, resp.RelevantTxns)
			require.Equal(t, hashes(b0), f.blockCalls)
		})
	}
}

// TestFilterFromNBytes pins how a raw filter served by pearld is turned into a compact filter.
func TestFilterFromNBytes(t *testing.T) {
	t.Parallel()

	hash := chainhash.Hash{1}
	full := testFilter(t, hash, []byte("a"), []byte("b"), []byte("c"))
	fullBytes, err := full.NBytes()
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(fullBytes), 4)

	emptyBytes, err := testFilter(t, hash).NBytes()
	require.NoError(t, err)

	t.Run("too short", func(t *testing.T) {
		t.Parallel()

		for _, data := range [][]byte{nil, {}, emptyBytes, {3, 1, 2}} {
			filter, err := filterFromNBytes(data)
			require.NoError(t, err)
			require.Nil(t, filter)
		}
	})

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		filter, err := filterFromNBytes(fullBytes)
		require.NoError(t, err)
		require.Equal(t, uint32(3), filter.N())
		match, err := filter.Match(builder.DeriveKey(&hash), []byte("b"))
		require.NoError(t, err)
		require.True(t, match)
	})

	t.Run("zero entries", func(t *testing.T) {
		t.Parallel()

		// Four bytes with N = 0 decode to an empty filter, which filterBlocks then skips.
		filter, err := filterFromNBytes([]byte{0, 0, 0, 0})
		require.NoError(t, err)
		require.NotNil(t, filter)
		require.Zero(t, filter.N())
	})

	t.Run("malformed", func(t *testing.T) {
		t.Parallel()

		filter, err := filterFromNBytes([]byte{0xff, 0, 0, 0})
		require.Nil(t, filter)
		require.ErrorIs(t, err, io.ErrUnexpectedEOF)

		filter, err = filterFromNBytes([]byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff})
		require.Nil(t, filter)
		require.ErrorIs(t, err, gcs.ErrNTooBig)
	})
}
