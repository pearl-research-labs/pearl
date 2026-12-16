package chain

import (
	"bytes"
	"errors"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs/builder"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	neutrino "github.com/pearl-research-labs/pearl/spv"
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

	filterCalls []chainhash.Hash
	blockCalls  []chainhash.Hash
}

func newFakeFetchers() *fakeFetchers {
	return &fakeFetchers{
		filters:   make(map[chainhash.Hash]*gcs.Filter),
		filterErr: make(map[chainhash.Hash]error),
		blocks:    make(map[chainhash.Hash]*wire.MsgBlock),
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
	block, ok := f.blocks[*hash]
	if !ok {
		return nil, errors.New("unexpected block fetch")
	}
	return block, nil
}

func (f *fakeFetchers) run(req *FilterBlocksRequest) (*FilterBlocksResponse, error) {
	return filterBlocks(req, f.fetchFilter, f.fetchBlock)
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
// scripts needed to build matching filters and blocks.
type filterBlocksFixture struct {
	req *FilterBlocksRequest

	extScript, intScript, opScript, otherScript []byte
	watchedOp                                   wire.OutPoint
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
		watchedOp:   wire.OutPoint{Hash: chainhash.Hash{0xaa}, Index: 3},
	}
	fx.req = &FilterBlocksRequest{
		Scripts:          map[string]struct{}{string(fx.extScript): {}, string(fx.intScript): {}},
		WatchedOutPoints: map[wire.OutPoint][]byte{fx.watchedOp: fx.opScript},
	}
	for i := range numBlocks {
		fx.req.Blocks = append(fx.req.Blocks, testBlockMeta(i))
	}
	return fx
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

	require.Equal(t, &FilterBlocksResponse{BatchIndex: 1, Block: f.blocks[b1.Hash]}, resp)
	require.Equal(t, hashes(b0, b1), f.filterCalls)
	require.Equal(t, hashes(b1), f.blockCalls)
	require.NotContains(t, f.filterCalls, b3.Hash)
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

// TestFilterBlocksFilterError checks that an error from the filter fetcher is returned unchanged and stops the scan.
func TestFilterBlocksFilterError(t *testing.T) {
	t.Parallel()

	errFetch := errors.New("fetch failed")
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
			require.Equal(t, []*wire.MsgTx{tx}, resp.Block.Transactions)
			require.Equal(t, hashes(b0), f.blockCalls)
		})
	}
}

// testTaprootAddr returns a simnet taproot address whose witness program is 32 copies of b.
func testTaprootAddr(t *testing.T, b byte) btcutil.Address {
	t.Helper()

	addr, err := btcutil.NewAddressTaproot(bytes.Repeat([]byte{b}, 32), &chaincfg.SimNetParams)
	require.NoError(t, err)
	return addr
}

// testPkScript returns the output script paying to addr.
func testPkScript(t *testing.T, addr btcutil.Address) []byte {
	t.Helper()

	script, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)
	return script
}

// testBlockMeta returns the metadata of the i-th test block.
func testBlockMeta(i int) wtxmgr.BlockMeta {
	return wtxmgr.BlockMeta{
		Block: wtxmgr.Block{Hash: chainhash.Hash{byte(i + 1)}, Height: int32(100 + i)},
		Time:  time.Unix(int64(1_700_000_000+i), 0),
	}
}

// testFilter builds a regular compact filter for the block hash holding the given scripts, as a full node would.
func testFilter(t *testing.T, hash chainhash.Hash, scripts ...[]byte) *gcs.Filter {
	t.Helper()

	filter, err := builder.WithKeyHash(&hash).AddEntries(scripts).Build()
	require.NoError(t, err)
	return filter
}

// emptyMatchingFilter returns a filter that reports N() == 0 but still matches any query, because its data decodes
// to the single value 0 and an empty filter reduces every query to 0. Only the N() == 0 check keeps it from causing
// a block fetch.
func emptyMatchingFilter(t *testing.T) *gcs.Filter {
	t.Helper()

	filter, err := gcs.FromBytes(0, builder.DefaultP, builder.DefaultM, []byte{0, 0, 0})
	require.NoError(t, err)
	require.Zero(t, filter.N())
	return filter
}

// payTx returns a transaction with one output paying value to script.
func payTx(script []byte, value int64) *wire.MsgTx {
	tx := wire.NewMsgTx(wire.TxVersion)
	tx.AddTxIn(wire.NewTxIn(&wire.OutPoint{Hash: chainhash.Hash{0xee}, Index: uint32(value)}, nil, nil))
	tx.AddTxOut(wire.NewTxOut(value, script))
	return tx
}

// filterChainService is a mock chain service that serves compact filters and blocks by hash and records which were
// requested. A hash without a filter gets a nil filter and no error.
type filterChainService struct {
	mockChainService

	filters  map[chainhash.Hash]*gcs.Filter
	blocks   map[chainhash.Hash]*wire.MsgBlock
	blockErr error

	filterCalls []chainhash.Hash
	blockCalls  []chainhash.Hash
}

func (f *filterChainService) GetCFilter(hash chainhash.Hash, filterType wire.FilterType,
	_ ...neutrino.QueryOption) (*gcs.Filter, error) {

	if filterType != wire.GCSFilterRegular {
		return nil, errors.New("unexpected filter type")
	}
	f.filterCalls = append(f.filterCalls, hash)
	return f.filters[hash], nil
}

func (f *filterChainService) GetBlock(hash chainhash.Hash, _ ...neutrino.QueryOption) (*btcutil.Block, error) {
	f.blockCalls = append(f.blockCalls, hash)
	if f.blockErr != nil {
		return nil, f.blockErr
	}
	block, ok := f.blocks[hash]
	if !ok {
		return nil, errors.New("unexpected block fetch")
	}
	return btcutil.NewBlock(block), nil
}

// newFilterNeutrinoClient returns an SPV chain client backed by cs.
func newFilterNeutrinoClient(cs *filterChainService) *NeutrinoClient {
	nc := newMockNeutrinoClient()
	nc.CS = cs
	nc.chainParams = &chaincfg.SimNetParams
	return nc
}

// TestNeutrinoClientFilterBlocks drives the SPV client's FilterBlocks through a chain service: a missing filter, an
// empty filter and a filter without a match skip their blocks, a matching block with nothing relevant is fetched and
// passed over, and the first relevant block is returned.
func TestNeutrinoClientFilterBlocks(t *testing.T) {
	t.Parallel()

	extAddr, otherAddr := testTaprootAddr(t, 1), testTaprootAddr(t, 9)
	extScript, otherScript := testPkScript(t, extAddr), testPkScript(t, otherAddr)

	req := &FilterBlocksRequest{Scripts: map[string]struct{}{string(extScript): {}}}
	for i := range 6 {
		req.Blocks = append(req.Blocks, testBlockMeta(i))
	}
	b := req.Blocks

	extTx := payTx(extScript, 42)
	cs := &filterChainService{
		filters: map[chainhash.Hash]*gcs.Filter{
			b[1].Hash: emptyMatchingFilter(t),
			b[2].Hash: testFilter(t, b[2].Hash, otherScript),
			b[3].Hash: testFilter(t, b[3].Hash, extScript),
			b[4].Hash: testFilter(t, b[4].Hash, extScript, otherScript),
			b[5].Hash: testFilter(t, b[5].Hash, extScript),
		},
		blocks: map[chainhash.Hash]*wire.MsgBlock{
			b[3].Hash: {Transactions: []*wire.MsgTx{payTx(otherScript, 1)}},
			b[4].Hash: {Transactions: []*wire.MsgTx{payTx(otherScript, 2), extTx}},
			b[5].Hash: {Transactions: []*wire.MsgTx{payTx(extScript, 3)}},
		},
	}

	resp, err := newFilterNeutrinoClient(cs).FilterBlocks(req)
	require.NoError(t, err)
	require.Equal(t, &FilterBlocksResponse{BatchIndex: 4, Block: cs.blocks[b[4].Hash]}, resp)
	require.Equal(t, []chainhash.Hash{b[0].Hash, b[1].Hash, b[2].Hash, b[3].Hash, b[4].Hash}, cs.filterCalls)
	require.Equal(t, []chainhash.Hash{b[3].Hash, b[4].Hash}, cs.blockCalls)
}

// TestNeutrinoClientFilterBlocksNoMatch checks that the SPV client reports no response when no block matches.
func TestNeutrinoClientFilterBlocksNoMatch(t *testing.T) {
	t.Parallel()

	extAddr := testTaprootAddr(t, 1)
	otherScript := testPkScript(t, testTaprootAddr(t, 9))
	req := &FilterBlocksRequest{
		Blocks:  []wtxmgr.BlockMeta{testBlockMeta(0), testBlockMeta(1)},
		Scripts: map[string]struct{}{string(testPkScript(t, extAddr)): {}},
	}
	cs := &filterChainService{filters: map[chainhash.Hash]*gcs.Filter{
		req.Blocks[0].Hash: testFilter(t, req.Blocks[0].Hash, otherScript),
	}}

	resp, err := newFilterNeutrinoClient(cs).FilterBlocks(req)
	require.NoError(t, err)
	require.Nil(t, resp)
	require.Len(t, cs.filterCalls, 2)
	require.Empty(t, cs.blockCalls)
}

// TestNeutrinoClientFilterBlocksBlockError checks that the SPV client returns a block fetch error unchanged and stops.
func TestNeutrinoClientFilterBlocksBlockError(t *testing.T) {
	t.Parallel()

	extAddr := testTaprootAddr(t, 1)
	extScript := testPkScript(t, extAddr)
	req := &FilterBlocksRequest{
		Blocks:  []wtxmgr.BlockMeta{testBlockMeta(0), testBlockMeta(1)},
		Scripts: map[string]struct{}{string(testPkScript(t, extAddr)): {}},
	}
	errBlock := errors.New("block unavailable")
	cs := &filterChainService{
		filters: map[chainhash.Hash]*gcs.Filter{
			req.Blocks[0].Hash: testFilter(t, req.Blocks[0].Hash, extScript),
			req.Blocks[1].Hash: testFilter(t, req.Blocks[1].Hash, extScript),
		},
		blockErr: errBlock,
	}

	resp, err := newFilterNeutrinoClient(cs).FilterBlocks(req)
	require.Nil(t, resp)
	require.Same(t, errBlock, err)
	require.Equal(t, []chainhash.Hash{req.Blocks[0].Hash}, cs.filterCalls)
	require.Equal(t, []chainhash.Hash{req.Blocks[0].Hash}, cs.blockCalls)
}
