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
