package chain

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs/builder"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/rpcclient"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	neutrino "github.com/pearl-research-labs/pearl/spv"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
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
	extIndex := waddrmgr.ScopedIndex{Scope: waddrmgr.KeyScopeBIP0086, Index: 4}

	req := &FilterBlocksRequest{ExternalAddrs: map[waddrmgr.ScopedIndex]btcutil.Address{extIndex: extAddr}}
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
	require.Equal(t, &FilterBlocksResponse{
		BatchIndex:         4,
		BlockMeta:          b[4],
		FoundExternalAddrs: map[waddrmgr.KeyScope]map[uint32]struct{}{extIndex.Scope: {extIndex.Index: {}}},
		FoundInternalAddrs: map[waddrmgr.KeyScope]map[uint32]struct{}{},
		FoundOutPoints:     map[wire.OutPoint]btcutil.Address{{Hash: extTx.TxHash(), Index: 0}: extAddr},
		RelevantTxns:       []*wire.MsgTx{extTx},
	}, resp)
	require.Equal(t, []chainhash.Hash{b[0].Hash, b[1].Hash, b[2].Hash, b[3].Hash, b[4].Hash}, cs.filterCalls)
	require.Equal(t, []chainhash.Hash{b[3].Hash, b[4].Hash}, cs.blockCalls)
}

// TestNeutrinoClientFilterBlocksNoMatch checks that the SPV client reports no response when no block matches.
func TestNeutrinoClientFilterBlocksNoMatch(t *testing.T) {
	t.Parallel()

	extAddr := testTaprootAddr(t, 1)
	otherScript := testPkScript(t, testTaprootAddr(t, 9))
	req := &FilterBlocksRequest{
		Blocks:        []wtxmgr.BlockMeta{testBlockMeta(0), testBlockMeta(1)},
		ExternalAddrs: map[waddrmgr.ScopedIndex]btcutil.Address{{Index: 1}: extAddr},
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
		Blocks:        []wtxmgr.BlockMeta{testBlockMeta(0), testBlockMeta(1)},
		ExternalAddrs: map[waddrmgr.ScopedIndex]btcutil.Address{{Index: 1}: extAddr},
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

// TestFilterBlocksWatchListError checks that both clients fail before fetching anything when a watched outpoint's
// address cannot be turned into a script.
func TestFilterBlocksWatchListError(t *testing.T) {
	t.Parallel()

	req := &FilterBlocksRequest{
		Blocks:           []wtxmgr.BlockMeta{testBlockMeta(0)},
		WatchedOutPoints: map[wire.OutPoint]btcutil.Address{{Index: 1}: (*btcutil.AddressTaproot)(nil)},
	}

	cs := &filterChainService{}
	resp, err := newFilterNeutrinoClient(cs).FilterBlocks(req)
	require.Nil(t, resp)
	require.True(t, txscript.IsErrorCode(err, txscript.ErrUnsupportedAddress), "got %v", err)
	require.Empty(t, cs.filterCalls)

	// The pearld client would fail to fetch a filter, so this error can only come from the watch list.
	resp, err = unconnectedRPCClient(t).FilterBlocks(req)
	require.Nil(t, resp)
	require.True(t, txscript.IsErrorCode(err, txscript.ErrUnsupportedAddress), "got %v", err)
}

// TestRPCClientFilterBlocks checks the pearld client without a server: a request without blocks fetches nothing, and
// a failed filter fetch is returned unchanged.
func TestRPCClientFilterBlocks(t *testing.T) {
	t.Parallel()

	client := unconnectedRPCClient(t)
	extAddr := testTaprootAddr(t, 1)
	req := &FilterBlocksRequest{ExternalAddrs: map[waddrmgr.ScopedIndex]btcutil.Address{{Index: 1}: extAddr}}

	resp, err := client.FilterBlocks(req)
	require.NoError(t, err)
	require.Nil(t, resp)

	req.Blocks = []wtxmgr.BlockMeta{testBlockMeta(0)}
	resp, err = client.FilterBlocks(req)
	require.Nil(t, resp)
	require.ErrorIs(t, err, rpcclient.ErrClientNotConnected)
}

// fakePearld is a websocket JSON-RPC server that answers getcfilter and getblock from maps keyed by block hash and
// records the requests in order. A hash without an entry gets an empty result.
type fakePearld struct {
	filters map[chainhash.Hash][]byte
	blocks  map[chainhash.Hash]*wire.MsgBlock

	mu    sync.Mutex
	calls []string
}

func (f *fakePearld) requests() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.calls...)
}

// result returns the hex string pearld would send for the request.
func (f *fakePearld) result(method string, hash chainhash.Hash) (string, error) {
	f.mu.Lock()
	f.calls = append(f.calls, method+" "+hash.String())
	f.mu.Unlock()

	switch method {
	case "getcfilter":
		return hex.EncodeToString(f.filters[hash]), nil
	case "getblock":
		block, ok := f.blocks[hash]
		if !ok {
			return "", errors.New("unexpected block fetch")
		}
		var buf bytes.Buffer
		if err := block.Serialize(&buf); err != nil {
			return "", err
		}
		return hex.EncodeToString(buf.Bytes()), nil
	}
	return "", errors.New("unexpected method " + method)
}

func (f *fakePearld) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	upgrader := websocket.Upgrader{}
	conn, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	defer conn.Close()

	for {
		var req struct {
			Method string            `json:"method"`
			Params []json.RawMessage `json:"params"`
			ID     json.RawMessage   `json:"id"`
		}
		if err := conn.ReadJSON(&req); err != nil {
			return
		}

		reply := map[string]any{"jsonrpc": "1.0", "id": req.ID, "result": nil, "error": nil}
		var hashStr string
		hash := new(chainhash.Hash)
		err := errors.New("missing block hash")
		if len(req.Params) > 0 {
			if err = json.Unmarshal(req.Params[0], &hashStr); err == nil {
				err = chainhash.Decode(hash, hashStr)
			}
		}
		var result string
		if err == nil {
			result, err = f.result(req.Method, *hash)
		}
		if err != nil {
			reply["error"] = map[string]any{"code": -1, "message": err.Error()}
		} else {
			reply["result"] = result
		}
		if err := conn.WriteJSON(reply); err != nil {
			return
		}
	}
}

// connectedRPCClient returns a pearld chain client connected to a websocket server run by handler.
func connectedRPCClient(t *testing.T, handler http.Handler) *RPCClient {
	t.Helper()

	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)

	host := strings.TrimPrefix(server.URL, "http://")
	client, err := NewRPCClient(&chaincfg.SimNetParams, host, "user", "pass", nil, true, 1)
	require.NoError(t, err)
	require.NoError(t, client.Connect(1))
	t.Cleanup(client.Stop)

	return client
}

// TestRPCClientFilterBlocksAgainstServer drives the pearld client's FilterBlocks over a real connection: filter data
// too short to decode, a filter without entries and a filter without a match skip their blocks, a matching block with
// nothing relevant is fetched and passed over, and the first relevant block is returned.
func TestRPCClientFilterBlocksAgainstServer(t *testing.T) {
	t.Parallel()

	extAddr, otherAddr := testTaprootAddr(t, 1), testTaprootAddr(t, 9)
	extScript, otherScript := testPkScript(t, extAddr), testPkScript(t, otherAddr)
	extIndex := waddrmgr.ScopedIndex{Scope: waddrmgr.KeyScopeBIP0086, Index: 4}

	req := &FilterBlocksRequest{ExternalAddrs: map[waddrmgr.ScopedIndex]btcutil.Address{extIndex: extAddr}}
	for i := range 7 {
		req.Blocks = append(req.Blocks, testBlockMeta(i))
	}
	b := req.Blocks

	nBytes := func(hash chainhash.Hash, scripts ...[]byte) []byte {
		data, err := testFilter(t, hash, scripts...).NBytes()
		require.NoError(t, err)
		return data
	}
	extTx := payTx(extScript, 42)
	server := &fakePearld{
		filters: map[chainhash.Hash][]byte{
			b[1].Hash: {0, 0, 0},
			b[2].Hash: {0, 0, 0, 0},
			b[3].Hash: nBytes(b[3].Hash, otherScript),
			b[4].Hash: nBytes(b[4].Hash, extScript),
			b[5].Hash: nBytes(b[5].Hash, extScript, otherScript),
			b[6].Hash: nBytes(b[6].Hash, extScript),
		},
		blocks: map[chainhash.Hash]*wire.MsgBlock{
			b[4].Hash: {Transactions: []*wire.MsgTx{payTx(otherScript, 1)}},
			b[5].Hash: {Transactions: []*wire.MsgTx{payTx(otherScript, 2), extTx}},
			b[6].Hash: {Transactions: []*wire.MsgTx{payTx(extScript, 3)}},
		},
	}

	resp, err := connectedRPCClient(t, server).FilterBlocks(req)
	require.NoError(t, err)
	require.NotNil(t, resp)
	require.Equal(t, uint32(5), resp.BatchIndex)
	require.Equal(t, b[5], resp.BlockMeta)
	require.Equal(t, map[waddrmgr.KeyScope]map[uint32]struct{}{extIndex.Scope: {extIndex.Index: {}}},
		resp.FoundExternalAddrs)
	require.Empty(t, resp.FoundInternalAddrs)
	require.Equal(t, map[wire.OutPoint]btcutil.Address{{Hash: extTx.TxHash(), Index: 0}: extAddr}, resp.FoundOutPoints)
	require.Len(t, resp.RelevantTxns, 1)
	require.Equal(t, extTx.TxHash(), resp.RelevantTxns[0].TxHash())

	want := []string{}
	for i := range 6 {
		want = append(want, "getcfilter "+b[i].Hash.String())
		if i >= 4 {
			want = append(want, "getblock "+b[i].Hash.String())
		}
	}
	require.Equal(t, want, server.requests())
}

// TestRPCClientFilterBlocksMalformedFilter checks that the pearld client fails on filter data it cannot decode,
// without fetching the block.
func TestRPCClientFilterBlocksMalformedFilter(t *testing.T) {
	t.Parallel()

	req := &FilterBlocksRequest{
		Blocks:        []wtxmgr.BlockMeta{testBlockMeta(0), testBlockMeta(1)},
		ExternalAddrs: map[waddrmgr.ScopedIndex]btcutil.Address{{Index: 1}: testTaprootAddr(t, 1)},
	}
	// The entry count announces eight bytes and is cut short.
	server := &fakePearld{filters: map[chainhash.Hash][]byte{req.Blocks[0].Hash: {0xff, 0, 0, 0}}}

	resp, err := connectedRPCClient(t, server).FilterBlocks(req)
	require.Nil(t, resp)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	require.Equal(t, []string{"getcfilter " + req.Blocks[0].Hash.String()}, server.requests())
}
