package wallet

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/btcsuite/websocket"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/rpcclient"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/stretchr/testify/require"
)

// reconnectPearld is a local fake of pearld serving the rescan test chain over websocket. Its first connection drops
// on the first rescan request without answering it. On every later connection a rescan sends rescanfinished at the
// tip and is then answered. A method a wallet sync does not use is answered with pearld's method-not-found error. It
// reports the connection of each rescan request and the txid of each broadcast.
type reconnectPearld struct {
	params  *chaincfg.Params
	heights map[chainhash.Hash]int32

	rescans chan int
	sent    chan chainhash.Hash

	mu    sync.Mutex
	conns int
}

// newReconnectPearld starts a reconnectPearld and returns it with a started chain client connected to it.
func newReconnectPearld(t *testing.T, params *chaincfg.Params) (*reconnectPearld, *chain.RPCClient) {
	t.Helper()

	p := &reconnectPearld{
		params:  params,
		heights: make(map[chainhash.Hash]int32),
		rescans: make(chan int, 16),
		sent:    make(chan chainhash.Hash, 16),
	}
	for h := int32(0); h <= rescanTestTip; h++ {
		p.heights[rescanTestHash(params, h)] = h
	}
	server := httptest.NewServer(http.HandlerFunc(p.serve))
	t.Cleanup(server.Close)

	client, err := chain.NewRPCClient(params, strings.TrimPrefix(server.URL, "http://"), "user", "pass", nil, true)
	require.NoError(t, err)
	require.NoError(t, client.Start(t.Context()))
	t.Cleanup(client.Stop)
	return p, client
}

func (p *reconnectPearld) serve(w http.ResponseWriter, r *http.Request) {
	upgrader := websocket.Upgrader{}
	conn, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	defer conn.Close()

	p.mu.Lock()
	p.conns++
	connNo := p.conns
	p.mu.Unlock()

	for {
		var request btcjson.Request
		if err := conn.ReadJSON(&request); err != nil {
			return
		}
		response := btcjson.Response{ID: &request.ID, Result: json.RawMessage("null")}
		switch request.Method {
		case "getcurrentnet":
			response.Result = json.RawMessage(strconv.FormatUint(uint64(p.params.Net), 10))

		case "notifyblocks":

		case "getbestblock":
			tip := rescanTestHash(p.params, rescanTestTip)
			response.Result = json.RawMessage(`{"hash":"` + tip.String() + `","height":` +
				strconv.Itoa(rescanTestTip) + `}`)

		case "getblockhash":
			var height int32
			if err := json.Unmarshal(request.Params[0], &height); err != nil {
				return
			}
			response.Result = json.RawMessage(strconv.Quote(rescanTestHash(p.params, height).String()))

		case "getblockheader":
			var hashStr string
			if err := json.Unmarshal(request.Params[0], &hashStr); err != nil {
				return
			}
			hash, err := chainhash.NewHashFromStr(hashStr)
			if err != nil {
				return
			}
			header := wire.BlockHeader{PrevBlock: rescanTestHash(p.params, p.heights[*hash]-1), Timestamp: rescanTestStamp(p.params, p.heights[*hash]).Timestamp}
			var buf bytes.Buffer
			if err := header.Serialize(&buf); err != nil {
				return
			}
			response.Result = json.RawMessage(strconv.Quote(hex.EncodeToString(buf.Bytes())))

		case "rescan":
			p.rescans <- connNo
			if connNo == 1 {
				return
			}
			tip := rescanTestStamp(p.params, rescanTestTip)
			ntfn := btcjson.NewRescanFinishedNtfn(tip.Hash.String(), tip.Height, tip.Timestamp.Unix())
			marshalled, err := btcjson.MarshalCmd(btcjson.RpcVersion1, nil, ntfn)
			if err != nil {
				return
			}
			if err := conn.WriteMessage(websocket.TextMessage, marshalled); err != nil {
				return
			}

		case "sendrawtransaction":
			var txHex string
			if err := json.Unmarshal(request.Params[0], &txHex); err != nil {
				return
			}
			raw, err := hex.DecodeString(txHex)
			if err != nil {
				return
			}
			var tx wire.MsgTx
			if err := tx.Deserialize(bytes.NewReader(raw)); err != nil {
				return
			}
			p.sent <- tx.TxHash()
			response.Result = json.RawMessage(strconv.Quote(tx.TxHash().String()))

		default:
			response.Result = nil
			response.Error = btcjson.ErrRPCMethodNotFound
		}
		if err := conn.WriteJSON(response); err != nil {
			return
		}
	}
}

// TestSyncRescanLostOnReconnect drives a wallet's sync through a real pearld chain client whose connection drops
// while the rescan is in flight. The rescan returns rpcclient.ErrRequestNotResent once the client has reconnected,
// the wallet runs it again on the new connection and ends synced, and shutting the wallet down returns, also while it
// waits to retry.
func TestSyncRescanLostOnReconnect(t *testing.T) {
	t.Run("the wallet runs the rescan again and ends synced", func(t *testing.T) {
		w := newRescanTestWallet(t)
		w.syncRetryInterval = time.Millisecond
		pearld, client := newReconnectPearld(t, w.ChainParams())

		w.SynchronizeRPC(client)

		require.Equal(t, 1, receive(t, pearld.rescans, "the rescan on the first connection"))
		require.Equal(t, 2, receive(t, pearld.rescans, "the rescan again on the second connection"))

		// The unmined transaction is broadcast again once the rescan has finished and the wallet is synced.
		require.Equal(t, w.unminedTx, receive(t, pearld.sent, "the rebroadcast after the rescan"))
		require.True(t, w.ChainSynced())
		require.Equal(t, rescanTestStamp(w.ChainParams(), rescanTestTip), w.syncedTo())
	})

	t.Run("the wallet shuts down while it waits to retry", func(t *testing.T) {
		logs := captureLog(t)
		w := newRescanTestWallet(t)
		w.syncRetryInterval = time.Hour
		pearld, client := newReconnectPearld(t, w.ChainParams())

		w.SynchronizeRPC(client)

		require.Equal(t, 1, receive(t, pearld.rescans, "the rescan on the first connection"))
		require.Eventually(t, func() bool {
			return strings.Contains(logs.String(), "Unable to synchronize wallet to chain, trying again in 1h0m0s: "+
				rpcclient.ErrRequestNotResent.Error())
		}, rescanTestTimeout, time.Millisecond, "the wallet waits to retry the sync")

		w.Stop()
		waitForShutdown(t, w.Wallet)
		require.False(t, w.ChainSynced())
		require.Empty(t, pearld.rescans, "no rescan after the shutdown")
	})
}
