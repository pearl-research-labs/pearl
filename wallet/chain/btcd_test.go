package chain

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/btcsuite/websocket"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/rpcclient"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/stretchr/testify/require"
)

// unconnectedRPCClient returns a pearld chain client that was never connected.
func unconnectedRPCClient(t *testing.T) *RPCClient {
	t.Helper()

	client, err := NewRPCClient(&chaincfg.SimNetParams, "127.0.0.1:1", "user", "pass", nil, true)
	require.NoError(t, err)

	return client
}

// pearldAnswer is how a fake pearld answers a request that arrived on its connNo-th connection, counted from 1. A nil
// response makes the fake drop the connection without answering.
type pearldAnswer func(connNo int, request btcjson.Request) *btcjson.Response

// result is a pearld response carrying the JSON result raw.
func result(raw string) *btcjson.Response {
	return &btcjson.Response{Result: json.RawMessage(raw)}
}

// rpcError is a pearld response carrying an error.
func rpcError(code btcjson.RPCErrorCode, message string) *btcjson.Response {
	return &btcjson.Response{Error: &btcjson.RPCError{Code: code, Message: message}}
}

// fakePearldClient returns a pearld chain client, not yet connected, for a local websocket JSON-RPC server that
// answers each request with answer. The client is stopped and the server closed when the test ends.
func fakePearldClient(t *testing.T, answer pearldAnswer) *RPCClient {
	t.Helper()

	var (
		mu    sync.Mutex
		conns int
	)
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()

		mu.Lock()
		conns++
		connNo := conns
		mu.Unlock()

		for {
			var request btcjson.Request
			if err := conn.ReadJSON(&request); err != nil {
				return
			}
			response := answer(connNo, request)
			if response == nil {
				return
			}
			response.ID = &request.ID
			if err := conn.WriteJSON(response); err != nil {
				return
			}
		}
	}))
	t.Cleanup(server.Close)

	client, err := NewRPCClient(&chaincfg.SimNetParams, strings.TrimPrefix(server.URL, "http://"), "user", "pass",
		nil, true)
	require.NoError(t, err)
	t.Cleanup(client.Stop)

	return client
}

// connectedRPCClient returns a pearld chain client connected to a fake pearld that answers with answer.
func connectedRPCClient(t *testing.T, answer pearldAnswer) *RPCClient {
	t.Helper()

	client := fakePearldClient(t, answer)
	require.NoError(t, client.Connect(1))
	return client
}

// TestRPCClientGetBlockHeight pins that GetBlockHeight asks pearld for the block's header and answers with its height,
// and with pearld's error for a block pearld does not know.
func TestRPCClientGetBlockHeight(t *testing.T) {
	t.Parallel()

	known := chainhash.Hash{1}
	client := connectedRPCClient(t, func(_ int, request btcjson.Request) *btcjson.Response {
		var hash string
		if request.Method != "getblockheader" || json.Unmarshal(request.Params[0], &hash) != nil {
			return nil
		}
		if hash != known.String() {
			return rpcError(btcjson.ErrRPCBlockNotFound, "Block not found")
		}
		return result(`{"hash":"` + hash + `","height":42}`)
	})

	height, err := client.GetBlockHeight(&known)
	require.NoError(t, err)
	require.Equal(t, int32(42), height)

	_, err = client.GetBlockHeight(&chainhash.Hash{2})
	require.Equal(t, &btcjson.RPCError{Code: btcjson.ErrRPCBlockNotFound, Message: "Block not found"}, err)
}

// TestRPCClientSendRawTransactionErrors pins what SendRawTransaction returns for pearld's rejections as they arrive
// over the wire: the duplicate ones wrap their outcome and pearld's *btcjson.RPCError, and any other one is pearld's
// error itself.
func TestRPCClientSendRawTransactionErrors(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		reply   *btcjson.RPCError
		wantErr error
	}{
		{
			name:    "in mempool",
			reply:   pearldReject(btcjson.ErrRPCTxRejected, "already have transaction in mempool "+testTxid.String()),
			wantErr: ErrTxAlreadyInMempool,
		},
		{
			name:    "already confirmed",
			reply:   pearldReject(btcjson.ErrRPCTxAlreadyInChain, "transaction already exists in blockchain"),
			wantErr: ErrTxAlreadyConfirmed,
		},
		{name: "database assertion", reply: pearldRejections()["database assertion"]},
		{name: "double spend", reply: pearldRejections()["double spend"]},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			client := connectedRPCClient(t, func(_ int, request btcjson.Request) *btcjson.Response {
				if request.Method != "sendrawtransaction" {
					return nil
				}
				return &btcjson.Response{Error: tt.reply}
			})
			hash, err := client.SendRawTransaction(wire.NewMsgTx(wire.TxVersion))
			require.Nil(t, hash)

			var rpcErr *btcjson.RPCError
			require.ErrorAs(t, err, &rpcErr)
			require.Equal(t, tt.reply, rpcErr)
			if tt.wantErr == nil {
				require.Equal(t, error(rpcErr), err, "an unmatched rejection must be pearld's error itself")
				return
			}
			require.ErrorIs(t, err, tt.wantErr)
			require.Equal(t, tt.wantErr.Error()+": "+tt.reply.Error(), err.Error())
		})
	}
}

// TestRPCClientSendRawTransactionRequest pins the request SendRawTransaction sends pearld: the serialized transaction
// in hex and the default maximum fee rate of 0.1 PRL/kvB, and that the txid pearld answers with is returned.
func TestRPCClientSendRawTransactionRequest(t *testing.T) {
	t.Parallel()

	tx := wire.NewMsgTx(wire.TxVersion)
	tx.AddTxOut(wire.NewTxOut(5, []byte{0x51}))
	txid := tx.TxHash()

	requests := make(chan btcjson.Request, 1)
	client := connectedRPCClient(t, func(_ int, request btcjson.Request) *btcjson.Response {
		requests <- request
		return result(`"` + txid.String() + `"`)
	})

	hash, err := client.SendRawTransaction(tx)
	require.NoError(t, err)
	require.Equal(t, &txid, hash)

	request := <-requests
	require.Equal(t, "sendrawtransaction", request.Method)
	params := make([]string, 0, len(request.Params))
	for _, param := range request.Params {
		params = append(params, string(param))
	}
	var buf bytes.Buffer
	require.NoError(t, tx.Serialize(&buf))
	require.Equal(t, []string{`"` + hex.EncodeToString(buf.Bytes()) + `"`, `0.1`}, params)
}

// answerNet answers getcurrentnet with net, and every other request with an error.
func answerNet(net wire.PearlNet) pearldAnswer {
	return func(_ int, request btcjson.Request) *btcjson.Response {
		if request.Method == "getcurrentnet" {
			return result(strconv.FormatUint(uint64(net), 10))
		}
		return rpcError(btcjson.ErrRPCMisc, "unavailable")
	}
}

// startRPCClient starts a pearld chain client against a local fake of pearld that reports network net and answers
// every other request with an error. The client is stopped when the test ends.
func startRPCClient(t *testing.T, net wire.PearlNet) (*RPCClient, error) {
	t.Helper()

	client := fakePearldClient(t, answerNet(net))
	return client, client.Start(t.Context())
}

// TestRPCClientStartMismatchedNetwork checks that Start connects, then fails against a pearld on another network.
func TestRPCClientStartMismatchedNetwork(t *testing.T) {
	t.Parallel()

	_, err := startRPCClient(t, chaincfg.MainNetParams.Net)
	require.EqualError(t, err, "mismatched networks")
}

// TestRPCClientHandlerMakesNoRequests checks that a started pearld client delivers notifications without asking pearld
// for anything beyond the network check of Start, and closes its notification channel when stopped. The server
// answers every other request with an error.
func TestRPCClientHandlerMakesNoRequests(t *testing.T) {
	t.Parallel()

	var (
		mu      sync.Mutex
		methods []string
	)
	answer := answerNet(chaincfg.SimNetParams.Net)
	client := fakePearldClient(t, func(connNo int, request btcjson.Request) *btcjson.Response {
		mu.Lock()
		methods = append(methods, request.Method)
		mu.Unlock()
		return answer(connNo, request)
	})
	require.NoError(t, client.Start(t.Context()))

	require.IsType(t, ClientConnected{}, nextNotification(t, client))
	mu.Lock()
	require.Equal(t, []string{"getcurrentnet"}, methods)
	mu.Unlock()

	client.Stop()
	client.WaitForShutdown()
	_, ok := <-client.Notifications()
	require.False(t, ok, "the notification channel is open after Stop")
}

// TestRPCClientRescanAfterReconnect checks that a rescan in flight when the connection to pearld drops returns
// rpcclient.ErrRequestNotResent once the client has reconnected, instead of waiting forever, and that the client
// keeps working on the new connection, where pearld is not asked for the rescan again.
func TestRPCClientRescanAfterReconnect(t *testing.T) {
	t.Parallel()

	var (
		mu      sync.Mutex
		methods []string
	)
	client := fakePearldClient(t, func(connNo int, request btcjson.Request) *btcjson.Response {
		mu.Lock()
		methods = append(methods, strconv.Itoa(connNo)+":"+request.Method)
		mu.Unlock()

		switch {
		case request.Method == "getcurrentnet":
			return result(strconv.FormatUint(uint64(chaincfg.SimNetParams.Net), 10))
		case request.Method == "rescan" && connNo == 1:
			// The first connection drops on the rescan without answering it.
			return nil
		}
		return result("null")
	})
	require.NoError(t, client.Start(t.Context()))

	rescanDone := make(chan error, 1)
	go func() { rescanDone <- client.Rescan(&chainhash.Hash{}, nil, nil) }()

	select {
	case err := <-rescanDone:
		require.ErrorIs(t, err, rpcclient.ErrRequestNotResent)
	case <-time.After(maxDur):
		require.FailNowf(t, "rescan stuck", "the rescan did not return within %v of the dropped connection", maxDur)
	}

	_, err := client.GetCurrentNet()
	require.NoError(t, err)

	mu.Lock()
	require.Equal(t, []string{"1:getcurrentnet", "1:rescan", "2:getcurrentnet"}, methods)
	mu.Unlock()

	stopped := make(chan struct{})
	go func() {
		client.Stop()
		client.WaitForShutdown()
		close(stopped)
	}()
	select {
	case <-stopped:
	case <-time.After(maxDur):
		require.FailNowf(t, "stop stuck", "Stop did not return within %v", maxDur)
	}
}

// TestRPCClientStartMismatchedNetworkStops checks that a client whose Start failed on the network check holds no
// connection afterwards: it is stopped rather than disconnected, so its automatic reconnect does not dial pearld again.
func TestRPCClientStartMismatchedNetworkStops(t *testing.T) {
	t.Parallel()

	var conns, open atomic.Int32
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conns.Add(1)
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		open.Add(1)
		defer open.Add(-1)
		defer conn.Close()
		for {
			var request btcjson.Request
			if err := conn.ReadJSON(&request); err != nil {
				return
			}
			response := answerNet(chaincfg.MainNetParams.Net)(1, request)
			response.ID = &request.ID
			if err := conn.WriteJSON(response); err != nil {
				return
			}
		}
	}))
	t.Cleanup(server.Close)

	client, err := NewRPCClient(&chaincfg.SimNetParams, strings.TrimPrefix(server.URL, "http://"), "user", "pass",
		nil, true)
	require.NoError(t, err)
	require.EqualError(t, client.Start(t.Context()), "mismatched networks")

	require.Eventually(t, func() bool { return open.Load() == 0 }, 5*time.Second, 10*time.Millisecond,
		"the connection stayed open")
	time.Sleep(500 * time.Millisecond)
	require.Equal(t, int32(1), conns.Load(), "the client dialed pearld again")
	require.Equal(t, int32(0), open.Load())
	client.Stop()
}
