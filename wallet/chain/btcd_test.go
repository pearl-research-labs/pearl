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

// TestRPCClientGetBlockHeight pins that GetBlockHeight asks pearld for the block's header and answers with its height,
// and with pearld's error for a block pearld does not know.
func TestRPCClientGetBlockHeight(t *testing.T) {
	t.Parallel()

	known := chainhash.Hash{1}
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		for {
			var request btcjson.Request
			if err := conn.ReadJSON(&request); err != nil {
				return
			}
			var hash string
			if request.Method != "getblockheader" || json.Unmarshal(request.Params[0], &hash) != nil {
				return
			}
			response := btcjson.Response{ID: &request.ID}
			if hash == known.String() {
				response.Result = json.RawMessage(`{"hash":"` + hash + `","height":42}`)
			} else {
				response.Error = &btcjson.RPCError{Code: btcjson.ErrRPCBlockNotFound, Message: "Block not found"}
			}
			if err := conn.WriteJSON(response); err != nil {
				return
			}
		}
	}))
	t.Cleanup(server.Close)

	client, err := NewRPCClient(&chaincfg.SimNetParams, strings.TrimPrefix(server.URL, "http://"), "user", "pass",
		nil, true)
	require.NoError(t, err)
	require.NoError(t, client.Connect(1))
	t.Cleanup(client.Stop)

	height, err := client.GetBlockHeight(&known)
	require.NoError(t, err)
	require.Equal(t, int32(42), height)

	_, err = client.GetBlockHeight(&chainhash.Hash{2})
	require.Equal(t, &btcjson.RPCError{Code: btcjson.ErrRPCBlockNotFound, Message: "Block not found"}, err)
}

// sendRawTxClient returns a pearld chain client connected to a local fake of pearld that answers every
// sendrawtransaction request with reply.
func sendRawTxClient(t *testing.T, reply *btcjson.RPCError) *RPCClient {
	t.Helper()

	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		for {
			var request btcjson.Request
			if err := conn.ReadJSON(&request); err != nil || request.Method != "sendrawtransaction" {
				return
			}
			if err := conn.WriteJSON(btcjson.Response{ID: &request.ID, Error: reply}); err != nil {
				return
			}
		}
	}))
	t.Cleanup(server.Close)

	client, err := NewRPCClient(&chaincfg.SimNetParams, strings.TrimPrefix(server.URL, "http://"), "user", "pass",
		nil, true)
	require.NoError(t, err)
	require.NoError(t, client.Connect(1))
	t.Cleanup(client.Stop)

	return client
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

			hash, err := sendRawTxClient(t, tt.reply).SendRawTransaction(wire.NewMsgTx(wire.TxVersion))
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
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		var request btcjson.Request
		if err := conn.ReadJSON(&request); err != nil {
			return
		}
		requests <- request
		_ = conn.WriteJSON(btcjson.Response{ID: &request.ID, Result: json.RawMessage(`"` + txid.String() + `"`)})
	}))
	t.Cleanup(server.Close)

	client, err := NewRPCClient(&chaincfg.SimNetParams, strings.TrimPrefix(server.URL, "http://"), "user", "pass",
		nil, true)
	require.NoError(t, err)
	require.NoError(t, client.Connect(1))
	t.Cleanup(client.Stop)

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

// startRPCClient starts a pearld chain client against a local fake of pearld that reports network net and answers
// every other request with an error. The client is stopped when the test ends.
func startRPCClient(t *testing.T, net wire.PearlNet) (*RPCClient, error) {
	t.Helper()

	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		for {
			var request btcjson.Request
			if err := conn.ReadJSON(&request); err != nil {
				return
			}
			response := btcjson.Response{ID: &request.ID}
			if request.Method == "getcurrentnet" {
				response.Result = json.RawMessage(strconv.FormatUint(uint64(net), 10))
			} else {
				response.Error = &btcjson.RPCError{Code: btcjson.ErrRPCMisc, Message: "unavailable"}
			}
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
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		for {
			var request btcjson.Request
			if err := conn.ReadJSON(&request); err != nil {
				return
			}
			mu.Lock()
			methods = append(methods, request.Method)
			mu.Unlock()

			response := btcjson.Response{ID: &request.ID}
			if request.Method == "getcurrentnet" {
				response.Result = json.RawMessage(strconv.FormatUint(uint64(chaincfg.SimNetParams.Net), 10))
			} else {
				response.Error = &btcjson.RPCError{Code: btcjson.ErrRPCMisc, Message: "unavailable"}
			}
			if err := conn.WriteJSON(response); err != nil {
				return
			}
		}
	}))
	t.Cleanup(server.Close)

	client, err := NewRPCClient(&chaincfg.SimNetParams, strings.TrimPrefix(server.URL, "http://"), "user", "pass",
		nil, true)
	require.NoError(t, err)
	require.NoError(t, client.Start(t.Context()))
	t.Cleanup(client.Stop)

	select {
	case n, ok := <-client.Notifications():
		require.True(t, ok, "the notification channel closed")
		require.IsType(t, ClientConnected{}, n)
	case <-time.After(maxDur):
		t.Fatalf("no ClientConnected notification within %v", maxDur)
	}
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
		conns   int
		methods []string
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
			mu.Lock()
			methods = append(methods, strconv.Itoa(connNo)+":"+request.Method)
			mu.Unlock()

			// The first connection drops on the rescan without answering it.
			if request.Method == "rescan" && connNo == 1 {
				return
			}
			response := btcjson.Response{ID: &request.ID, Result: json.RawMessage("null")}
			if request.Method == "getcurrentnet" {
				response.Result = json.RawMessage(strconv.FormatUint(uint64(chaincfg.SimNetParams.Net), 10))
			}
			if err := conn.WriteJSON(response); err != nil {
				return
			}
		}
	}))
	t.Cleanup(server.Close)

	client, err := NewRPCClient(&chaincfg.SimNetParams, strings.TrimPrefix(server.URL, "http://"), "user", "pass",
		nil, true)
	require.NoError(t, err)
	require.NoError(t, client.Start(t.Context()))
	t.Cleanup(client.Stop)

	rescanDone := make(chan error, 1)
	go func() { rescanDone <- client.Rescan(&chainhash.Hash{}, nil, nil) }()

	select {
	case err := <-rescanDone:
		require.ErrorIs(t, err, rpcclient.ErrRequestNotResent)
	case <-time.After(maxDur):
		t.Fatalf("the rescan did not return within %v of the dropped connection", maxDur)
	}

	_, err = client.GetCurrentNet()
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
		t.Fatalf("Stop did not return within %v", maxDur)
	}
}
