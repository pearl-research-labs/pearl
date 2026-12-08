package chain

import (
	"encoding/json"
	"errors"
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
	"github.com/stretchr/testify/require"
)

// unconnectedRPCClient returns a pearld chain client that was never connected.
func unconnectedRPCClient(t *testing.T) *RPCClient {
	t.Helper()

	client, err := NewRPCClient(&chaincfg.SimNetParams, "127.0.0.1:1", "user", "pass", nil, true, 0)
	require.NoError(t, err)

	return client
}

// disconnectedRPCClient returns a pearld chain client that connected to a websocket server which has since gone
// away. Such a client queues every request until it reconnects, which never happens here.
func disconnectedRPCClient(t *testing.T) *RPCClient {
	t.Helper()

	upgrader := websocket.Upgrader{}
	conns := make(chan *websocket.Conn, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err == nil {
			conns <- conn
		}
	}))

	host := strings.TrimPrefix(server.URL, "http://")
	client, err := NewRPCClient(&chaincfg.SimNetParams, host, "user", "pass", nil, true, 1)
	require.NoError(t, err)
	require.NoError(t, client.Connect(1))
	t.Cleanup(client.Stop)

	// Stop listening before dropping the connection, so the client cannot reconnect.
	conn := <-conns
	server.Close()
	require.NoError(t, conn.Close())
	require.Eventually(t, client.Disconnected, 10*time.Second, time.Millisecond)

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
		nil, true, 1)
	require.NoError(t, err)
	require.NoError(t, client.Connect(1))
	t.Cleanup(client.Stop)

	height, err := client.GetBlockHeight(&known)
	require.NoError(t, err)
	require.Equal(t, int32(42), height)

	_, err = client.GetBlockHeight(&chainhash.Hash{2})
	require.Equal(t, &btcjson.RPCError{Code: btcjson.ErrRPCBlockNotFound, Message: "Block not found"}, err)
}

// mapRPCErrPromptly calls client.MapRPCErr and fails the test if it does not return within maxDur.
func mapRPCErrPromptly(t *testing.T, client *RPCClient, rpcErr error) error {
	t.Helper()

	result := make(chan error, 1)
	go func() {
		result <- client.MapRPCErr(rpcErr)
	}()

	select {
	case err := <-result:
		return err
	case <-time.After(maxDur):
		t.Fatalf("MapRPCErr(%q) did not return within %v", rpcErr, maxDur)
		return nil
	}
}

// TestRPCClientMapRPCErrKnown checks that pearld error strings map to their errors, with dashes in either the key or
// the error text treated as spaces.
func TestRPCClientMapRPCErrKnown(t *testing.T) {
	t.Parallel()

	client := unconnectedRPCClient(t)

	tests := []struct {
		rpcErr  string
		wantErr error
	}{
		{"-26: TX rejected: transaction already exists in blockchain", ErrTxAlreadyConfirmed},
		{"already have transaction in mempool", ErrTxAlreadyInMempool},
		{"output 0 referenced from transaction abc either does not exist or has already been spent",
			ErrMissingInputs},
		{"missing-inputs", ErrMissingInputs},
		{"missing inputs", ErrMissingInputs},
		{"max fee exceeded", ErrMaxFeeExceeded},
	}

	for _, tc := range tests {
		err := mapRPCErrPromptly(t, client, errors.New(tc.rpcErr))
		require.ErrorIs(t, err, tc.wantErr, tc.rpcErr)
	}
}

// TestRPCClientMapRPCErrUnmatched checks that an error no pearld string matches comes back wrapping ErrUndefined
// with its original text and nothing else, at once, whether the client was never connected or lost its connection.
func TestRPCClientMapRPCErrUnmatched(t *testing.T) {
	t.Parallel()

	clients := []struct {
		name   string
		client func(*testing.T) *RPCClient
	}{
		{"never connected", unconnectedRPCClient},
		{"disconnected", disconnectedRPCClient},
	}

	for _, tc := range clients {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			rpcErr := errors.New("some error pearld has no string for")
			err := mapRPCErrPromptly(t, tc.client(t), rpcErr)
			require.ErrorIs(t, err, ErrUndefined)
			require.EqualError(t, err, "undefined: some error pearld has no string for")
		})
	}
}

// TestMapRPCErrPre2402Strings checks that the reject strings only PearldErrMapPre2402 holds are mapped for SPV
// peers but not for pearld.
func TestMapRPCErrPre2402Strings(t *testing.T) {
	t.Parallel()

	rpcClient := unconnectedRPCClient(t)
	neutrinoClient := &NeutrinoClient{}

	tests := []struct {
		rpcErr  string
		wantErr error
	}{
		{"transaction abc already spent by transaction def in the memory pool", ErrMempoolConflict},
		{"replacement transaction abc evicts more transactions than permitted: max is 100", ErrTooManyReplacements},
	}

	for _, tc := range tests {
		rpcErr := errors.New(tc.rpcErr)

		err := mapRPCErrPromptly(t, rpcClient, rpcErr)
		require.ErrorIs(t, err, ErrUndefined, tc.rpcErr)
		require.NotErrorIs(t, err, tc.wantErr, tc.rpcErr)

		require.ErrorIs(t, neutrinoClient.MapRPCErr(rpcErr), tc.wantErr, tc.rpcErr)
	}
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
		nil, true, 1)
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
