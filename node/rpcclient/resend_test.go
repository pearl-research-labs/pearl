package rpcclient

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/stretchr/testify/require"
)

// resendTestTimeout bounds every wait, so a request that is never answered fails the test instead of hanging it.
const resendTestTimeout = 10 * time.Second

// receiveResponse waits for the response a future promises.
func receiveResponse(t *testing.T, future chan *Response, what string) *Response {
	t.Helper()
	select {
	case r := <-future:
		return r
	case <-time.After(resendTestTimeout):
		t.Fatalf("no response to %s", what)
	}
	panic("unreachable")
}

// Oyster must be told when a submission loses its reply. Only the read
// can safely be repeated on its behalf.
func TestResendRequestsAfterReconnect(t *testing.T) {
	t.Parallel()

	registering := make(chan struct{})
	var (
		mu      sync.Mutex
		conns   int
		methods = make(map[int][]string)
	)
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
			methods[connNo] = append(methods[connNo], request.Method)
			seen := len(methods[connNo])
			mu.Unlock()

			// On reconnect, let the caller send a fresh transaction
			// while the client is restoring its notification state.
			if connNo == 2 && request.Method == "notifyblocks" {
				close(registering)
				id := request.ID
				if err := conn.ReadJSON(&request); err != nil {
					return
				}
				mu.Lock()
				methods[2] = append(methods[2], request.Method)
				mu.Unlock()
				if err := conn.WriteJSON(btcjson.Response{ID: &id, Result: json.RawMessage("null")}); err != nil {
					return
				}
			}
			if connNo == 1 && request.Method != "notifyblocks" {
				if seen == 4 {
					return
				}
				continue
			}
			response := btcjson.Response{ID: &request.ID, Result: json.RawMessage("null")}
			if request.Method == "getblockcount" {
				response.Result = json.RawMessage("7")
			}
			if err := conn.WriteJSON(response); err != nil {
				return
			}
		}
	}))
	t.Cleanup(server.Close)

	client, err := New(&ConnConfig{
		Host:                     strings.TrimPrefix(server.URL, "http://"),
		Endpoint:                 "ws",
		User:                     "user",
		Pass:                     "pass",
		DisableTLS:               true,
		DisableTransactionReplay: true,
	}, &NotificationHandlers{})
	require.NoError(t, err)
	t.Cleanup(func() {
		client.Shutdown()
		client.WaitForShutdown()
	})

	require.NoError(t, client.NotifyBlocks())
	// Simulate a submission interrupted between registration and writing.
	delayed := &jsonRequest{
		id: client.NextID(), method: "sendrawtransaction", responseChan: make(chan *Response, 1),
	}
	sender, err := client.addRequest(delayed)
	require.NoError(t, err)
	rescan := client.RescanAsync(&chainhash.Hash{}, nil, nil) // nolint:staticcheck
	payment := client.SendRawTransactionAsync(nil, false)
	blockCount := client.GetBlockCountAsync()

	select {
	case <-registering:
	case <-time.After(resendTestTimeout):
		t.Fatal("client did not restore notifications")
	}
	require.ErrorIs(t, receiveResponse(t, delayed.responseChan, "delayed payment").err, ErrRequestNotResent)
	require.NotEqual(t, sender.queue, client.sender.queue)
	fresh := client.SendRawTransactionAsync(nil, false)
	require.NoError(t, receiveResponse(t, fresh, "fresh payment").err)

	r := receiveResponse(t, blockCount, "getblockcount")
	require.NoError(t, r.err)
	require.Equal(t, "7", string(r.result))

	r = receiveResponse(t, rescan, "the rescan")
	require.ErrorIs(t, r.err, ErrRequestNotResent)
	r = receiveResponse(t, payment, "the payment")
	require.ErrorIs(t, r.err, ErrRequestNotResent)

	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, []string{"notifyblocks", "rescan", "sendrawtransaction", "getblockcount"}, methods[1])
	require.Equal(t, []string{"notifyblocks", "sendrawtransaction", "getblockcount"}, methods[2])
}
