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

// TestResendRequestsAfterReconnect pins what a websocket client does with the requests still unanswered when its
// connection drops: after the reconnect, a rescan is not sent again and its caller gets ErrRequestNotResent, while
// any other request is sent again on the new connection and answered there.
func TestResendRequestsAfterReconnect(t *testing.T) {
	t.Parallel()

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

			// The first connection drops once both requests are in flight, without answering either.
			if connNo == 1 {
				if seen == 2 {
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
		Host:       strings.TrimPrefix(server.URL, "http://"),
		Endpoint:   "ws",
		User:       "user",
		Pass:       "pass",
		DisableTLS: true,
	}, &NotificationHandlers{})
	require.NoError(t, err)
	t.Cleanup(func() {
		client.Shutdown()
		client.WaitForShutdown()
	})

	rescan := client.RescanAsync(&chainhash.Hash{}, nil, nil) // nolint:staticcheck
	blockCount := client.GetBlockCountAsync()

	r := receiveResponse(t, blockCount, "getblockcount")
	require.NoError(t, r.err)
	require.Equal(t, "7", string(r.result))

	r = receiveResponse(t, rescan, "the rescan")
	require.ErrorIs(t, r.err, ErrRequestNotResent)

	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, []string{"rescan", "getblockcount"}, methods[1])
	require.Equal(t, []string{"getblockcount"}, methods[2], "only getblockcount is sent again")
}
