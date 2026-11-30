// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package jsonrpc

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/btcsuite/websocket"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCheckCredentials(t *testing.T) {
	t.Parallel()

	s := &Server{credHash: sha256.Sum256([]byte("user:pass"))}

	cases := []struct {
		name       string
		user, pass string
		want       bool
	}{
		{"correct", "user", "pass", true},
		{"wrong pass", "user", "nope", false},
		{"wrong user", "nope", "pass", false},
		{"empty", "", "", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := s.checkCredentials(tc.user, tc.pass)
			require.Equal(t, tc.want, got)
		})
	}

}

// TestWebsocketHandshakeAuth is the regression test for the former
// authentication bypass: a websocket client with missing or incorrect
// credentials must be rejected during the HTTP handshake (HTTP 401), before
// the connection is ever upgraded.  Only correct credentials succeed.
func TestWebsocketHandshakeAuth(t *testing.T) {
	t.Parallel()

	_, addr := startTestServer(t)
	url := "ws://" + addr + "/ws"
	dialer := websocket.Dialer{HandshakeTimeout: 5 * time.Second}

	dial := func(user, pass string, withAuth bool) (int, error) {
		h := http.Header{}
		if withAuth {
			cred := base64.StdEncoding.EncodeToString([]byte(user + ":" + pass))
			h.Set("Authorization", "Basic "+cred)
		}
		conn, resp, err := dialer.Dial(url, h)
		if conn != nil {
			conn.Close()
		}
		code := 0
		if resp != nil {
			code = resp.StatusCode
			resp.Body.Close()
		}
		return code, err
	}

	// Unauthenticated handshake should fail with 401 Unauthorized.
	code, err := dial("", "", false)
	require.Error(t, err)
	require.Equal(t, http.StatusUnauthorized, code)

	// Wrong password handshake should fail with 401 Unauthorized.
	code, err = dial("user", "wrong", true)
	require.Error(t, err)
	require.Equal(t, http.StatusUnauthorized, code)

	// Correct credentials handshake should succeed.
	_, err = dial("user", "pass", true)
	require.NoError(t, err)
}

// TestWebsocketAuthenticateHandledLocally is the regression test for the
// authenticate fallthrough: a redundant in-band authenticate from an
// already-authenticated websocket client must be answered locally with
// success and never proxied to the chain server.  With no chain client
// configured, a passthrough would instead report "Chain RPC is inactive".
func TestWebsocketAuthenticateHandledLocally(t *testing.T) {
	t.Parallel()

	_, addr := startTestServer(t)

	h := http.Header{}
	cred := base64.StdEncoding.EncodeToString([]byte("user:pass"))
	h.Set("Authorization", "Basic "+cred)

	dialer := websocket.Dialer{HandshakeTimeout: 5 * time.Second}
	conn, resp, err := dialer.Dial("ws://"+addr+"/ws", h)
	require.NoError(t, err)
	if resp != nil {
		resp.Body.Close()
	}
	defer conn.Close()

	req := `{"jsonrpc":"1.0","id":7,"method":"authenticate","params":["user","pass"]}`
	require.NoError(t, conn.WriteMessage(websocket.TextMessage, []byte(req)))

	require.NoError(t, conn.SetReadDeadline(time.Now().Add(5*time.Second)))
	_, msg, err := conn.ReadMessage()
	require.NoError(t, err)

	var got struct {
		Result json.RawMessage `json:"result"`
		Error  json.RawMessage `json:"error"`
		ID     json.RawMessage `json:"id"`
	}
	require.NoError(t, json.Unmarshal(msg, &got))
	assert.Equal(t, "null", string(got.Error),
		"authenticate must be answered locally, not proxied to the chain server")
	assert.Equal(t, "7", string(got.ID))
}

// TestPostHandshakeAuth checks route-level HTTP Basic auth on the POST
// endpoint: missing or wrong credentials are rejected with 401 before the
// request is processed, and correct credentials are accepted.
func TestPostHandshakeAuth(t *testing.T) {
	t.Parallel()

	_, addr := startTestServer(t)
	endpoint := "http://" + addr + "/"
	body := `{"jsonrpc":"1.0","id":1,"method":"getinfo","params":[]}`

	post := func(user, pass string, withAuth bool) int {
		req, err := http.NewRequest(http.MethodPost, endpoint,
			strings.NewReader(body))
		require.NoError(t, err)
		if withAuth {
			req.SetBasicAuth(user, pass)
		}
		resp, err := http.DefaultClient.Do(req)
		require.NoError(t, err)
		resp.Body.Close()
		return resp.StatusCode
	}

	assert.Equal(t, http.StatusUnauthorized, post("", "", false))
	assert.Equal(t, http.StatusUnauthorized, post("user", "wrong", true))
	assert.Equal(t, http.StatusOK, post("user", "pass", true))
}

// TestStopRequestsProcessShutdown checks that authenticated stop requests over
// HTTP POST and websocket return the expected response and request process
// shutdown, while unauthenticated stop requests are rejected without signaling
// shutdown.
func TestStopRequestsProcessShutdown(t *testing.T) {
	t.Parallel()

	t.Run("http post authenticated", func(t *testing.T) {
		t.Parallel()

		srv, addr := startTestServer(t)
		body := strings.NewReader(`{"jsonrpc":"1.0","id":1,"method":"stop"}`)
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://"+addr+"/", body)
		require.NoError(t, err)
		req.SetBasicAuth("user", "pass")
		resp, err := http.DefaultClient.Do(req)
		require.NoError(t, err)
		raw, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		require.NoError(t, err)
		require.Equal(t, http.StatusOK, resp.StatusCode)

		var got struct {
			Result string          `json:"result"`
			Error  json.RawMessage `json:"error"`
		}
		require.NoError(t, json.Unmarshal(raw, &got))
		require.Equal(t, "oyster stopping", got.Result)
		require.Equal(t, "null", string(got.Error))

		select {
		case <-srv.RequestProcessShutdown():
		case <-time.After(5 * time.Second):
			t.Fatal("shutdown was not requested")
		}
	})

	t.Run("http post unauthenticated rejected", func(t *testing.T) {
		t.Parallel()

		srv, addr := startTestServer(t)
		body := strings.NewReader(`{"jsonrpc":"1.0","id":1,"method":"stop"}`)
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://"+addr+"/", body)
		require.NoError(t, err)
		resp, err := http.DefaultClient.Do(req)
		require.NoError(t, err)
		resp.Body.Close()
		require.Equal(t, http.StatusUnauthorized, resp.StatusCode)

		select {
		case <-srv.RequestProcessShutdown():
			t.Fatal("unauthenticated stop must not request shutdown")
		default:
		}
	})

	t.Run("websocket authenticated", func(t *testing.T) {
		t.Parallel()

		srv, addr := startTestServer(t)
		h := http.Header{}
		h.Set("Authorization", "Basic "+base64.StdEncoding.EncodeToString([]byte("user:pass")))

		dialer := websocket.Dialer{HandshakeTimeout: 5 * time.Second}
		conn, resp, err := dialer.Dial("ws://"+addr+"/ws", h)
		require.NoError(t, err)
		if resp != nil {
			resp.Body.Close()
		}
		defer conn.Close()

		req := `{"jsonrpc":"1.0","id":2,"method":"stop"}`
		require.NoError(t, conn.WriteMessage(websocket.TextMessage, []byte(req)))
		require.NoError(t, conn.SetReadDeadline(time.Now().Add(5*time.Second)))
		_, msg, err := conn.ReadMessage()
		require.NoError(t, err)

		var got struct {
			Result string          `json:"result"`
			Error  json.RawMessage `json:"error"`
		}
		require.NoError(t, json.Unmarshal(msg, &got))
		require.Equal(t, "oyster stopping.", got.Result)
		require.Equal(t, "null", string(got.Error))

		select {
		case <-srv.RequestProcessShutdown():
		case <-time.After(5 * time.Second):
			t.Fatal("websocket stop did not request shutdown")
		}
	})
}

// TestStopSerializesLateHandlers verifies that once Server.Stop closes s.quit,
// late HTTP POST requests, websocket upgrades, and serve calls are rejected
// without racing s.wg.Add against s.wg.Wait.
func TestStopSerializesLateHandlers(t *testing.T) {
	t.Parallel()

	t.Run("late http post returns 503", func(t *testing.T) {
		t.Parallel()

		srv, _ := startTestServer(t)
		srv.Stop()

		req := httptest.NewRequest(
			http.MethodPost, "/", strings.NewReader(`{"jsonrpc":"1.0","id":1,"method":"getinfo"}`),
		)
		req.SetBasicAuth("user", "pass")
		rec := httptest.NewRecorder()
		srv.httpServer.Handler.ServeHTTP(rec, req)
		require.Equal(t, http.StatusServiceUnavailable, rec.Code)
	})

	t.Run("late serve after stop is a no-op", func(t *testing.T) {
		t.Parallel()

		srv, _ := startTestServer(t)
		srv.Stop()

		lis, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		defer lis.Close()

		srv.serve(lis)
		srv.wg.Wait()
	})

	t.Run("late websocket closes without spawning", func(t *testing.T) {
		t.Parallel()

		srv, _ := startTestServer(t)
		srv.Stop()

		upgrader := websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
		handlerDone := make(chan struct{})
		wsSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			defer close(handlerDone)
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			srv.websocketClientRPC(newWebsocketClient(conn, r.RemoteAddr))
		}))
		t.Cleanup(wsSrv.Close)

		wsURL := "ws" + strings.TrimPrefix(wsSrv.URL, "http")
		dialer := websocket.Dialer{HandshakeTimeout: 5 * time.Second}
		conn, resp, err := dialer.Dial(wsURL, nil)
		require.NoError(t, err)
		if resp != nil {
			resp.Body.Close()
		}
		defer conn.Close()

		select {
		case <-handlerDone:
		case <-time.After(5 * time.Second):
			t.Fatal("late websocketClientRPC did not return immediately")
		}

		require.NoError(t, conn.SetReadDeadline(time.Now().Add(5*time.Second)))
		_, _, err = conn.ReadMessage()
		require.Error(t, err, "late websocket connection was not closed")
		var netErr net.Error
		require.False(t, errors.As(err, &netErr) && netErr.Timeout(),
			"late websocket connection timed out instead of being closed: %v", err)
		srv.wg.Wait()
	})

	t.Run("concurrent requests racing stop", func(t *testing.T) {
		t.Parallel()

		srv, _ := startTestServer(t)
		start := make(chan struct{})
		var wg sync.WaitGroup
		for range 16 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				req := httptest.NewRequest(
					http.MethodPost, "/", strings.NewReader(`{"jsonrpc":"1.0","id":1,"method":"getinfo"}`),
				)
				req.SetBasicAuth("user", "pass")
				rec := httptest.NewRecorder()
				srv.httpServer.Handler.ServeHTTP(rec, req)
			}()
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			srv.Stop()
		}()

		close(start)
		wg.Wait()
	})
}

func TestThrottle(t *testing.T) {
	const threshold = 1
	busy := make(chan struct{})

	srv := httptest.NewServer(throttledFn(threshold,
		func(w http.ResponseWriter, r *http.Request) {
			<-busy
		}),
	)

	codes := make(chan int, 2)
	for i := 0; i < cap(codes); i++ {
		go func() {
			res, err := http.Get(srv.URL)
			if !assert.NoError(t, err) {
				return
			}
			codes <- res.StatusCode
			_ = res.Body.Close()
		}()
	}

	got := make(map[int]int, cap(codes))
	for i := 0; i < cap(codes); i++ {
		got[<-codes]++

		if i == 0 {
			close(busy)
		}
	}

	require.Equal(t, map[int]int{200: 1, 429: 1}, got)
}

// startTestServer starts a server for the user "user" with the password "pass", and returns it with the address it
// listens on.
func startTestServer(t *testing.T) (*Server, string) {
	t.Helper()

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)

	opts := &Options{Username: "user", Password: "pass", MaxPOSTClients: 10, MaxWebsocketClients: 10}
	srv := NewServer(opts, nil, []net.Listener{lis})
	srv.Start()
	t.Cleanup(srv.Stop)

	return srv, lis.Addr().String()
}
