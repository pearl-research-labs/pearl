// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package jsonrpc

import (
	"bufio"
	"crypto/sha256"
	"encoding/base64"
	"io"
	stdlog "log"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestCheckCredentials pins which presented credentials match the configured ones. Credentials containing ":" are
// matched on the joined "user:pass" string, so a different split of the same string is accepted. A server configured
// with an empty username and passphrase accepts empty credentials; the daemon refuses to start the RPC server without
// both.
func TestCheckCredentials(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name               string
		confUser, confPass string
		user, pass         string
		want               bool
	}{
		{"correct", "user", "pass", "user", "pass", true},
		{"wrong pass", "user", "pass", "user", "nope", false},
		{"wrong user", "user", "pass", "nope", "pass", false},
		{"empty", "user", "pass", "", "", false},
		{"shorter", "user", "pass", "use", "pas", false},
		{"prefix", "user", "pass", "user", "pas", false},
		{"longer", "user", "pass", "user", "pass" + strings.Repeat("x", 4096), false},
		{"case", "user", "pass", "User", "pass", false},
		{"trailing colon", "user", "pass", "user:pass", "", false},
		{"colon in user", "a:b", "c", "a:b", "c", true},
		{"colon moved to pass", "a:b", "c", "a", "b:c", true},
		{"colon dropped", "a:b", "c", "a", "bc", false},
		{"colon dropped from user", "a:b", "c", "ab", "c", false},
		{"empty configured, empty presented", "", "", "", "", true},
		{"empty configured", "", "", "user", "pass", false},
		{"empty configured, pass presented", "", "", "", "x", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := &Server{creds: newCredentials(tc.confUser, tc.confPass)}
			require.Equal(t, tc.want, s.checkCredentials(tc.user, tc.pass))
		})
	}
}

// TestCredentialsRandomKey checks that two instances built from the same credentials use different keys and store
// different MACs, and that each still accepts the right credentials.
func TestCredentialsRandomKey(t *testing.T) {
	t.Parallel()

	a := newCredentials("user", "pass")
	b := newCredentials("user", "pass")
	require.NotEqual(t, a.key, b.key)
	require.NotEqual(t, a.mac, b.mac)
	require.Len(t, a.mac, sha256.Size)
	require.True(t, a.check("user", "pass"))
	require.True(t, b.check("user", "pass"))
	require.False(t, a.check("user", "nope"))
	require.False(t, b.check("user", "nope"))
}

// TestCredentialsCompareWholeMAC checks that the whole MAC is compared: with a fixed key, a wrong passphrase whose
// MAC shares its first byte with the stored MAC is rejected.
func TestCredentialsCompareWholeMAC(t *testing.T) {
	t.Parallel()

	var c credentials
	c.mac = c.sum("user", "pass")
	for i := 0; ; i++ {
		pass := "wrong" + strconv.Itoa(i)
		if c.sum("user", pass)[0] == c.mac[0] {
			require.False(t, c.check("user", pass))
			return
		}
	}
}

// TestNewServerCredentials checks credentials through NewServer and HTTP Basic auth: only the configured username
// and passphrase are accepted.
func TestNewServerCredentials(t *testing.T) {
	t.Parallel()

	_, addr := startTestServer(t)
	endpoint := "http://" + addr + "/"
	body := `{"jsonrpc":"1.0","id":1,"method":"getinfo","params":[]}`

	post := func(t *testing.T, user, pass string) int {
		t.Helper()
		req, err := http.NewRequest(http.MethodPost, endpoint, strings.NewReader(body))
		require.NoError(t, err)
		req.SetBasicAuth(user, pass)
		resp, err := http.DefaultClient.Do(req)
		require.NoError(t, err)
		resp.Body.Close()
		return resp.StatusCode
	}

	cases := []struct {
		name       string
		user, pass string
		want       int
	}{
		{"correct", "user", "pass", http.StatusOK},
		{"wrong pass", "user", "nope", http.StatusUnauthorized},
		{"wrong user", "nope", "pass", http.StatusUnauthorized},
		{"empty", "", "", http.StatusUnauthorized},
		{"shorter", "user", "pas", http.StatusUnauthorized},
		{"longer", "user", "pass" + strings.Repeat("x", 4096), http.StatusUnauthorized},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, post(t, tc.user, tc.pass))
		})
	}
}

// startTestServer starts a server for a new wallet without a chain client that accepts user:pass on a loopback
// listener and returns it with its address.
func startTestServer(t *testing.T) (*Server, string) {
	t.Helper()

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)

	opts := &Options{
		Username:       "user",
		Password:       "pass",
		MaxPOSTClients: 10,
	}
	srv := NewServer(opts, newChainTestWallet(t, &chaincfg.SimNetParams, nil), []net.Listener{lis})
	srv.Start()
	t.Cleanup(srv.Stop)
	return srv, lis.Addr().String()
}

// basicAuth returns the value of an HTTP Basic Authorization header for user and pass.
func basicAuth(user, pass string) string {
	return "Basic " + base64.StdEncoding.EncodeToString([]byte(user+":"+pass))
}

// TestWebsocketHandshakeNotUpgraded sends a websocket handshake to /ws.  The server has no websocket endpoint, so
// the request reaches the POST handler: without valid credentials it is rejected with 401, and with them the empty
// GET body is answered as an invalid JSON-RPC request.  The connection is never upgraded.
func TestWebsocketHandshakeNotUpgraded(t *testing.T) {
	t.Parallel()

	_, addr := startTestServer(t)

	handshake := func(t *testing.T, auth string) (*http.Response, string) {
		t.Helper()

		conn, err := net.DialTimeout("tcp", addr, 5*time.Second)
		require.NoError(t, err)
		defer conn.Close()
		require.NoError(t, conn.SetDeadline(time.Now().Add(5*time.Second)))

		req := "GET /ws HTTP/1.1\r\n" +
			"Host: " + addr + "\r\n" +
			"Connection: Upgrade\r\n" +
			"Upgrade: websocket\r\n" +
			"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n" +
			"Sec-WebSocket-Version: 13\r\n"
		if auth != "" {
			req += "Authorization: " + auth + "\r\n"
		}
		req += "\r\n"
		_, err = io.WriteString(conn, req)
		require.NoError(t, err)

		resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
		require.NoError(t, err)
		defer resp.Body.Close()
		body, err := io.ReadAll(resp.Body)
		require.NoError(t, err)
		return resp, string(body)
	}

	t.Run("valid credentials", func(t *testing.T) {
		resp, body := handshake(t, basicAuth("user", "pass"))
		require.NotEqual(t, http.StatusSwitchingProtocols, resp.StatusCode)
		assert.Equal(t, http.StatusOK, resp.StatusCode)
		assert.Empty(t, resp.Header.Get("Upgrade"))
		assert.Empty(t, resp.Header.Get("Sec-WebSocket-Accept"))
		assert.True(t, resp.Close, "the response must carry Connection: close")
		assert.Equal(t, "application/json", resp.Header.Get("Content-Type"))
		assert.JSONEq(t,
			`{"jsonrpc":"1.0","result":null,"error":{"code":-32600,"message":"Invalid request"},"id":null}`, body)
	})

	unauthorized := []struct {
		name string
		auth string
	}{
		{"no credentials", ""},
		{"wrong password", basicAuth("user", "wrong")},
	}
	for _, tc := range unauthorized {
		t.Run(tc.name, func(t *testing.T) {
			resp, body := handshake(t, tc.auth)
			assert.Equal(t, http.StatusUnauthorized, resp.StatusCode)
			assert.Empty(t, resp.Header.Get("Upgrade"))
			assert.Equal(t, `Basic realm="oyster RPC"`, resp.Header.Get("WWW-Authenticate"))
			assert.Equal(t, "401 Unauthorized.\n", body)
		})
	}
}

// TestPostRequests pins the replies of the HTTP POST endpoint at / and whether each request asks the process to
// shut down.
func TestPostRequests(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		auth     string
		body     string
		status   int
		reply    string // Exact JSON reply; empty when the body is compared verbatim to text.
		text     string // Exact non-JSON body.
		shutdown bool
	}{
		{
			// The wallet answers its methods from the first request.
			name:   "wallet method",
			auth:   basicAuth("user", "pass"),
			body:   `{"jsonrpc":"1.0","id":1,"method":"getbalance","params":[]}`,
			status: http.StatusOK,
			reply:  `{"jsonrpc":"1.0","result":0,"error":null,"id":1}`,
		},
		{
			// No chain client is configured, so a method passed through to pearld reports that.
			name:   "passthrough method",
			auth:   basicAuth("user", "pass"),
			body:   `{"jsonrpc":"1.0","id":1,"method":"getblockhash","params":[0]}`,
			status: http.StatusOK,
			reply:  `{"jsonrpc":"1.0","result":null,"error":{"code":-1,"message":"Chain RPC is inactive"},"id":1}`,
		},
		{
			// authenticate is dropped: the handler writes nothing.
			name:   "authenticate",
			auth:   basicAuth("user", "pass"),
			body:   `{"jsonrpc":"1.0","id":2,"method":"authenticate","params":["user","pass"]}`,
			status: http.StatusOK,
		},
		{
			name:     "stop",
			auth:     basicAuth("user", "pass"),
			body:     `{"jsonrpc":"1.0","id":3,"method":"stop","params":[]}`,
			status:   http.StatusOK,
			reply:    `{"jsonrpc":"1.0","result":"oyster stopping","error":null,"id":3}`,
			shutdown: true,
		},
		{
			name:   "malformed body",
			auth:   basicAuth("user", "pass"),
			body:   `{"jsonrpc":"1.0","id":4,`,
			status: http.StatusOK,
			reply:  `{"jsonrpc":"1.0","result":null,"error":{"code":-32600,"message":"Invalid request"},"id":null}`,
		},
		{
			name:   "wrong credentials",
			auth:   basicAuth("user", "wrong"),
			body:   `{"jsonrpc":"1.0","id":5,"method":"stop","params":[]}`,
			status: http.StatusUnauthorized,
			text:   "401 Unauthorized.\n",
		},
		{
			name:   "no credentials",
			body:   `{"jsonrpc":"1.0","id":6,"method":"stop","params":[]}`,
			status: http.StatusUnauthorized,
			text:   "401 Unauthorized.\n",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			srv, addr := startTestServer(t)

			req, err := http.NewRequest(http.MethodPost, "http://"+addr+"/", strings.NewReader(tc.body))
			require.NoError(t, err)
			if tc.auth != "" {
				req.Header.Set("Authorization", tc.auth)
			}
			client := &http.Client{Timeout: 5 * time.Second}
			resp, err := client.Do(req)
			require.NoError(t, err)
			defer resp.Body.Close()
			body, err := io.ReadAll(resp.Body)
			require.NoError(t, err)

			assert.Equal(t, tc.status, resp.StatusCode)
			switch {
			case tc.reply != "":
				assert.Equal(t, "application/json", resp.Header.Get("Content-Type"))
				assert.JSONEq(t, tc.reply, string(body))
			default:
				assert.Equal(t, tc.text, string(body))
			}

			// The handler signals shutdown before it returns, and the reply is only flushed once it returns, so
			// the signal is already queued when the reply has been read.
			select {
			case <-srv.RequestProcessShutdown():
				assert.True(t, tc.shutdown, "unexpected shutdown request")
			default:
				assert.False(t, tc.shutdown, "missing shutdown request")
			}
		})
	}
}

func TestThrottle(t *testing.T) {
	const threshold = 1
	busy := make(chan struct{})

	srv := httptest.NewServer(throttledFn(threshold,
		func(w http.ResponseWriter, r *http.Request) {
			<-busy
		}),
	)
	t.Cleanup(srv.Close)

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

// TestStopAfterHandlerPanic pins that a request whose handler panics does not keep Stop from returning: net/http
// recovers the panic and drops the connection, and the server no longer counts the request as in flight. It swaps a
// handler in the package-level table, so it does not run in parallel.
func TestStopAfterHandlerPanic(t *testing.T) {
	saved := rpcHandlers["getbalance"]
	rpcHandlers["getbalance"] = func(interface{}, *wallet.Wallet) (interface{}, error) {
		panic("handler panic")
	}
	t.Cleanup(func() { rpcHandlers["getbalance"] = saved })

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	opts := &Options{Username: "user", Password: "pass", MaxPOSTClients: 10}
	srv := NewServer(opts, newChainTestWallet(t, &chaincfg.SimNetParams, nil), []net.Listener{lis})
	srv.httpServer.ErrorLog = stdlog.New(io.Discard, "", 0) // Keep net/http's panic report out of the test output.
	srv.Start()
	t.Cleanup(srv.Stop)

	req, err := http.NewRequest(http.MethodPost, "http://"+lis.Addr().String()+"/",
		strings.NewReader(`{"jsonrpc":"1.0","id":1,"method":"getbalance","params":[]}`))
	require.NoError(t, err)
	req.Header.Set("Authorization", basicAuth("user", "pass"))
	_, err = (&http.Client{Timeout: 5 * time.Second}).Do(req)
	require.ErrorIs(t, err, io.EOF, "the panicking request drops the connection")

	stopped := make(chan struct{})
	go func() {
		srv.Stop()
		close(stopped)
	}()
	select {
	case <-stopped:
	case <-time.After(10 * time.Second):
		require.FailNow(t, "Stop did not return after a handler panic")
	}
}
