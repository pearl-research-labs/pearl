// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// freeLoopbackAddr returns a loopback address with a port that nothing listens on.
func freeLoopbackAddr(t *testing.T) string {
	t.Helper()
	lis, err := net.Listen("tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	addr := lis.Addr().String()
	require.NoError(t, lis.Close())
	return addr
}

// requireNotBound fails unless addr can be bound, that is nothing was left listening on it.
func requireNotBound(t *testing.T, addr string) {
	t.Helper()
	lis, err := net.Listen("tcp4", addr)
	require.NoError(t, err, "the RPC listener was left bound")
	require.NoError(t, lis.Close())
}

// requireDBClosed fails unless the wallet in dir is unloaded from loader and its database is closed, so another
// loader can open it.
func requireDBClosed(t *testing.T, loader *wallet.Loader, dir string) {
	t.Helper()
	_, loaded := loader.LoadedWallet()
	require.False(t, loaded)
	other := testLoader(dir)
	_, err := other.OpenExistingWallet([]byte(wallet.InsecurePubPassphrase))
	require.NoError(t, err, "the wallet database was left open")
	require.NoError(t, other.UnloadWallet())
}

// callRPC posts method without parameters to the plain HTTP RPC server at addr and returns the JSON result and error.
func callRPC(t *testing.T, addr, method string) (string, string) {
	t.Helper()
	body := fmt.Sprintf(`{"jsonrpc":"1.0","id":1,"method":%q,"params":[]}`, method)
	req, err := http.NewRequest(http.MethodPost, "http://"+addr+"/", strings.NewReader(body))
	require.NoError(t, err)
	req.SetBasicAuth(cfg.Username, cfg.Password)
	resp, err := (&http.Client{Timeout: 5 * time.Second}).Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	var reply struct {
		Result json.RawMessage `json:"result"`
		Error  json.RawMessage `json:"error"`
	}
	require.NoError(t, json.Unmarshal(data, &reply))
	return string(reply.Result), string(reply.Error)
}

// TestOpenWalletAndRPC pins start-up: the RPC configuration is checked and the TLS certificate written before the
// wallet opens, the RPC port binds only after the wallet opened, the server answers wallet methods from its first
// request, no signal handling is installed (so an interrupt during the open ends the process), and a failure leaves
// neither the RPC port bound nor the wallet database open.
func TestOpenWalletAndRPC(t *testing.T) {
	tests := []struct {
		name string
		// setup adjusts cfg and returns the wallet directory.
		setup func(t *testing.T) string
		// errText is the expected error text; empty when start-up succeeds.
		errText string
		// opened reports whether the wallet open was attempted, which creates the wallet directory.
		opened bool
		// certWritten reports whether rpc.cert exists afterwards.
		certWritten bool
	}{
		{
			name:   "wallet exists",
			setup:  func(t *testing.T) string { return createTestWallet(t) },
			opened: true,
		},
		{
			name: "wallet missing",
			setup: func(t *testing.T) string {
				useSimnet(t)
				return filepath.Join(t.TempDir(), "simnet")
			},
			errText: walletdb.ErrDbDoesNotExist.Error(),
			opened:  true,
		},
		{
			name: "wrong public passphrase",
			setup: func(t *testing.T) string {
				dir := createTestWallet(t)
				cfg.WalletPass = "wrong"
				return dir
			},
			errText: "invalid passphrase for master public key",
			opened:  true,
		},
		{
			name: "missing credentials",
			setup: func(t *testing.T) string {
				useSimnet(t)
				cfg.Password = ""
				return filepath.Join(t.TempDir(), "simnet")
			},
			errText: "the RPC server requires a username and password",
		},
		{
			name: "unreadable TLS key",
			setup: func(t *testing.T) string {
				useSimnet(t)
				cfg.DisableServerTLS = false
				require.NoError(t, os.WriteFile(cfg.RPCKey.Value, []byte("not a key"), 0o600))
				require.NoError(t, os.WriteFile(cfg.RPCCert.Value, []byte("not a cert"), 0o600))
				return filepath.Join(t.TempDir(), "simnet")
			},
			errText:     "tls: failed to find any PEM data in certificate input",
			certWritten: true,
		},
		{
			name: "certificate written before the open",
			setup: func(t *testing.T) string {
				useSimnet(t)
				cfg.DisableServerTLS = false
				return filepath.Join(t.TempDir(), "simnet")
			},
			errText:     walletdb.ErrDbDoesNotExist.Error(),
			opened:      true,
			certWritten: true,
		},
		{
			name: "no listener binds",
			setup: func(t *testing.T) string {
				dir := createTestWallet(t)
				lis, err := net.Listen("tcp4", "127.0.0.1:0")
				require.NoError(t, err)
				t.Cleanup(func() { lis.Close() })
				cfg.RPCListeners = []string{lis.Addr().String()}
				return dir
			},
			errText: "failed to create listeners for the RPC server",
			opened:  true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			useTestConfig(t)
			cfg.DisableServerTLS = true
			addr := freeLoopbackAddr(t)
			cfg.RPCListeners = []string{addr}
			dir := tt.setup(t)
			if len(cfg.RPCListeners) == 1 && cfg.RPCListeners[0] != addr {
				addr = ""
			}
			loader := testLoader(dir)

			w, rpcServer, err := openWalletAndRPC(loader)
			assert.Nil(t, interruptChannel, "start-up must not install signal handling")

			_, statErr := os.Stat(dir)
			assert.Equal(t, tt.opened, statErr == nil, "whether the wallet open was attempted")
			_, statErr = os.Stat(cfg.RPCCert.Value)
			assert.Equal(t, tt.certWritten, statErr == nil, "whether rpc.cert exists")

			if tt.errText != "" {
				require.EqualError(t, err, tt.errText)
				assert.Nil(t, w)
				assert.Nil(t, rpcServer)
				if addr != "" {
					requireNotBound(t, addr)
				}
				if tt.opened {
					if _, err := os.Stat(filepath.Join(dir, wallet.WalletDBName)); err == nil {
						requireDBClosed(t, loader, dir)
					}
				}
				return
			}

			require.NoError(t, err)
			t.Cleanup(func() { shutdown(rpcServer, loader) })
			loaded, ok := loader.LoadedWallet()
			require.True(t, ok)
			require.Same(t, loaded, w)

			// The first request is answered by the wallet.
			result, rpcErr := callRPC(t, addr, "getbalance")
			assert.Equal(t, "null", rpcErr)
			assert.Equal(t, "0", result)
		})
	}
}

// shutdownRecorder records the shutdown steps that a test can observe, in order.
type shutdownRecorder struct {
	mu     sync.Mutex
	events []string
}

func (r *shutdownRecorder) add(event string) {
	r.mu.Lock()
	r.events = append(r.events, event)
	r.mu.Unlock()
}

func (r *shutdownRecorder) list() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.events...)
}

// recordingChainClient is a chain backend that sends no notifications and records when it is stopped and waited for,
// with whether the wallet was stopping at the time.  Its other methods are not implemented and panic.
type recordingChainClient struct {
	chain.Interface

	rec   *shutdownRecorder
	w     *wallet.Wallet
	ntfns chan interface{}
}

func (c *recordingChainClient) Notifications() <-chan interface{} { return c.ntfns }

func (c *recordingChainClient) Stop() {
	c.rec.add(fmt.Sprintf("chain client stop, wallet stopping %v", c.w.ShuttingDown()))
}

func (c *recordingChainClient) WaitForShutdown() { c.rec.add("chain client wait") }

// recordingListener records when it is first closed, with whether the wallet was still loaded at the time.  The HTTP
// server closes it again when it stops serving, which is not recorded.
type recordingListener struct {
	net.Listener

	rec    *shutdownRecorder
	loader *wallet.Loader
	once   sync.Once
}

func (l *recordingListener) Close() error {
	l.once.Do(func() {
		_, loaded := l.loader.LoadedWallet()
		l.rec.add(fmt.Sprintf("listener close, wallet loaded %v", loaded))
	})
	return l.Listener.Close()
}

// TestShutdownOrder pins the order in which shutdown stops the process components: the wallet stops (and with it its
// chain client), the server stops the chain client again, the RPC listener closes, the chain client is waited for,
// and only then is the wallet unloaded and its database closed.
func TestShutdownOrder(t *testing.T) {
	useTestConfig(t)
	cfg.DisableServerTLS = true
	dir := createTestWallet(t)
	loader := testLoader(dir)
	w, err := loader.OpenExistingWallet([]byte(cfg.WalletPass))
	require.NoError(t, err)

	rec := &shutdownRecorder{}
	lis, err := net.Listen("tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	rpcServer := serveRPC(w, []net.Listener{&recordingListener{Listener: lis, rec: rec, loader: loader}})

	// Associate a chain client the way rpcClientConnectLoop does.
	chainClient := &recordingChainClient{rec: rec, w: w, ntfns: make(chan interface{})}
	w.SynchronizeRPC(chainClient)
	rpcServer.SetChainServer(chainClient)

	shutdown(rpcServer, loader)

	assert.Equal(t, []string{
		"chain client stop, wallet stopping true",
		"chain client stop, wallet stopping true",
		"listener close, wallet loaded true",
		"chain client wait",
	}, rec.list())
	requireDBClosed(t, loader, dir)
	requireNotBound(t, lis.Addr().String())
}
