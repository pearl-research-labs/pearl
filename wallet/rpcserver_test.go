// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/wallet/internal/cfgutil"
	"github.com/pearl-research-labs/pearl/wallet/snacl"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "oyster-rpc-logs")
	if err != nil {
		fmt.Fprintf(os.Stderr, "temp log dir: %v\n", err)
		os.Exit(1)
	}
	initLogRotator(filepath.Join(dir, "oyster.log"), 1024)
	os.Exit(m.Run())
}

func useTestConfig(t *testing.T) {
	t.Helper()
	dir := t.TempDir()
	cfg = &config{
		RPCKey:        cfgutil.NewExplicitString(filepath.Join(dir, "rpc.key")),
		RPCCert:       cfgutil.NewExplicitString(filepath.Join(dir, "rpc.cert")),
		Username:      "rpcuser",
		Password:      "rpcpass",
		RPCListeners:  []string{"127.0.0.1:0"},
		RPCMaxClients: defaultRPCMaxClients,
		WalletPass:    wallet.InsecurePubPassphrase,
	}
}

// useFastKeyGen makes the address manager derive passphrase keys with cheap scrypt parameters for the duration of
// the test. The key generator is process-wide, so callers must not run in parallel.
func useFastKeyGen(t *testing.T) {
	t.Helper()
	fastKeyGen := func(passphrase *[]byte, _ *waddrmgr.ScryptOptions) (*snacl.SecretKey, error) {
		fast := waddrmgr.FastScryptOptions
		return snacl.NewSecretKey(passphrase, fast.N, fast.R, fast.P)
	}
	oldKeyGen := waddrmgr.SetSecretKeyGen(fastKeyGen)
	t.Cleanup(func() { waddrmgr.SetSecretKeyGen(oldKeyGen) })
}

// createTestWallet creates a simnet wallet database with the default public passphrase in a new directory, using
// fast key derivation, and returns the directory.
func createTestWallet(t *testing.T) string {
	t.Helper()
	useSimnet(t)
	useFastKeyGen(t)

	dir := t.TempDir()
	loader := testLoader(dir)
	_, err := loader.CreateNewWallet([]byte(wallet.InsecurePubPassphrase), []byte(testPrivPass), nil, time.Now())
	require.NoError(t, err)
	require.NoError(t, loader.UnloadWallet())
	return dir
}

// testLoader returns a loader for the wallet in dir.  A database left open makes an open fail after one second.
func testLoader(dir string) *wallet.Loader {
	return wallet.NewLoader(activeNet.Params, dir, time.Second)
}

// openTestWallet creates a wallet and opens it with a loader that unloads it when the test ends.
func openTestWallet(t *testing.T) (*wallet.Loader, *wallet.Wallet) {
	t.Helper()
	loader := testLoader(createTestWallet(t))
	w, err := loader.OpenExistingWallet([]byte(wallet.InsecurePubPassphrase))
	require.NoError(t, err)
	t.Cleanup(func() {
		err := loader.UnloadWallet()
		if !errors.Is(err, wallet.ErrNotLoaded) {
			require.NoError(t, err)
		}
	})
	return loader, w
}

func serveTestRPC(t *testing.T) string {
	t.Helper()
	_, w := openTestWallet(t)
	listen, err := prepareRPC()
	require.NoError(t, err)
	listeners, err := openRPCListeners(listen)
	require.NoError(t, err)
	require.NotEmpty(t, listeners)

	server := serveRPC(w, listeners)
	t.Cleanup(func() { server.Stop() })
	return listeners[0].Addr().String()
}

// postRPC posts method without parameters to the RPC server at url with the given basic auth credentials, none when
// both are empty, over TLS with tlsCfg when it is not nil.
func postRPC(t *testing.T, url, user, pass string, tlsCfg *tls.Config, method string) *http.Response {
	t.Helper()
	body := fmt.Sprintf(`{"jsonrpc":"1.0","id":"1","method":%q,"params":[]}`, method)
	req, err := http.NewRequest(http.MethodPost, url, strings.NewReader(body))
	require.NoError(t, err)
	if user != "" || pass != "" {
		req.SetBasicAuth(user, pass)
	}
	client := &http.Client{Timeout: 5 * time.Second}
	if tlsCfg != nil {
		client.Transport = &http.Transport{TLSClientConfig: tlsCfg}
	}
	resp, err := client.Do(req)
	require.NoError(t, err)
	t.Cleanup(func() { resp.Body.Close() })
	return resp
}

func assertJSONRPCReply(t *testing.T, resp *http.Response) {
	t.Helper()
	assert.Equal(t, http.StatusOK, resp.StatusCode)
	assert.Contains(t, resp.Header.Get("Content-Type"), "application/json")

	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err)

	var payload struct {
		ID    json.RawMessage `json:"id"`
		Error *struct {
			Message string `json:"message"`
		} `json:"error"`
		Result json.RawMessage `json:"result"`
	}
	require.NoError(t, json.Unmarshal(body, &payload))
	assert.JSONEq(t, `"1"`, string(payload.ID))
	if payload.Error == nil {
		assert.NotEmpty(t, payload.Result)
		return
	}
	assert.NotEmpty(t, payload.Error.Message)
}

func TestPrepareRPCRequiresCredentials(t *testing.T) {
	tests := []struct {
		name string
		user string
		pass string
	}{
		{name: "missing username", pass: "rpcpass"},
		{name: "missing password", user: "rpcuser"},
		{name: "missing both"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			useTestConfig(t)
			cfg.Username = tt.user
			cfg.Password = tt.pass

			listen, err := prepareRPC()
			require.EqualError(t, err, "the RPC server requires a username and password")
			assert.Nil(t, listen)
		})
	}
}

func TestOpenRPCKeyPairLifecycle(t *testing.T) {
	t.Run("loads an existing pair", func(t *testing.T) {
		useTestConfig(t)

		first, err := openRPCKeyPair()
		require.NoError(t, err)
		certBefore, err := os.ReadFile(cfg.RPCCert.Value)
		require.NoError(t, err)
		keyBefore, err := os.ReadFile(cfg.RPCKey.Value)
		require.NoError(t, err)

		second, err := openRPCKeyPair()
		require.NoError(t, err)
		certAfter, err := os.ReadFile(cfg.RPCCert.Value)
		require.NoError(t, err)
		keyAfter, err := os.ReadFile(cfg.RPCKey.Value)
		require.NoError(t, err)

		assert.Equal(t, certBefore, certAfter)
		assert.Equal(t, keyBefore, keyAfter)
		assert.Equal(t, first.Certificate, second.Certificate)
	})

	t.Run("one time key writes only the cert", func(t *testing.T) {
		useTestConfig(t)
		cfg.OneTimeTLSKey = true

		_, err := openRPCKeyPair()
		require.NoError(t, err)
		assert.FileExists(t, cfg.RPCCert.Value)
		_, err = os.Stat(cfg.RPCKey.Value)
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("one time key rejects an existing key file", func(t *testing.T) {
		useTestConfig(t)
		require.NoError(t, os.WriteFile(cfg.RPCKey.Value, []byte("key"), 0o600))
		cfg.OneTimeTLSKey = true

		_, err := openRPCKeyPair()
		require.EqualError(t, err, fmt.Sprintf("one time TLS keys are enabled, but TLS key `%s` already exists",
			cfg.RPCKey.Value))
	})
}

func TestRPCServerTLS(t *testing.T) {
	useTestConfig(t)
	addr := serveTestRPC(t)

	tlsCfg := &tls.Config{
		InsecureSkipVerify: true,
		MinVersion:         tls.VersionTLS12,
		NextProtos:         []string{"h2", "http/1.1"},
	}
	resp := postRPC(t, "https://"+addr+"/", cfg.Username, cfg.Password, tlsCfg, "help")
	require.NotNil(t, resp.TLS)
	assert.Equal(t, uint16(tls.VersionTLS13), resp.TLS.Version)
	assert.Equal(t, "http/1.1", resp.TLS.NegotiatedProtocol)
	assertJSONRPCReply(t, resp)

	conn, err := tls.Dial("tcp", addr, &tls.Config{
		InsecureSkipVerify: true,
		MinVersion:         tls.VersionTLS12,
		MaxVersion:         tls.VersionTLS12,
	})
	if conn != nil {
		conn.Close()
	}
	require.Error(t, err)
}

func TestRPCServerAuth(t *testing.T) {
	useTestConfig(t)
	cfg.DisableServerTLS = true
	addr := serveTestRPC(t)
	url := "http://" + addr + "/"

	t.Run("accepts configured credentials", func(t *testing.T) {
		resp := postRPC(t, url, cfg.Username, cfg.Password, nil, "help")
		assertJSONRPCReply(t, resp)
	})

	t.Run("rejects a wrong password", func(t *testing.T) {
		resp := postRPC(t, url, cfg.Username, "wrong", nil, "help")
		assert.Equal(t, http.StatusUnauthorized, resp.StatusCode)
		assert.Contains(t, resp.Header.Get("WWW-Authenticate"), "Basic")
	})

	t.Run("rejects a missing password", func(t *testing.T) {
		resp := postRPC(t, url, "", "", nil, "help")
		assert.Equal(t, http.StatusUnauthorized, resp.StatusCode)
	})
}
