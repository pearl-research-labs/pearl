// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"

	neutrino "github.com/pearl-research-labs/pearl/spv"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/internal/cfgutil"
	"github.com/pearl-research-labs/pearl/wallet/rpc/jsonrpc"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// useSPVConfig configures the daemon for SPV on simnet in a new data directory, with one peer address that refuses
// connections, so the chain service makes no connection beyond loopback.  It creates the network directory, where
// neutrino.db is, as the wallet creation does for the daemon, and returns it.
func useSPVConfig(t *testing.T) string {
	t.Helper()
	useSimnet(t)
	appData := t.TempDir()
	cfg.AppDataDir = cfgutil.NewExplicitString(appData)
	cfg.UseSPV = true
	cfg.ConnectPeers = []string{freeLoopbackAddr(t)}
	cfg.DBTimeout = 100 * time.Millisecond
	netDir := networkDir(appData, activeNet.Params)
	require.NoError(t, os.MkdirAll(netDir, 0o700))
	return netDir
}

// requireSPVDBClosed fails unless neutrino.db in netDir can be opened, that is no SPV chain service holds it.
func requireSPVDBClosed(t *testing.T, netDir string) {
	t.Helper()
	db, err := walletdb.Open("bdb", filepath.Join(netDir, "neutrino.db"), true, 100*time.Millisecond, false)
	require.NoError(t, err, "neutrino.db was left open")
	require.NoError(t, db.Close())
}

// chainServiceRunning reports whether the chain service still answers queries: ConnectedPeers fails with
// ErrShuttingDown once the service has stopped.
func chainServiceRunning(t *testing.T, cs *neutrino.ChainService) bool {
	t.Helper()
	_, cancel, err := cs.ConnectedPeers()
	if err != nil {
		require.ErrorIs(t, err, neutrino.ErrShuttingDown)
		return false
	}
	cancel()
	return true
}

// spvLoop is the chain-client loop of the daemon running in SPV mode for a test wallet.
type spvLoop struct {
	loader    *wallet.Loader
	w         *wallet.Wallet
	rpcServer *jsonrpc.Server
	done      chan struct{}
}

// startSPVLoop opens a test wallet with an RPC server and runs rpcClientConnectLoop for it until the loop has
// associated an SPV chain client with the wallet.
func startSPVLoop(t *testing.T) *spvLoop {
	t.Helper()
	dir := createTestWallet(t)
	loader := testLoader(dir)
	w, err := loader.OpenExistingWallet([]byte(cfg.WalletPass))
	require.NoError(t, err)
	lis, err := net.Listen("tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	l := &spvLoop{loader: loader, w: w, rpcServer: serveRPC(w, []net.Listener{lis}), done: make(chan struct{})}
	go func() {
		defer close(l.done)
		rpcClientConnectLoop(l.rpcServer, loader, w)
	}()
	t.Cleanup(func() {
		l.rpcServer.Stop()
		l.waitReturned(t)
		unloadWallet(loader)
	})
	require.Eventually(t, func() bool { return w.ChainClient() != nil }, 10*time.Second, 5*time.Millisecond)
	return l
}

// chainService returns the SPV chain service behind the wallet's chain client.
func (l *spvLoop) chainService(t *testing.T) *neutrino.ChainService {
	t.Helper()
	client, ok := l.w.ChainClient().(*chain.NeutrinoClient)
	require.True(t, ok, "chain client %T", l.w.ChainClient())
	cs, ok := client.CS.(*neutrino.ChainService)
	require.True(t, ok, "chain service %T", client.CS)
	return cs
}

// waitReturned fails unless rpcClientConnectLoop returns.
func (l *spvLoop) waitReturned(t *testing.T) {
	t.Helper()
	select {
	case <-l.done:
	case <-time.After(10 * time.Second):
		require.FailNow(t, "rpcClientConnectLoop did not return")
	}
}

// TestSPVChainServiceStoppedAtShutdown: when the RPC server stops the wallet, the loop stops the chain service it
// created and closes neutrino.db before it returns. The daemon does not wait for the loop when the process exits, so
// this pins the order of the two steps, not that both finish before the exit.
func TestSPVChainServiceStoppedAtShutdown(t *testing.T) {
	useTestConfig(t)
	cfg.DisableServerTLS = true
	netDir := useSPVConfig(t)
	l := startSPVLoop(t)
	cs := l.chainService(t)
	require.True(t, chainServiceRunning(t, cs))

	l.rpcServer.Stop()
	l.waitReturned(t)

	assert.False(t, chainServiceRunning(t, cs), "the chain service was left running")
	requireSPVDBClosed(t, netDir)
}

// TestSPVChainServiceReplacedOnReconnect: when the chain client shuts down while the wallet keeps running, the loop
// stops the chain service and closes neutrino.db, and the next pass opens it again for a new chain service.
func TestSPVChainServiceReplacedOnReconnect(t *testing.T) {
	useTestConfig(t)
	cfg.DisableServerTLS = true
	netDir := useSPVConfig(t)
	l := startSPVLoop(t)
	first := l.w.ChainClient()
	firstCS := l.chainService(t)

	first.Stop()

	require.Eventually(t, func() bool {
		client := l.w.ChainClient()
		return client != nil && client != first
	}, 10*time.Second, 5*time.Millisecond, "no new chain client after the first one shut down")
	assert.False(t, chainServiceRunning(t, firstCS), "the first chain service was left running")
	secondCS := l.chainService(t)
	assert.True(t, chainServiceRunning(t, secondCS))

	l.rpcServer.Stop()
	l.waitReturned(t)
	assert.False(t, chainServiceRunning(t, secondCS), "the second chain service was left running")
	requireSPVDBClosed(t, netDir)
}

// TestNewSPVChainClientFailure: when neutrino.db or the chain service cannot be created, newSPVChainClient returns
// the error and holds no lock on neutrino.db, so the next attempt can open it once no one else holds it.
func TestNewSPVChainClientFailure(t *testing.T) {
	tests := []struct {
		name    string
		prepare func(t *testing.T, netDir string)
		// dbFree is whether neutrino.db can be opened afterwards: in the second case the test itself holds it.
		dbFree bool
	}{
		{
			name: "chain service fails",
			prepare: func(t *testing.T, netDir string) {
				// A directory where the header file belongs makes NewChainService fail after neutrino.db opened.
				require.NoError(t, os.Mkdir(filepath.Join(netDir, "block_headers.bin"), 0o700))
			},
			dbFree: true,
		},
		{
			name: "database held by another holder",
			prepare: func(t *testing.T, netDir string) {
				db, err := walletdb.Create("bdb", filepath.Join(netDir, "neutrino.db"), true, time.Second, false)
				require.NoError(t, err)
				t.Cleanup(func() { require.NoError(t, db.Close()) })
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			useTestConfig(t)
			netDir := useSPVConfig(t)
			tc.prepare(t, netDir)

			client, stop, err := newSPVChainClient(netDir)

			require.Error(t, err)
			assert.Nil(t, client)
			assert.Nil(t, stop)
			if tc.dbFree {
				requireSPVDBClosed(t, netDir)
			}
		})
	}
}

// recordingService is a chain service that records when it is stopped and fails the stop with err.
type recordingService struct {
	rec *shutdownRecorder
	err error
}

func (s *recordingService) Stop() error {
	s.rec.add("service stop")
	return s.err
}

// recordingDB is a database that records when it is closed.
type recordingDB struct {
	walletdb.DB

	rec *shutdownRecorder
}

func (d *recordingDB) Close() error {
	d.rec.add("database close")
	return nil
}

// TestStopChainServiceOrder: the chain service is stopped before its database is closed, and the database is closed
// also when the stop fails.
func TestStopChainServiceOrder(t *testing.T) {
	for _, stopErr := range []error{nil, errors.New("stop failed")} {
		t.Run(fmt.Sprintf("stop error %v", stopErr), func(t *testing.T) {
			rec := &shutdownRecorder{}
			stopChainService(&recordingService{rec: rec, err: stopErr}, &recordingDB{rec: rec})
			assert.Equal(t, []string{"service stop", "database close"}, rec.list())
		})
	}
}
