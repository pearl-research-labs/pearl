// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	neutrino "github.com/pearl-research-labs/pearl/spv"
	"github.com/pearl-research-labs/pearl/spv/headerfs"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/internal/cfgutil"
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

func TestSPVChainServiceStoppedAtShutdown(t *testing.T) {
	useTestConfig(t)
	netDir := useSPVConfig(t)
	loader := testLoader(createTestWallet(t))
	w, err := loader.OpenExistingWallet([]byte(cfg.WalletPass))
	require.NoError(t, err)
	stop, err := startChain(w, netDir)
	require.NoError(t, err)
	cs := w.ChainClient().(*chain.NeutrinoClient).CS.(*neutrino.ChainService)
	require.True(t, chainServiceRunning(t, cs))
	unloadWallet(loader)
	assert.False(t, chainServiceRunning(t, cs), "SPV must stop before wallet workers are joined")
	stop()
	requireSPVDBClosed(t, netDir)
}

func TestSPVMissingIndex(t *testing.T) {
	useTestConfig(t)
	netDir := useSPVConfig(t)
	path := filepath.Join(netDir, "block_headers.bin")
	var header bytes.Buffer
	require.NoError(t, activeNet.GenesisBlock.BlockHeader().Serialize(&header))
	require.NoError(t, os.WriteFile(path, header.Bytes(), 0o600))

	_, _, err := newSPVChainClient(netDir)
	require.ErrorIs(t, err, headerfs.ErrMissingTip)
	for _, file := range []string{"neutrino.db", "block_headers.bin", "reg_filter_headers.bin"} {
		require.ErrorContains(t, err, file)
	}
	requireSPVDBClosed(t, netDir)
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, header.Bytes(), data)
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
