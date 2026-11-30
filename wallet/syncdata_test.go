// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/btcsuite/btclog"
	"github.com/btcsuite/websocket"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/spv/headerfs"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/internal/cfgutil"
	"github.com/pearl-research-labs/pearl/wallet/netparams"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
	bbolterrors "go.etcd.io/bbolt/errors"
)

// useTestChain points the global config at a simnet SPV wallet and returns its network directory.
func useTestChain(t *testing.T, dbTimeout time.Duration) string {
	t.Helper()

	prevLevels := make(map[string]btclog.Level, len(subsystemLoggers))
	for name, logger := range subsystemLoggers {
		prevLevels[name] = logger.Level()
	}
	setLogLevels("off")
	t.Cleanup(func() {
		for name, level := range prevLevels {
			subsystemLoggers[name].SetLevel(level)
		}
	})

	appData := t.TempDir()
	prevCfg, prevNet := cfg, activeNet
	cfg = &config{
		UseSPV:     true,
		DBTimeout:  dbTimeout,
		AppDataDir: cfgutil.NewExplicitString(appData),
	}
	activeNet = &netparams.SimNetParams
	t.Cleanup(func() { cfg, activeNet = prevCfg, prevNet })

	netDir := networkDir(appData, activeNet.Params)
	require.NoError(t, os.MkdirAll(netDir, 0o700))

	return netDir
}

func writeFiles(t *testing.T, dir string, files map[string]string) {
	t.Helper()

	for name, content := range files {
		err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o600)
		require.NoError(t, err)
	}
}

func readFile(t *testing.T, path string) string {
	t.Helper()

	content, err := os.ReadFile(path)
	require.NoError(t, err)

	return string(content)
}

// openSyncFiles lists the chain sync files in dir this process holds open via
// /proc/self/fd on Linux and /dev/fd + F_GETPATH on macOS.
func openSyncFiles(t *testing.T, dir string) []string {
	t.Helper()

	if runtime.GOOS == "darwin" {
		return openSyncFilesDarwin(t, dir)
	}
	if runtime.GOOS != "linux" {
		return nil
	}
	resolvedDir, err := filepath.EvalSymlinks(dir)
	require.NoError(t, err)

	fds, err := os.ReadDir("/proc/self/fd")
	require.NoError(t, err)

	var open []string
	for _, fd := range fds {
		target, err := os.Readlink(filepath.Join("/proc/self/fd", fd.Name()))
		if err != nil {
			continue
		}
		if filepath.Dir(target) == resolvedDir && slices.Contains(syncDataFiles, filepath.Base(target)) {
			open = append(open, filepath.Base(target))
		}
	}

	return open
}

// assertSyncFilesReleased verifies on every OS that neutrino.db's lock is
// released and each present sync file can be renamed (enforcing closed file
// handles on Windows), in addition to FD checks on Linux and macOS.
func assertSyncFilesReleased(t *testing.T, netDir string) {
	t.Helper()

	require.Empty(t, openSyncFiles(t, netDir))

	dbPath := filepath.Join(netDir, neutrinoDBName)
	if _, err := os.Stat(dbPath); err == nil {
		db, err := walletdb.Create("bdb", dbPath, true, 100*time.Millisecond, false)
		require.NoError(t, err)
		require.NoError(t, db.Close())
	}

	for _, name := range syncDataFiles {
		path := filepath.Join(netDir, name)
		if _, err := os.Stat(path); errors.Is(err, fs.ErrNotExist) {
			continue
		}
		tmp := path + ".release-check"
		require.NoError(t, os.Rename(path, tmp))
		require.NoError(t, os.Rename(tmp, path))
	}
}

// runConnectLoop starts the connect loop and returns a function that stops it.
func runConnectLoop(t *testing.T, loader *wallet.Loader) func() {
	t.Helper()

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan struct{})
	go func() {
		defer close(done)
		rpcClientConnectLoop(ctx, nil, nil, nil, loader)
	}()

	stop := func() {
		cancel()
		select {
		case <-done:
		case <-time.After(20 * time.Second):
			t.Fatal("connect loop did not stop")
		}
	}
	t.Cleanup(cancel)

	return stop
}

// TestResetSyncData makes sure only the chain sync files are moved aside.
func TestResetSyncData(t *testing.T) {
	netDir := useTestChain(t, time.Second)
	files := map[string]string{
		neutrinoDBName:                    "neutrino",
		headerfs.BlockHeadersFileName:     "blocks",
		headerfs.RegFilterHeadersFileName: "filters",
		"wallet.db":                       "wallet",
		"peers.json":                      "peers",
	}
	writeFiles(t, netDir, files)

	require.NoError(t, resetSyncData(netDir))

	for name, content := range files {
		path := filepath.Join(netDir, name)
		if !slices.Contains(syncDataFiles, name) {
			require.Equal(t, content, readFile(t, path))
			continue
		}

		require.NoFileExists(t, path)
		moved, err := filepath.Glob(path + ".corrupt-*")
		require.NoError(t, err)
		require.Len(t, moved, 1)
		require.Equal(t, content, readFile(t, moved[0]))
	}

	entries, err := os.ReadDir(netDir)
	require.NoError(t, err)
	require.Len(t, entries, len(files))
}

// TestConnectLoopResetsCorruptSyncData runs the connect loop on header files without the database that indexes them:
// the chain sync data is moved aside and the chain service starts over.
func TestConnectLoopResetsCorruptSyncData(t *testing.T) {
	netDir := useTestChain(t, 5*time.Second)
	headers := string(make([]byte, 5*headerfs.BlockHeaderSize))
	writeFiles(t, netDir, map[string]string{
		headerfs.BlockHeadersFileName: headers,
		"wallet.db":                   "wallet",
	})

	loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
	stop := runConnectLoop(t, loader)

	// A fresh header file holds just the genesis header.
	path := filepath.Join(netDir, headerfs.BlockHeadersFileName)
	require.Eventually(t, func() bool {
		info, err := os.Stat(path)
		return err == nil && info.Size() == headerfs.BlockHeaderSize
	}, 20*time.Second, 20*time.Millisecond)
	stop()

	moved, err := filepath.Glob(path + ".corrupt-*")
	require.NoError(t, err)
	require.Len(t, moved, 1)
	require.Equal(t, headers, readFile(t, moved[0]))
	require.Equal(t, "wallet", readFile(t, filepath.Join(netDir, "wallet.db")))
	assertSyncFilesReleased(t, netDir)
}

// TestConnectLoopReconnectsAfterClientStops makes sure a chain client that goes away is replaced by one on the same
// database, which only works if the previous attempt let go of it.
func TestConnectLoopReconnectsAfterClientStops(t *testing.T) {
	netDir := useTestChain(t, 3*time.Second)

	prevScrypt := waddrmgr.DefaultScryptOptions
	waddrmgr.DefaultScryptOptions = waddrmgr.FastScryptOptions
	t.Cleanup(func() { waddrmgr.DefaultScryptOptions = prevScrypt })

	loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
	w, err := loader.CreateNewWatchingOnlyWallet([]byte("public"), time.Now())
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })

	stop := runConnectLoop(t, loader)

	require.Eventually(t, func() bool {
		return w.ChainClient() != nil
	}, 20*time.Second, 20*time.Millisecond)
	first := w.ChainClient()
	first.Stop()

	require.Eventually(t, func() bool {
		current := w.ChainClient()
		return current != nil && current != first
	}, 20*time.Second, 20*time.Millisecond)

	stop()
	assertSyncFilesReleased(t, netDir)
}

// TestConnectLoopStopsWhileRetrying makes sure shutdown doesn't wait out the delay before the next attempt.
func TestConnectLoopStopsWhileRetrying(t *testing.T) {
	netDir := useTestChain(t, 50*time.Millisecond)

	prevMin, prevMax := chainClientRetryMin, chainClientRetryMax
	chainClientRetryMin, chainClientRetryMax = time.Minute, time.Minute
	t.Cleanup(func() { chainClientRetryMin, chainClientRetryMax = prevMin, prevMax })

	enteredWait := make(chan struct{})
	var once sync.Once
	prevWait := onConnectRetryWait
	onConnectRetryWait = func(time.Duration) {
		once.Do(func() { close(enteredWait) })
	}
	t.Cleanup(func() { onConnectRetryWait = prevWait })

	// Every attempt times out on a database held by someone else.
	held, err := walletdb.Create("bdb", filepath.Join(netDir, neutrinoDBName), true, time.Second, false)
	require.NoError(t, err)
	defer held.Close()

	loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
	stop := runConnectLoop(t, loader)

	select {
	case <-enteredWait:
	case <-time.After(5 * time.Second):
		t.Fatal("connect loop did not enter retry wait")
	}

	start := time.Now()
	stop()
	require.Less(t, time.Since(start), 2*time.Second)
}

// TestIsSyncDataCorruptClassification verifies that only proven corruption
// errors trigger quarantine while transient I/O, permission, and lock timeout
// errors do not.
func TestIsSyncDataCorruptClassification(t *testing.T) {
	cases := []struct {
		name string
		err  error
		want bool
	}{
		{
			name: "header store corrupt sentinel",
			err:  fmt.Errorf("reconcile: %w", headerfs.ErrHeaderStoreCorrupt),
			want: true,
		},
		{
			name: "corrupt neutrino db invalid",
			err:  classifyNeutrinoDBErr(walletdb.ErrInvalid),
			want: true,
		},
		{
			name: "corrupt neutrino db checksum",
			err:  classifyNeutrinoDBErr(bbolterrors.ErrChecksum),
			want: true,
		},
		{
			name: "corrupt neutrino db version mismatch",
			err:  classifyNeutrinoDBErr(bbolterrors.ErrVersionMismatch),
			want: true,
		},
		{
			name: "corrupt neutrino db truncated file size",
			err:  classifyNeutrinoDBErr(errors.New("file size too small 4096")),
			want: true,
		},
		{
			name: "unwrapped ErrHeaderNotFound from transient ReadAt IO error",
			err:  &headerfs.ErrHeaderNotFound{},
			want: false,
		},
		{
			name: "db lock timeout",
			err:  classifyNeutrinoDBErr(bbolterrors.ErrTimeout),
			want: false,
		},
		{
			name: "db already open",
			err:  classifyNeutrinoDBErr(walletdb.ErrDbAlreadyOpen),
			want: false,
		},
		{
			name: "permission denied",
			err:  classifyNeutrinoDBErr(fs.ErrPermission),
			want: false,
		},
		{
			name: "untagged invalid db error outside neutrino db open",
			err:  walletdb.ErrInvalid,
			want: false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, isSyncDataCorrupt(tc.err))
		})
	}
}

// TestConnectLoopResetsCorruptNeutrinoDB verifies that a corrupted or truncated
// neutrino.db is quarantined and rebuilt without touching wallet.db.
func TestConnectLoopResetsCorruptNeutrinoDB(t *testing.T) {
	cases := []struct {
		name    string
		content string
	}{
		{name: "short_truncated", content: "not-a-db"},
		{name: "single_page_truncated", content: strings.Repeat("x", 4096)},
		{name: "large_garbage", content: strings.Repeat("g", 65536)},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			netDir := useTestChain(t, 5*time.Second)
			writeFiles(t, netDir, map[string]string{
				neutrinoDBName: tc.content,
				"wallet.db":    "wallet-untouched",
			})

			loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
			stop := runConnectLoop(t, loader)

			blockPath := filepath.Join(netDir, headerfs.BlockHeadersFileName)
			require.Eventually(t, func() bool {
				info, err := os.Stat(blockPath)
				return err == nil && info.Size() == headerfs.BlockHeaderSize
			}, 20*time.Second, 20*time.Millisecond)
			stop()

			moved, err := filepath.Glob(filepath.Join(netDir, neutrinoDBName+".corrupt-*"))
			require.NoError(t, err)
			require.Len(t, moved, 1)
			require.Equal(t, tc.content, readFile(t, moved[0]))
			require.Equal(t, "wallet-untouched", readFile(t, filepath.Join(netDir, "wallet.db")))
			assertSyncFilesReleased(t, netDir)
		})
	}
}

// TestConnectLoopDoesNotQuarantineOnDBLockTimeout verifies that a transient
// bbolt lock timeout never moves aside healthy sync files.
func TestConnectLoopDoesNotQuarantineOnDBLockTimeout(t *testing.T) {
	netDir := useTestChain(t, 50*time.Millisecond)

	prevMin, prevMax := chainClientRetryMin, chainClientRetryMax
	chainClientRetryMin, chainClientRetryMax = time.Minute, time.Minute
	t.Cleanup(func() { chainClientRetryMin, chainClientRetryMax = prevMin, prevMax })

	enteredWait := make(chan struct{})
	var once sync.Once
	prevWait := onConnectRetryWait
	onConnectRetryWait = func(time.Duration) {
		once.Do(func() { close(enteredWait) })
	}
	t.Cleanup(func() { onConnectRetryWait = prevWait })

	writeFiles(t, netDir, map[string]string{
		headerfs.BlockHeadersFileName:     "healthy-blocks",
		headerfs.RegFilterHeadersFileName: "healthy-filters",
		"wallet.db":                       "wallet",
	})
	held, err := walletdb.Create("bdb", filepath.Join(netDir, neutrinoDBName), true, time.Second, false)
	require.NoError(t, err)
	defer held.Close()

	loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
	stop := runConnectLoop(t, loader)

	select {
	case <-enteredWait:
	case <-time.After(5 * time.Second):
		t.Fatal("connect loop did not hit retry wait on lock timeout")
	}
	stop()

	corruptFiles, err := filepath.Glob(filepath.Join(netDir, "*.corrupt-*"))
	require.NoError(t, err)
	require.Empty(t, corruptFiles)
	require.Equal(t, "healthy-blocks", readFile(t, filepath.Join(netDir, headerfs.BlockHeadersFileName)))
	require.Equal(t, "healthy-filters", readFile(t, filepath.Join(netDir, headerfs.RegFilterHeadersFileName)))
	require.Equal(t, "wallet", readFile(t, filepath.Join(netDir, "wallet.db")))
}

// TestConnectLoopDoesNotQuarantineInNonSPVMode verifies that non-SPV mode never
// quarantines SPV sync files even if connectChainClient returns a corruption error.
func TestConnectLoopDoesNotQuarantineInNonSPVMode(t *testing.T) {
	netDir := useTestChain(t, time.Second)
	cfg.UseSPV = false
	cfg.DisableClientTLS = true

	prevMin, prevMax := chainClientRetryMin, chainClientRetryMax
	chainClientRetryMin, chainClientRetryMax = time.Minute, time.Minute
	t.Cleanup(func() { chainClientRetryMin, chainClientRetryMax = prevMin, prevMax })

	writeFiles(t, netDir, map[string]string{
		headerfs.BlockHeadersFileName:     "blocks",
		headerfs.RegFilterHeadersFileName: "filters",
		neutrinoDBName:                    "db",
		"wallet.db":                       "wallet",
	})

	enteredWait := make(chan struct{})
	var waitOnce sync.Once
	prevWait := onConnectRetryWait
	onConnectRetryWait = func(time.Duration) {
		waitOnce.Do(func() { close(enteredWait) })
	}
	t.Cleanup(func() { onConnectRetryWait = prevWait })

	prevConnect := connectChainClient
	connectChainClient = func(context.Context, string, []byte) (chain.Interface, func(), error) {
		return nil, nil, headerfs.ErrHeaderStoreCorrupt
	}
	t.Cleanup(func() { connectChainClient = prevConnect })

	loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
	stop := runConnectLoop(t, loader)

	select {
	case <-enteredWait:
	case <-time.After(5 * time.Second):
		t.Fatal("non-SPV connect loop did not enter retry wait")
	}
	stop()

	corruptFiles, err := filepath.Glob(filepath.Join(netDir, "*.corrupt-*"))
	require.NoError(t, err)
	require.Empty(t, corruptFiles)
	require.Equal(t, "blocks", readFile(t, filepath.Join(netDir, headerfs.BlockHeadersFileName)))
	require.Equal(t, "filters", readFile(t, filepath.Join(netDir, headerfs.RegFilterHeadersFileName)))
	require.Equal(t, "db", readFile(t, filepath.Join(netDir, neutrinoDBName)))
	require.Equal(t, "wallet", readFile(t, filepath.Join(netDir, "wallet.db")))
}

// TestResetSyncDataUniqueNamesAndPruning verifies that identical timestamps do
// not overwrite prior quarantine files, wallet.db is untouched, and old
// quarantine sets are pruned to maxCorruptBackups.
func TestResetSyncDataUniqueNamesAndPruning(t *testing.T) {
	netDir := useTestChain(t, time.Second)

	fixed := time.Date(2026, 11, 29, 12, 0, 0, 123456789, time.UTC)
	prevNow := syncDataNow
	syncDataNow = func() time.Time { return fixed }
	t.Cleanup(func() { syncDataNow = prevNow })

	writeFiles(t, netDir, map[string]string{
		"wallet.db":           "wallet-data",
		"wallet.db.corrupt-0": "user-file",
	})

	const totalRuns = 5
	for i := 1; i <= totalRuns; i++ {
		writeFiles(t, netDir, map[string]string{
			headerfs.RegFilterHeadersFileName: fmt.Sprintf("filters-%d", i),
			headerfs.BlockHeadersFileName:     fmt.Sprintf("blocks-%d", i),
			neutrinoDBName:                    fmt.Sprintf("db-%d", i),
		})
		require.NoError(t, resetSyncData(netDir))
	}

	require.Equal(t, "wallet-data", readFile(t, filepath.Join(netDir, "wallet.db")))
	require.Equal(t, "user-file", readFile(t, filepath.Join(netDir, "wallet.db.corrupt-0")))

	for _, base := range syncDataFiles {
		matches, err := filepath.Glob(filepath.Join(netDir, base+".corrupt-*"))
		require.NoError(t, err)
		require.Len(t, matches, maxCorruptBackups)

		var contents []string
		for _, m := range matches {
			contents = append(contents, readFile(t, m))
		}
		slices.Sort(contents)

		prefix := "db-"
		switch base {
		case headerfs.RegFilterHeadersFileName:
			prefix = "filters-"
		case headerfs.BlockHeadersFileName:
			prefix = "blocks-"
		}
		require.Equal(t, []string{prefix + "3", prefix + "4", prefix + "5"}, contents)
	}
}

// TestResetSyncDataPartialRenameFailure verifies that filter headers move
// before block headers, a mid-way rename error is returned so the caller can
// retry, and a retry finishes quarantining remaining files without overwriting
// earlier quarantined files.
func TestResetSyncDataPartialRenameFailure(t *testing.T) {
	netDir := useTestChain(t, time.Second)
	writeFiles(t, netDir, map[string]string{
		headerfs.RegFilterHeadersFileName: "corrupt-filters",
		headerfs.BlockHeadersFileName:     "corrupt-blocks",
		neutrinoDBName:                    "corrupt-db",
		"wallet.db":                       "wallet",
	})

	fixed := time.Date(2026, 11, 29, 12, 0, 0, 0, time.UTC)
	prevNow := syncDataNow
	syncDataNow = func() time.Time { return fixed }
	t.Cleanup(func() { syncDataNow = prevNow })

	var (
		failOnce = true
		order    []string
	)
	prevRename := syncDataRename
	syncDataRename = func(oldpath, newpath string) error {
		base := filepath.Base(oldpath)
		order = append(order, base)
		if failOnce && base == headerfs.BlockHeadersFileName {
			failOnce = false
			return errors.New("simulated av lock")
		}
		return os.Rename(oldpath, newpath)
	}
	t.Cleanup(func() { syncDataRename = prevRename })

	err := resetSyncData(netDir)
	require.ErrorContains(t, err, "simulated av lock")

	// Filter headers moved first, so a corrupt filter file cannot remain after
	// block_headers.bin disappears.
	require.Equal(t, []string{headerfs.RegFilterHeadersFileName, headerfs.BlockHeadersFileName}, order)
	require.NoFileExists(t, filepath.Join(netDir, headerfs.RegFilterHeadersFileName))
	require.FileExists(t, filepath.Join(netDir, headerfs.BlockHeadersFileName))

	// Retrying moves the remaining files with a distinct suffix and preserves
	// the previously moved filter file.
	require.NoError(t, resetSyncData(netDir))
	for _, base := range syncDataFiles {
		require.NoFileExists(t, filepath.Join(netDir, base))
		matches, err := filepath.Glob(filepath.Join(netDir, base+".corrupt-*"))
		require.NoError(t, err)
		require.Len(t, matches, 1)
	}
	require.Equal(t, "wallet", readFile(t, filepath.Join(netDir, "wallet.db")))
}

// TestConnectLoopExitsImmediatelyOnCanceledConnectError verifies that when
// connectChainClient fails after ctx is canceled, rpcClientConnectLoop exits
// immediately without invoking retry wait or quarantining sync files.
func TestConnectLoopExitsImmediatelyOnCanceledConnectError(t *testing.T) {
	netDir := useTestChain(t, time.Second)
	writeFiles(t, netDir, map[string]string{
		headerfs.BlockHeadersFileName: "blocks",
	})

	var retryWaits atomic.Int32
	prevWait := onConnectRetryWait
	onConnectRetryWait = func(time.Duration) { retryWaits.Add(1) }
	t.Cleanup(func() { onConnectRetryWait = prevWait })

	ctx, cancel := context.WithCancel(t.Context())
	prevConnect := connectChainClient
	connectChainClient = func(context.Context, string, []byte) (chain.Interface, func(), error) {
		cancel()
		return nil, nil, headerfs.ErrHeaderStoreCorrupt
	}
	t.Cleanup(func() { connectChainClient = prevConnect })

	loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
	done := make(chan struct{})
	go func() {
		defer close(done)
		rpcClientConnectLoop(ctx, nil, nil, nil, loader)
	}()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("connect loop did not exit on canceled connect error")
	}

	require.Zero(t, retryWaits.Load(), "retry wait ran after context cancellation")
	require.FileExists(t, filepath.Join(netDir, headerfs.BlockHeadersFileName))
}

// TestOpenSyncFilesDetectsOpenHeaderFD verifies that openSyncFiles reports open
// SPV header file descriptors on Linux and macOS until the file is closed.
func TestOpenSyncFilesDetectsOpenHeaderFD(t *testing.T) {
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" {
		t.Skip("FD inspection only applies on Linux and macOS")
	}

	dir := t.TempDir()
	path := filepath.Join(dir, headerfs.BlockHeadersFileName)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o600)
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })

	require.Contains(t, openSyncFiles(t, dir), headerfs.BlockHeadersFileName)
	require.NoError(t, f.Close())
	require.Empty(t, openSyncFiles(t, dir))
}

type stubChainClient struct {
	chain.Interface
	ntfns      chan interface{}
	stopped    chan struct{}
	stopOnce   sync.Once
	onSyncProg func() (*chain.SyncProgress, error)
	onStop     func()
}

func newStubChainClient() *stubChainClient {
	return &stubChainClient{
		ntfns:   make(chan interface{}),
		stopped: make(chan struct{}),
	}
}

func (s *stubChainClient) Start(context.Context) error       { return nil }
func (s *stubChainClient) BackEnd() string                   { return "neutrino" }
func (s *stubChainClient) IsCurrent() bool                   { return false }
func (s *stubChainClient) Notifications() <-chan interface{} { return s.ntfns }

func (s *stubChainClient) Stop() {
	s.stopOnce.Do(func() {
		if s.onStop != nil {
			s.onStop()
		}
		close(s.ntfns)
		close(s.stopped)
	})
}

func (s *stubChainClient) WaitForShutdown() { <-s.stopped }

func (s *stubChainClient) SyncProgress() (*chain.SyncProgress, error) {
	if s.onSyncProg != nil {
		return s.onSyncProg()
	}

	return &chain.SyncProgress{Connections: 1}, nil
}

func (s *stubChainClient) BlockStamp() (*waddrmgr.BlockStamp, error) {
	select {
	case <-s.stopped:
		return nil, errors.New("disconnected")
	default:
	}

	return &waddrmgr.BlockStamp{
		Hash:   *activeNet.Params.GenesisHash,
		Height: 1,
	}, nil
}

func (s *stubChainClient) NotifyReceived([]btcutil.Address) error { return nil }
func (s *stubChainClient) NotifyBlocks() error                    { return nil }
func (s *stubChainClient) Rescan(*chainhash.Hash, []btcutil.Address, map[wire.OutPoint]btcutil.Address) error {
	return nil
}

// TestStartChainClientReleasesOnCancelAndError verifies that SPV startup
// releases ChainService and neutrino.db on pre-cancellation, constructor error,
// and cancellation right after connectChainClient returns.
func TestStartChainClientReleasesOnCancelAndError(t *testing.T) {
	t.Run("pre-canceled context", func(t *testing.T) {
		netDir := useTestChain(t, time.Second)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		client, release, err := startChainClient(ctx, netDir, nil)
		require.ErrorIs(t, err, context.Canceled)
		require.Nil(t, client)
		require.Nil(t, release)
		require.NoFileExists(t, filepath.Join(netDir, neutrinoDBName))
	})

	t.Run("chain service constructor error releases db and header files", func(t *testing.T) {
		netDir := useTestChain(t, time.Second)
		writeFiles(t, netDir, map[string]string{
			headerfs.BlockHeadersFileName: string(make([]byte, 5*headerfs.BlockHeaderSize)),
		})

		client, release, err := startChainClient(t.Context(), netDir, nil)
		require.ErrorIs(t, err, headerfs.ErrHeaderStoreCorrupt)
		require.Nil(t, client)
		require.Nil(t, release)
		assertSyncFilesReleased(t, netDir)
	})

	t.Run("canceled right after connect stops client and releases resources", func(t *testing.T) {
		netDir := useTestChain(t, time.Second)
		ctx, cancel := context.WithCancel(t.Context())
		stub := newStubChainClient()
		var (
			stopped  atomic.Bool
			released atomic.Bool
		)
		stub.onStop = func() { stopped.Store(true) }

		prevConnect := connectChainClient
		connectChainClient = func(context.Context, string, []byte) (chain.Interface, func(), error) {
			cancel()
			return stub, func() { released.Store(true) }, nil
		}
		t.Cleanup(func() { connectChainClient = prevConnect })

		loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
		done := make(chan struct{})
		go func() {
			defer close(done)
			rpcClientConnectLoop(ctx, nil, nil, nil, loader)
		}()

		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatal("connect loop did not exit when canceled right after connect")
		}
		require.True(t, stopped.Load(), "chain client was not stopped")
		require.True(t, released.Load(), "release was not called")
	})
}

// TestConnectLoopNonSPVHonorsCancellation verifies that non-SPV mode aborts
// promptly when its context is canceled while connecting to an unresponsive
// pearld endpoint.
func TestConnectLoopNonSPVHonorsCancellation(t *testing.T) {
	netDir := useTestChain(t, time.Second)

	// Accept the TCP connection and stall the HTTP/websocket handshake so the
	// test cancels deterministically while startChainRPC is in flight.
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	accepted := make(chan struct{})
	releaseConn := make(chan struct{})
	go func() {
		conn, acceptErr := lis.Accept()
		if acceptErr != nil {
			return
		}
		close(accepted)
		<-releaseConn
		_ = conn.Close()
	}()
	t.Cleanup(func() {
		close(releaseConn)
		_ = lis.Close()
	})

	cfg.UseSPV = false
	cfg.DisableClientTLS = true
	cfg.RPCConnect = lis.Addr().String()
	cfg.PearldUsername = "user"
	cfg.PearldPassword = "pass"

	var retryWaits atomic.Int32
	prevWait := onConnectRetryWait
	onConnectRetryWait = func(time.Duration) { retryWaits.Add(1) }
	t.Cleanup(func() { onConnectRetryWait = prevWait })

	loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan struct{})
	go func() {
		defer close(done)
		rpcClientConnectLoop(ctx, nil, nil, nil, loader)
	}()

	select {
	case <-accepted:
	case <-time.After(5 * time.Second):
		t.Fatal("non-SPV client did not attempt TCP connection")
	}

	cancel()

	// releaseConn remains open until t.Cleanup, so exiting here proves ctx
	// cancellation aborted the stalled handshake rather than waiting on it.
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("non-SPV connect loop ignored cancellation")
	}
	require.Zero(t, retryWaits.Load(), "retry wait ran after context cancellation")
}

// TestStartChainRPCStopsClientOnNetworkMismatch verifies that when GetCurrentNet
// fails or mismatches, startChainRPC stops the RPCClient so its auto-reconnect
// handler does not keep an open connection running in the background.
func TestStartChainRPCStopsClientOnNetworkMismatch(t *testing.T) {
	_ = useTestChain(t, time.Second)

	var (
		activeConns atomic.Int32
		hadConn     = make(chan struct{})
		hadConnOnce sync.Once
		upgrader    = websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		activeConns.Add(1)
		hadConnOnce.Do(func() { close(hadConn) })
		defer func() {
			_ = conn.Close()
			activeConns.Add(-1)
		}()

		for {
			_, msg, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var req struct {
				ID     json.RawMessage `json:"id"`
				Method string          `json:"method"`
			}
			if err := json.Unmarshal(msg, &req); err != nil {
				return
			}
			if req.Method == "getcurrentnet" {
				resp := fmt.Sprintf(`{"result":%d,"error":null,"id":%s}`, uint32(0xdeadbeef), req.ID)
				if err := conn.WriteMessage(websocket.TextMessage, []byte(resp)); err != nil {
					return
				}
			}
		}
	}))
	t.Cleanup(srv.Close)

	cfg.UseSPV = false
	cfg.DisableClientTLS = true
	cfg.RPCConnect = strings.TrimPrefix(srv.URL, "http://")
	cfg.PearldUsername = "user"
	cfg.PearldPassword = "pass"

	rpcc, err := startChainRPC(t.Context(), nil)
	require.ErrorContains(t, err, "mismatched networks")
	require.Nil(t, rpcc)

	<-hadConn
	require.Eventually(t, func() bool {
		return activeConns.Load() == 0
	}, 5*time.Second, 10*time.Millisecond, "leaked RPCClient kept a connection open after mismatch")
}

// TestShutdownReleasesChainAfterUsersStop verifies that daemon shutdown drains
// active RPC handlers and unloads the wallet before releasing ChainService and
// closing the SPV database.
func TestShutdownReleasesChainAfterUsersStop(t *testing.T) {
	netDir := useTestChain(t, 3*time.Second)

	prevScrypt := waddrmgr.DefaultScryptOptions
	waddrmgr.DefaultScryptOptions = waddrmgr.FastScryptOptions
	t.Cleanup(func() { waddrmgr.DefaultScryptOptions = prevScrypt })

	loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
	srv, addr := startDaemonTestRPCServer(t, loader)
	ih, _ := newTestInterruptHandler()

	inRPC := make(chan struct{})
	releaseRPC := make(chan struct{})
	rpcDone := make(chan struct{})
	clientStopped := make(chan struct{})
	released := make(chan struct{})

	var (
		mu              sync.Mutex
		events          []string
		record          = func(e string) { mu.Lock(); events = append(events, e); mu.Unlock() }
		relCalls        atomic.Int32
		loadedAtRelease atomic.Bool
	)

	stub := newStubChainClient()
	stub.onSyncProg = func() (*chain.SyncProgress, error) {
		close(inRPC)
		<-releaseRPC
		record("rpc_handler_done")
		return &chain.SyncProgress{}, nil
	}
	stub.onStop = func() {
		record("client_stop")
		close(clientStopped)
	}

	prevConnect := connectChainClient
	connectChainClient = func(context.Context, string, []byte) (chain.Interface, func(), error) {
		release := func() {
			_, stillLoaded := loader.LoadedWallet()
			loadedAtRelease.Store(stillLoaded)
			relCalls.Add(1)
			record("release")
			close(released)
		}
		return stub, release, nil
	}
	t.Cleanup(func() { connectChainClient = prevConnect })

	daemonErr := make(chan error, 1)
	go func() {
		daemonErr <- runWalletDaemon(
			ih,
			srv,
			loader,
			func() error {
				_, err := loader.CreateNewWatchingOnlyWallet([]byte("public"), time.Now())
				return err
			},
			func(ctx context.Context, usersStopped <-chan struct{}, gate *restartGate) {
				rpcClientConnectLoop(ctx, usersStopped, gate, srv, loader)
			},
		)
	}()

	require.Eventually(t, func() bool {
		w, ok := loader.LoadedWallet()
		return ok && w.ChainClient() == stub
	}, 5*time.Second, 10*time.Millisecond)

	// Hold an RPC handler inside ChainClient.SyncProgress during shutdown.
	go func() {
		defer close(rpcDone)
		body := strings.NewReader(`{"jsonrpc":"1.0","id":1,"method":"getsyncprogress"}`)
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://"+addr+"/", body)
		if err != nil {
			return
		}
		req.SetBasicAuth("user", "pass")
		resp, err := http.DefaultClient.Do(req)
		if err == nil {
			resp.Body.Close()
		}
	}()

	select {
	case <-inRPC:
	case <-time.After(5 * time.Second):
		t.Fatal("RPC handler did not enter SyncProgress")
	}

	ih.simulateInterrupt()

	select {
	case <-clientStopped:
	case <-time.After(5 * time.Second):
		t.Fatal("chain client was not stopped on shutdown")
	}

	require.Equal(t, int32(0), relCalls.Load(), "release ran while RPC handler was still active")

	close(releaseRPC)
	select {
	case <-rpcDone:
	case <-time.After(5 * time.Second):
		t.Fatal("RPC handler did not finish")
	}

	select {
	case err := <-daemonErr:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("daemon did not shut down")
	}

	select {
	case <-released:
	default:
		t.Fatal("daemon exited before release completed")
	}

	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, []string{"client_stop", "rpc_handler_done", "release"}, events)
	require.False(t, loadedAtRelease.Load(), "wallet was still loaded when release ran")
	_, stillLoaded := loader.LoadedWallet()
	require.False(t, stillLoaded)
}

// TestShutdownClosesRealSPVFilesBeforeExit verifies that a real SPV daemon
// shutdown unloads the wallet and closes neutrino.db and both header files
// before runWalletDaemon returns.
func TestShutdownClosesRealSPVFilesBeforeExit(t *testing.T) {
	netDir := useTestChain(t, 3*time.Second)

	prevScrypt := waddrmgr.DefaultScryptOptions
	waddrmgr.DefaultScryptOptions = waddrmgr.FastScryptOptions
	t.Cleanup(func() { waddrmgr.DefaultScryptOptions = prevScrypt })

	loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
	srv, addr := startDaemonTestRPCServer(t, loader)
	ih, _ := newTestInterruptHandler()

	daemonErr := make(chan error, 1)
	go func() {
		daemonErr <- runWalletDaemon(
			ih,
			srv,
			loader,
			func() error {
				_, err := loader.CreateNewWatchingOnlyWallet([]byte("public"), time.Now())
				return err
			},
			func(ctx context.Context, usersStopped <-chan struct{}, gate *restartGate) {
				rpcClientConnectLoop(ctx, usersStopped, gate, srv, loader)
			},
		)
	}()

	require.Eventually(t, func() bool {
		w, ok := loader.LoadedWallet()
		return ok && w.ChainClient() != nil
	}, 20*time.Second, 20*time.Millisecond)

	sendStopRPC(t, addr)

	// Allow more than chainLoopStopTimeout so an internal shutdown timeout
	// surfaces via daemonErr instead of racing the test's safety bound.
	select {
	case err := <-daemonErr:
		require.NoError(t, err)
	case <-time.After(10 * time.Second):
		t.Fatal("real SPV daemon shutdown stalled")
	}

	_, stillLoaded := loader.LoadedWallet()
	require.False(t, stillLoaded)
	assertSyncFilesReleased(t, netDir)
}

// TestShutdownReportsChainLoopTimeout verifies that runWalletDaemon returns an
// explicit error when the chain loop fails to stop within chainLoopStopTimeout,
// mentioning SPV files only in SPV mode.
func TestShutdownReportsChainLoopTimeout(t *testing.T) {
	for _, tc := range []struct {
		name       string
		useSPV     bool
		wantSPVMsg bool
	}{
		{name: "spv", useSPV: true, wantSPVMsg: true},
		{name: "non_spv", useSPV: false, wantSPVMsg: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_ = useTestChain(t, time.Second)
			cfg.UseSPV = tc.useSPV

			prevTimeout := chainLoopStopTimeout
			chainLoopStopTimeout = 50 * time.Millisecond
			t.Cleanup(func() { chainLoopStopTimeout = prevTimeout })

			loader := wallet.NewLoader(activeNet.Params, t.TempDir(), true, time.Second, 250)
			srv, _ := startDaemonTestRPCServer(t, loader)
			ih, _ := newTestInterruptHandler()

			unblock := make(chan struct{})
			t.Cleanup(func() { close(unblock) })
			loopStarted := make(chan struct{})

			errCh := make(chan error, 1)
			go func() {
				errCh <- runWalletDaemon(
					ih,
					srv,
					loader,
					func() error { return nil },
					func(ctx context.Context, _ <-chan struct{}, _ *restartGate) {
						close(loopStarted)
						<-ctx.Done()
						<-unblock
					},
				)
			}()

			<-loopStarted
			ih.simulateInterrupt()

			select {
			case err := <-errCh:
				require.Error(t, err)
				require.ErrorContains(t, err, "timed out")
				if tc.wantSPVMsg {
					require.ErrorContains(t, err, "SPV database and header files")
				} else {
					require.NotContains(t, err.Error(), "SPV database and header files")
				}
			case <-time.After(5 * time.Second):
				t.Fatal("runWalletDaemon did not time out")
			}
		})
	}
}

// TestShutdownDoesNotDeadlockWithConcurrentReconnectRestart verifies that
// daemon shutdown racing a reconnect wallet restart does not allow a late
// Wallet.Start to swap w.quit between rpcServer.Stop's wallet.Stop and
// wallet.WaitForShutdown.
func TestShutdownDoesNotDeadlockWithConcurrentReconnectRestart(t *testing.T) {
	netDir := useTestChain(t, 3*time.Second)

	prevScrypt := waddrmgr.DefaultScryptOptions
	waddrmgr.DefaultScryptOptions = waddrmgr.FastScryptOptions
	t.Cleanup(func() { waddrmgr.DefaultScryptOptions = prevScrypt })

	loader := wallet.NewLoader(activeNet.Params, netDir, true, cfg.DBTimeout, 250)
	srv, addr := startDaemonTestRPCServer(t, loader)
	ih, _ := newTestInterruptHandler()

	first := newStubChainClient()
	var attempts atomic.Int32
	prevConnect := connectChainClient
	connectChainClient = func(context.Context, string, []byte) (chain.Interface, func(), error) {
		if attempts.Add(1) == 1 {
			return first, func() {}, nil
		}
		return newStubChainClient(), func() {}, nil
	}
	t.Cleanup(func() { connectChainClient = prevConnect })

	atRestart := make(chan struct{})
	releaseRestart := make(chan struct{})
	daemonDone := make(chan struct{})
	var (
		restartOnce  sync.Once
		openedWallet *wallet.Wallet
	)
	prevBeforeRestart := beforeReconnectRestart
	beforeReconnectRestart = func() {
		restartOnce.Do(func() { close(atRestart) })
		<-releaseRestart
	}
	t.Cleanup(func() {
		select {
		case <-releaseRestart:
		default:
			close(releaseRestart)
		}
		select {
		case <-daemonDone:
			if openedWallet != nil && !openedWallet.ShuttingDown() {
				openedWallet.Stop()
				openedWallet.WaitForShutdown()
			}
		case <-time.After(time.Second):
		}
		beforeReconnectRestart = prevBeforeRestart
	})

	chainCanceled := make(chan struct{})
	usersStoppedCh := make(chan (<-chan struct{}), 1)
	gateCh := make(chan *restartGate, 1)
	daemonErr := make(chan error, 1)
	go func() {
		defer close(daemonDone)
		daemonErr <- runWalletDaemon(
			ih,
			srv,
			loader,
			func() error {
				var err error
				openedWallet, err = loader.CreateNewWatchingOnlyWallet([]byte("public"), time.Now())
				return err
			},
			func(ctx context.Context, usersStopped <-chan struct{}, gate *restartGate) {
				usersStoppedCh <- usersStopped
				gateCh <- gate
				stopWatch := context.AfterFunc(ctx, func() { close(chainCanceled) })
				defer stopWatch()
				rpcClientConnectLoop(ctx, usersStopped, gate, srv, loader)
			},
		)
	}()

	require.Eventually(t, func() bool {
		w, ok := loader.LoadedWallet()
		return ok && w.ChainClient() == first
	}, 5*time.Second, 10*time.Millisecond)

	// Trigger reconnect and pause right before w.Start() after ctx.Err() == nil.
	first.Stop()
	select {
	case <-atRestart:
	case <-time.After(5 * time.Second):
		t.Fatal("reconnect did not reach restart point")
	}

	usersStopped := <-usersStoppedCh
	gate := <-gateCh

	// Keep releaseRestart held after chainCtx is canceled so shutdown must block
	// in restartGate.close() rather than stopping the RPC server and unloading
	// the wallet before w.Start() finishes.
	ih.simulateInterrupt()
	select {
	case <-chainCanceled:
	case <-time.After(5 * time.Second):
		t.Fatal("shutdown did not cancel chainCtx")
	}
	select {
	case <-usersStopped:
		t.Fatal("shutdown unloaded wallet while reconnect restart held restartGate")
	case <-time.After(100 * time.Millisecond):
	}
	req, err := http.NewRequestWithContext(
		t.Context(), http.MethodPost, "http://"+addr+"/", strings.NewReader("{"),
	)
	require.NoError(t, err)
	req.SetBasicAuth("user", "pass")
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err, "RPC server closed while reconnect restart held restartGate")
	_ = resp.Body.Close()
	require.Equal(
		t, http.StatusOK, resp.StatusCode,
		"RPC server began stopping while reconnect restart held restartGate",
	)

	close(releaseRestart)

	select {
	case err := <-daemonErr:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("daemon shutdown deadlocked with concurrent reconnect restart")
	}

	require.True(t, openedWallet.ShuttingDown(), "unloaded wallet was restarted during shutdown")
	_, stillLoaded := loader.LoadedWallet()
	require.False(t, stillLoaded)

	// Exercise the closed-gate fast path directly because beforeReconnectRestart
	// only runs when restartGate is still open.
	beforeReconnectRestart = func() { t.Fatal("startWallet bypassed closed restartGate") }
	require.False(t, gate.startWallet(t.Context(), openedWallet))
	require.True(t, openedWallet.ShuttingDown())
}
