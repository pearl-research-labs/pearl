package neutrino

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/spv/headerfs"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func testChainServiceConfig(t *testing.T) Config {
	t.Helper()

	dir := t.TempDir()
	db, err := walletdb.Create("bdb", filepath.Join(dir, "neutrino.db"), true, 10*time.Second, false)
	require.NoError(t, err)
	t.Cleanup(func() { assert.NoError(t, db.Close()) })

	return Config{DataDir: dir, Database: db, ChainParams: chaincfg.SimNetParams}
}

// openHeaderFiles lists the header files in dir held open by this process on Linux.
func openHeaderFiles(t *testing.T, dir string) []string {
	t.Helper()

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
		if filepath.Dir(target) == resolvedDir && filepath.Ext(target) == ".bin" {
			open = append(open, filepath.Base(target))
		}
	}

	return open
}

// assertHeaderFilesReleased checks OS-specific handle release guarantees:
// /proc/self/fd on Linux and os.Rename (which fails with sharing violation if a
// handle is still open) on Windows.
func assertHeaderFilesReleased(t *testing.T, dir string) {
	t.Helper()

	switch runtime.GOOS {
	case "linux":
		require.Empty(t, openHeaderFiles(t, dir))
	case "windows":
		for _, name := range []string{headerfs.BlockHeadersFileName, headerfs.RegFilterHeadersFileName} {
			path := filepath.Join(dir, name)
			moved := path + ".moved"
			require.NoError(t, os.Rename(path, moved))
			require.NoError(t, os.Rename(moved, path))
		}
	}
}

// TestChainServiceReleasesHeaderFiles verifies that header files are closed
// when ChainService stops or fails during initialization.
func TestChainServiceReleasesHeaderFiles(t *testing.T) {
	cfg := testChainServiceConfig(t)

	cs, err := NewChainService(cfg)
	require.NoError(t, err)
	require.NoError(t, cs.Start(t.Context()))
	if runtime.GOOS == "linux" {
		require.Len(t, openHeaderFiles(t, cfg.DataDir), 2)
	}
	require.NoError(t, cs.Stop())
	assertHeaderFilesReleased(t, cfg.DataDir)

	// Post-stop reads must observe closed files on every OS.
	_, err = cs.BlockHeaders.FetchHeaderByHeight(0)
	require.ErrorContains(t, err, os.ErrClosed.Error())
	_, err = cs.RegFilterHeaders.FetchHeaderByHeight(0)
	require.ErrorContains(t, err, os.ErrClosed.Error())

	// Corrupting the filter tip makes NewFilterHeaderStore fail after
	// NewBlockHeaderStore already opened block_headers.bin.
	err = walletdb.Update(cfg.Database, func(tx walletdb.ReadWriteTx) error {
		return tx.ReadWriteBucket([]byte("header-index")).Put([]byte("regular"), []byte{0x01})
	})
	require.NoError(t, err)

	_, err = NewChainService(cfg)
	require.ErrorIs(t, err, headerfs.ErrHeaderStoreCorrupt)
	assertHeaderFilesReleased(t, cfg.DataDir)
}

// TestChainServiceStopWithoutStart ensures stopping a ChainService that was
// never started returns promptly and releases its header files instead of
// hanging in UtxoScanner.Stop.
func TestChainServiceStopWithoutStart(t *testing.T) {
	for _, tc := range []struct {
		name         string
		connectPeers []string
	}{
		{name: "no peers"},
		{name: "with permanent peer", connectPeers: []string{"127.0.0.1:1"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := testChainServiceConfig(t)
			cfg.ConnectPeers = tc.connectPeers

			cs, err := NewChainService(cfg)
			require.NoError(t, err)

			stopped := make(chan error, 1)
			go func() { stopped <- cs.Stop() }()

			select {
			case err := <-stopped:
				require.NoError(t, err)
			case <-time.After(5 * time.Second):
				t.Fatal("Stop hung on a ChainService that was never started")
			}

			assertHeaderFilesReleased(t, cfg.DataDir)
			_, err = cs.BlockHeaders.FetchHeaderByHeight(0)
			require.ErrorContains(t, err, os.ErrClosed.Error())
			_, err = cs.RegFilterHeaders.FetchHeaderByHeight(0)
			require.ErrorContains(t, err, os.ErrClosed.Error())
		})
	}
}

type failingCloseBlockStore struct {
	headerfs.BlockHeaderStore
	closeErr error
}

func (f *failingCloseBlockStore) Close() error {
	if closer, ok := f.BlockHeaderStore.(io.Closer); ok {
		_ = closer.Close()
	}
	return f.closeErr
}

// TestChainServiceStopReportsCloseError ensures ChainService.Stop surfaces
// errors from closing its header stores instead of discarding them.
func TestChainServiceStopReportsCloseError(t *testing.T) {
	cfg := testChainServiceConfig(t)

	cs, err := NewChainService(cfg)
	require.NoError(t, err)
	require.NoError(t, cs.Start(t.Context()))

	closeErr := errors.New("close block headers failed")
	cs.BlockHeaders = &failingCloseBlockStore{
		BlockHeaderStore: cs.BlockHeaders,
		closeErr:         closeErr,
	}

	err = cs.Stop()
	require.ErrorIs(t, err, closeErr)
}

// TestChainServiceStartsWithShortHeaderFiles covers header files that lost
// their tails by different amounts while the database kept the full chain.
func TestChainServiceStartsWithShortHeaderFiles(t *testing.T) {
	const (
		numHeaders = 10
		lostBlocks = 3
	)
	cfg := testChainServiceConfig(t)

	blockStore, err := headerfs.NewBlockHeaderStore(cfg.DataDir, cfg.Database, &cfg.ChainParams)
	require.NoError(t, err)
	filterStore, err := headerfs.NewFilterHeaderStore(
		cfg.DataDir, cfg.Database, headerfs.RegularFilter, &cfg.ChainParams, nil,
	)
	require.NoError(t, err)

	prev := cfg.ChainParams.GenesisBlock.BlockHeader()
	var (
		blocks  []headerfs.BlockHeader
		filters []headerfs.FilterHeader
	)
	for i := uint32(1); i <= numHeaders; i++ {
		header := &wire.BlockHeader{Bits: i, Timestamp: prev.Timestamp.Add(time.Minute), PrevBlock: prev.BlockHash()}
		blocks = append(blocks, headerfs.BlockHeader{BlockHeader: header, Height: i})
		filters = append(filters, headerfs.FilterHeader{
			HeaderHash: header.BlockHash(),
			FilterHash: chainhash.HashH(header.PrevBlock[:]),
			Height:     i,
		})
		prev = header
	}
	require.NoError(t, blockStore.WriteHeaders(blocks...))
	require.NoError(t, filterStore.WriteHeaders(filters...))
	require.NoError(t, blockStore.(io.Closer).Close())
	require.NoError(t, filterStore.(io.Closer).Close())

	for name, lost := range map[string]int64{
		headerfs.BlockHeadersFileName:     lostBlocks * headerfs.BlockHeaderSize,
		headerfs.RegFilterHeadersFileName: headerfs.RegularFilterHeaderSize,
	} {
		path := filepath.Join(cfg.DataDir, name)
		info, err := os.Stat(path)
		require.NoError(t, err)
		require.NoError(t, os.Truncate(path, info.Size()-lost))
	}

	cs, err := NewChainService(cfg)
	require.NoError(t, err)
	require.NoError(t, cs.Start(t.Context()))
	t.Cleanup(func() { assert.NoError(t, cs.Stop()) })

	// Filter headers must be clamped to the surviving block header height.
	wantHeight := uint32(numHeaders - lostBlocks)
	best, err := cs.BestBlock()
	require.NoError(t, err)
	require.EqualValues(t, wantHeight, best.Height)

	filterTip, filterHeight, err := cs.RegFilterHeaders.ChainTip()
	require.NoError(t, err)
	require.Equal(t, wantHeight, filterHeight)
	require.Equal(t, filters[wantHeight-1].FilterHash, *filterTip)

	filterInfo, err := os.Stat(filepath.Join(cfg.DataDir, headerfs.RegFilterHeadersFileName))
	require.NoError(t, err)
	require.EqualValues(t, (wantHeight+1)*headerfs.RegularFilterHeaderSize, filterInfo.Size())
}
