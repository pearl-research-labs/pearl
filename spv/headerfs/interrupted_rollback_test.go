package headerfs

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// The stores keep headers in a flat file and their heights in a database index. Headers are added to the file first
// and removed from the index first, so a process that stops between the two steps leaves the file ahead, which the
// stores repair when opened. These tests cover that order, and a store whose index is ahead of its file, as a
// rollback that truncated the file first could leave it.

// failingTruncateFile is a header file that cannot be truncated.
type failingTruncateFile struct {
	File
}

var errTruncate = errors.New("truncate failed")

func (failingTruncateFile) Truncate(int64) error {
	return errTruncate
}

// newTestIndexDB returns an empty database in dir.
func newTestIndexDB(t *testing.T, dir string) walletdb.DB {
	t.Helper()

	db, err := walletdb.Create("bdb", filepath.Join(dir, "test.db"), true, 10*time.Second, false)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })

	return db
}

// openBlockHeaders opens the block header store of dir, as a start of the process does.
func openBlockHeaders(t *testing.T, dir string, db walletdb.DB) *blockHeaderStore {
	t.Helper()

	store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
	require.NoError(t, err)
	bhs := store.(*blockHeaderStore)
	t.Cleanup(func() { _ = bhs.file.Close() })

	return bhs
}

// openFilterHeaders opens the filter header store of dir, as a start of the process does.
func openFilterHeaders(t *testing.T, dir string, db walletdb.DB) *filterHeaderStore {
	t.Helper()

	store, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
	require.NoError(t, err)
	fhs := store.(*filterHeaderStore)
	t.Cleanup(func() { _ = fhs.file.Close() })

	return fhs
}

func fileSize(t *testing.T, f File) int64 {
	t.Helper()

	info, err := f.Stat()
	require.NoError(t, err)

	return info.Size()
}

// TestBlockHeaderStoreIndexAhead opens a block header store whose index holds more headers than its file. The index
// must come back to the file's tip, forget the headers above it, and take new headers.
func TestBlockHeaderStoreIndexAhead(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		missing uint32
		// filterTip is the height of the header the filter header tip names, or 0 to leave it at the genesis.
		filterTip uint32
	}{
		{name: "one header", missing: 1},
		{name: "three headers", missing: 3},
		{name: "the filter tip names a missing header", missing: 2, filterTip: 10},
		{name: "the filter tip names a kept header", missing: 2, filterTip: 7},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			dir := t.TempDir()
			db := newTestIndexDB(t, dir)
			bhs := openBlockHeaders(t, dir, db)

			headers := createTestBlockHeaderChain(10)
			require.NoError(t, bhs.WriteHeaders(headers...))
			if test.filterTip != 0 {
				tip := headers[test.filterTip-1].BlockHash()
				require.NoError(t, walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
					return tx.ReadWriteBucket(indexBucket).Put(regFilterTip, tip[:])
				}))
			}

			// The file loses its last headers and the index keeps them.
			require.NoError(t, bhs.truncateHeaders(test.missing, Block))

			bhs = openBlockHeaders(t, dir, db)

			wantHeight := 10 - test.missing
			tip, height, err := bhs.ChainTip()
			require.NoError(t, err)
			require.Equal(t, wantHeight, height)
			require.Equal(t, headers[wantHeight-1].BlockHash(), tip.BlockHash())
			require.Equal(t, int64(wantHeight+1)*BlockHeaderSize, fileSize(t, bhs.file))

			for _, header := range headers {
				hash := header.BlockHash()
				if header.Height > wantHeight {
					_, err := bhs.heightFromHash(&hash)
					require.Error(t, err, "the index still knows the header at height %d", header.Height)
					continue
				}
				_, got, err := bhs.FetchHeader(&hash)
				require.NoError(t, err, "height %d", header.Height)
				require.Equal(t, header.Height, got)
			}

			// The filter header tip still names a header the index knows.
			if test.filterTip != 0 {
				fhIndex, err := newHeaderIndex(db, RegularFilter)
				require.NoError(t, err)
				filterTip, filterHeight, err := fhIndex.chainTip()
				require.NoError(t, err)
				if test.filterTip > wantHeight {
					require.Equal(t, wantHeight, filterHeight)
					require.Equal(t, headers[wantHeight-1].BlockHash(), *filterTip)
				} else {
					require.Equal(t, test.filterTip, filterHeight)
				}
			}

			// The headers that follow can be written again, and the store opens again.
			require.NoError(t, bhs.WriteHeaders(headers[wantHeight:]...))
			bhs = openBlockHeaders(t, dir, db)
			_, height, err = bhs.ChainTip()
			require.NoError(t, err)
			require.Equal(t, uint32(10), height)
		})
	}
}

// TestRollbackBlockHeadersIndexFirst fails the truncation of the header file during a rollback. The index must
// already hold the new tip, so that the next open finds the file ahead and truncates it.
func TestRollbackBlockHeadersIndexFirst(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	db := newTestIndexDB(t, dir)
	bhs := openBlockHeaders(t, dir, db)

	headers := createTestBlockHeaderChain(10)
	require.NoError(t, bhs.WriteHeaders(headers...))

	bhs.file = failingTruncateFile{bhs.file}
	_, err := bhs.RollbackBlockHeaders(2)
	require.ErrorIs(t, err, errTruncate)

	_, height, err := bhs.chainTip()
	require.NoError(t, err)
	require.Equal(t, uint32(8), height, "the index is rolled back before the file")

	bhs = openBlockHeaders(t, dir, db)
	tip, height, err := bhs.ChainTip()
	require.NoError(t, err)
	require.Equal(t, uint32(8), height)
	require.Equal(t, headers[7].BlockHash(), tip.BlockHash())
	require.Equal(t, int64(9)*BlockHeaderSize, fileSize(t, bhs.file))
}

// preloadBlockIndex records the block hashes of the filter headers in the index, as the block header store does
// before filter headers are written.
func preloadBlockIndex(t *testing.T, db walletdb.DB, headers []FilterHeader) {
	t.Helper()

	require.NoError(t, walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		rootBucket := tx.ReadWriteBucket(indexBucket)
		for _, header := range headers {
			err := putHeaderEntry(rootBucket, headerEntry{hash: header.HeaderHash, height: header.Height})
			if err != nil {
				return err
			}
		}

		return nil
	}))
}

// TestFilterHeaderStoreIndexAhead opens a filter header store whose index tip is above the end of its file. The
// store must open, starting again from the genesis block, and take the headers again.
func TestFilterHeaderStoreIndexAhead(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	db := newTestIndexDB(t, dir)
	// The block header store records the genesis block, which the filter header tip of a new store names.
	openBlockHeaders(t, dir, db)
	fhs := openFilterHeaders(t, dir, db)

	headers := createTestFilterHeaderChain(10)
	preloadBlockIndex(t, db, headers)
	require.NoError(t, fhs.WriteHeaders(headers...))

	// The file loses its last headers and the index keeps its tip.
	require.NoError(t, fhs.truncateHeaders(2, RegularFilter))

	fhs = openFilterHeaders(t, dir, db)
	_, height, err := fhs.ChainTip()
	require.NoError(t, err)
	require.Equal(t, uint32(0), height)
	require.Equal(t, int64(chainhash.HashSize), fileSize(t, fhs.file))

	require.NoError(t, fhs.WriteHeaders(headers...))
	fhs = openFilterHeaders(t, dir, db)
	tip, height, err := fhs.ChainTip()
	require.NoError(t, err)
	require.Equal(t, uint32(10), height)
	require.Equal(t, headers[9].FilterHash, *tip)
}

// TestRollbackLastBlockIndexFirst fails the truncation of the filter header file during a rollback. The index must
// already hold the new tip, so that the next open finds the file ahead and truncates it.
func TestRollbackLastBlockIndexFirst(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	db := newTestIndexDB(t, dir)
	// The block header store records the genesis block, which the filter header tip of a new store names.
	openBlockHeaders(t, dir, db)
	fhs := openFilterHeaders(t, dir, db)

	headers := createTestFilterHeaderChain(10)
	preloadBlockIndex(t, db, headers)
	require.NoError(t, fhs.WriteHeaders(headers...))

	fhs.file = failingTruncateFile{fhs.file}
	_, err := fhs.RollbackLastBlock(&headers[8].HeaderHash)
	require.ErrorIs(t, err, errTruncate)

	fhs = openFilterHeaders(t, dir, db)
	tip, height, err := fhs.ChainTip()
	require.NoError(t, err)
	require.Equal(t, uint32(9), height)
	require.Equal(t, headers[8].FilterHash, *tip)
	require.Equal(t, int64(10)*chainhash.HashSize, fileSize(t, fhs.file))
}

// TestHeaderStoresOpenAfterEveryRollback keeps the existing behaviour in view: a completed rollback leaves stores
// that open at the new tip.
func TestHeaderStoresOpenAfterEveryRollback(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	db := newTestIndexDB(t, dir)
	bhs := openBlockHeaders(t, dir, db)

	headers := createTestBlockHeaderChain(10)
	require.NoError(t, bhs.WriteHeaders(headers...))
	for want := uint32(9); want >= 7; want-- {
		stamp, err := bhs.RollbackBlockHeaders(1)
		require.NoError(t, err)
		require.Equal(t, int32(want), stamp.Height)

		reopened := openBlockHeaders(t, dir, db)
		_, height, err := reopened.ChainTip()
		require.NoError(t, err)
		require.Equal(t, want, height)
		require.Equal(t, int64(want+1)*BlockHeaderSize, fileSize(t, reopened.file))
	}
	require.NoFileExists(t, filepath.Join(dir, "reg_filter_headers.bin"))
	_, err := os.Stat(filepath.Join(dir, "block_headers.bin"))
	require.NoError(t, err)
}

func TestPartialHeaderWrites(t *testing.T) {
	dir := t.TempDir()
	db := newTestIndexDB(t, dir)
	blocks := openBlockHeaders(t, dir, db)
	headers := createTestBlockHeaderChain(10)
	require.NoError(t, blocks.WriteHeaders(headers...))
	require.NoError(t, blocks.file.Truncate(fileSize(t, blocks.file)-BlockHeaderSize/2))
	require.NoError(t, blocks.file.Close())
	blocks = openBlockHeaders(t, dir, db)
	require.NoError(t, blocks.WriteHeaders(headers[9]))
	h, err := blocks.FetchHeaderByHeight(10)
	require.NoError(t, err)
	require.Equal(t, headers[9].BlockHash(), h.BlockHash())

	// Even a partial genesis must reopen at zero with no stale index.
	require.NoError(t, blocks.file.Truncate(1))
	require.NoError(t, blocks.file.Close())
	blocks = openBlockHeaders(t, dir, db)
	require.Equal(t, int64(BlockHeaderSize), fileSize(t, blocks.file))
	hash := h.BlockHash()
	_, err = blocks.heightFromHash(&hash)
	require.ErrorIs(t, err, ErrHashNotFound)

	filters := openFilterHeaders(t, dir, db)
	for _, size := range []int64{1, RegularFilterHeaderSize + 3} {
		require.NoError(t, filters.file.Truncate(size))
		require.NoError(t, filters.file.Close())
		filters = openFilterHeaders(t, dir, db)
		require.Equal(t, int64(RegularFilterHeaderSize), fileSize(t, filters.file))
	}
}
