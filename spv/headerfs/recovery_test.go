package headerfs

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

type truncateMode struct {
	name           string
	truncateByPath bool
}

var truncateModes = []truncateMode{
	{name: "direct", truncateByPath: false},
	{name: "reopen", truncateByPath: true},
}

// injectTruncateFault causes truncation to fail whenever shouldFail returns
// true on both the direct ftruncate route and the Windows close/truncate/reopen
// route, falling back to real truncation once shouldFail clears.
func injectTruncateFault(hf *headerFile, mode truncateMode,
	shouldFail func() bool, faultErr error) {

	hf.truncateByPath = mode.truncateByPath
	hf.truncatePath = func(path string, size int64) error {
		if shouldFail() {
			return faultErr
		}
		return os.Truncate(path, size)
	}

	if mode.truncateByPath {
		return
	}

	if mf, ok := hf.file.(*mockFile); ok {
		orig := mf.File
		mf.truncFn = func(size int64, _ string) error {
			if shouldFail() {
				return faultErr
			}
			return orig.Truncate(size)
		}
		return
	}

	orig := hf.file.(*os.File)
	hf.file = &mockFile{
		File: orig,
		truncFn: func(size int64, _ string) error {
			if shouldFail() {
				return faultErr
			}
			return orig.Truncate(size)
		},
	}
}

// TestInjectTruncateFaultCoversReopenRoute verifies that fault injection arms
// truncateReopen even in direct mode, matching Windows where runtime.GOOS
// routes truncateToSize through truncateReopen regardless of truncateByPath.
func TestInjectTruncateFaultCoversReopenRoute(t *testing.T) {
	t.Parallel()

	path := filepath.Join(t.TempDir(), "headers.bin")
	require.NoError(t, os.WriteFile(path, make([]byte, 2*BlockHeaderSize), 0o644))

	f, err := os.OpenFile(path, os.O_RDWR|os.O_APPEND, 0o644)
	require.NoError(t, err)
	h := &headerStore{
		headerFile:  &headerFile{file: f},
		headerIndex: &headerIndex{indexType: Block},
	}
	t.Cleanup(func() { _ = h.Close() })

	injectTruncateFault(h.headerFile, truncateModes[0], func() bool { return true }, errInjected)
	require.ErrorIs(t, h.truncateReopen(BlockHeaderSize), errInjected)
	requireFileLen(t, path, 1, BlockHeaderSize)
}

// errInjected is the error returned by the fault injecting test doubles.
var errInjected = errors.New("injected fault")

// faultyDB wraps a walletdb.DB and fails Update transactions while failUpdates
// is set or View transactions while failViews is set, letting tests inject DB
// errors at exact points.
type faultyDB struct {
	walletdb.DB

	failUpdates bool
	failViews   bool
}

// Update implements walletdb.DB, failing if failUpdates is set.
func (f *faultyDB) Update(fn func(tx walletdb.ReadWriteTx) error,
	reset func()) error {

	if f.failUpdates {
		return errInjected
	}

	return f.DB.Update(fn, reset)
}

// View implements walletdb.DB, failing if failViews is set.
func (f *faultyDB) View(fn func(tx walletdb.ReadTx) error,
	reset func()) error {

	if f.failViews {
		return errInjected
	}

	return f.DB.View(fn, reset)
}

// newFaultyDB creates a new bdb instance in dir wrapped in a faultyDB.
func newFaultyDB(t *testing.T, dir string) *faultyDB {
	t.Helper()

	db, err := walletdb.Create(
		"bdb", filepath.Join(dir, "test.db"), true, time.Second*10,
		false,
	)
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })

	return &faultyDB{DB: db}
}

// newFilterStoreWithChain creates a block header store holding three headers
// and a filter header store alongside it in dir, and returns the filter store
// together with a matching chain of three filter headers. The filter index
// resolves heights through the block header index, so both are required.
func newFilterStoreWithChain(t *testing.T, dir string,
	db walletdb.DB) (*filterHeaderStore, []FilterHeader) {

	t.Helper()

	blockStore, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
	require.NoError(t, err)
	t.Cleanup(func() { _ = blockStore.(*blockHeaderStore).Close() })
	blocks := createTestBlockHeaderChain(3)
	require.NoError(t, blockStore.WriteHeaders(blocks...))

	store, err := NewFilterHeaderStore(
		dir, db, RegularFilter, &chaincfg.SimNetParams, nil,
	)
	require.NoError(t, err)
	t.Cleanup(func() { _ = store.(*filterHeaderStore).Close() })

	chain := createTestFilterHeaderChain(3)
	for i := range chain {
		chain[i].HeaderHash = blocks[i].BlockHash()
	}

	return store.(*filterHeaderStore), chain
}

// requireFileLen asserts that the flat file at path has exactly the length
// required to hold the headers up to and including the index tip.
func requireFileLen(t *testing.T, path string, tipHeight uint32,
	recordSize int64) {

	t.Helper()

	info, err := os.Stat(path)
	require.NoError(t, err)
	require.Equal(t, (int64(tipHeight)+1)*recordSize, info.Size())
}

// TestAppendRawPartialWriteAfterReopen asserts that a partial write on a file
// freshly opened with O_APPEND, where the file offset is still zero, only
// removes the partially written bytes rather than the entire file.
func TestAppendRawPartialWriteAfterReopen(t *testing.T) {
	t.Parallel()

	for _, mode := range truncateModes {
		t.Run(mode.name, func(t *testing.T) {
			t.Parallel()

			path := filepath.Join(t.TempDir(), "headers.bin")
			existing := make([]byte, 3*BlockHeaderSize)
			require.NoError(t, os.WriteFile(path, existing, 0644))

			file, err := os.OpenFile(path, os.O_RDWR|os.O_APPEND, 0644)
			require.NoError(t, err)

			// Write half of the record to the real file, then fail.
			mock := &mockFile{
				File: file,
				writeFn: func(p []byte, f File) (int, error) {
					n, _ := f.Write(p[:len(p)/2])
					return n, errInjected
				},
			}
			h := &headerStore{
				headerFile: &headerFile{
					file:           mock,
					truncateByPath: mode.truncateByPath,
				},
				headerIndex: &headerIndex{indexType: Block},
			}
			// Close through h so a handle replaced by truncateReopen is never leaked.
			t.Cleanup(func() { _ = h.Close() })

			err = h.appendRaw(make([]byte, BlockHeaderSize))
			require.ErrorIs(t, err, errInjected)

			info, err := os.Stat(path)
			require.NoError(t, err)
			require.Equal(t, int64(len(existing)), info.Size())

			if mode.truncateByPath {
				require.NotSame(t, mock, h.file)
			}
			require.NoError(t, h.Close())
			_, err = h.file.Stat()
			require.ErrorIs(t, err, os.ErrClosed)
		})
	}
}

// TestWriteHeadersIndexFailure asserts that if the index write fails after the
// flat file was written and synced, no orphan bytes are left in the flat file,
// both before and after a reopen.
func TestWriteHeadersIndexFailure(t *testing.T) {
	t.Parallel()

	for _, mode := range truncateModes {
		t.Run("block/"+mode.name, func(t *testing.T) {
			t.Parallel()

			dir := t.TempDir()
			db := newFaultyDB(t, dir)
			store, err := NewBlockHeaderStore(
				dir, db, &chaincfg.SimNetParams,
			)
			require.NoError(t, err)
			bhs := store.(*blockHeaderStore)
			bhs.truncateByPath = mode.truncateByPath
			t.Cleanup(func() { _ = bhs.Close() })

			chain := createTestBlockHeaderChain(3)
			require.NoError(t, bhs.WriteHeaders(chain[:2]...))

			db.failUpdates = true
			err = bhs.WriteHeaders(chain[2])
			require.ErrorContains(t, err, "failed to add block headers to db")
			db.failUpdates = false

			path := filepath.Join(dir, BlockHeadersFileName)
			requireFileLen(t, path, 2, BlockHeaderSize)
			require.NoError(t, bhs.Close())

			reopened, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
			require.NoError(t, err)
			t.Cleanup(func() { _ = reopened.(*blockHeaderStore).Close() })
			requireFileLen(t, path, 2, BlockHeaderSize)
		})

		t.Run("filter/"+mode.name, func(t *testing.T) {
			t.Parallel()

			dir := t.TempDir()
			db := newFaultyDB(t, dir)
			fhs, chain := newFilterStoreWithChain(t, dir, db)
			fhs.truncateByPath = mode.truncateByPath
			require.NoError(t, fhs.WriteHeaders(chain[:2]...))

			db.failUpdates = true
			err := fhs.WriteHeaders(chain[2])
			require.ErrorContains(t, err, "failed to add filter headers to db")
			db.failUpdates = false

			path := filepath.Join(dir, RegFilterHeadersFileName)
			requireFileLen(t, path, 2, RegularFilterHeaderSize)
			require.NoError(t, fhs.Close())

			reopened, err := NewFilterHeaderStore(
				dir, db, RegularFilter, &chaincfg.SimNetParams, nil,
			)
			require.NoError(t, err)
			t.Cleanup(func() { _ = reopened.(*filterHeaderStore).Close() })
			requireFileLen(t, path, 2, RegularFilterHeaderSize)
		})
	}
}

// TestRollbackIndexFailure asserts that if the index update during a rollback
// fails, the flat file isn't truncated, so the file never ends up shorter than
// the index tip.
func TestRollbackIndexFailure(t *testing.T) {
	t.Parallel()

	t.Run("block", func(t *testing.T) {
		dir := t.TempDir()
		db := newFaultyDB(t, dir)
		store, err := NewBlockHeaderStore(
			dir, db, &chaincfg.SimNetParams,
		)
		require.NoError(t, err)
		bhs := store.(*blockHeaderStore)
		t.Cleanup(func() { _ = bhs.Close() })
		require.NoError(t, bhs.WriteHeaders(
			createTestBlockHeaderChain(3)...,
		))

		db.failUpdates = true
		_, err = bhs.RollbackBlockHeaders(2)
		require.Error(t, err)
		db.failUpdates = false

		path := filepath.Join(dir, "block_headers.bin")
		_, tip, err := bhs.ChainTip()
		require.NoError(t, err)
		requireFileLen(t, path, tip, BlockHeaderSize)
		require.NoError(t, bhs.Close())

		reopened, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		t.Cleanup(func() { _ = reopened.(*blockHeaderStore).Close() })
		requireFileLen(t, path, tip, BlockHeaderSize)
	})

	t.Run("filter", func(t *testing.T) {
		dir := t.TempDir()
		db := newFaultyDB(t, dir)
		fhs, chain := newFilterStoreWithChain(t, dir, db)
		require.NoError(t, fhs.WriteHeaders(chain...))

		db.failUpdates = true
		_, err := fhs.RollbackLastBlock(&chain[1].HeaderHash)
		require.Error(t, err)
		db.failUpdates = false

		path := filepath.Join(dir, "reg_filter_headers.bin")
		_, tip, err := fhs.ChainTip()
		require.NoError(t, err)
		requireFileLen(t, path, tip, RegularFilterHeaderSize)
		require.NoError(t, fhs.Close())

		reopened, err := NewFilterHeaderStore(
			dir, db, RegularFilter, &chaincfg.SimNetParams, nil,
		)
		require.NoError(t, err)
		t.Cleanup(func() { _ = reopened.(*filterHeaderStore).Close() })
		requireFileLen(t, path, tip, RegularFilterHeaderSize)
	})
}

// TestReopenReconcilesFile asserts that on startup, a trailing partial record
// is truncated away, and that a file shorter than the index tip is reconciled
// in place by rolling the index back to the surviving header.
func TestReopenReconcilesFile(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	db := newFaultyDB(t, dir)
	store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
	require.NoError(t, err)
	t.Cleanup(func() { _ = store.(*blockHeaderStore).Close() })
	require.NoError(t, store.WriteHeaders(createTestBlockHeaderChain(3)...))

	path := filepath.Join(dir, "block_headers.bin")
	_, tip, err := store.ChainTip()
	require.NoError(t, err)
	require.NoError(t, store.(*blockHeaderStore).Close())

	// Simulate a crash in the middle of a write by leaving a partial
	// record at the end of the file.
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0644)
	require.NoError(t, err)
	_, err = f.Write(make([]byte, BlockHeaderSize/2))
	require.NoError(t, err)
	require.NoError(t, f.Close())

	trimmed, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
	require.NoError(t, err)
	require.NoError(t, trimmed.(*blockHeaderStore).Close())
	requireFileLen(t, path, tip, BlockHeaderSize)

	// Now cut the file short of the index tip; Pearl recovers in place by
	// rolling the index back to the surviving header.
	require.NoError(t, os.Truncate(path, int64(tip)*BlockHeaderSize))
	reopened, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
	require.NoError(t, err)
	t.Cleanup(func() { _ = reopened.(*blockHeaderStore).Close() })
	_, gotTip, err := reopened.ChainTip()
	require.NoError(t, err)
	require.Equal(t, tip-1, gotTip)
	requireFileLen(t, path, tip-1, BlockHeaderSize)
}

// TestRollbackCrashInterleavings proves crash safety when rollback fails
// between committing the index update and truncating the flat file, leaving
// file > index so reopening trims the unindexed tail cleanly. Index-update
// failure before truncation is covered by TestRollbackIndexFailure.
func TestRollbackCrashInterleavings(t *testing.T) {
	t.Parallel()

	for _, mode := range truncateModes {
		t.Run("block/fail_between_index_and_truncate/"+mode.name, func(t *testing.T) {
			t.Parallel()

			dir := t.TempDir()
			db := newFaultyDB(t, dir)
			store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
			require.NoError(t, err)
			bhs := store.(*blockHeaderStore)
			t.Cleanup(func() { _ = bhs.Close() })

			chain := createTestBlockHeaderChain(4)
			require.NoError(t, bhs.WriteHeaders(chain[:3]...))

			// Fail the file truncate that runs after truncateIndices commits.
			injectTruncateFault(bhs.headerFile, mode, func() bool { return true }, errInjected)

			_, err = bhs.RollbackBlockHeaders(2)
			require.ErrorIs(t, err, errInjected)

			// Index is already at height 1 while the file still holds height 3.
			_, tip, err := bhs.chainTip()
			require.NoError(t, err)
			require.EqualValues(t, 1, tip)
			path := filepath.Join(dir, BlockHeadersFileName)
			requireFileLen(t, path, 3, BlockHeaderSize)

			require.NoError(t, bhs.Close())

			// Reopening must trim the unindexed tail back to height 1 cleanly.
			reopened, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
			require.NoError(t, err)
			reopenedBHS := reopened.(*blockHeaderStore)
			t.Cleanup(func() { _ = reopenedBHS.Close() })

			tipHdr, gotTip, err := reopened.ChainTip()
			require.NoError(t, err)
			require.EqualValues(t, 1, gotTip)
			require.Equal(t, chain[0].BlockHash(), tipHdr.BlockHash())
			requireFileLen(t, path, 1, BlockHeaderSize)
			require.NoError(t, reopenedBHS.CheckConnectivity())

			// Appending from the recovered tip must succeed.
			require.NoError(t, reopened.WriteHeaders(chain[1:]...))
			_, gotTip, err = reopened.ChainTip()
			require.NoError(t, err)
			require.EqualValues(t, 4, gotTip)
			require.NoError(t, reopenedBHS.CheckConnectivity())
		})

		t.Run("filter/fail_between_index_and_truncate/"+mode.name, func(t *testing.T) {
			t.Parallel()

			dir := t.TempDir()
			db := newFaultyDB(t, dir)
			fhs, chain := newFilterStoreWithChain(t, dir, db)
			require.NoError(t, fhs.WriteHeaders(chain...))

			injectTruncateFault(fhs.headerFile, mode, func() bool { return true }, errInjected)

			_, err := fhs.RollbackLastBlock(&chain[1].HeaderHash)
			require.ErrorIs(t, err, errInjected)

			// Index moved back to height 2 while the file still holds height 3.
			_, tip, err := fhs.chainTip()
			require.NoError(t, err)
			require.EqualValues(t, 2, tip)
			path := filepath.Join(dir, RegFilterHeadersFileName)
			requireFileLen(t, path, 3, RegularFilterHeaderSize)

			require.NoError(t, fhs.Close())

			reopened, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
			require.NoError(t, err)
			t.Cleanup(func() { _ = reopened.(*filterHeaderStore).Close() })

			tipHash, gotTip, err := reopened.ChainTip()
			require.NoError(t, err)
			require.EqualValues(t, 2, gotTip)
			require.Equal(t, chain[1].FilterHash, *tipHash)
			requireFileLen(t, path, 2, RegularFilterHeaderSize)

			require.NoError(t, reopened.WriteHeaders(chain[2]))
			tipHash, gotTip, err = reopened.ChainTip()
			require.NoError(t, err)
			require.EqualValues(t, 3, gotTip)
			require.Equal(t, chain[2].FilterHash, *tipHash)
		})
	}
}

// TestWriteHeadersCrashBetweenFileAndIndex proves that if a crash occurs after
// appending and syncing the flat file (leaving rollback truncation unrun) and
// before the index commits, reopening trims the orphaned headers cleanly.
func TestWriteHeadersCrashBetweenFileAndIndex(t *testing.T) {
	t.Parallel()

	for _, mode := range truncateModes {
		t.Run("block/"+mode.name, func(t *testing.T) {
			t.Parallel()

			dir := t.TempDir()
			db := newFaultyDB(t, dir)
			store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
			require.NoError(t, err)
			bhs := store.(*blockHeaderStore)
			t.Cleanup(func() { _ = bhs.Close() })

			chain := createTestBlockHeaderChain(3)
			require.NoError(t, bhs.WriteHeaders(chain[:2]...))

			injectTruncateFault(bhs.headerFile, mode, func() bool { return true }, errInjected)
			db.failUpdates = true
			require.Error(t, bhs.WriteHeaders(chain[2]))
			db.failUpdates = false

			path := filepath.Join(dir, BlockHeadersFileName)
			requireFileLen(t, path, 3, BlockHeaderSize)
			require.NoError(t, bhs.Close())

			reopened, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
			require.NoError(t, err)
			t.Cleanup(func() { _ = reopened.(*blockHeaderStore).Close() })

			_, tip, err := reopened.ChainTip()
			require.NoError(t, err)
			require.EqualValues(t, 2, tip)
			requireFileLen(t, path, 2, BlockHeaderSize)
		})

		t.Run("filter/"+mode.name, func(t *testing.T) {
			t.Parallel()

			dir := t.TempDir()
			db := newFaultyDB(t, dir)
			fhs, chain := newFilterStoreWithChain(t, dir, db)
			require.NoError(t, fhs.WriteHeaders(chain[:2]...))

			injectTruncateFault(fhs.headerFile, mode, func() bool { return true }, errInjected)
			db.failUpdates = true
			require.Error(t, fhs.WriteHeaders(chain[2]))
			db.failUpdates = false

			path := filepath.Join(dir, RegFilterHeadersFileName)
			requireFileLen(t, path, 3, RegularFilterHeaderSize)
			require.NoError(t, fhs.Close())

			reopened, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
			require.NoError(t, err)
			t.Cleanup(func() { _ = reopened.(*filterHeaderStore).Close() })

			_, tip, err := reopened.ChainTip()
			require.NoError(t, err)
			require.EqualValues(t, 2, tip)
			requireFileLen(t, path, 2, RegularFilterHeaderSize)
		})
	}
}

// TestWriteHeadersRetryAfterFailedRollbackTruncate verifies that when rollback
// truncation fails, subsequent retries (such as blockManager retrying
// WriteHeaders without restarting) never append past misaligned bytes, keep
// indexed reads safe, and realign the file once truncation succeeds again.
func TestWriteHeadersRetryAfterFailedRollbackTruncate(t *testing.T) {
	t.Parallel()

	type faultKind string
	const (
		faultDBError       faultKind = "db_error"
		faultPartialWrite  faultKind = "partial_write"
		faultSyncError     faultKind = "sync_error"
		faultRollbackTrunc faultKind = "rollback_truncate"
	)

	faults := []faultKind{faultDBError, faultPartialWrite, faultSyncError, faultRollbackTrunc}

	for _, mode := range truncateModes {
		for _, kind := range faults {
			t.Run("block/"+string(kind)+"/"+mode.name, func(t *testing.T) {
				t.Parallel()

				dir := t.TempDir()
				db := newFaultyDB(t, dir)
				store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
				require.NoError(t, err)
				bhs := store.(*blockHeaderStore)
				t.Cleanup(func() { _ = bhs.Close() })

				chain := createTestBlockHeaderChain(4)
				require.NoError(t, bhs.WriteHeaders(chain[:2]...))

				path := filepath.Join(dir, BlockHeadersFileName)
				failTrunc := true
				var wantDirtySize int64

				switch kind {
				case faultDBError:
					injectTruncateFault(bhs.headerFile, mode, func() bool { return failTrunc }, errInjected)
					db.failUpdates = true
					require.Error(t, bhs.WriteHeaders(chain[2]))
					db.failUpdates = false
					wantDirtySize = 4 * BlockHeaderSize

				case faultPartialWrite:
					orig := bhs.file.(*os.File)
					failWrite := true
					bhs.file = &mockFile{
						File: orig,
						writeFn: func(p []byte, f File) (int, error) {
							if !failWrite {
								return f.Write(p)
							}
							failWrite = false
							n, _ := f.Write(p[:len(p)/2])
							return n, errInjected
						},
					}
					injectTruncateFault(bhs.headerFile, mode, func() bool { return failTrunc }, errInjected)
					require.ErrorIs(t, bhs.WriteHeaders(chain[2]), errInjected)
					wantDirtySize = 3*BlockHeaderSize + BlockHeaderSize/2

				case faultSyncError:
					orig := bhs.file.(*os.File)
					failSync := true
					bhs.file = &mockFile{
						File: orig,
						syncFn: func() error {
							if !failSync {
								return orig.Sync()
							}
							failSync = false
							return errInjected
						},
					}
					injectTruncateFault(bhs.headerFile, mode, func() bool { return failTrunc }, errInjected)
					require.ErrorIs(t, bhs.WriteHeaders(chain[2]), errInjected)
					wantDirtySize = 4 * BlockHeaderSize

				case faultRollbackTrunc:
					require.NoError(t, bhs.WriteHeaders(chain[2]))
					injectTruncateFault(bhs.headerFile, mode, func() bool { return failTrunc }, errInjected)
					_, err = bhs.RollbackBlockHeaders(1)
					require.ErrorIs(t, err, errInjected)
					wantDirtySize = 4 * BlockHeaderSize
				}

				require.Equal(t, wantDirtySize, fileSize(t, path))

				// Reads of committed heights remain safe while misaligned, and
				// uncommitted tail bytes are not exposed.
				tipHdr, tipHeight, err := bhs.ChainTip()
				require.NoError(t, err)
				require.EqualValues(t, 2, tipHeight)
				require.Equal(t, chain[1].BlockHash(), tipHdr.BlockHash())
				_, err = bhs.FetchHeaderByHeight(3)
				var notFound *ErrHeaderNotFound
				require.ErrorAs(t, err, &notFound)

				// Retrying while truncation still fails must reject without appending.
				require.ErrorIs(t, bhs.WriteHeaders(chain[2]), errInjected)
				require.Equal(t, wantDirtySize, fileSize(t, path))

				// Once the transient truncation error clears, retry repairs EOF
				// alignment and writes cleanly into slot 3.
				failTrunc = false
				require.NoError(t, bhs.WriteHeaders(chain[2]))
				requireFileLen(t, path, 3, BlockHeaderSize)
				require.NoError(t, bhs.CheckConnectivity())

				gotHdr, err := bhs.FetchHeaderByHeight(3)
				require.NoError(t, err)
				require.Equal(t, chain[2].BlockHash(), gotHdr.BlockHash())

				require.NoError(t, bhs.Close())
				reopened, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
				require.NoError(t, err)
				reopenedBHS := reopened.(*blockHeaderStore)
				t.Cleanup(func() { _ = reopenedBHS.Close() })

				tipHdr, tipHeight, err = reopened.ChainTip()
				require.NoError(t, err)
				require.EqualValues(t, 3, tipHeight)
				require.Equal(t, chain[2].BlockHash(), tipHdr.BlockHash())
				require.NoError(t, reopenedBHS.CheckConnectivity())
			})

			t.Run("filter/"+string(kind)+"/"+mode.name, func(t *testing.T) {
				t.Parallel()

				dir := t.TempDir()
				db := newFaultyDB(t, dir)
				fhs, chain := newFilterStoreWithChain(t, dir, db)
				require.NoError(t, fhs.WriteHeaders(chain[:2]...))

				path := filepath.Join(dir, RegFilterHeadersFileName)
				failTrunc := true
				var wantDirtySize int64

				switch kind {
				case faultDBError:
					injectTruncateFault(fhs.headerFile, mode, func() bool { return failTrunc }, errInjected)
					db.failUpdates = true
					require.Error(t, fhs.WriteHeaders(chain[2]))
					db.failUpdates = false
					wantDirtySize = 4 * RegularFilterHeaderSize

				case faultPartialWrite:
					orig := fhs.file.(*os.File)
					failWrite := true
					fhs.file = &mockFile{
						File: orig,
						writeFn: func(p []byte, f File) (int, error) {
							if !failWrite {
								return f.Write(p)
							}
							failWrite = false
							n, _ := f.Write(p[:len(p)/2])
							return n, errInjected
						},
					}
					injectTruncateFault(fhs.headerFile, mode, func() bool { return failTrunc }, errInjected)
					require.ErrorIs(t, fhs.WriteHeaders(chain[2]), errInjected)
					wantDirtySize = 3*RegularFilterHeaderSize + RegularFilterHeaderSize/2

				case faultSyncError:
					orig := fhs.file.(*os.File)
					failSync := true
					fhs.file = &mockFile{
						File: orig,
						syncFn: func() error {
							if !failSync {
								return orig.Sync()
							}
							failSync = false
							return errInjected
						},
					}
					injectTruncateFault(fhs.headerFile, mode, func() bool { return failTrunc }, errInjected)
					require.ErrorIs(t, fhs.WriteHeaders(chain[2]), errInjected)
					wantDirtySize = 4 * RegularFilterHeaderSize

				case faultRollbackTrunc:
					require.NoError(t, fhs.WriteHeaders(chain[2]))
					injectTruncateFault(fhs.headerFile, mode, func() bool { return failTrunc }, errInjected)
					_, err := fhs.RollbackLastBlock(&chain[1].HeaderHash)
					require.ErrorIs(t, err, errInjected)
					wantDirtySize = 4 * RegularFilterHeaderSize
				}

				require.Equal(t, wantDirtySize, fileSize(t, path))

				tipHash, tipHeight, err := fhs.ChainTip()
				require.NoError(t, err)
				require.EqualValues(t, 2, tipHeight)
				require.Equal(t, chain[1].FilterHash, *tipHash)
				_, err = fhs.FetchHeaderByHeight(3)
				var notFound *ErrHeaderNotFound
				require.ErrorAs(t, err, &notFound)

				// Write a distinct replacement filter hash on retry so silent
				// retention of stale slot-3 bytes is caught immediately.
				retryHdr := chain[2]
				retryHdr.FilterHash[0] ^= 0xff

				require.ErrorIs(t, fhs.WriteHeaders(retryHdr), errInjected)
				require.Equal(t, wantDirtySize, fileSize(t, path))

				failTrunc = false
				require.NoError(t, fhs.WriteHeaders(retryHdr))
				requireFileLen(t, path, 3, RegularFilterHeaderSize)

				gotFilter, err := fhs.FetchHeaderByHeight(3)
				require.NoError(t, err)
				require.Equal(t, retryHdr.FilterHash, *gotFilter)

				require.NoError(t, fhs.Close())
				reopened, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
				require.NoError(t, err)
				t.Cleanup(func() { _ = reopened.(*filterHeaderStore).Close() })

				tipHash, tipHeight, err = reopened.ChainTip()
				require.NoError(t, err)
				require.EqualValues(t, 3, tipHeight)
				require.Equal(t, retryHdr.FilterHash, *tipHash)
				requireFileLen(t, path, 3, RegularFilterHeaderSize)
			})
		}
	}

	t.Run("block/transient_truncate_and_reopen_failure", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)
		store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		bhs := store.(*blockHeaderStore)
		t.Cleanup(func() { _ = bhs.Close() })

		chain := createTestBlockHeaderChain(4)
		require.NoError(t, bhs.WriteHeaders(chain[:2]...))

		path := filepath.Join(dir, BlockHeadersFileName)
		truncErr := errors.New("sharing violation")
		openErr := errors.New("access denied")
		failTrunc := true
		failOpen := true

		bhs.truncateByPath = true
		bhs.truncatePath = func(p string, size int64) error {
			if failTrunc {
				return truncErr
			}
			return os.Truncate(p, size)
		}
		bhs.openFile = func(name string, flag int, perm os.FileMode) (File, error) {
			if failOpen {
				return nil, openErr
			}
			f, err := os.OpenFile(name, flag, perm)
			if err != nil {
				return nil, err
			}
			return f, nil
		}

		db.failUpdates = true
		err = bhs.WriteHeaders(chain[2])
		db.failUpdates = false
		require.Error(t, err)
		require.ErrorContains(t, err, truncErr.Error())
		require.ErrorContains(t, err, openErr.Error())
		require.EqualValues(t, 4*BlockHeaderSize, fileSize(t, path))

		// Retrying while both faults persist must keep reporting them instead of os.ErrClosed.
		err = bhs.WriteHeaders(chain[2])
		require.ErrorIs(t, err, truncErr)
		require.ErrorIs(t, err, openErr)
		require.NotErrorIs(t, err, os.ErrClosed)
		require.EqualValues(t, 4*BlockHeaderSize, fileSize(t, path))

		// Truncation succeeds while reopen still fails: file shrinks to repairSize and stays retryable.
		failTrunc = false
		err = bhs.WriteHeaders(chain[2])
		require.ErrorIs(t, err, openErr)
		require.NotErrorIs(t, err, os.ErrClosed)
		require.EqualValues(t, 3*BlockHeaderSize, fileSize(t, path))

		// Once reopen clears, WriteHeaders reopens the handle and commits cleanly.
		failOpen = false
		require.NoError(t, bhs.WriteHeaders(chain[2]))
		requireFileLen(t, path, 3, BlockHeaderSize)
		require.NoError(t, bhs.CheckConnectivity())

		gotHdr, err := bhs.FetchHeaderByHeight(3)
		require.NoError(t, err)
		require.Equal(t, chain[2].BlockHash(), gotHdr.BlockHash())

		// Verify RollbackBlockHeaders also recovers from a transient truncate+reopen failure.
		require.NoError(t, bhs.WriteHeaders(chain[3]))
		failTrunc = true
		failOpen = true
		_, err = bhs.RollbackBlockHeaders(1)
		require.ErrorIs(t, err, truncErr)
		require.ErrorIs(t, err, openErr)
		require.EqualValues(t, 5*BlockHeaderSize, fileSize(t, path))

		failTrunc = false
		failOpen = false
		stamp, err := bhs.RollbackBlockHeaders(1)
		require.NoError(t, err)
		require.EqualValues(t, 2, stamp.Height)
		requireFileLen(t, path, 2, BlockHeaderSize)
		require.NoError(t, bhs.CheckConnectivity())

		require.NoError(t, bhs.Close())
		reopened, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		reopenedBHS := reopened.(*blockHeaderStore)
		t.Cleanup(func() { _ = reopenedBHS.Close() })

		tipHdr, tipHeight, err := reopened.ChainTip()
		require.NoError(t, err)
		require.EqualValues(t, 2, tipHeight)
		require.Equal(t, chain[1].BlockHash(), tipHdr.BlockHash())
		require.NoError(t, reopenedBHS.CheckConnectivity())
	})

	t.Run("filter/transient_truncate_and_reopen_failure", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)
		fhs, chain := newFilterStoreWithChain(t, dir, db)
		require.NoError(t, fhs.WriteHeaders(chain[:2]...))

		path := filepath.Join(dir, RegFilterHeadersFileName)
		truncErr := errors.New("sharing violation")
		openErr := errors.New("access denied")
		failTrunc := true
		failOpen := true

		fhs.truncateByPath = true
		fhs.truncatePath = func(p string, size int64) error {
			if failTrunc {
				return truncErr
			}
			return os.Truncate(p, size)
		}
		fhs.openFile = func(name string, flag int, perm os.FileMode) (File, error) {
			if failOpen {
				return nil, openErr
			}
			f, err := os.OpenFile(name, flag, perm)
			if err != nil {
				return nil, err
			}
			return f, nil
		}

		db.failUpdates = true
		err := fhs.WriteHeaders(chain[2])
		db.failUpdates = false
		require.Error(t, err)
		require.ErrorContains(t, err, truncErr.Error())
		require.ErrorContains(t, err, openErr.Error())
		require.EqualValues(t, 4*RegularFilterHeaderSize, fileSize(t, path))

		retryHdr := chain[2]
		retryHdr.FilterHash[0] ^= 0xff

		err = fhs.WriteHeaders(retryHdr)
		require.ErrorIs(t, err, truncErr)
		require.ErrorIs(t, err, openErr)
		require.NotErrorIs(t, err, os.ErrClosed)
		require.EqualValues(t, 4*RegularFilterHeaderSize, fileSize(t, path))

		failTrunc = false
		failOpen = false
		require.NoError(t, fhs.WriteHeaders(retryHdr))
		requireFileLen(t, path, 3, RegularFilterHeaderSize)

		gotFilter, err := fhs.FetchHeaderByHeight(3)
		require.NoError(t, err)
		require.Equal(t, retryHdr.FilterHash, *gotFilter)

		// Verify RollbackLastBlock also recovers after both truncate and reopen fail transiently.
		failTrunc = true
		failOpen = true
		_, err = fhs.RollbackLastBlock(&chain[1].HeaderHash)
		require.ErrorIs(t, err, truncErr)
		require.ErrorIs(t, err, openErr)
		require.EqualValues(t, 4*RegularFilterHeaderSize, fileSize(t, path))

		failTrunc = false
		failOpen = false
		stamp, err := fhs.RollbackLastBlock(&chain[0].HeaderHash)
		require.NoError(t, err)
		require.EqualValues(t, 1, stamp.Height)
		require.Equal(t, chain[0].FilterHash, stamp.Hash)
		requireFileLen(t, path, 1, RegularFilterHeaderSize)

		require.NoError(t, fhs.Close())
		reopened, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		t.Cleanup(func() { _ = reopened.(*filterHeaderStore).Close() })

		tipHash, tipHeight, err := reopened.ChainTip()
		require.NoError(t, err)
		require.EqualValues(t, 1, tipHeight)
		require.Equal(t, chain[0].FilterHash, *tipHash)
		requireFileLen(t, path, 1, RegularFilterHeaderSize)
	})

	t.Run("block/closed_store_does_not_reopen_pending", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)
		store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		bhs := store.(*blockHeaderStore)
		t.Cleanup(func() { _ = bhs.Close() })

		chain := createTestBlockHeaderChain(3)
		require.NoError(t, bhs.WriteHeaders(chain[:2]...))

		failTrunc := true
		failOpen := true
		openCalls := 0
		bhs.truncateByPath = true
		bhs.truncatePath = func(p string, size int64) error {
			if failTrunc {
				return errInjected
			}
			return os.Truncate(p, size)
		}
		bhs.openFile = func(name string, flag int, perm os.FileMode) (File, error) {
			openCalls++
			if failOpen {
				return nil, errInjected
			}
			f, err := os.OpenFile(name, flag, perm)
			if err != nil {
				return nil, err
			}
			return f, nil
		}

		db.failUpdates = true
		require.Error(t, bhs.WriteHeaders(chain[2]))
		db.failUpdates = false
		require.Equal(t, 1, openCalls)

		require.NoError(t, bhs.Close())
		failTrunc = false
		failOpen = false

		require.ErrorIs(t, bhs.WriteHeaders(chain[2]), os.ErrClosed)
		_, err = bhs.RollbackBlockHeaders(1)
		require.ErrorIs(t, err, os.ErrClosed)
		require.Equal(t, 1, openCalls)
	})
}
