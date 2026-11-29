package headerfs

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// TestAppendRow verifies that headerStore.appendRaw correctly appends data to
// the file, handles full and partial write errors, and properly recovers from
// failures.
func TestAppendRow(t *testing.T) {
	t.Parallel()

	errTruncFail := errors.New("simulated truncate failure")

	tests := []struct {
		name          string
		initialData   []byte
		headerToWrite []byte
		writeFn       func([]byte, File) (int, error)
		syncFn        func() error
		truncFn       func(int64, string) error
		reopened      bool
		expected      []byte
		wantErr       bool
		wantTruncErr  error
		errMsg        string
	}{
		{
			name:          "ValidWrite AppendsData",
			initialData:   []byte{0x01, 0x02, 0x03},
			headerToWrite: []byte{0x04, 0x05, 0x06},
			expected: []byte{
				0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
			},
		},
		{
			name:          "WriteError NoData Preserved",
			initialData:   []byte{0x01, 0x02, 0x03},
			headerToWrite: []byte{0x04, 0x05, 0x06},
			writeFn: func(p []byte, _ File) (int, error) {
				return 0, errors.New("simulated write failure")
			},
			expected: []byte{0x01, 0x02, 0x03},
			wantErr:  true,
			errMsg:   "simulated write failure",
		},
		{
			name:          "PartialWrite MidwayError Rollback",
			initialData:   []byte{0x01, 0x02, 0x03},
			headerToWrite: []byte{0x04, 0x05, 0x06},
			writeFn: func(p []byte, file File) (int, error) {
				// Mock a partial write - write the first two
				// bytes.
				n, err := file.Write(p[:2])
				if err != nil {
					return n, err
				}

				return n, errors.New("simulated partial " +
					"write failure")
			},
			expected: []byte{0x01, 0x02, 0x03},
			wantErr:  true,
			errMsg:   "simulated partial write failure",
		},
		{
			name:          "TruncateError CompoundFail",
			initialData:   []byte{0x01, 0x02, 0x03},
			headerToWrite: []byte{0x04, 0x05, 0x06},
			writeFn: func(p []byte, file File) (int, error) {
				// Mock a partial write - write just the first
				// byte.
				n, err := file.Write(p[:1])
				if err != nil {
					return n, err
				}

				return n, errors.New("simulated partial " +
					"write failure")
			},
			truncFn: func(size int64, _ string) error {
				return errTruncFail
			},
			expected:     []byte{0x01, 0x02, 0x03, 0x04},
			wantErr:      true,
			wantTruncErr: errTruncFail,
			errMsg: fmt.Sprintf("failed to write header type %s: "+
				"partial write (1 bytes), write error: "+
				"simulated partial write failure, truncate "+
				"error: simulated truncate failure", Block),
		},
		{
			name:          "PartialWrite TruncateFail Unrecovered",
			initialData:   []byte{0x01, 0x02, 0x03},
			headerToWrite: []byte{0x04, 0x05, 0x06},
			writeFn: func(p []byte, file File) (int, error) {
				// Mock a partial write - write the first two
				// bytes.
				n, err := file.Write(p[:2])
				if err != nil {
					return n, err
				}

				return n, errors.New("simulated partial " +
					"write failure")
			},
			truncFn: func(size int64, path string) error {
				// Simulate an incomplete truncation: shrink the
				// file by just one byte, leaving part of the
				// partial write data in place in other words
				// not fully removing the partially written
				// header from the end of the file.
				err := os.Truncate(path, 4)
				if err != nil {
					return err
				}

				return errTruncFail
			},
			expected:     []byte{0x01, 0x02, 0x03, 0x04},
			wantErr:      true,
			wantTruncErr: errTruncFail,
			errMsg: fmt.Sprintf("failed to write header type "+
				"%s: partial write (2 bytes), write error: "+
				"simulated partial write failure, truncate "+
				"error: simulated truncate failure", Block),
		},
		{
			name:          "PartialWrite AfterReopen KeepsData",
			initialData:   []byte{0x01, 0x02, 0x03},
			headerToWrite: []byte{0x04, 0x05, 0x06},
			writeFn: func(p []byte, file File) (int, error) {
				n, err := file.Write(p[:1])
				if err != nil {
					return n, err
				}

				return n, errors.New("disk full")
			},
			reopened: true,
			expected: []byte{0x01, 0x02, 0x03},
			wantErr:  true,
			errMsg:   "disk full",
		},
		{
			name:          "SyncError RollsBack",
			initialData:   []byte{0x01, 0x02, 0x03},
			headerToWrite: []byte{0x04, 0x05, 0x06},
			syncFn: func() error {
				return errors.New("sync failure")
			},
			expected: []byte{0x01, 0x02, 0x03},
			wantErr:  true,
			errMsg:   "sync failure",
		},
		{
			name:          "SyncError TruncateFail CompoundError",
			initialData:   []byte{0x01, 0x02, 0x03},
			headerToWrite: []byte{0x04, 0x05, 0x06},
			syncFn: func() error {
				return errors.New("sync failure")
			},
			truncFn: func(int64, string) error {
				return errTruncFail
			},
			expected:     []byte{0x01, 0x02, 0x03, 0x04, 0x05, 0x06},
			wantErr:      true,
			wantTruncErr: errTruncFail,
			errMsg:       "sync failure, truncate error: simulated truncate failure",
		},
		{
			name:          "NormalWrite ValidHeader DataAppended",
			initialData:   []byte{},
			headerToWrite: []byte{0x01, 0x02, 0x03},
			expected:      []byte{0x01, 0x02, 0x03},
		},
	}

	modes := []struct {
		name           string
		truncateByPath bool
	}{
		{name: "direct", truncateByPath: false},
		{name: "reopen", truncateByPath: true},
	}

	for _, mode := range modes {
		for _, test := range tests {
			t.Run(mode.name+"/"+test.name, func(t *testing.T) {
				t.Parallel()

				var (
					tmpFile *os.File
					path    string
				)
				if test.reopened {
					path = filepath.Join(t.TempDir(), "header_store_test")
					require.NoError(t, os.WriteFile(path, test.initialData, 0o644))

					var err error
					tmpFile, err = os.OpenFile(path, os.O_RDWR|os.O_APPEND, 0o644)
					require.NoError(t, err)
				} else {
					var cleanup func()
					tmpFile, cleanup = createFile(t, "header_store_test")
					defer cleanup()
					path = tmpFile.Name()

					if _, err := tmpFile.Write(test.initialData); err != nil {
						t.Fatalf("Failed to write initial data: %v", err)
					}
					if _, err := tmpFile.Seek(int64(len(test.initialData)), io.SeekStart); err != nil {
						t.Fatalf("Failed to seek: %v", err)
					}
				}

				mockFile := &mockFile{
					File:    tmpFile,
					writeFn: test.writeFn,
					syncFn:  test.syncFn,
					truncFn: test.truncFn,
				}

				hdrFile := &headerFile{
					file:           mockFile,
					truncateByPath: mode.truncateByPath,
				}
				if test.truncFn != nil {
					hdrFile.truncatePath = func(p string, size int64) error {
						return test.truncFn(size, p)
					}
				}
				// Truncation by path replaces the handle, so close whichever handle is active.
				defer func() { _ = hdrFile.file.Close() }()

				h := &headerStore{
					headerFile:  hdrFile,
					headerIndex: &headerIndex{indexType: Block},
				}

				err := h.appendRaw(test.headerToWrite)
				if err == nil && test.wantErr {
					t.Fatal("expected an error, but got none")
				}
				if err != nil && !test.wantErr {
					t.Fatalf("unexpected error: %v", err)
				}
				if err != nil && test.wantErr &&
					!strings.Contains(err.Error(), test.errMsg) {

					t.Errorf("expected error message %q to be "+
						"in %q", test.errMsg, err.Error())
				}
				if test.wantTruncErr != nil {
					require.ErrorIs(t, err, test.wantTruncErr)
				}

				// Read by path because close-truncate-reopen replaces tmpFile.
				actualData, err := os.ReadFile(path)
				if err != nil {
					t.Fatalf("Failed to read file: %v", err)
				}

				if !bytes.Equal(actualData, test.expected) {
					t.Fatalf("Expected file data: %v, "+
						"got: %v", test.expected, actualData)
				}
			})
		}
	}
}

// TestTruncateToSizeReopenErrors verifies that the Windows close-truncate-reopen
// path restores the file handle when truncation fails and leaves h.file safe
// (never nil or typed-nil) when reopening fails.
func TestTruncateToSizeReopenErrors(t *testing.T) {
	t.Parallel()

	initial := []byte{0x01, 0x02, 0x03, 0x04, 0x05, 0x06}
	truncErr := errors.New("sharing violation")
	openErr := errors.New("access denied")

	openTemp := func(t *testing.T) (*os.File, string) {
		t.Helper()
		path := filepath.Join(t.TempDir(), "headers.bin")
		require.NoError(t, os.WriteFile(path, initial, 0o644))
		f, err := os.OpenFile(path, os.O_RDWR|os.O_APPEND, 0o644)
		require.NoError(t, err)
		return f, path
	}

	t.Run("truncate fails reopen restores usable handle", func(t *testing.T) {
		t.Parallel()

		f, path := openTemp(t)
		hf := &headerFile{
			file:           f,
			truncateByPath: true,
			truncatePath:   func(string, int64) error { return truncErr },
		}
		defer func() { _ = hf.file.Close() }()

		err := hf.truncateToSize(3)
		require.ErrorIs(t, err, truncErr)

		// Handle was reopened, so subsequent reads and writes must still work.
		size, err := hf.size()
		require.NoError(t, err)
		require.EqualValues(t, len(initial), size)

		buf := make([]byte, len(initial))
		_, err = hf.file.ReadAt(buf, 0)
		require.NoError(t, err)
		require.Equal(t, initial, buf)

		data, err := os.ReadFile(path)
		require.NoError(t, err)
		require.Equal(t, initial, data)
	})

	t.Run("truncate succeeds reopen fails keeps safe non-nil handle", func(t *testing.T) {
		t.Parallel()

		f, path := openTemp(t)
		hf := &headerFile{
			file:           f,
			truncateByPath: true,
			openFile:       func(string, int, os.FileMode) (File, error) { return nil, openErr },
		}

		err := hf.truncateToSize(3)
		require.ErrorIs(t, err, openErr)

		data, err := os.ReadFile(path)
		require.NoError(t, err)
		require.Equal(t, initial[:3], data)

		// Subsequent operations must fail with an error rather than panicking on a typed-nil *os.File.
		require.NotNil(t, hf.file)
		require.Equal(t, path, hf.file.Name())
		_, err = hf.size()
		require.ErrorIs(t, err, os.ErrClosed)
		require.ErrorIs(t, hf.truncateToSize(0), os.ErrClosed)
	})

	t.Run("truncate and reopen both fail returns both errors safely", func(t *testing.T) {
		t.Parallel()

		f, path := openTemp(t)
		hf := &headerFile{
			file:           f,
			truncateByPath: true,
			truncatePath:   func(string, int64) error { return truncErr },
			openFile:       func(string, int, os.FileMode) (File, error) { return nil, openErr },
		}

		err := hf.truncateToSize(3)
		require.ErrorIs(t, err, truncErr)
		require.ErrorIs(t, err, openErr)

		require.NotNil(t, hf.file)
		require.Equal(t, path, hf.file.Name())
		_, err = hf.size()
		require.ErrorIs(t, err, os.ErrClosed)
	})
}

// BenchmarkHeaderStoreAppendRaw measures headerStore.appendRaw throughput,
// including the per-append file Sync that ensures durability before index
// commits.
func BenchmarkHeaderStoreAppendRaw(b *testing.B) {
	// Setup temporary file and headerStore.
	tmpFile, cleanup := createFile(b, "header_benchmark")
	defer cleanup()

	hdrFile := &headerFile{file: tmpFile}

	store := &headerStore{
		headerFile:  hdrFile,
		headerIndex: &headerIndex{indexType: Block},
	}

	// Sample header data.
	header := make([]byte, BlockHeaderSize)

	// Reset timer to exclude setup time.
	b.ResetTimer()

	// Run benchmark.
	for i := 0; i < b.N; i++ {
		if err := store.appendRaw(header); err != nil {
			b.Fatal(err)
		}

		// Reset file position to beginning to maintain constant file
		// size. This isolates the appendRaw performance overhead
		// without measuring effects of increasing file size.
		if _, err := tmpFile.Seek(0, io.SeekStart); err != nil {
			b.Fatal(err)
		}
	}
}

// mockFile wraps a real file but allows us to override the Write, Sync, and
// Truncate methods.
type mockFile struct {
	*os.File
	writeFn  func([]byte, File) (int, error)
	syncFn   func() error
	truncFn  func(int64, string) error
	readAtFn func([]byte, int64) (int, error)
	closeFn  func() error
}

// Close implements io.Closer for mockFile.
func (m *mockFile) Close() error {
	if m.closeFn != nil {
		return m.closeFn()
	}
	return m.File.Close()
}

// ReadAt implements io.ReaderAt for mockFile.
func (m *mockFile) ReadAt(p []byte, off int64) (int, error) {
	if m.readAtFn != nil {
		return m.readAtFn(p, off)
	}
	return m.File.ReadAt(p, off)
}

// Write implements the Write method for FileInterface.
func (m *mockFile) Write(p []byte) (int, error) {
	if m.writeFn != nil {
		return m.writeFn(p, m.File)
	}
	return m.File.Write(p)
}

// Sync implements the Sync method for FileInterface.
func (m *mockFile) Sync() error {
	if m.syncFn != nil {
		return m.syncFn()
	}
	return m.File.Sync()
}

// Truncate implements the Truncate method for FileInterface.
func (m *mockFile) Truncate(size int64) error {
	if m.truncFn != nil {
		return m.truncFn(size, m.Name())
	}
	return m.File.Truncate(size)
}

// Ensure mockFile implements necessary interfaces.
var _ io.Writer = &mockFile{}

// createFile creates a temporary file for testing.
func createFile(t testing.TB, filename string) (*os.File, func()) {
	tmpFile, err := os.CreateTemp(t.TempDir(), filename)
	if err != nil {
		t.Fatalf("Failed to create temp file: %v", err)
	}

	cleanup := func() {
		tmpFile.Close()
		os.Remove(tmpFile.Name())
	}

	return tmpFile, cleanup
}
