package headerfs

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

// TestErrHeaderNotFoundUnwrap checks that ErrHeaderNotFound exposes the read
// error behind it from a real header store, so a caller can tell a read past
// the end of the flat file from an I/O failure.
func TestErrHeaderNotFoundUnwrap(t *testing.T) {
	dir := t.TempDir()

	db, err := walletdb.Create("bdb", filepath.Join(dir, "headers.db"), true, time.Second, false)
	if err != nil {
		t.Fatalf("create db: %v", err)
	}
	defer func() {
		if closeErr := db.Close(); closeErr != nil {
			t.Errorf("close db: %v", closeErr)
		}
	}()

	store, err := NewBlockHeaderStore(dir, db, &chaincfg.TestNetParams)
	if err != nil {
		t.Fatalf("create block header store: %v", err)
	}

	closer, ok := store.(io.Closer)
	if !ok {
		t.Fatal("BlockHeaderStore does not implement io.Closer")
	}

	closed := false
	defer func() {
		if !closed {
			_ = closer.Close()
		}
	}()

	_, eofErr := store.FetchHeaderByHeight(1)
	var notFound *ErrHeaderNotFound
	if !errors.As(eofErr, &notFound) {
		t.Fatalf("past-tip error %v is not *ErrHeaderNotFound", eofErr)
	}
	if !errors.Is(eofErr, io.EOF) {
		t.Fatalf("past-tip error %v does not unwrap to io.EOF", eofErr)
	}

	if err := closer.Close(); err != nil {
		t.Fatalf("close header store: %v", err)
	}
	closed = true

	_, closedErr := store.FetchHeaderByHeight(1)
	if !errors.As(closedErr, &notFound) {
		t.Fatalf("closed-store error %v is not *ErrHeaderNotFound", closedErr)
	}
	if !errors.Is(closedErr, os.ErrClosed) {
		t.Fatalf("closed-store error %v does not unwrap to os.ErrClosed", closedErr)
	}
	if errors.Is(closedErr, io.EOF) {
		t.Fatalf("closed-store error %v unexpectedly unwraps to io.EOF", closedErr)
	}
}
