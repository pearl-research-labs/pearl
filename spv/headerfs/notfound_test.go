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
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
)

// TestErrHeaderNotFoundUnwrap checks that ErrHeaderNotFound from a real block header store exposes the underlying read
// error, so a caller can distinguish a read past the end of the flat file from a closed-file or I/O failure.
func TestErrHeaderNotFoundUnwrap(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()

	db, err := walletdb.Create("bdb", filepath.Join(dir, "headers.db"), true, time.Second, false)
	if err != nil {
		t.Fatalf("create header db: %v", err)
	}
	defer func() {
		if err := db.Close(); err != nil {
			t.Errorf("close header db: %v", err)
		}
	}()

	store, err := NewBlockHeaderStore(dir, db, &chaincfg.TestNetParams)
	if err != nil {
		t.Fatalf("open block header store: %v", err)
	}

	bhs, ok := store.(*blockHeaderStore)
	if !ok {
		t.Fatalf("unexpected store type %T", store)
	}

	closed := false
	defer func() {
		if !closed {
			_ = bhs.file.Close()
		}
	}()

	var notFound *ErrHeaderNotFound

	_, eofErr := store.FetchHeaderByHeight(1)
	if !errors.As(eofErr, &notFound) {
		t.Fatalf("past-tip error %v is not *ErrHeaderNotFound", eofErr)
	}
	if !errors.Is(eofErr, io.EOF) {
		t.Fatalf("past-tip error %v does not unwrap to io.EOF", eofErr)
	}

	if err := bhs.file.Close(); err != nil {
		t.Fatalf("close header flat file: %v", err)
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
