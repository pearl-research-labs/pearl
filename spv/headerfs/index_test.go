package headerfs

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"fmt"
	"io/ioutil"
	mathRand "math/rand"
	"os"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/stretchr/testify/require"
)

func createTestIndex(t testing.TB) (func(), *headerIndex, error) {
	tempDir, err := ioutil.TempDir("", "neutrino")
	if err != nil {
		return nil, nil, err
	}

	db, err := walletdb.Create(
		"bdb", tempDir+"/test.db", true, time.Second*10, false,
	)
	if err != nil {
		return nil, nil, err
	}

	cleanUp := func() {
		_ = db.Close()
		fi, _ := os.Stat(tempDir + "/test.db")
		t.Logf("DB file size at cleanup: %d bytes\n", fi.Size())
		_ = os.RemoveAll(tempDir)
	}

	filterDB, err := newHeaderIndex(db, Block)
	if err != nil {
		return nil, nil, err
	}

	return cleanUp, filterDB, nil
}

func TestAddHeadersIndexRetrieve(t *testing.T) {
	cleanUp, hIndex, err := createTestIndex(t)
	defer cleanUp()
	if err != nil {
		t.Fatalf("unable to create test db: %v", err)
	}

	// First, we'll create a series of random headers that we'll use to
	// write into the database.
	const numHeaders = 100
	headerEntries, headerIndex, err := writeRandomBatch(hIndex, numHeaders)
	if err != nil {
		t.Fatalf("error writing random batch: %v", err)
	}

	// Next, verify that the database tip matches the _final_ header
	// inserted.
	dbTip, dbHeight, err := hIndex.chainTip()
	if err != nil {
		t.Fatalf("unable to obtain chain tip: %v", err)
	}
	lastEntry := headerIndex[numHeaders-1]
	if dbHeight != lastEntry.height {
		t.Fatalf("height doesn't match: expected %v, got %v",
			lastEntry.height, dbHeight)
	}
	if !bytes.Equal(dbTip[:], lastEntry.hash[:]) {
		t.Fatalf("tip doesn't match: expected %x, got %x",
			lastEntry.hash[:], dbTip[:])
	}

	// For each header written, check that we're able to retrieve the entry
	// both by hash and height.
	for i, headerEntry := range headerEntries {
		height, err := hIndex.heightFromHash(&headerEntry.hash)
		if err != nil {
			t.Fatalf("unable to retrieve height(%v): %v", i, err)
		}
		if height != headerEntry.height {
			t.Fatalf("height doesn't match: expected %v, got %v",
				headerEntry.height, height)
		}
	}

	// Next if we truncate the index by one, then we should end up at the
	// second to last entry for the tip.
	newTip := headerIndex[numHeaders-2]
	oldTipHash := headerIndex[numHeaders-1].hash
	if err := hIndex.truncateIndices(&newTip.hash, []*chainhash.Hash{&oldTipHash}, true); err != nil {
		t.Fatalf("unable to truncate index: %v", err)
	}

	// This time the database tip should be the _second_ to last entry
	// inserted.
	dbTip, dbHeight, err = hIndex.chainTip()
	if err != nil {
		t.Fatalf("unable to obtain chain tip: %v", err)
	}
	lastEntry = headerIndex[numHeaders-2]
	if dbHeight != lastEntry.height {
		t.Fatalf("height doesn't match: expected %v, got %v",
			lastEntry.height, dbHeight)
	}
	if !bytes.Equal(dbTip[:], lastEntry.hash[:]) {
		t.Fatalf("tip doesn't match: expected %x, got %x",
			lastEntry.hash[:], dbTip[:])
	}
}

// TestHeaderStorageFallback makes sure that the changes to the header storage
// location in the bbolt database for reduced memory consumption don't impact
// existing users that already have entries in their database.
func TestHeaderStorageFallback(t *testing.T) {
	cleanUp, hIndex, err := createTestIndex(t)
	if err != nil {
		t.Fatalf("unable to create test db: %v", err)
	}
	defer cleanUp()

	// First, write some headers directly to the root index bucket manually
	// to simulate users with the old database format.
	const numHeaders = 100
	oldHeaderEntries := make(headerBatch, numHeaders)

	err = walletdb.Update(hIndex.db, func(tx walletdb.ReadWriteTx) error {
		rootBucket := tx.ReadWriteBucket(indexBucket)

		for i := uint32(0); i < numHeaders; i++ {
			var header headerEntry
			if _, err := rand.Read(header.hash[:]); err != nil {
				return fmt.Errorf("unable to read header: %v",
					err)
			}
			header.height = i
			oldHeaderEntries[i] = header

			var heightBytes [4]byte
			binary.BigEndian.PutUint32(heightBytes[:], header.height)
			err := rootBucket.Put(header.hash[:], heightBytes[:])
			if err != nil {
				return err
			}
		}

		return nil
	})
	if err != nil {
		t.Fatalf("error writing random batch with old data: %v", err)
	}

	// Next, we'll create a series of random headers that we'll use to
	// write into the database through the normal interface. This means they
	// will be written to the new sub buckets.
	newHeaderEntries, _, err := writeRandomBatch(hIndex, numHeaders)
	if err != nil {
		t.Fatalf("error writing random batch: %v", err)
	}

	// Now we'll check that we can read all the headers.
	for _, header := range oldHeaderEntries {
		height, err := hIndex.heightFromHash(&header.hash)
		if err != nil {
			t.Fatalf("error reading old entry: %v", err)
		}

		if height != header.height {
			t.Fatalf("unexpected height, got %d wanted %d", height,
				header.height)
		}
	}
	for _, header := range newHeaderEntries {
		height, err := hIndex.heightFromHash(&header.hash)
		if err != nil {
			t.Fatalf("error reading old entry: %v", err)
		}

		if height != header.height {
			t.Fatalf("unexpected height, got %d wanted %d", height,
				header.height)
		}
	}

	// And finally, we trim the chain all the way down to the first header.
	// To do so, we first need to make sure the tip points to the last entry
	// we added.
	lastEntry := newHeaderEntries[len(newHeaderEntries)-1]
	if err := hIndex.truncateIndices(&lastEntry.hash, nil, false); err != nil {
		t.Fatalf("error setting new tip: %v", err)
	}
	for _, header := range newHeaderEntries {
		if err := hIndex.truncateIndices(&header.hash, []*chainhash.Hash{&header.hash}, true); err != nil {
			t.Fatalf("error truncating tip: %v", err)
		}
	}
	for i := 0; i < len(oldHeaderEntries)-1; i++ {
		header := oldHeaderEntries[i]
		if err := hIndex.truncateIndices(&header.hash, []*chainhash.Hash{&header.hash}, true); err != nil {
			t.Fatalf("error truncating tip: %v", err)
		}
	}

	// All the headers except the very last should now be deleted.
	for i := 0; i < len(oldHeaderEntries)-1; i++ {
		header := oldHeaderEntries[i]
		if _, err := hIndex.heightFromHash(&header.hash); err == nil {
			t.Fatalf("expected error reading old entry %x",
				header.hash[:])
		}
	}
	for _, header := range newHeaderEntries {
		if _, err := hIndex.heightFromHash(&header.hash); err == nil {
			t.Fatalf("expected error reading old entry %x",
				header.hash[:])
		}
	}

	// The last entry should still be there.
	lastEntry = oldHeaderEntries[len(oldHeaderEntries)-1]
	height, err := hIndex.heightFromHash(&lastEntry.hash)
	if err != nil {
		t.Fatalf("error reading old entry: %v", err)
	}

	if height != lastEntry.height {
		t.Fatalf("unexpected height, got %d wanted %d", height,
			lastEntry.height)
	}
}

// BenchmarkWriteHeadersSmallBatch measures the performance of writing 500k
// headers to the database in small size batches (100 headers per batch).
func BenchmarkWriteHeadersSmallBatch(b *testing.B) {
	const (
		batchSize  = 100
		numBatches = 5000
	)
	for n := 0; n < b.N; n++ {
		cleanUp, hIndex, err := createTestIndex(b)
		if err != nil {
			b.Fatalf("unable to create test db: %v", err)
		}

		for j := 0; j < numBatches; j++ {
			_, _, err := writeRandomBatch(hIndex, batchSize)
			if err != nil {
				b.Fatalf("error writing random batch: %v", err)
			}
		}

		cleanUp()
	}
}

// BenchmarkWriteHeadersMediumBatch measures the performance of writing 500k
// headers to the database in medium size batches (2000 headers per batch).
func BenchmarkWriteHeadersMediumBatch(b *testing.B) {
	const (
		batchSize  = 2000
		numBatches = 250
	)
	for n := 0; n < b.N; n++ {
		cleanUp, hIndex, err := createTestIndex(b)
		if err != nil {
			b.Fatalf("unable to create test db: %v", err)
		}

		for j := 0; j < numBatches; j++ {
			_, _, err := writeRandomBatch(hIndex, batchSize)
			if err != nil {
				b.Fatalf("error writing random batch: %v", err)
			}
		}

		cleanUp()
	}
}

// BenchmarkWriteHeadersLargeBatch measures the performance of writing 500k
// headers to the database in large size batches (10000 headers per batch).
func BenchmarkWriteHeadersLargeBatch(b *testing.B) {
	const (
		batchSize  = 10000
		numBatches = 50
	)
	for n := 0; n < b.N; n++ {
		cleanUp, hIndex, err := createTestIndex(b)
		if err != nil {
			b.Fatalf("unable to create test db: %v", err)
		}

		for j := 0; j < numBatches; j++ {
			_, _, err := writeRandomBatch(hIndex, batchSize)
			if err != nil {
				b.Fatalf("error writing random batch: %v", err)
			}
		}

		cleanUp()
	}
}

// BenchmarkHeightLookupLatency benchmarks the speed for randomly accessing the
// index with a hash.
func BenchmarkHeightLookupLatency(b *testing.B) {
	// Start by creating an index with 10k headers.
	cleanUp, hIndex, err := createTestIndex(b)
	if err != nil {
		b.Fatalf("unable to create test db: %v", err)
	}

	const batchSize = 50000
	_, headerIndex, err := writeRandomBatch(hIndex, batchSize)
	if err != nil {
		b.Fatalf("error writing random batch: %v", err)
	}

	// Only start the benchmark counter now, for this test we don't want to
	// know how fast we can write the index but how fast we can read it.
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		index := uint32(mathRand.Int31n(batchSize))
		hash := headerIndex[index].hash
		_, err := hIndex.heightFromHash(&hash)
		if err != nil {
			b.Fatalf("error fetching height: %v", err)
		}
	}

	cleanUp()
}

// writeRandomBatch creates a random batch with numHeaders headers and writes it
// to the given header index in one update transaction.
func writeRandomBatch(hIndex *headerIndex, numHeaders uint32) (headerBatch,
	map[uint32]headerEntry, error) {

	headerEntries := make(headerBatch, numHeaders)
	headerIndex := make(map[uint32]headerEntry)
	for i := uint32(0); i < numHeaders; i++ {
		var header headerEntry
		if _, err := rand.Read(header.hash[:]); err != nil {
			return nil, nil, fmt.Errorf("unable to read header: %v",
				err)
		}
		header.height = i

		headerEntries[i] = header
		headerIndex[i] = header
	}

	// With the headers constructed, we'll write them to disk in a single
	// batch.
	if err := hIndex.addHeaders(headerEntries); err != nil {
		return nil, nil, fmt.Errorf("unable to add headers: %v", err)
	}

	return headerEntries, headerIndex, nil
}

// TestSetTipAtHeightNeedsOneHeader ensures setTipAtHeight only succeeds when a
// unique header is indexed at the target height, and handles legacy root-bucket
// entries alongside sub-bucket entries.
func TestSetTipAtHeightNeedsOneHeader(t *testing.T) {
	t.Parallel()

	cleanUp, hIndex, err := createTestIndex(t)
	require.NoError(t, err)
	defer cleanUp()

	put := func(seed string, height uint32, inRoot bool) chainhash.Hash {
		entry := headerEntry{hash: chainhash.HashH([]byte(seed)), height: height}
		err := walletdb.Update(hIndex.db, func(tx walletdb.ReadWriteTx) error {
			root := tx.ReadWriteBucket(indexBucket)
			if inRoot {
				var heightBytes [4]byte
				binary.BigEndian.PutUint32(heightBytes[:], height)
				return root.Put(entry.hash[:], heightBytes[:])
			}
			return putHeaderEntry(root, entry)
		})
		require.NoError(t, err)

		return entry.hash
	}

	only := put("only", 3, false)
	legacy := put("legacy-root", 4, true)
	put("first", 5, false)
	put("second", 5, true)

	require.NoError(t, hIndex.setTipAtHeight(3))
	tip, tipHeight, err := hIndex.chainTip()
	require.NoError(t, err)
	require.EqualValues(t, 3, tipHeight)
	require.Equal(t, only, *tip)

	// Legacy root-bucket entries must also be visible to setTipAtHeight.
	require.NoError(t, hIndex.setTipAtHeight(4))
	tip, tipHeight, err = hIndex.chainTip()
	require.NoError(t, err)
	require.EqualValues(t, 4, tipHeight)
	require.Equal(t, legacy, *tip)

	err = hIndex.setTipAtHeight(5)
	require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
	require.ErrorContains(t, err, "multiple headers")

	err = hIndex.setTipAtHeight(9)
	require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
	require.ErrorIs(t, err, ErrHeightNotFound)

	// Failed attempts must leave the tip unchanged.
	_, tipHeight, err = hIndex.chainTip()
	require.NoError(t, err)
	require.EqualValues(t, 4, tipHeight)
}

// TestGetHeaderEntryMalformedBytes ensures getHeaderEntry returns
// ErrHashNotFound instead of panicking on short hashes or truncated heights.
func TestGetHeaderEntryMalformedBytes(t *testing.T) {
	t.Parallel()

	cleanUp, hIndex, err := createTestIndex(t)
	require.NoError(t, err)
	defer cleanUp()

	badHash := chainhash.HashH([]byte("bad-height"))
	require.NoError(t, walletdb.Update(hIndex.db, func(tx walletdb.ReadWriteTx) error {
		root := tx.ReadWriteBucket(indexBucket)
		sub, err := root.CreateBucketIfNotExists(badHash[:numSubBucketBytes])
		if err != nil {
			return err
		}
		return sub.Put(badHash[:], []byte{0x01, 0x02})
	}))

	require.NoError(t, walletdb.View(hIndex.db, func(tx walletdb.ReadTx) error {
		root := tx.ReadBucket(indexBucket)

		_, err := getHeaderEntry(root, []byte{0x01})
		require.ErrorIs(t, err, ErrHashNotFound)

		_, err = getHeaderEntry(root, badHash[:])
		require.ErrorIs(t, err, ErrHashNotFound)

		return nil
	}))
}

// TestResetGenesisIndexRejectsForeignGenesis verifies that resetGenesisIndex
// rejects any pre-existing height-0 entry with a different hash (in either a
// sub-bucket or the legacy root bucket) as ErrHeaderStoreCorrupt instead of
// leaving two entries at height 0.
func TestResetGenesisIndexRejectsForeignGenesis(t *testing.T) {
	t.Parallel()

	genesisHash := chainhash.HashH([]byte("simnet-genesis"))
	foreignHash := chainhash.HashH([]byte("foreign-genesis"))
	staleHash := chainhash.HashH([]byte("stale-height-1"))

	for _, inRoot := range []bool{false, true} {
		name := "sub-bucket"
		if inRoot {
			name = "legacy-root"
		}
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			cleanUp, hIndex, err := createTestIndex(t)
			require.NoError(t, err)
			defer cleanUp()

			require.NoError(t, walletdb.Update(hIndex.db, func(tx walletdb.ReadWriteTx) error {
				root := tx.ReadWriteBucket(indexBucket)
				if err := putHeaderEntry(root, headerEntry{hash: staleHash, height: 1}); err != nil {
					return err
				}
				if inRoot {
					var zero [4]byte
					return root.Put(foreignHash[:], zero[:])
				}
				return putHeaderEntry(root, headerEntry{hash: foreignHash, height: 0})
			}))

			err = hIndex.resetGenesisIndex(&genesisHash)
			require.ErrorIs(t, err, ErrHeaderStoreCorrupt)

			// The aborted transaction must not have inserted genesisHash or blockTip.
			_, err = hIndex.heightFromHash(&genesisHash)
			require.ErrorIs(t, err, ErrHashNotFound)
			_, _, err = hIndex.chainTip()
			require.ErrorIs(t, err, errTipNotFound)
		})
	}

	t.Run("same genesis clears stale heights", func(t *testing.T) {
		t.Parallel()

		cleanUp, hIndex, err := createTestIndex(t)
		require.NoError(t, err)
		defer cleanUp()

		require.NoError(t, walletdb.Update(hIndex.db, func(tx walletdb.ReadWriteTx) error {
			root := tx.ReadWriteBucket(indexBucket)
			if err := putHeaderEntry(root, headerEntry{hash: genesisHash, height: 0}); err != nil {
				return err
			}
			return putHeaderEntry(root, headerEntry{hash: staleHash, height: 1})
		}))

		require.NoError(t, hIndex.resetGenesisIndex(&genesisHash))

		tip, height, err := hIndex.chainTip()
		require.NoError(t, err)
		require.Zero(t, height)
		require.Equal(t, genesisHash, *tip)

		_, err = hIndex.heightFromHash(&staleHash)
		require.ErrorIs(t, err, ErrHashNotFound)
		require.NoError(t, hIndex.setTipAtHeight(0))
	})
}
