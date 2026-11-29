package headerfs

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"io"
	"io/ioutil"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/davecgh/go-spew/spew"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

func createTestBlockHeaderStore() (func(), walletdb.DB, string,
	*blockHeaderStore, error) {

	tempDir, err := ioutil.TempDir("", "store_test")
	if err != nil {
		return nil, nil, "", nil, err
	}

	dbPath := filepath.Join(tempDir, "test.db")
	db, err := walletdb.Create(
		"bdb", dbPath, true, time.Second*10, false,
	)
	if err != nil {
		return nil, nil, "", nil, err
	}

	hStore, err := NewBlockHeaderStore(tempDir, db, &chaincfg.SimNetParams)
	if err != nil {
		return nil, nil, "", nil, err
	}

	cleanUp := func() {
		_ = hStore.(io.Closer).Close()
		_ = db.Close()
		_ = os.RemoveAll(tempDir)
	}

	return cleanUp, db, tempDir, hStore.(*blockHeaderStore), nil
}

func createTestBlockHeaderChain(numHeaders uint32) []BlockHeader {
	blockHeaders := make([]BlockHeader, numHeaders)
	prevHeader := chaincfg.SimNetParams.GenesisBlock.BlockHeader()
	for i := uint32(1); i <= numHeaders; i++ {
		blockHeader := &wire.BlockHeader{
			Bits:      uint32(rand.Int31()),
			Timestamp: prevHeader.Timestamp.Add(time.Minute * 1),
			PrevBlock: prevHeader.BlockHash(),
		}

		blockHeaders[i-1] = BlockHeader{
			BlockHeader: blockHeader,
			Height:      i,
		}

		prevHeader = blockHeader
	}

	return blockHeaders
}

func TestBlockHeaderStoreOperations(t *testing.T) {
	cleanUp, _, _, bhs, err := createTestBlockHeaderStore()
	if cleanUp != nil {
		defer cleanUp()
	}
	if err != nil {
		t.Fatalf("unable to create new block header store: %v", err)
	}

	rand.Seed(time.Now().Unix())

	// With our test instance created, we'll now generate a series of
	// "fake" block headers to insert into the database.
	const numHeaders = 100
	blockHeaders := createTestBlockHeaderChain(numHeaders)

	// With all the headers inserted, we'll now insert them into the
	// database in a single batch.
	if err := bhs.WriteHeaders(blockHeaders...); err != nil {
		t.Fatalf("unable to write block headers: %v", err)
	}

	// At this point, the _tip_ of the chain from the PoV of the database
	// should be the very last header we inserted.
	lastHeader := blockHeaders[len(blockHeaders)-1]
	tipHeader, tipHeight, err := bhs.ChainTip()
	if err != nil {
		t.Fatalf("unable to fetch chain tip")
	}
	if !reflect.DeepEqual(lastHeader.BlockHeader, tipHeader) {
		t.Fatalf("tip height headers don't match up: "+
			"expected %v, got %v", spew.Sdump(lastHeader),
			spew.Sdump(tipHeader))
	}
	if tipHeight != lastHeader.Height {
		t.Fatalf("chain tip doesn't match: expected %v, got %v",
			lastHeader.Height, tipHeight)
	}

	// Ensure that from the PoV of the database, the headers perfectly
	// connect.
	if err := bhs.CheckConnectivity(); err != nil {
		t.Fatalf("bhs detects that headers don't connect: %v", err)
	}

	// With all the headers written, we should be able to retrieve each
	// header according to its hash _and_ height.
	for _, header := range blockHeaders {
		dbHeader, err := bhs.FetchHeaderByHeight(header.Height)
		if err != nil {
			t.Fatalf("unable to fetch header by height: %v", err)
		}
		if !reflect.DeepEqual(*header.BlockHeader, *dbHeader) {
			t.Fatalf("retrieved by height headers don't match up: "+
				"expected %v, got %v", spew.Sdump(*header.BlockHeader),
				spew.Sdump(*dbHeader))
		}

		blockHash := header.BlockHash()
		dbHeader, _, err = bhs.FetchHeader(&blockHash)
		if err != nil {
			t.Fatalf("unable to fetch header by hash: %v", err)
		}
		if !reflect.DeepEqual(*dbHeader, *header.BlockHeader) {
			t.Fatalf("retrieved by hash headers don't match up: "+
				"expected %v, got %v", spew.Sdump(header),
				spew.Sdump(dbHeader))
		}
	}

	// Finally, we'll test the roll back scenario. Roll back the chain by a
	// single block, the returned block stamp should exactly match the last
	// header inserted, and the current chain tip should be the second to
	// last header inserted.
	secondToLastHeader := blockHeaders[len(blockHeaders)-2]
	blockStamp, err := bhs.RollbackLastBlock()
	if err != nil {
		t.Fatalf("unable to rollback chain: %v", err)
	}
	if secondToLastHeader.Height != uint32(blockStamp.Height) {
		t.Fatalf("chain tip doesn't match: expected %v, got %v",
			secondToLastHeader.Height, blockStamp.Height)
	}
	headerHash := secondToLastHeader.BlockHash()
	if !bytes.Equal(headerHash[:], blockStamp.Hash[:]) {
		t.Fatalf("header hashes don't match: expected %v, got %v",
			headerHash, blockStamp.Hash)
	}
	tipHeader, tipHeight, err = bhs.ChainTip()
	if err != nil {
		t.Fatalf("unable to fetch chain tip")
	}
	if !reflect.DeepEqual(secondToLastHeader.BlockHeader, tipHeader) {
		t.Fatalf("tip height headers don't match up: "+
			"expected %v, got %v", spew.Sdump(secondToLastHeader),
			spew.Sdump(tipHeader))
	}
	if tipHeight != secondToLastHeader.Height {
		t.Fatalf("chain tip doesn't match: expected %v, got %v",
			secondToLastHeader.Height, tipHeight)
	}
}

func TestBlockHeaderStoreRecovery(t *testing.T) {
	// In this test we want to exercise the ability of the block header
	// store to recover in the face of a partial batch write (the headers
	// were written, but the index wasn't updated).
	cleanUp, db, tempDir, bhs, err := createTestBlockHeaderStore()
	if cleanUp != nil {
		defer cleanUp()
	}
	if err != nil {
		t.Fatalf("unable to create new block header store: %v", err)
	}

	// First we'll generate a test header chain of length 10, inserting it
	// into the header store.
	blockHeaders := createTestBlockHeaderChain(10)
	if err := bhs.WriteHeaders(blockHeaders...); err != nil {
		t.Fatalf("unable to write block headers: %v", err)
	}

	// Next, in order to simulate a partial write, we'll roll back the
	// internal index by 5 blocks.
	for i := 0; i < 5; i++ {
		tipIdx := len(blockHeaders) - i - 1
		tipHash := blockHeaders[tipIdx].BlockHeader.BlockHash()
		newTip := blockHeaders[tipIdx].PrevBlock
		if err := bhs.truncateIndices(&newTip, []*chainhash.Hash{&tipHash}, true); err != nil {
			t.Fatalf("unable to truncate index: %v", err)
		}
	}

	// Close the original store before reopening so Windows can truncate on open.
	if err := bhs.Close(); err != nil {
		t.Fatalf("unable to close bhs: %v", err)
	}

	// Next, we'll re-create the block header store in order to trigger the
	// recovery logic.
	hs, err := NewBlockHeaderStore(tempDir, db, &chaincfg.SimNetParams)
	if err != nil {
		t.Fatalf("unable to re-create bhs: %v", err)
	}
	bhs = hs.(*blockHeaderStore)
	defer bhs.Close()

	// The chain tip of this new instance should be of height 5, and match
	// the 5th to last block header.
	tipHash, tipHeight, err := bhs.ChainTip()
	if err != nil {
		t.Fatalf("unable to get chain tip: %v", err)
	}
	if tipHeight != 5 {
		t.Fatalf("tip height mismatch: expected %v, got %v", 5, tipHeight)
	}
	prevHeaderHash := blockHeaders[5].BlockHash()
	tipBlockHash := tipHash.BlockHash()
	if bytes.Equal(prevHeaderHash[:], tipBlockHash[:]) {
		t.Fatalf("block hash mismatch: expected %v, got %v",
			prevHeaderHash, tipBlockHash)
	}
}

func createTestFilterHeaderStore() (func(), walletdb.DB, string, FilterHeaderStore, error) {
	tempDir, err := ioutil.TempDir("", "store_test")
	if err != nil {
		return nil, nil, "", nil, err
	}

	dbPath := filepath.Join(tempDir, "test.db")
	db, err := walletdb.Create("bdb", dbPath, true, time.Second*10, false)
	if err != nil {
		return nil, nil, "", nil, err
	}

	hStore, err := NewFilterHeaderStore(
		tempDir, db, RegularFilter, &chaincfg.SimNetParams, nil,
	)
	if err != nil {
		return nil, nil, "", nil, err
	}

	cleanUp := func() {
		_ = hStore.(io.Closer).Close()
		_ = db.Close()
		_ = os.RemoveAll(tempDir)
	}

	return cleanUp, db, tempDir, hStore, nil
}

func createTestFilterHeaderChain(numHeaders uint32) []FilterHeader {
	filterHeaders := make([]FilterHeader, numHeaders)
	for i := uint32(1); i <= numHeaders; i++ {
		filterHeaders[i-1] = FilterHeader{
			HeaderHash: chainhash.DoubleHashH([]byte{byte(i)}),
			FilterHash: sha256.Sum256([]byte{byte(i)}),
			Height:     i,
		}
	}

	return filterHeaders
}

func TestFilterHeaderStoreOperations(t *testing.T) {
	cleanUp, db, _, fhs, err := createTestFilterHeaderStore()
	if cleanUp != nil {
		defer cleanUp()
	}
	if err != nil {
		t.Fatalf("unable to create new block header store: %v", err)
	}

	rand.Seed(time.Now().Unix())

	// With our test instance created, we'll now generate a series of
	// "fake" filter headers to insert into the database.
	const numHeaders = 100
	blockHeaders := createTestFilterHeaderChain(numHeaders)

	// We simulate the expected behavior of the block headers being written
	// to disk before the filter headers are.
	if err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		rootBucket := tx.ReadWriteBucket(indexBucket)

		for _, header := range blockHeaders {
			entry := headerEntry{
				hash:   header.HeaderHash,
				height: header.Height,
			}
			if err := putHeaderEntry(rootBucket, entry); err != nil {
				return err
			}
		}

		return nil
	}); err != nil {
		t.Fatalf("unable to pre-load block index: %v", err)
	}

	// With all the headers inserted, we'll now insert them into the
	// database in a single batch.
	if err := fhs.WriteHeaders(blockHeaders...); err != nil {
		t.Fatalf("unable to write block headers: %v", err)
	}

	// At this point, the _tip_ of the chain from the PoV of the database
	// should be the very last header we inserted.
	lastHeader := blockHeaders[len(blockHeaders)-1]
	tipHeader, tipHeight, err := fhs.ChainTip()
	if err != nil {
		t.Fatalf("unable to fetch chain tip")
	}
	if !bytes.Equal(lastHeader.FilterHash[:], tipHeader[:]) {
		t.Fatalf("tip height headers don't match up: "+
			"expected %v, got %v", lastHeader, tipHeader)
	}
	if tipHeight != lastHeader.Height {
		t.Fatalf("chain tip doesn't match: expected %v, got %v",
			lastHeader.Height, tipHeight)
	}

	// With all the headers written, we should be able to retrieve each
	// header according to its hash _and_ height.
	for _, header := range blockHeaders {
		dbHeader, err := fhs.FetchHeaderByHeight(header.Height)
		if err != nil {
			t.Fatalf("unable to fetch header by height: %v", err)
		}
		if !bytes.Equal(header.FilterHash[:], dbHeader[:]) {
			t.Fatalf("retrieved by height headers don't match up: "+
				"expected %v, got %v", header.FilterHash,
				dbHeader)
		}

		blockHash := header.HeaderHash
		dbHeader, err = fhs.FetchHeader(&blockHash)
		if err != nil {
			t.Fatalf("unable to fetch header by hash: %v", err)
		}
		if !bytes.Equal(dbHeader[:], header.FilterHash[:]) {
			t.Fatalf("retrieved by hash headers don't match up: "+
				"expected %v, got %v", spew.Sdump(header),
				spew.Sdump(dbHeader))
		}
	}

	lastHash := lastHeader.HeaderHash
	_, startHeight, err := fhs.FetchHeaderAncestors(numHeaders, &lastHash)
	if err != nil || startHeight != 0 {
		t.Fatalf("expected walk back to genesis, got start height %v and error %v", startHeight, err)
	}
	// MaxUint32 would wrap startHeight and return no headers.
	_, _, err = fhs.FetchHeaderAncestors(math.MaxUint32, &lastHash)
	if err == nil {
		t.Fatal("expected error walking back past genesis")
	}

	// Finally, we'll test the roll back scenario. Roll back the chain by a
	// single block, the returned block stamp should exactly match the last
	// header inserted, and the current chain tip should be the second to
	// last header inserted.
	secondToLastHeader := blockHeaders[len(blockHeaders)-2]
	blockStamp, err := fhs.RollbackLastBlock(&secondToLastHeader.HeaderHash)
	if err != nil {
		t.Fatalf("unable to rollback chain: %v", err)
	}
	if secondToLastHeader.Height != uint32(blockStamp.Height) {
		t.Fatalf("chain tip doesn't match: expected %v, got %v",
			secondToLastHeader.Height, blockStamp.Height)
	}
	if !bytes.Equal(secondToLastHeader.FilterHash[:], blockStamp.Hash[:]) {
		t.Fatalf("header hashes don't match: expected %v, got %v",
			secondToLastHeader.FilterHash, blockStamp.Hash)
	}
	tipHeader, tipHeight, err = fhs.ChainTip()
	if err != nil {
		t.Fatalf("unable to fetch chain tip")
	}
	if !bytes.Equal(secondToLastHeader.FilterHash[:], tipHeader[:]) {
		t.Fatalf("tip height headers don't match up: "+
			"expected %v, got %v", spew.Sdump(secondToLastHeader),
			spew.Sdump(tipHeader))
	}
	if tipHeight != secondToLastHeader.Height {
		t.Fatalf("chain tip doesn't match: expected %v, got %v",
			secondToLastHeader.Height, tipHeight)
	}
}

func TestFilterHeaderStoreRecovery(t *testing.T) {
	// In this test we want to exercise the ability of the filter header
	// store to recover in the face of a partial batch write (the headers
	// were written, but the index wasn't updated).
	cleanUp, db, tempDir, fhs, err := createTestFilterHeaderStore()
	if cleanUp != nil {
		defer cleanUp()
	}
	if err != nil {
		t.Fatalf("unable to create new block header store: %v", err)
	}

	blockHeaders := createTestFilterHeaderChain(10)

	// We simulate the expected behavior of the block headers being written
	// to disk before the filter headers are.
	if err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		rootBucket := tx.ReadWriteBucket(indexBucket)

		for _, header := range blockHeaders {
			entry := headerEntry{
				hash:   header.HeaderHash,
				height: header.Height,
			}
			if err := putHeaderEntry(rootBucket, entry); err != nil {
				return err
			}
		}

		return nil
	}); err != nil {
		t.Fatalf("unable to pre-load block index: %v", err)
	}

	// Next, we'll insert the filter header chain itself in to the
	// database.
	if err := fhs.WriteHeaders(blockHeaders...); err != nil {
		t.Fatalf("unable to write block headers: %v", err)
	}

	// Next, in order to simulate a partial write, we'll roll back the
	// internal index by 5 blocks.
	for i := 0; i < 5; i++ {
		newTip := blockHeaders[len(blockHeaders)-i-2].HeaderHash
		if _, err := fhs.RollbackLastBlock(&newTip); err != nil {
			t.Fatalf("unable to rollback block: %v", err)
		}
	}

	// Close the original store before reopening so Windows can truncate on open.
	if err := fhs.(io.Closer).Close(); err != nil {
		t.Fatalf("unable to close fhs: %v", err)
	}

	// Next, we'll re-create the block header store in order to trigger the
	// recovery logic.
	fhs, err = NewFilterHeaderStore(
		tempDir, db, RegularFilter, &chaincfg.SimNetParams, nil,
	)
	if err != nil {
		t.Fatalf("unable to re-create bhs: %v", err)
	}
	defer fhs.(io.Closer).Close()

	// The chain tip of this new instance should be of height 5, and match
	// the 5th to last filter header.
	tipHash, tipHeight, err := fhs.ChainTip()
	if err != nil {
		t.Fatalf("unable to get chain tip: %v", err)
	}
	if tipHeight != 5 {
		t.Fatalf("tip height mismatch: expected %v, got %v", 5, tipHeight)
	}
	prevHeaderHash := blockHeaders[5].FilterHash
	if bytes.Equal(prevHeaderHash[:], tipHash[:]) {
		t.Fatalf("block hash mismatch: expected %v, got %v",
			prevHeaderHash, tipHash[:])
	}
}

// TestBlockHeadersFetchHeaderAncestors tests that we're able to properly fetch
// the ancestors of a particular block, going from a set distance back to the
// target block.
func TestBlockHeadersFetchHeaderAncestors(t *testing.T) {
	t.Parallel()

	cleanUp, _, _, bhs, err := createTestBlockHeaderStore()
	if cleanUp != nil {
		defer cleanUp()
	}
	if err != nil {
		t.Fatalf("unable to create new block header store: %v", err)
	}

	rand.Seed(time.Now().Unix())

	// With our test instance created, we'll now generate a series of
	// "fake" block headers to insert into the database.
	const numHeaders = 100
	blockHeaders := createTestBlockHeaderChain(numHeaders)

	// With all the headers inserted, we'll now insert them into the
	// database in a single batch.
	if err := bhs.WriteHeaders(blockHeaders...); err != nil {
		t.Fatalf("unable to write block headers: %v", err)
	}

	// Now that the headers have been written to disk, we'll attempt to
	// query for all the ancestors of the final header written, to query
	// the entire range.
	lastHeader := blockHeaders[numHeaders-1]
	lastHash := lastHeader.BlockHash()
	diskHeaders, startHeight, err := bhs.FetchHeaderAncestors(
		numHeaders-1, &lastHash,
	)
	if err != nil {
		t.Fatalf("unable to fetch headers: %v", err)
	}

	// Ensure that the first height of the block is height 1, and not the
	// genesis block.
	if startHeight != 1 {
		t.Fatalf("expected start height of %v got %v", 1, startHeight)
	}

	// Ensure that we retrieve the correct number of headers.
	if len(diskHeaders) != numHeaders {
		t.Fatalf("expected %v headers got %v headers",
			numHeaders, len(diskHeaders))
	}

	// We should get back the exact same set of headers that we inserted in
	// the first place.
	for i := 0; i < len(diskHeaders); i++ {
		diskHeader := diskHeaders[i]
		blockHeader := blockHeaders[i].BlockHeader
		if !reflect.DeepEqual(diskHeader, *blockHeader) {
			t.Fatalf("header mismatch, expected %v got %v",
				spew.Sdump(blockHeader), spew.Sdump(diskHeader))
		}
	}

	_, startHeight, err = bhs.FetchHeaderAncestors(numHeaders, &lastHash)
	if err != nil || startHeight != 0 {
		t.Fatalf("expected walk back to genesis, got start height %v and error %v", startHeight, err)
	}
	// MaxUint32 would wrap startHeight and return no headers.
	_, _, err = bhs.FetchHeaderAncestors(math.MaxUint32, &lastHash)
	if err == nil {
		t.Fatal("expected error walking back past genesis")
	}
}

// TestFilterHeaderStateAssertion tests that we'll properly delete or not
// delete the current on disk filter header state if a headerStateAssertion is
// passed in during initialization.
func TestFilterHeaderStateAssertion(t *testing.T) {
	t.Parallel()

	const chainTip = 10
	filterHeaderChain := createTestFilterHeaderChain(chainTip)

	setup := func(t *testing.T) (func(), string, walletdb.DB) {
		cleanUp, db, tempDir, fhs, err := createTestFilterHeaderStore()
		if err != nil {
			t.Fatalf("unable to create new filter header store: %v",
				err)
		}

		// We simulate the expected behavior of the block headers being
		// written to disk before the filter headers are.
		if err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			rootBucket := tx.ReadWriteBucket(indexBucket)

			for _, header := range filterHeaderChain {
				entry := headerEntry{
					hash:   header.HeaderHash,
					height: header.Height,
				}
				err := putHeaderEntry(rootBucket, entry)
				if err != nil {
					return err
				}
			}

			return nil
		}); err != nil {
			cleanUp()
			t.Fatalf("unable to pre-load block index: %v", err)
		}

		// Next we'll also write the chain to the flat file we'll make
		// our assertions against it.
		if err := fhs.WriteHeaders(filterHeaderChain...); err != nil {
			cleanUp()
			t.Fatalf("unable to write filter headers: %v", err)
		}

		// Close before reopening so Windows can delete the file on failed assertion.
		if err := fhs.(io.Closer).Close(); err != nil {
			cleanUp()
			t.Fatalf("unable to close filter header store: %v", err)
		}

		return cleanUp, tempDir, db
	}

	testCases := []struct {
		name            string
		headerAssertion *FilterHeader
		shouldRemove    bool
	}{
		// A header that we know already to be in our local chain. It
		// shouldn't remove the state.
		{
			name:            "correct assertion",
			headerAssertion: &filterHeaderChain[3],
			shouldRemove:    false,
		},

		// A made up header that isn't in the chain. It should remove
		// all state.
		{
			name: "incorrect assertion",
			headerAssertion: &FilterHeader{
				Height: 5,
			},
			shouldRemove: true,
		},

		// A header that's well beyond the chain height, it should be a
		// noop.
		{
			name: "assertion not found",
			headerAssertion: &FilterHeader{
				Height: 500,
			},
			shouldRemove: false,
		},
	}

	for _, testCase := range testCases {
		success := t.Run(testCase.name, func(t *testing.T) {
			// We'll start the test by setting up our required
			// dependencies.
			cleanUp, tempDir, db := setup(t)
			defer cleanUp()

			// We'll then re-initialize the filter header store with
			// its expected assertion.
			fhs, err := NewFilterHeaderStore(
				tempDir, db, RegularFilter, &chaincfg.SimNetParams,
				testCase.headerAssertion,
			)
			if err != nil {
				t.Fatalf("unable to make new fhs: %v", err)
			}
			defer fhs.(io.Closer).Close()

			// If the assertion failed, we should expect the tip of
			// the chain to no longer exist as the state should've
			// been removed.
			_, err = fhs.FetchHeaderByHeight(chainTip)
			if testCase.shouldRemove {
				if _, ok := err.(*ErrHeaderNotFound); !ok {
					t.Fatal("expected file to be removed")
				}
			}
			if !testCase.shouldRemove && err != nil {
				t.Fatal("expected file to not be removed")
			}
		})
		if !success {
			break
		}
	}
}

// TestTruncateHeadersBounds ensures asking to truncate more headers than the
// file contains is rejected before reaching the OS truncate call.
func TestTruncateHeadersBounds(t *testing.T) {
	t.Parallel()

	cleanUp, _, dir, bhs, err := createTestBlockHeaderStore()
	require.NoError(t, err)
	defer cleanUp()

	path := filepath.Join(dir, "block_headers.bin")
	require.ErrorContains(t, bhs.truncateHeaders(2, Block), "cannot truncate 2 headers")

	info, err := os.Stat(path)
	require.NoError(t, err)
	require.EqualValues(t, BlockHeaderSize, info.Size())

	require.NoError(t, bhs.truncateHeaders(1, Block))
	info, err = os.Stat(path)
	require.NoError(t, err)
	require.Zero(t, info.Size())
}

// TestWriteHeadersSyncsBeforeIndexCommit verifies that both block and filter
// header stores flush the flat file before committing the index transaction,
// and that empty batches do not trigger a sync.
func TestWriteHeadersSyncsBeforeIndexCommit(t *testing.T) {
	t.Parallel()

	t.Run("block", func(t *testing.T) {
		t.Parallel()

		cleanUp, _, _, bhs, err := createTestBlockHeaderStore()
		require.NoError(t, err)
		defer cleanUp()

		syncs := 0
		bhs.file = &mockFile{
			File: bhs.file.(*os.File),
			syncFn: func() error {
				syncs++
				_, tipHeight, err := bhs.chainTip()
				require.NoError(t, err)
				require.Zero(t, tipHeight)
				return nil
			},
		}

		require.NoError(t, bhs.WriteHeaders())
		require.Zero(t, syncs)

		require.NoError(t, bhs.WriteHeaders(createTestBlockHeaderChain(10)...))
		require.Equal(t, 1, syncs)
	})

	t.Run("filter", func(t *testing.T) {
		t.Parallel()

		cleanUp, db, _, store, err := createTestFilterHeaderStore()
		require.NoError(t, err)
		defer cleanUp()

		fhs := store.(*filterHeaderStore)
		chain := createTestFilterHeaderChain(10)
		require.NoError(t, walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			rootBucket := tx.ReadWriteBucket(indexBucket)
			genesis := headerEntry{hash: *chaincfg.SimNetParams.GenesisHash, height: 0}
			if err := putHeaderEntry(rootBucket, genesis); err != nil {
				return err
			}
			for _, header := range chain {
				if err := putHeaderEntry(rootBucket, header.toIndexEntry()); err != nil {
					return err
				}
			}
			return nil
		}))

		syncs := 0
		fhs.file = &mockFile{
			File: fhs.file.(*os.File),
			syncFn: func() error {
				syncs++
				_, tipHeight, err := fhs.chainTip()
				require.NoError(t, err)
				require.Zero(t, tipHeight)
				return nil
			},
		}

		require.NoError(t, fhs.WriteHeaders())
		require.Zero(t, syncs)

		require.NoError(t, fhs.WriteHeaders(chain...))
		require.Equal(t, 1, syncs)
	})
}

func fileSize(t *testing.T, path string) int64 {
	t.Helper()

	info, err := os.Stat(path)
	require.NoError(t, err)

	return info.Size()
}

// resize cuts -delta bytes off the end of path, or appends delta junk bytes.
func resize(t *testing.T, path string, delta int64) {
	t.Helper()

	if delta <= 0 {
		require.NoError(t, os.Truncate(path, fileSize(t, path)+delta))
		return
	}

	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0)
	require.NoError(t, err)
	defer f.Close()
	_, err = f.Write(bytes.Repeat([]byte{0xab}, int(delta)))
	require.NoError(t, err)
}

// preloadBlockIndex inserts block index entries that filter headers reference.
func preloadBlockIndex(t *testing.T, db walletdb.DB, chain []FilterHeader) {
	t.Helper()

	batch := headerBatch{{hash: *chaincfg.SimNetParams.GenesisHash}}
	for _, header := range chain {
		batch = append(batch, header.toIndexEntry())
	}
	blockIndex := &headerIndex{db: db, indexType: Block}
	require.NoError(t, blockIndex.addHeaders(batch))
}

// assertClosedBeforeCleanup wraps cleanUp to assert that a reopened store's
// flat file handle is already closed before cleanUp deletes the temp directory.
func assertClosedBeforeCleanup(t *testing.T, cleanUp func(), reopened **headerStore) func() {
	t.Helper()
	return func() {
		if *reopened != nil {
			_, err := (*reopened).file.Stat()
			require.ErrorIs(t, err, os.ErrClosed)
		}
		cleanUp()
	}
}

// TestBlockHeaderStoreReconcile covers reopening block header stores whose flat
// file and index disagree after a crash or incomplete write.
func TestBlockHeaderStoreReconcile(t *testing.T) {
	t.Parallel()

	const numHeaders = 10

	tests := []struct {
		name       string
		delta      int64
		wantHeight uint32
	}{
		{"consistent", 0, numHeaders},
		{"index ahead of file", -3 * BlockHeaderSize, numHeaders - 3},
		{"short file with partial trailing record", -3*BlockHeaderSize + BlockHeaderSize/2, numHeaders - 3},
		{"file ahead of index", 2 * BlockHeaderSize, numHeaders},
		{"file ahead with partial trailing record", 2*BlockHeaderSize + BlockHeaderSize/2, numHeaders},
		{"file empty", -(numHeaders + 1) * BlockHeaderSize, 0},
		{"partial genesis header", -(numHeaders+1)*BlockHeaderSize + BlockHeaderSize/2, 0},
		{"partial trailing record", BlockHeaderSize / 2, numHeaders},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			cleanUp, db, dir, bhs, err := createTestBlockHeaderStore()
			require.NoError(t, err)
			var reopened *headerStore
			t.Cleanup(assertClosedBeforeCleanup(t, cleanUp, &reopened))

			chain := createTestBlockHeaderChain(numHeaders + 2)
			require.NoError(t, bhs.WriteHeaders(chain[:numHeaders]...))
			require.NoError(t, bhs.Close())

			path := filepath.Join(dir, BlockHeadersFileName)
			resize(t, path, test.delta)

			store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
			require.NoError(t, err)
			reopened = store.(*blockHeaderStore).headerStore
			t.Cleanup(func() { _ = store.(*blockHeaderStore).Close() })

			_, tipHeight, err := store.ChainTip()
			require.NoError(t, err)
			require.Equal(t, test.wantHeight, tipHeight)
			require.EqualValues(t, (test.wantHeight+1)*BlockHeaderSize, fileSize(t, path))

			for _, header := range chain[test.wantHeight:] {
				hash := header.BlockHash()
				_, err := store.HeightFromHash(&hash)
				require.ErrorIs(t, err, ErrHashNotFound)
			}

			// The recovered store must accept subsequent headers and stay connected.
			require.NoError(t, store.WriteHeaders(chain[test.wantHeight:]...))
			_, tipHeight, err = store.ChainTip()
			require.NoError(t, err)
			require.EqualValues(t, numHeaders+2, tipHeight)
			require.NoError(t, store.(*blockHeaderStore).CheckConnectivity())
		})
	}
}

// TestFilterHeaderStoreReconcile covers reopening filter header stores whose
// flat file, filter tip, and block tip disagree.
func TestFilterHeaderStoreReconcile(t *testing.T) {
	t.Parallel()

	const numHeaders = 10

	tests := []struct {
		name       string
		delta      int64
		wantHeight uint32
	}{
		{"consistent", 0, numHeaders},
		{"index ahead of file", -3 * RegularFilterHeaderSize, numHeaders - 3},
		{"file ahead of index", 2 * RegularFilterHeaderSize, numHeaders},
		{"file ahead with partial trailing record", 2*RegularFilterHeaderSize + RegularFilterHeaderSize/2, numHeaders},
		{"partial genesis header", -(numHeaders+1)*RegularFilterHeaderSize + RegularFilterHeaderSize/2, 0},
		{"partial trailing record", RegularFilterHeaderSize / 2, numHeaders},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			cleanUp, db, dir, fhs, err := createTestFilterHeaderStore()
			require.NoError(t, err)
			var reopened *headerStore
			t.Cleanup(assertClosedBeforeCleanup(t, cleanUp, &reopened))

			chain := createTestFilterHeaderChain(numHeaders)
			preloadBlockIndex(t, db, chain)
			require.NoError(t, fhs.WriteHeaders(chain...))
			genesis, err := fhs.FetchHeaderByHeight(0)
			require.NoError(t, err)
			require.NoError(t, fhs.(*filterHeaderStore).Close())

			path := filepath.Join(dir, RegFilterHeadersFileName)
			resize(t, path, test.delta)

			store, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
			require.NoError(t, err)
			reopened = store.(*filterHeaderStore).headerStore
			t.Cleanup(func() { _ = store.(*filterHeaderStore).Close() })

			wantTip := *genesis
			if test.wantHeight > 0 {
				wantTip = chain[test.wantHeight-1].FilterHash
			}
			tip, tipHeight, err := store.ChainTip()
			require.NoError(t, err)
			require.Equal(t, test.wantHeight, tipHeight)
			require.Equal(t, wantTip, *tip)
			require.EqualValues(t, (test.wantHeight+1)*RegularFilterHeaderSize, fileSize(t, path))

			require.NoError(t, store.WriteHeaders(chain[test.wantHeight:]...))
			tip, _, err = store.ChainTip()
			require.NoError(t, err)
			require.Equal(t, chain[numHeaders-1].FilterHash, *tip)
		})
	}

	t.Run("tip ahead of block tip with stale index entries", func(t *testing.T) {
		t.Parallel()

		cleanUp, db, dir, fhs, err := createTestFilterHeaderStore()
		require.NoError(t, err)
		var reopened *headerStore
		t.Cleanup(assertClosedBeforeCleanup(t, cleanUp, &reopened))

		chain := createTestFilterHeaderChain(numHeaders)
		preloadBlockIndex(t, db, chain)
		require.NoError(t, fhs.WriteHeaders(chain...))
		require.NoError(t, fhs.(*filterHeaderStore).Close())

		// Move blockTip back to height 6 while leaving heights 7..10 in indexBucket
		// so fhs.chainTip() still resolves regFilterTip to height 10.
		const blockTipHeight = 6
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.ReadWriteBucket(indexBucket).Put(blockTip, chain[blockTipHeight-1].HeaderHash[:])
		})
		require.NoError(t, err)

		store, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		reopened = store.(*filterHeaderStore).headerStore
		t.Cleanup(func() { _ = store.(*filterHeaderStore).Close() })

		tip, tipHeight, err := store.ChainTip()
		require.NoError(t, err)
		require.EqualValues(t, blockTipHeight, tipHeight)
		require.Equal(t, chain[blockTipHeight-1].FilterHash, *tip)
		path := filepath.Join(dir, RegFilterHeadersFileName)
		require.EqualValues(t, (blockTipHeight+1)*RegularFilterHeaderSize, fileSize(t, path))
	})

	t.Run("state assertion ignores unindexed trailing filter header", func(t *testing.T) {
		t.Parallel()

		cleanUp, db, dir, fhs, err := createTestFilterHeaderStore()
		require.NoError(t, err)
		var reopened *headerStore
		t.Cleanup(assertClosedBeforeCleanup(t, cleanUp, &reopened))

		const indexedHeight = 5
		chain := createTestFilterHeaderChain(indexedHeight)
		preloadBlockIndex(t, db, chain)
		require.NoError(t, fhs.WriteHeaders(chain...))
		require.NoError(t, fhs.(*filterHeaderStore).Close())

		// Append one unindexed record at height 6 that disagrees with the assertion.
		path := filepath.Join(dir, RegFilterHeadersFileName)
		resize(t, path, RegularFilterHeaderSize)

		assertion := &FilterHeader{
			Height:     indexedHeight + 1,
			FilterHash: chainhash.Hash{0x01},
		}
		store, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, assertion)
		require.NoError(t, err)
		reopened = store.(*filterHeaderStore).headerStore
		t.Cleanup(func() { _ = store.(*filterHeaderStore).Close() })

		// Reconciliation must have trimmed the unindexed height before the
		// assertion ran, so the store remains at indexedHeight instead of resetting.
		tip, tipHeight, err := store.ChainTip()
		require.NoError(t, err)
		require.EqualValues(t, indexedHeight, tipHeight)
		require.Equal(t, chain[indexedHeight-1].FilterHash, *tip)
		require.EqualValues(t, (indexedHeight+1)*RegularFilterHeaderSize, fileSize(t, path))
	})
}

// TestHeaderStoreCorrupt verifies that irreconcilable on-disk inconsistencies
// return ErrHeaderStoreCorrupt without panicking.
func TestHeaderStoreCorrupt(t *testing.T) {
	t.Parallel()

	newBlockStore := func(t *testing.T) (walletdb.DB, string) {
		cleanUp, db, dir, bhs, err := createTestBlockHeaderStore()
		require.NoError(t, err)
		t.Cleanup(cleanUp)

		require.NoError(t, bhs.WriteHeaders(createTestBlockHeaderChain(5)...))
		require.NoError(t, bhs.Close())

		return db, dir
	}

	t.Run("block header index lost", func(t *testing.T) {
		t.Parallel()

		db, dir := newBlockStore(t)
		err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.DeleteTopLevelBucket(indexBucket)
		})
		require.NoError(t, err)

		_, err = NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
	})

	t.Run("block header tip differs from the file", func(t *testing.T) {
		t.Parallel()

		db, dir := newBlockStore(t)
		path := filepath.Join(dir, BlockHeadersFileName)
		data, err := os.ReadFile(path)
		require.NoError(t, err)
		data[len(data)-1] ^= 0xff
		require.NoError(t, os.WriteFile(path, data, 0o644))

		_, err = NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
	})

	t.Run("short block file with corrupt surviving header", func(t *testing.T) {
		t.Parallel()

		db, dir := newBlockStore(t)
		path := filepath.Join(dir, BlockHeadersFileName)
		resize(t, path, -2*BlockHeaderSize)
		data, err := os.ReadFile(path)
		require.NoError(t, err)
		data[len(data)-1] ^= 0xff
		require.NoError(t, os.WriteFile(path, data, 0o644))

		_, err = NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
	})

	t.Run("corrupt short tip hash bytes do not panic", func(t *testing.T) {
		t.Parallel()

		db, dir := newBlockStore(t)
		err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.ReadWriteBucket(indexBucket).Put(blockTip, []byte{0x01})
		})
		require.NoError(t, err)

		_, err = NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
	})

	t.Run("filter header tip lost", func(t *testing.T) {
		t.Parallel()

		cleanUp, db, dir, fhs, err := createTestFilterHeaderStore()
		require.NoError(t, err)
		defer cleanUp()

		chain := createTestFilterHeaderChain(5)
		preloadBlockIndex(t, db, chain)
		require.NoError(t, fhs.WriteHeaders(chain...))
		require.NoError(t, fhs.(*filterHeaderStore).Close())

		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.ReadWriteBucket(indexBucket).Delete(regFilterTip)
		})
		require.NoError(t, err)

		_, err = NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
	})

	t.Run("corrupt genesis filter header at height 0", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)

		bStore, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		t.Cleanup(func() { _ = bStore.(*blockHeaderStore).Close() })

		fStore, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		require.NoError(t, fStore.(*filterHeaderStore).Close())

		path := filepath.Join(dir, RegFilterHeadersFileName)
		require.NoError(t, os.WriteFile(path, make([]byte, RegularFilterHeaderSize), 0o644))

		_, err = NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
	})

	t.Run("corrupt genesis filter header at non-zero height", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)

		fhs, chain := newFilterStoreWithChain(t, dir, db)
		require.NoError(t, fhs.WriteHeaders(chain...))
		require.NoError(t, fhs.Close())

		path := filepath.Join(dir, RegFilterHeadersFileName)
		data, err := os.ReadFile(path)
		require.NoError(t, err)
		data[0] ^= 0xff
		require.NoError(t, os.WriteFile(path, data, 0o644))

		_, err = NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
	})
}

// failNthViewDB fails the failAt-th View call (1-indexed) with errInjected.
type failNthViewDB struct {
	walletdb.DB

	failAt int
	views  int
}

func (f *failNthViewDB) View(fn func(tx walletdb.ReadTx) error, reset func()) error {
	f.views++
	if f.views == f.failAt {
		return errInjected
	}
	return f.DB.View(fn, reset)
}

// TestGenesisInitCrashRecovery verifies that crashing after writing the genesis
// header to disk but before committing the tip index reopens cleanly instead of
// misreporting ErrHeaderStoreCorrupt, while genuinely corrupt genesis bytes or
// malformed tips are still rejected.
func TestGenesisInitCrashRecovery(t *testing.T) {
	t.Parallel()

	t.Run("fresh block store crash before index commit", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)

		store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		require.NoError(t, store.(*blockHeaderStore).Close())

		// Leave the valid 108-byte genesis file intact while removing the
		// uncommitted index entries and tip key.
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.DeleteTopLevelBucket(indexBucket)
		})
		require.NoError(t, err)

		reopened, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		bhs := reopened.(*blockHeaderStore)
		t.Cleanup(func() { _ = bhs.Close() })

		tipHdr, tipHeight, err := bhs.ChainTip()
		require.NoError(t, err)
		require.Zero(t, tipHeight)
		require.Equal(t, *chaincfg.SimNetParams.GenesisHash, tipHdr.BlockHash())

		chain := createTestBlockHeaderChain(3)
		require.NoError(t, bhs.WriteHeaders(chain...))
		require.NoError(t, bhs.CheckConnectivity())
	})

	t.Run("block empty-file reset crash with dangling tip", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)

		store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		chain := createTestBlockHeaderChain(3)
		require.NoError(t, store.WriteHeaders(chain...))
		require.NoError(t, store.(*blockHeaderStore).Close())

		// Simulate dropEntriesAbove(0) committing and appendRaw(genesis)
		// finishing before addHeaders updates blockTip.
		require.NoError(t, os.Truncate(filepath.Join(dir, BlockHeadersFileName), BlockHeaderSize))
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return dropEntriesAbove(tx.ReadWriteBucket(indexBucket), 0)
		})
		require.NoError(t, err)

		reopened, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		bhs := reopened.(*blockHeaderStore)
		t.Cleanup(func() { _ = bhs.Close() })

		tipHdr, tipHeight, err := bhs.ChainTip()
		require.NoError(t, err)
		require.Zero(t, tipHeight)
		require.Equal(t, *chaincfg.SimNetParams.GenesisHash, tipHdr.BlockHash())

		require.NoError(t, bhs.WriteHeaders(chain...))
		require.NoError(t, bhs.CheckConnectivity())
	})

	t.Run("fresh filter store crash preserves synced block headers", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)

		bStore, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		t.Cleanup(func() { _ = bStore.(*blockHeaderStore).Close() })
		blocks := createTestBlockHeaderChain(5)
		require.NoError(t, bStore.WriteHeaders(blocks...))

		fStore, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		wantGenesis, err := fStore.FetchHeaderByHeight(0)
		require.NoError(t, err)
		require.NoError(t, fStore.(*filterHeaderStore).Close())

		// Remove regFilterTip to match a crash after appendRaw(genesis) and
		// before truncateIndices commits the filter tip.
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.ReadWriteBucket(indexBucket).Delete(regFilterTip)
		})
		require.NoError(t, err)

		reopened, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		t.Cleanup(func() { _ = reopened.(*filterHeaderStore).Close() })

		tipHash, tipHeight, err := reopened.ChainTip()
		require.NoError(t, err)
		require.Zero(t, tipHeight)
		require.Equal(t, *wantGenesis, *tipHash)

		_, blockTipHeight, err := bStore.ChainTip()
		require.NoError(t, err)
		require.EqualValues(t, 5, blockTipHeight)
	})

	t.Run("corrupt genesis bytes or malformed tip still fail as corrupt", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)

		bStore, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		require.NoError(t, bStore.(*blockHeaderStore).Close())

		// Malformed short blockTip on a genesis-only store must still report corruption.
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.ReadWriteBucket(indexBucket).Put(blockTip, []byte{0x01})
		})
		require.NoError(t, err)
		_, err = NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)

		// Corrupt block genesis bytes with missing tip must report corruption.
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.ReadWriteBucket(indexBucket).Delete(blockTip)
		})
		require.NoError(t, err)
		blockPath := filepath.Join(dir, BlockHeadersFileName)
		data, err := os.ReadFile(blockPath)
		require.NoError(t, err)
		data[0] ^= 0xff
		require.NoError(t, os.WriteFile(blockPath, data, 0o644))
		_, err = NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)

		// Corrupt filter genesis bytes with missing tip must report corruption.
		fStore, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		require.NoError(t, fStore.(*filterHeaderStore).Close())
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.ReadWriteBucket(indexBucket).Delete(regFilterTip)
		})
		require.NoError(t, err)
		filterPath := filepath.Join(dir, RegFilterHeadersFileName)
		fData, err := os.ReadFile(filterPath)
		require.NoError(t, err)
		fData[0] ^= 0xff
		require.NoError(t, os.WriteFile(filterPath, fData, 0o644))
		_, err = NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
	})

	t.Run("filter genesis recovery requires valid height-0 genesis index when block index exists", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)

		bStore, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		blocks := createTestBlockHeaderChain(5)
		require.NoError(t, bStore.WriteHeaders(blocks...))
		require.NoError(t, bStore.(*blockHeaderStore).Close())

		fStore, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		require.NoError(t, fStore.(*filterHeaderStore).Close())

		genesisHash := chaincfg.SimNetParams.GenesisHash

		assertNoFilterTip := func(t *testing.T) {
			t.Helper()
			require.NoError(t, walletdb.View(db, func(tx walletdb.ReadTx) error {
				require.Nil(t, tx.ReadBucket(indexBucket).Get(regFilterTip))
				return nil
			}))
		}

		// Delete regFilterTip and the height-0 genesis block entry while blockTip remains at height 5.
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			root := tx.ReadWriteBucket(indexBucket)
			if err := root.Delete(regFilterTip); err != nil {
				return err
			}
			return deleteHeaderEntries(root, []*chainhash.Hash{genesisHash})
		})
		require.NoError(t, err)

		_, err = NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
		assertNoFilterTip(t)

		// Genesis indexed at a non-zero height must also fail as corrupt without persisting regFilterTip.
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return putHeaderEntry(tx.ReadWriteBucket(indexBucket), headerEntry{
				hash:   *genesisHash,
				height: 2,
			})
		})
		require.NoError(t, err)

		_, err = NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
		assertNoFilterTip(t)

		// Restore genesis at height 0, then point blockTip at an unindexed hash (dangling blockTip).
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			root := tx.ReadWriteBucket(indexBucket)
			if err := putHeaderEntry(root, headerEntry{hash: *genesisHash, height: 0}); err != nil {
				return err
			}
			dangling := chainhash.HashH([]byte("unindexed-block-tip"))
			return root.Put(blockTip, dangling[:])
		})
		require.NoError(t, err)

		_, err = NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
		assertNoFilterTip(t)

		// Malformed short blockTip must also report ErrHeaderStoreCorrupt without persisting regFilterTip.
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.ReadWriteBucket(indexBucket).Put(blockTip, []byte{0x01})
		})
		require.NoError(t, err)

		_, err = NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
		assertNoFilterTip(t)

		// Transient DB View errors on blockIndex.chainTip or heightFromHash stay unwrapped.
		tip5 := blocks[len(blocks)-1].BlockHash()
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.ReadWriteBucket(indexBucket).Put(blockTip, tip5[:])
		})
		require.NoError(t, err)

		for _, failOnView := range []int{2, 3} {
			hookDB := &failNthViewDB{DB: db, failAt: failOnView}
			_, err = NewFilterHeaderStore(dir, hookDB, RegularFilter, &chaincfg.SimNetParams, nil)
			require.ErrorIs(t, err, errInjected)
			require.NotErrorIs(t, err, ErrHeaderStoreCorrupt)
			assertNoFilterTip(t)
		}

		// Standalone filter store (no blockTip) still recovers genesis cleanly.
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.ReadWriteBucket(indexBucket).Delete(blockTip)
		})
		require.NoError(t, err)

		reopened, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		t.Cleanup(func() { _ = reopened.(*filterHeaderStore).Close() })

		require.NoError(t, walletdb.View(db, func(tx walletdb.ReadTx) error {
			require.Equal(t, genesisHash[:], tx.ReadBucket(indexBucket).Get(regFilterTip))
			return nil
		}))
	})

	t.Run("block genesis recovery rejects foreign height-0 index entry", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)

		store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		require.NoError(t, store.(*blockHeaderStore).Close())

		foreignGenesis := chainhash.HashH([]byte("wrong-network-genesis"))
		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			root := tx.ReadWriteBucket(indexBucket)
			if err := root.Delete(blockTip); err != nil {
				return err
			}
			if err := deleteHeaderEntries(root, []*chainhash.Hash{chaincfg.SimNetParams.GenesisHash}); err != nil {
				return err
			}
			return putHeaderEntry(root, headerEntry{hash: foreignGenesis, height: 0})
		})
		require.NoError(t, err)

		_, err = NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.ErrorIs(t, err, ErrHeaderStoreCorrupt)
	})
}

// TestHeaderStoreTransientErrorsNotCorrupt verifies that OS and database errors
// during startup reconciliation are never misclassified as ErrHeaderStoreCorrupt.
func TestHeaderStoreTransientErrorsNotCorrupt(t *testing.T) {
	t.Parallel()

	t.Run("closed db on block store open", func(t *testing.T) {
		t.Parallel()

		cleanUp, db, dir, bhs, err := createTestBlockHeaderStore()
		require.NoError(t, err)
		defer cleanUp()

		require.NoError(t, bhs.WriteHeaders(createTestBlockHeaderChain(3)...))
		require.NoError(t, bhs.Close())
		require.NoError(t, db.Close())

		_, err = NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.Error(t, err)
		require.NotErrorIs(t, err, ErrHeaderStoreCorrupt)
	})

	t.Run("os truncate error during block reconcile", func(t *testing.T) {
		t.Parallel()

		cleanUp, _, dir, bhs, err := createTestBlockHeaderStore()
		require.NoError(t, err)
		defer cleanUp()

		require.NoError(t, bhs.WriteHeaders(createTestBlockHeaderChain(3)...))
		path := filepath.Join(dir, BlockHeadersFileName)
		resize(t, path, BlockHeaderSize/2)

		osErr := errors.New("sharing violation")
		bhs.truncateByPath = true
		bhs.truncatePath = func(string, int64) error { return osErr }

		err = bhs.reconcile(&chaincfg.SimNetParams)
		require.ErrorIs(t, err, osErr)
		require.NotErrorIs(t, err, ErrHeaderStoreCorrupt)
	})

	t.Run("os truncate error during filter reconcile", func(t *testing.T) {
		t.Parallel()

		cleanUp, db, dir, store, err := createTestFilterHeaderStore()
		require.NoError(t, err)
		defer cleanUp()

		fhs := store.(*filterHeaderStore)
		chain := createTestFilterHeaderChain(3)
		preloadBlockIndex(t, db, chain)
		require.NoError(t, fhs.WriteHeaders(chain...))
		path := filepath.Join(dir, RegFilterHeadersFileName)
		resize(t, path, RegularFilterHeaderSize/2)

		osErr := errors.New("sharing violation")
		fhs.truncateByPath = true
		fhs.truncatePath = func(string, int64) error { return osErr }

		err = fhs.reconcile(db, RegularFilter, &chaincfg.SimNetParams, RegularFilterHeaderSize)
		require.ErrorIs(t, err, osErr)
		require.NotErrorIs(t, err, ErrHeaderStoreCorrupt)
	})

	t.Run("transient db view error on open", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)
		bhs, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		require.NoError(t, bhs.WriteHeaders(createTestBlockHeaderChain(3)...))
		require.NoError(t, bhs.(*blockHeaderStore).Close())

		fhs, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		require.NoError(t, fhs.(*filterHeaderStore).Close())

		db.failViews = true
		_, err = NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.ErrorIs(t, err, errInjected)
		require.NotErrorIs(t, err, ErrHeaderStoreCorrupt)

		_, err = NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.ErrorIs(t, err, errInjected)
		require.NotErrorIs(t, err, ErrHeaderStoreCorrupt)
		db.failViews = false
	})

	t.Run("non-EOF read error during block reconcile", func(t *testing.T) {
		t.Parallel()

		cleanUp, _, _, bhs, err := createTestBlockHeaderStore()
		require.NoError(t, err)
		defer cleanUp()

		require.NoError(t, bhs.WriteHeaders(createTestBlockHeaderChain(3)...))

		ioErr := errors.New("disk I/O error")
		bhs.file = &mockFile{
			File: bhs.file.(*os.File),
			readAtFn: func([]byte, int64) (int, error) {
				return 0, ioErr
			},
		}

		err = bhs.reconcile(&chaincfg.SimNetParams)
		require.Error(t, err)
		require.ErrorContains(t, err, ioErr.Error())
		require.NotErrorIs(t, err, ErrHeaderStoreCorrupt)
	})

	t.Run("non-EOF read error during filter reconcile", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db := newFaultyDB(t, dir)
		fhs, chain := newFilterStoreWithChain(t, dir, db)
		require.NoError(t, fhs.WriteHeaders(chain...))

		ioErr := errors.New("disk I/O error")
		fhs.file = &mockFile{
			File: fhs.file.(*os.File),
			readAtFn: func([]byte, int64) (int, error) {
				return 0, ioErr
			},
		}

		err := fhs.reconcile(db, RegularFilter, &chaincfg.SimNetParams, RegularFilterHeaderSize)
		require.Error(t, err)
		require.ErrorContains(t, err, ioErr.Error())
		require.NotErrorIs(t, err, ErrHeaderStoreCorrupt)
	})
}

// TestHeaderStoreCloseAndLocking verifies that Close is idempotent, propagates
// close errors, leaves post-close reads returning os.ErrClosed without
// panicking, and serializes with FetchHeaderAncestors and Windows-style
// close-truncate-reopen under the race detector.
func TestHeaderStoreCloseAndLocking(t *testing.T) {
	t.Parallel()

	t.Run("idempotent close and post-close reads", func(t *testing.T) {
		t.Parallel()

		cleanUp, _, _, bhs, err := createTestBlockHeaderStore()
		require.NoError(t, err)
		defer cleanUp()

		require.NoError(t, bhs.Close())
		require.NoError(t, bhs.Close())

		_, err = bhs.FetchHeaderByHeight(0)
		require.Error(t, err)
		var notFound *ErrHeaderNotFound
		require.ErrorAs(t, err, &notFound)
		require.ErrorIs(t, notFound.error, os.ErrClosed)
	})

	t.Run("post-close reads above repairSize return os.ErrClosed", func(t *testing.T) {
		t.Parallel()

		t.Run("block", func(t *testing.T) {
			t.Parallel()

			dir := t.TempDir()
			db := newFaultyDB(t, dir)
			store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
			require.NoError(t, err)
			bhs := store.(*blockHeaderStore)
			t.Cleanup(func() { _ = bhs.Close() })

			chain := createTestBlockHeaderChain(3)
			require.NoError(t, bhs.WriteHeaders(chain[:2]...))

			injectTruncateFault(bhs.headerFile, truncateModes[0], func() bool { return true }, errInjected)
			db.failUpdates = true
			require.Error(t, bhs.WriteHeaders(chain[2]))
			db.failUpdates = false

			require.NoError(t, bhs.Close())

			_, err = bhs.FetchHeaderByHeight(3)
			var notFound *ErrHeaderNotFound
			require.ErrorAs(t, err, &notFound)
			require.ErrorIs(t, notFound.error, os.ErrClosed)

			_, err = bhs.readHeaderRange(0, 3)
			require.ErrorIs(t, err, os.ErrClosed)
		})

		t.Run("filter", func(t *testing.T) {
			t.Parallel()

			dir := t.TempDir()
			db := newFaultyDB(t, dir)
			fhs, chain := newFilterStoreWithChain(t, dir, db)
			require.NoError(t, fhs.WriteHeaders(chain[:2]...))

			injectTruncateFault(fhs.headerFile, truncateModes[0], func() bool { return true }, errInjected)
			db.failUpdates = true
			require.Error(t, fhs.WriteHeaders(chain[2]))
			db.failUpdates = false

			require.NoError(t, fhs.Close())

			_, err := fhs.FetchHeaderByHeight(3)
			var notFound *ErrHeaderNotFound
			require.ErrorAs(t, err, &notFound)
			require.ErrorIs(t, notFound.error, os.ErrClosed)

			_, _, err = fhs.FetchHeaderAncestors(1, &chain[2].HeaderHash)
			require.ErrorIs(t, err, os.ErrClosed)
		})
	})

	t.Run("propagates close error once", func(t *testing.T) {
		t.Parallel()

		cleanUp, _, _, bhs, err := createTestBlockHeaderStore()
		require.NoError(t, err)
		defer cleanUp()

		closeErr := errors.New("close failed")
		orig := bhs.file.(*os.File)
		calls := 0
		bhs.file = &mockFile{
			File: orig,
			closeFn: func() error {
				calls++
				_ = orig.Close()
				return closeErr
			},
		}

		require.ErrorIs(t, bhs.Close(), closeErr)
		require.NoError(t, bhs.Close())
		require.Equal(t, 1, calls)
	})

	t.Run("block concurrent FetchHeaderAncestors truncateReopen and Close", func(t *testing.T) {
		t.Parallel()

		cleanUp, _, _, bhs, err := createTestBlockHeaderStore()
		require.NoError(t, err)
		defer cleanUp()

		chain := createTestBlockHeaderChain(6)
		require.NoError(t, bhs.WriteHeaders(chain[:5]...))
		bhs.truncateByPath = true

		stopHash := chain[2].BlockHash()
		var wg sync.WaitGroup
		start := make(chan struct{})
		active := make(chan struct{})
		var activeOnce sync.Once

		for range 4 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				for range 40 {
					_, _, _ = bhs.FetchHeaderAncestors(2, &stopHash)
					activeOnce.Do(func() { close(active) })
				}
			}()
		}

		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for range 15 {
				if _, err := bhs.RollbackLastBlock(); err != nil {
					return
				}
				if err := bhs.WriteHeaders(chain[4]); err != nil {
					return
				}
			}
		}()

		close(start)
		<-active
		require.NoError(t, bhs.Close())
		wg.Wait()
	})

	t.Run("filter concurrent FetchHeaderAncestors truncateReopen and Close", func(t *testing.T) {
		t.Parallel()

		cleanUp, db, _, store, err := createTestFilterHeaderStore()
		require.NoError(t, err)
		defer cleanUp()

		fhs := store.(*filterHeaderStore)
		chain := createTestFilterHeaderChain(6)
		preloadBlockIndex(t, db, chain)
		require.NoError(t, fhs.WriteHeaders(chain[:5]...))
		fhs.truncateByPath = true

		stopHash := chain[2].HeaderHash
		var wg sync.WaitGroup
		start := make(chan struct{})
		active := make(chan struct{})
		var activeOnce sync.Once

		for range 4 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				for range 40 {
					_, _, _ = fhs.FetchHeaderAncestors(2, &stopHash)
					activeOnce.Do(func() { close(active) })
				}
			}()
		}

		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for range 15 {
				if _, err := fhs.RollbackLastBlock(&chain[3].HeaderHash); err != nil {
					return
				}
				if err := fhs.WriteHeaders(chain[4]); err != nil {
					return
				}
			}
		}()

		close(start)
		<-active
		require.NoError(t, fhs.Close())
		wg.Wait()
	})
}

// TestBlockLocatorConcurrentCloseNoDeadlock verifies that LatestBlockLocator
// and BlockLocatorFromHash do not recursively re-acquire h.mtx.RLock while a
// writer (Close) is waiting on h.mtx.Lock, which deadlocks sync.RWMutex.
func TestBlockLocatorConcurrentCloseNoDeadlock(t *testing.T) {
	t.Parallel()

	callers := []struct {
		name string
		call func(bhs *blockHeaderStore, tipHash *chainhash.Hash) (int, error)
	}{
		{
			name: "LatestBlockLocator",
			call: func(bhs *blockHeaderStore, _ *chainhash.Hash) (int, error) {
				loc, err := bhs.LatestBlockLocator()
				return len(loc), err
			},
		},
		{
			name: "BlockLocatorFromHash",
			call: func(bhs *blockHeaderStore, tipHash *chainhash.Hash) (int, error) {
				loc, err := bhs.BlockLocatorFromHash(tipHash)
				return len(loc), err
			},
		},
	}

	for _, tc := range callers {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			dir := t.TempDir()
			db := newFaultyDB(t, dir)
			store, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
			require.NoError(t, err)
			bhs := store.(*blockHeaderStore)

			chain := createTestBlockHeaderChain(3)
			require.NoError(t, bhs.WriteHeaders(chain...))
			tipHash := chain[len(chain)-1].BlockHash()

			orig := bhs.file.(*os.File)
			inFirstRead := make(chan struct{})
			stopWait := make(chan struct{})
			var firstOnce sync.Once

			bhs.file = &mockFile{
				File: orig,
				readAtFn: func(p []byte, off int64) (int, error) {
					firstOnce.Do(func() {
						close(inFirstRead)
						// Wait until Close has entered h.mtx.Lock() and marked
						// a pending writer, which makes TryRLock return false.
						for {
							select {
							case <-stopWait:
								return
							default:
							}
							if !bhs.mtx.TryRLock() {
								return
							}
							bhs.mtx.RUnlock()
							runtime.Gosched()
						}
					})
					return orig.ReadAt(p, off)
				},
			}

			type locRes struct {
				n   int
				err error
			}
			locDone := make(chan locRes, 1)
			closeDone := make(chan error, 1)

			go func() {
				n, err := tc.call(bhs, &tipHash)
				locDone <- locRes{n: n, err: err}
			}()
			go func() {
				<-inFirstRead
				closeDone <- bhs.Close()
			}()

			deadline := time.NewTimer(2 * time.Second)
			defer deadline.Stop()

			var (
				gotLoc   bool
				gotClose bool
			)
			for !gotLoc || !gotClose {
				select {
				case res := <-locDone:
					require.NoError(t, res.err)
					require.Equal(t, 4, res.n)
					gotLoc = true
				case err := <-closeDone:
					require.NoError(t, err)
					gotClose = true
				case <-deadline.C:
					close(stopWait)
					_ = orig.Close()
					t.Fatalf("%s deadlocked against concurrent Close", tc.name)
				}
			}
		})
	}
}

// TODO(roasbeef): combined re-org scenarios
