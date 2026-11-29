package headerfs

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil/gcs/builder"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// buildPreChangeStoreFixture writes block_headers.bin, reg_filter_headers.bin,
// and the bbolt header-index bucket directly in the exact pre-change
// (origin/master) format without going through WriteHeaders.
func buildPreChangeStoreFixture(t *testing.T, dir string, numBlocks uint32,
	legacyRootCount uint32) (walletdb.DB, []BlockHeader, []FilterHeader) {

	t.Helper()

	params := &chaincfg.SimNetParams
	genesisHdr := params.GenesisBlock.BlockHeader()
	genesisHash := genesisHdr.BlockHash()

	basicFilter, err := builder.BuildBasicFilter(params.GenesisBlock, nil)
	require.NoError(t, err)
	genesisFilterHash, err := builder.MakeHeaderForFilter(basicFilter, genesisHdr.PrevBlock)
	require.NoError(t, err)

	blocks := make([]BlockHeader, 0, numBlocks+1)
	filters := make([]FilterHeader, 0, numBlocks+1)
	blocks = append(blocks, BlockHeader{BlockHeader: genesisHdr, Height: 0})
	filters = append(filters, FilterHeader{
		HeaderHash: genesisHash,
		FilterHash: genesisFilterHash,
		Height:     0,
	})

	prev := genesisHdr
	for i := uint32(1); i <= numBlocks; i++ {
		hdr := &wire.BlockHeader{
			Bits:      i,
			Timestamp: prev.Timestamp.Add(time.Minute),
			PrevBlock: prev.BlockHash(),
		}
		blocks = append(blocks, BlockHeader{BlockHeader: hdr, Height: i})
		filters = append(filters, FilterHeader{
			HeaderHash: hdr.BlockHash(),
			FilterHash: chainhash.HashH(hdr.PrevBlock[:]),
			Height:     i,
		})
		prev = hdr
	}

	var blockBuf bytes.Buffer
	var filterBuf bytes.Buffer
	for i := range blocks {
		require.NoError(t, blocks[i].Serialize(&blockBuf))
		_, err := filterBuf.Write(filters[i].FilterHash[:])
		require.NoError(t, err)
	}
	require.NoError(t, os.WriteFile(filepath.Join(dir, BlockHeadersFileName), blockBuf.Bytes(), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(dir, RegFilterHeadersFileName), filterBuf.Bytes(), 0o644))

	db, err := walletdb.Create("bdb", filepath.Join(dir, "neutrino.db"), true, 10*time.Second, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })

	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		root, err := tx.CreateTopLevelBucket(indexBucket)
		if err != nil {
			return err
		}

		for i, blk := range blocks {
			hash := blk.BlockHash()
			var heightBytes [4]byte
			binary.BigEndian.PutUint32(heightBytes[:], blk.Height)

			if uint32(i) < legacyRootCount {
				if err := root.Put(hash[:], heightBytes[:]); err != nil {
					return err
				}
				continue
			}

			sub, err := root.CreateBucketIfNotExists(hash[:numSubBucketBytes])
			if err != nil {
				return err
			}
			if err := sub.Put(hash[:], heightBytes[:]); err != nil {
				return err
			}
		}

		tipHash := blocks[len(blocks)-1].BlockHash()
		if err := root.Put(blockTip, tipHash[:]); err != nil {
			return err
		}
		return root.Put(regFilterTip, tipHash[:])
	})
	require.NoError(t, err)

	return db, blocks, filters
}

func fileSHA256(t *testing.T, path string) [32]byte {
	t.Helper()

	data, err := os.ReadFile(path)
	require.NoError(t, err)
	return sha256.Sum256(data)
}

// TestPreChangeStoreCompatibility verifies that header stores written in the
// pre-change on-disk layout open unchanged, support legacy root-bucket entries,
// and recover pre-existing short-file crash states in place.
func TestPreChangeStoreCompatibility(t *testing.T) {
	t.Parallel()

	t.Run("healthy pre-change store opens unchanged", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db, blocks, filters := buildPreChangeStoreFixture(t, dir, 5, 0)

		blockPath := filepath.Join(dir, BlockHeadersFileName)
		filterPath := filepath.Join(dir, RegFilterHeadersFileName)
		blockHashBefore := fileSHA256(t, blockPath)
		filterHashBefore := fileSHA256(t, filterPath)

		bhs, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		t.Cleanup(func() { _ = bhs.(io.Closer).Close() })

		fhs, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		t.Cleanup(func() { _ = fhs.(io.Closer).Close() })

		// Opening a healthy store must leave both flat files byte-for-byte intact.
		require.Equal(t, blockHashBefore, fileSHA256(t, blockPath))
		require.Equal(t, filterHashBefore, fileSHA256(t, filterPath))

		tipHdr, tipHeight, err := bhs.ChainTip()
		require.NoError(t, err)
		require.EqualValues(t, 5, tipHeight)
		require.Equal(t, blocks[5].BlockHash(), tipHdr.BlockHash())
		require.NoError(t, bhs.(*blockHeaderStore).CheckConnectivity())

		tipFilter, filterHeight, err := fhs.ChainTip()
		require.NoError(t, err)
		require.EqualValues(t, 5, filterHeight)
		require.Equal(t, filters[5].FilterHash, *tipFilter)

		// Appending on top of a pre-change store must continue cleanly.
		nextHdr := &wire.BlockHeader{
			Bits:      6,
			Timestamp: blocks[5].Timestamp.Add(time.Minute),
			PrevBlock: blocks[5].BlockHash(),
		}
		require.NoError(t, bhs.WriteHeaders(BlockHeader{BlockHeader: nextHdr, Height: 6}))
		require.NoError(t, fhs.WriteHeaders(FilterHeader{
			HeaderHash: nextHdr.BlockHash(),
			FilterHash: chainhash.HashH(nextHdr.PrevBlock[:]),
			Height:     6,
		}))
		require.NoError(t, bhs.(*blockHeaderStore).CheckConnectivity())
	})

	t.Run("legacy root-bucket entries open and recover", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db, blocks, filters := buildPreChangeStoreFixture(t, dir, 5, 4)

		bhs, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		for _, blk := range blocks {
			h := blk.BlockHash()
			gotHeight, err := bhs.HeightFromHash(&h)
			require.NoError(t, err)
			require.Equal(t, blk.Height, gotHeight)
		}
		require.NoError(t, bhs.(io.Closer).Close())

		// Truncate back to height 2 (stored in the root bucket) and reopen.
		require.NoError(t, os.Truncate(filepath.Join(dir, BlockHeadersFileName), 3*BlockHeaderSize))
		require.NoError(t, os.Truncate(filepath.Join(dir, RegFilterHeadersFileName), 3*RegularFilterHeaderSize))

		bhs, err = NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		t.Cleanup(func() { _ = bhs.(io.Closer).Close() })
		_, tipHeight, err := bhs.ChainTip()
		require.NoError(t, err)
		require.EqualValues(t, 2, tipHeight)

		fhs, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		t.Cleanup(func() { _ = fhs.(io.Closer).Close() })
		tipFilter, filterHeight, err := fhs.ChainTip()
		require.NoError(t, err)
		require.EqualValues(t, 2, filterHeight)
		require.Equal(t, filters[2].FilterHash, *tipFilter)
	})

	t.Run("pre-change short-file crash state recovers in place", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		db, blocks, filters := buildPreChangeStoreFixture(t, dir, 5, 0)

		// Older releases could persist the bbolt index ahead of the flat files.
		require.NoError(t, os.Truncate(filepath.Join(dir, BlockHeadersFileName), 4*BlockHeaderSize))
		require.NoError(t, os.Truncate(filepath.Join(dir, RegFilterHeadersFileName), 5*RegularFilterHeaderSize))

		bhs, err := NewBlockHeaderStore(dir, db, &chaincfg.SimNetParams)
		require.NoError(t, err)
		t.Cleanup(func() { _ = bhs.(io.Closer).Close() })

		fhs, err := NewFilterHeaderStore(dir, db, RegularFilter, &chaincfg.SimNetParams, nil)
		require.NoError(t, err)
		t.Cleanup(func() { _ = fhs.(io.Closer).Close() })

		tipHdr, tipHeight, err := bhs.ChainTip()
		require.NoError(t, err)
		require.EqualValues(t, 3, tipHeight)
		require.Equal(t, blocks[3].BlockHash(), tipHdr.BlockHash())
		require.NoError(t, bhs.(*blockHeaderStore).CheckConnectivity())

		tipFilter, filterHeight, err := fhs.ChainTip()
		require.NoError(t, err)
		require.EqualValues(t, 3, filterHeight)
		require.Equal(t, filters[3].FilterHash, *tipFilter)
		requireFileLen(t, filepath.Join(dir, RegFilterHeadersFileName), 3, RegularFilterHeaderSize)
	})
}
