package wallet

import (
	"fmt"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	// defaultBlockInterval is the default time interval between any two
	// blocks in a mocked chain.
	defaultBlockInterval = 10 * time.Minute
)

var (
	// chainParams are the chain parameters used throughout the wallet
	// tests.
	chainParams = chaincfg.MainNetParams
)

// mockChainConn is a mock in-memory implementation of the chainConn interface
// that will be used for the birthday block sanity check tests. The struct is
// capable of being backed by a chain in order to reproduce real-world
// scenarios.
type mockChainConn struct {
	chainTip    uint32
	blockHashes map[uint32]chainhash.Hash
	blocks      map[chainhash.Hash]*wire.MsgBlock
}

var _ chainConn = (*mockChainConn)(nil)

// createMockChainConn creates a new mock chain connection backed by a chain
// with N blocks. Each block has a timestamp that is exactly blockInterval after
// the previous block's timestamp.
func createMockChainConn(genesis *wire.MsgBlock, n uint32,
	blockInterval time.Duration) *mockChainConn {

	c := &mockChainConn{
		chainTip:    n,
		blockHashes: make(map[uint32]chainhash.Hash),
		blocks:      make(map[chainhash.Hash]*wire.MsgBlock),
	}

	genesisHash := genesis.BlockHash()
	c.blockHashes[0] = genesisHash
	c.blocks[genesisHash] = genesis

	for i := uint32(1); i <= n; i++ {
		prevTimestamp := c.blocks[c.blockHashes[i-1]].BlockHeader().Timestamp
		block := &wire.MsgBlock{
			MsgHeader: wire.MsgHeader{BlockHeader: wire.BlockHeader{
				Timestamp: prevTimestamp.Add(blockInterval),
			}},
		}

		blockHash := block.BlockHash()
		c.blockHashes[i] = blockHash
		c.blocks[blockHash] = block
	}

	return c
}

// GetBestBlock returns the hash and height of the best block known to the
// backend.
func (c *mockChainConn) GetBestBlock() (*chainhash.Hash, int32, error) {
	bestHash, ok := c.blockHashes[c.chainTip]
	if !ok {
		return nil, 0, fmt.Errorf("block with height %d not found",
			c.chainTip)
	}

	return &bestHash, int32(c.chainTip), nil
}

// GetBlockHash returns the hash of the block with the given height.
func (c *mockChainConn) GetBlockHash(height int64) (*chainhash.Hash, error) {
	hash, ok := c.blockHashes[uint32(height)]
	if !ok {
		return nil, fmt.Errorf("block with height %d not found", height)
	}

	return &hash, nil
}

// GetBlockHeader returns the header for the block with the given hash.
func (c *mockChainConn) GetBlockHeader(hash *chainhash.Hash) (*wire.BlockHeader, error) {
	block, ok := c.blocks[*hash]
	if !ok {
		return nil, fmt.Errorf("header for block %v not found", hash)
	}

	return block.BlockHeader(), nil
}

// mockBirthdayStore is a mock in-memory implementation of the birthdayStore interface
// that will be used for the birthday block sanity check tests.
type mockBirthdayStore struct {
	birthday              time.Time
	birthdayBlock         *waddrmgr.BlockStamp
	birthdayBlockVerified bool
	syncedTo              waddrmgr.BlockStamp
}

var _ birthdayStore = (*mockBirthdayStore)(nil)

// Birthday returns the birthday timestamp of the wallet.
func (s *mockBirthdayStore) Birthday() time.Time {
	return s.birthday
}

// BirthdayBlock returns the birthday block of the wallet.
func (s *mockBirthdayStore) BirthdayBlock() (waddrmgr.BlockStamp, bool, error) {
	if s.birthdayBlock == nil {
		err := waddrmgr.ManagerError{
			ErrorCode: waddrmgr.ErrBirthdayBlockNotSet,
		}
		return waddrmgr.BlockStamp{}, false, err
	}

	return *s.birthdayBlock, s.birthdayBlockVerified, nil
}

// SetBirthdayBlock updates the birthday block of the wallet to the given block.
// The boolean can be used to signal whether this block should be sanity checked
// the next time the wallet starts.
func (s *mockBirthdayStore) SetBirthdayBlock(block waddrmgr.BlockStamp) error {
	s.birthdayBlock = &block
	s.birthdayBlockVerified = true
	s.syncedTo = block
	return nil
}

// TestBirthdaySanityCheckEmptyBirthdayBlock ensures that a sanity check is not
// done if the birthday block does not exist in the first place.
func TestBirthdaySanityCheckEmptyBirthdayBlock(t *testing.T) {
	t.Parallel()

	birthdayBlock, err := birthdaySanityCheck(&mockChainConn{}, &mockBirthdayStore{})
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrBirthdayBlockNotSet), "want ErrBirthdayBlockNotSet, got %v", err)
	require.Nil(t, birthdayBlock)
}

// TestBirthdaySanityCheckVerifiedBirthdayBlock ensures that a sanity check is
// not performed if the birthday block has already been verified.
func TestBirthdaySanityCheckVerifiedBirthdayBlock(t *testing.T) {
	t.Parallel()

	const chainTip = 5000
	chainConn := createMockChainConn(
		chainParams.GenesisBlock, chainTip, defaultBlockInterval,
	)
	expectedBirthdayBlock := waddrmgr.BlockStamp{Height: 1337}

	// Our birthday store reflects that our birthday block has already been
	// verified and should not require a sanity check.
	birthdayStore := &mockBirthdayStore{
		birthdayBlock:         &expectedBirthdayBlock,
		birthdayBlockVerified: true,
		syncedTo: waddrmgr.BlockStamp{
			Height: chainTip,
		},
	}

	birthdayBlock, err := birthdaySanityCheck(chainConn, birthdayStore)
	require.NoError(t, err)
	require.Equal(t, expectedBirthdayBlock, *birthdayBlock)

	// The synced height would have moved to a new candidate had the check run.
	require.Equal(t, int32(chainTip), birthdayStore.syncedTo.Height)
}

// TestBirthdaySanityCheckEstimate ensures that a better birthday block candidate is found when the stored estimate
// is too far back or too far ahead in the chain, and that the synced height moves to it, so the wallet does not miss
// any events from that block on.
func TestBirthdaySanityCheckEstimate(t *testing.T) {
	t.Parallel()

	// The birthday is around the timestamp of the 1337th block of a 5000 block chain.
	genesisTimestamp := chainParams.GenesisBlock.BlockHeader().Timestamp
	birthday := genesisTimestamp.Add(1337 * defaultBlockInterval)
	chainConn := createMockChainConn(chainParams.GenesisBlock, 5000, defaultBlockInterval)
	bestBlock := chainConn.blocks[chainConn.blockHashes[5000]]

	tests := []struct {
		name     string
		estimate waddrmgr.BlockStamp
	}{
		{
			name:     "lower",
			estimate: waddrmgr.BlockStamp{Hash: *chainParams.GenesisHash, Timestamp: genesisTimestamp},
		},
		{
			name: "higher",
			estimate: waddrmgr.BlockStamp{
				Hash: bestBlock.BlockHash(), Height: 5000, Timestamp: bestBlock.BlockHeader().Timestamp,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			birthdayStore := &mockBirthdayStore{
				birthday:      birthday,
				birthdayBlock: &tt.estimate,
				syncedTo:      waddrmgr.BlockStamp{Height: 5000},
			}
			birthdayBlock, err := birthdaySanityCheck(chainConn, birthdayStore)
			require.NoError(t, err)
			assert.Less(t, birthday.Sub(birthdayBlock.Timestamp), birthdayBlockDelta)
			assert.Equal(t, *birthdayBlock, birthdayStore.syncedTo)
		})
	}
}
