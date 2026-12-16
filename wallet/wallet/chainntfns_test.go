package wallet

import (
	"fmt"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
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

// SetBirthdayBlock stores the given block as the verified birthday block and
// moves the synced tip up to it if the tip is below it.
func (s *mockBirthdayStore) SetBirthdayBlock(block waddrmgr.BlockStamp) error {
	s.birthdayBlock = &block
	s.birthdayBlockVerified = true
	if block.Height > s.syncedTo.Height {
		s.syncedTo = block
	}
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
// is too far back or too far ahead in the chain, and that a wallet already synced past it keeps its synced height.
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
			assert.Equal(t, int32(5000), birthdayStore.syncedTo.Height)
		})
	}
}

// fixedBirthdayStore is the wallet's birthday store with its birthday timestamp replaced. Release v1.1.5's
// importprivkey moved the birthday to the genesis time when it stored an unverified birthday block at genesis.
type fixedBirthdayStore struct {
	walletBirthdayStore
	birthday time.Time
}

func (s *fixedBirthdayStore) Birthday() time.Time {
	return s.birthday
}

// setUnverifiedGenesisBirthday stores the genesis block as an unverified birthday block, as v1.1.5's importprivkey
// did.
func setUnverifiedGenesisBirthday(t *testing.T, w *Wallet) {
	t.Helper()
	require.NoError(t, walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		genesis := waddrmgr.BlockStamp{Hash: branchHash(canonicalBranch, 0), Height: 0, Timestamp: branchTime(0)}
		return w.Manager.SetBirthdayBlock(tx.ReadWriteBucket(waddrmgrNamespaceKey), genesis, false)
	}))
}

// requireSyncState checks the stored birthday block and the synced tip, in memory and in the database.
func requireSyncState(t *testing.T, w *Wallet, birthday waddrmgr.BlockStamp, verified bool, tip waddrmgr.BlockStamp) {
	t.Helper()
	require.Equal(t, tip, w.Manager.SyncedTo())
	require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		gotBirthday, gotVerified, err := w.Manager.BirthdayBlock(ns)
		require.NoError(t, err)
		require.Equal(t, birthday, gotBirthday)
		require.Equal(t, verified, gotVerified)
		gotTip, err := waddrmgr.FetchSyncedTo(ns)
		require.NoError(t, err)
		require.Equal(t, tip, *gotTip)
		hash, err := w.Manager.BlockHash(ns, tip.Height)
		require.NoError(t, err)
		require.Equal(t, tip.Hash, *hash)
		return nil
	}))
}

func canonicalStamp(height int32) waddrmgr.BlockStamp {
	return waddrmgr.BlockStamp{Hash: branchHash(canonicalBranch, height), Height: height, Timestamp: branchTime(height)}
}

// TestBirthdaySanityCheckKeepsSyncedTip checks a wallet synced well past an unverified birthday block whose early
// block hashes are pruned. The check stores the located block as the verified birthday block and leaves the synced
// tip alone, and a second check does nothing.
func TestBirthdaySanityCheckKeepsSyncedTip(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		birthday time.Time
		located  int32
	}{
		{
			// Blocks are a minute apart, so the search stops at the first block within two hours of genesis.
			name:     "above genesis",
			birthday: branchTime(0),
			located:  62,
		},
		{
			// No block is within two hours of the birthday, so the search ends at genesis, the stored block.
			name:     "at genesis",
			birthday: branchTime(0).Add(-3 * time.Hour),
			located:  0,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			w := testWallet(t)
			syncManagerTo(t, w, canonicalBranch, tipHeight-10, tipHeight)
			setUnverifiedGenesisBirthday(t, w)
			store := &fixedBirthdayStore{walletBirthdayStore{db: w.db, manager: w.Manager}, tt.birthday}
			conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
			want := canonicalStamp(tt.located)

			got, err := birthdaySanityCheck(conn, store)
			require.NoError(t, err)
			require.Equal(t, want, *got)
			requireSyncState(t, w, want, true, canonicalStamp(tipHeight))

			calls := conn.blockHashCalls
			got, err = birthdaySanityCheck(conn, store)
			require.NoError(t, err)
			require.Equal(t, want, *got)
			require.Equal(t, calls, conn.blockHashCalls, "the second check searched the chain again")
			requireSyncState(t, w, want, true, canonicalStamp(tipHeight))
		})
	}
}

// TestBirthdaySanityCheckMovesTipUpToBirthday checks a wallet whose synced tip is below the located birthday block:
// the tip moves up to it although the hash below it is not stored, and the rollback check that follows at start-up
// finds the new tip on the chain.
func TestBirthdaySanityCheckMovesTipUpToBirthday(t *testing.T) {
	t.Parallel()

	w := testWallet(t)
	syncManagerTo(t, w, canonicalBranch, 1, 20)
	setUnverifiedGenesisBirthday(t, w)
	store := &fixedBirthdayStore{walletBirthdayStore{db: w.db, manager: w.Manager}, branchTime(0)}
	conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}
	want := canonicalStamp(62)

	got, err := birthdaySanityCheck(conn, store)
	require.NoError(t, err)
	require.Equal(t, want, *got)
	requireSyncState(t, w, want, true, want)

	require.NoError(t, w.rollbackToChain(conn, nil))
	require.Equal(t, want, w.Manager.SyncedTo())
}

// TestBirthdaySanityCheckFailedWrite checks that a failed write of the located birthday block leaves the birthday
// block and the synced tip as they were, whether or not the tip had to move.
func TestBirthdaySanityCheckFailedWrite(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		from, to int32
	}{
		{name: "tip above birthday", from: tipHeight - 10, to: tipHeight},
		{name: "tip below birthday", from: 1, to: 20},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			w := testWallet(t)
			syncManagerTo(t, w, canonicalBranch, tt.from, tt.to)
			setUnverifiedGenesisBirthday(t, w)
			db := &failBlockWrite{DB: w.db, fail: true}
			store := &fixedBirthdayStore{walletBirthdayStore{db: db, manager: w.Manager}, branchTime(0)}
			conn := &reorgChainConn{branch: canonicalBranch, tip: tipHeight}

			_, err := birthdaySanityCheck(conn, store)
			require.ErrorContains(t, err, "injected block commit failure")
			requireSyncState(t, w, canonicalStamp(0), false, canonicalStamp(tt.to))
			require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
				_, err := w.Manager.BlockHash(tx.ReadBucket(waddrmgrNamespaceKey), 62)
				require.True(t, waddrmgr.IsError(err, waddrmgr.ErrBlockNotFound), "want ErrBlockNotFound, got %v", err)
				return nil
			}))
		})
	}
}

// TestStartWithUnverifiedBirthdaySyncs starts the sync of a wallet synced to the chain tip, with an unverified
// birthday block at genesis and only its two newest block hashes stored. The sanity check locates a birthday block
// whose predecessor hash is not stored; the wallet must still make its rescan request from its tip and finish syncing.
func TestStartWithUnverifiedBirthdaySyncs(t *testing.T) {
	w := testWalletWithParams(t, &chaincfg.SimNetParams)
	t.Cleanup(func() {
		w.Stop()
		waitForShutdown(t, w)
	})
	w.chainClientLock.Lock()
	w.chainClient = nil
	w.chainClientLock.Unlock()
	w.recoveryWindow = 0
	params := w.ChainParams()

	// The tip is written before the birthday block, as the manager checks for the hash below a new tip only once a
	// birthday block is set.
	require.NoError(t, walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		for h := int32(rescanTestTip - 1); h <= rescanTestTip; h++ {
			stamp := rescanTestStamp(params, h)
			if err := w.Manager.SetSyncedTo(ns, &stamp); err != nil {
				return err
			}
		}
		return w.Manager.SetBirthdayBlock(ns, rescanTestStamp(params, 0), false)
	}))

	c := newRescanChainClient(params)
	located, err := locateBirthdayBlock(c, w.Manager.Birthday())
	require.NoError(t, err)
	require.Greater(t, located.Height, int32(1))
	require.Less(t, located.Height, int32(rescanTestTip))

	w.Synchronize(c)
	c.notify(t, chain.ClientConnected{})
	call := receive(t, c.rescans, "the rescan request")
	require.Equal(t, rescanTestHash(params, rescanTestTip), call.start)
	c.rescanResults <- nil
	c.notify(t, &chain.RescanFinished{Hash: new(rescanTestHash(params, rescanTestTip)), Height: rescanTestTip})
	c.barrier(t)

	require.True(t, w.ChainSynced())
	require.Equal(t, rescanTestStamp(params, rescanTestTip), w.Manager.SyncedTo())
	require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		birthday, verified, err := w.Manager.BirthdayBlock(tx.ReadBucket(waddrmgrNamespaceKey))
		require.NoError(t, err)
		require.True(t, verified)
		require.Equal(t, *located, birthday)
		return nil
	}))
}
