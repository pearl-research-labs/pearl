// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package jsonrpc

import (
	"errors"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

// Includes the fee-only row of the all-internal transfer.
const v115HistoryRows = 129

// The block hashes of the v1.1.5 simnet wallet that the listsinceblock tests use, by height.
const (
	v115Hash1   = "73e8603bab4d345a0267e4df1e8821d8234a0866f2ad201ba9591eb4120c1bda"
	v115Hash50  = "ddaf43b31de596939222143a203e7480e7218f78e5d531bba81f2988cef3ee48"
	v115Hash112 = "93bd4b91a639c199b71a7bd92e48f8c2d096819bcb9c1921f06249eab590b1ed"
	v115Hash113 = "628ea749b145c0e6f87a8256012162c4aed7fa3674c2593982f72b40571352f1"
	v115Hash114 = "3996114a8dddf4540c8638e4f53371defc839124f4fd38e57288454dc560940c"
)

var (
	errBlockNotFound = &btcjson.RPCError{Code: btcjson.ErrRPCInvalidAddressOrKey, Message: "Block not found"}
	errTargetConfs   = &btcjson.RPCError{
		Code:    btcjson.ErrRPCInvalidParameter,
		Message: "targetconfirmations must be 1 or greater",
	}
	zeroHash = chainhash.Hash{}.String()
)

// callListSinceBlock calls listsinceblock with params and returns its result, failing the test on an error.
func callListSinceBlock(t *testing.T, w *wallet.Wallet, params ...any) btcjson.ListSinceBlockResult {
	t.Helper()
	resp, rpcErr := callHandler(t, w, "listsinceblock", params...)
	require.Nil(t, rpcErr, "%v", params)
	return resp.(btcjson.ListSinceBlockResult)
}

// withFewerConfs returns the entries of txs with fewer than confs confirmations, in their order.
func withFewerConfs(txs []btcjson.ListTransactionsResult, confs int64) []btcjson.ListTransactionsResult {
	fewer := []btcjson.ListTransactionsResult{}
	for _, tx := range txs {
		if tx.Confirmations < confs {
			fewer = append(fewer, tx)
		}
	}
	return fewer
}

// TestV115ListSinceBlock pins listsinceblock on a copy of the v1.1.5 simnet wallet, which is synced to height 114,
// stores the hashes of blocks 0 to 114 and has no unmined transactions, with no chain client and with an SPV client
// whose chain service is not set, so that any use of the chain backend would panic. The expected transactions are the
// entries of the full listing with fewer confirmations than the given block has, which is what the handler listed
// with a pearld chain client before it answered from the wallet's database.
func TestV115ListSinceBlock(t *testing.T) {
	backends := []struct {
		name        string
		chainClient chain.Interface
	}{
		{"no chain client", nil},
		{"spv", &chain.NeutrinoClient{}},
	}

	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			w := openV115Wallet(t)
			if backend.chainClient != nil {
				w.Synchronize(backend.chainClient)
			}

			all := callListSinceBlock(t, w)
			require.Equal(t, v115Hash114, all.LastBlock)
			require.Len(t, all.Transactions, v115HistoryRows)
			internal := 0
			for _, tx := range all.Transactions {
				if tx.Category == "send" && tx.Amount == 0 && tx.Address == "" {
					internal++
					require.NotNil(t, tx.Fee)
					require.Negative(t, *tx.Fee)
				}
				require.GreaterOrEqual(t, tx.Confirmations, int64(1))
				require.LessOrEqual(t, tx.Confirmations, int64(114))
			}

			require.Equal(t, 1, internal)

			// Blocks by hash: the transactions are those mined above the block.
			for _, test := range []struct {
				name      string
				blockHash string
				confs     int64
				wantLen   int
			}{
				{"tip", v115Hash114, 1, 0},
				{"below the tip", v115Hash113, 2, 1},
				{"two below the tip", v115Hash112, 3, 6},
				{"middle", v115Hash50, 65, -1},
				{"first block", v115Hash1, 114, -1},
				{"genesis", chaincfg.SimNetParams.GenesisHash.String(), 115, v115HistoryRows},
				{"all-zero hash", zeroHash, 115, v115HistoryRows},
				{"empty string", "", 115, v115HistoryRows},
			} {
				got := callListSinceBlock(t, w, test.blockHash)
				want := withFewerConfs(all.Transactions, test.confs)
				require.Equal(t, want, got.Transactions, test.name)
				if test.wantLen >= 0 {
					require.Len(t, got.Transactions, test.wantLen, test.name)
				}
				require.Equal(t, v115Hash114, got.LastBlock, test.name)
			}

			// lastblock by targetconfirmations: the block with that many confirmations, or the all-zero hash when
			// there is none.
			for _, test := range []struct {
				targetConfs int64
				want        string
			}{
				{1, v115Hash114},
				{2, v115Hash113},
				{3, v115Hash112},
				{65, v115Hash50},
				{114, v115Hash1},
				{115, chaincfg.SimNetParams.GenesisHash.String()},
				{116, zeroHash},
				{math.MaxInt32, zeroHash},
				{math.MaxInt64, zeroHash},
			} {
				got := callListSinceBlock(t, w, nil, test.targetConfs)
				require.Equal(t, test.want, got.LastBlock, "targetconfirmations %d", test.targetConfs)
				require.Equal(t, all.Transactions, got.Transactions, "targetconfirmations %d", test.targetConfs)
			}

			// The cursor: listing since the lastblock of a call with targetconfirmations N lists exactly the
			// transactions with fewer than N confirmations, and none at or below that block.
			for _, targetConfs := range []int64{1, 2, 3, 4, 5, 65, 114, 115, 116} {
				cursor := callListSinceBlock(t, w, nil, targetConfs).LastBlock
				got := callListSinceBlock(t, w, cursor, targetConfs)
				require.Equal(t, withFewerConfs(all.Transactions, targetConfs), got.Transactions,
					"targetconfirmations %d", targetConfs)
			}

			// Errors.
			for _, test := range []struct {
				name    string
				params  []any
				wantErr *btcjson.RPCError
			}{
				{"unknown hash", []any{strings.Repeat("ab", 32)}, errBlockNotFound},
				{"short unknown hash", []any{"1"}, errBlockNotFound},
				{
					"malformed hash", []any{"zz"},
					&btcjson.RPCError{
						Code:    btcjson.ErrRPCDeserialization,
						Message: "encoding/hex: invalid byte: U+007A 'z'",
					},
				},
				{
					"too long hash", []any{strings.Repeat("ab", 33)},
					&btcjson.RPCError{Code: btcjson.ErrRPCDeserialization, Message: chainhash.ErrHashStrSize.Error()},
				},
				{"zero targetconfirmations", []any{nil, 0}, errTargetConfs},
				{"negative targetconfirmations", []any{nil, -1}, errTargetConfs},
				{"most negative targetconfirmations", []any{v115Hash50, math.MinInt64}, errTargetConfs},
			} {
				resp, rpcErr := callHandler(t, w, "listsinceblock", test.params...)
				require.Nil(t, resp, test.name)
				require.Equal(t, test.wantErr, rpcErr, test.name)
			}
		})
	}
}

// olderBlocksChainService is an SPV chain service that knows the blocks in its maps. Its other methods are not
// implemented and panic.
type olderBlocksChainService struct {
	chain.NeutrinoChainService

	heights map[chainhash.Hash]int32
	hashes  map[int64]chainhash.Hash
	asked   int
}

func (s *olderBlocksChainService) GetBlockHeight(hash *chainhash.Hash) (int32, error) {
	s.asked++
	height, ok := s.heights[*hash]
	if !ok {
		return 0, errors.New("header not found")
	}
	return height, nil
}

func (s *olderBlocksChainService) GetBlockHash(height int64) (*chainhash.Hash, error) {
	hash, ok := s.hashes[height]
	if !ok {
		return nil, errors.New("header not found")
	}
	return &hash, nil
}

// TestListSinceBlockOlderBlocks pins listsinceblock for blocks the wallet stores no hash for, on a new wallet synced
// to height 7 that stores the hash of that block only. Such a block is looked up through the chain backend, whose
// answer is taken only for a height below the stored hashes, and is not found without a chain backend.
func TestListSinceBlockOlderBlocks(t *testing.T) {
	tip := chainhash.Hash{7}
	older, stale, above, unknown := chainhash.Hash{3}, chainhash.Hash{0x77}, chainhash.Hash{8}, chainhash.Hash{9}
	service := &olderBlocksChainService{
		heights: map[chainhash.Hash]int32{older: 3, stale: 7, above: 8, tip: 7},
		hashes:  map[int64]chainhash.Hash{3: older, 5: {5}, 7: tip},
	}

	t.Run("spv", func(t *testing.T) {
		w := newChainTestWallet(t, &chaincfg.SimNetParams, &chain.NeutrinoClient{CS: service})

		// The tip is stored, so the chain service is not asked.
		got := callListSinceBlock(t, w, tip.String())
		require.Equal(t, btcjson.ListSinceBlockResult{Transactions: []btcjson.ListTransactionsResult{},
			LastBlock: tip.String()}, got)
		require.Zero(t, service.asked)

		got = callListSinceBlock(t, w, older.String(), 3)
		require.Equal(t, btcjson.ListSinceBlockResult{Transactions: []btcjson.ListTransactionsResult{},
			LastBlock: chainhash.Hash{5}.String()}, got)
		require.Equal(t, 1, service.asked)

		// A block at a stored height with another hash, a block above the sync height, and a block the chain
		// service does not know are not found.
		for _, hash := range []chainhash.Hash{stale, above, unknown} {
			resp, rpcErr := callHandler(t, w, "listsinceblock", hash.String())
			require.Nil(t, resp)
			require.Equal(t, errBlockNotFound, rpcErr, hash.String())
		}
		require.Equal(t, 4, service.asked)

		// lastblock at height 4, which neither the wallet nor the chain service knows.
		resp, rpcErr := callHandler(t, w, "listsinceblock", nil, 4)
		require.Nil(t, resp)
		require.Equal(t, &btcjson.RPCError{Code: btcjson.ErrRPCWallet, Message: "header not found"}, rpcErr)
	})

	t.Run("no chain client", func(t *testing.T) {
		w := newChainTestWallet(t, &chaincfg.SimNetParams, nil)

		require.Equal(t, tip.String(), callListSinceBlock(t, w, tip.String()).LastBlock)

		resp, rpcErr := callHandler(t, w, "listsinceblock", older.String())
		require.Nil(t, resp)
		require.Equal(t, errBlockNotFound, rpcErr)

		resp, rpcErr = callHandler(t, w, "listsinceblock", nil, 3)
		require.Nil(t, resp)
		require.Equal(t, &btcjson.RPCError{
			Code:    btcjson.ErrRPCWallet,
			Message: "wallet is not connected to a chain backend",
		}, rpcErr)
	})
}

// openV115WalletWithZeroHash opens a copy of the v1.1.5 simnet wallet whose stored hash at height 113 is the all-zero
// hash. It is written the way a rollback to height 113 stored it before block 114 was connected again, which is how
// such a hash is found in existing wallets.
func openV115WalletWithZeroHash(t *testing.T) *wallet.Wallet {
	t.Helper()

	dir, path := copyV115Wallet(t)
	db, err := walletdb.Open("bdb", path, true, time.Minute, false)
	require.NoError(t, err)
	tip, err := chainhash.NewHashFromStr(v115Hash114)
	require.NoError(t, err)
	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket([]byte("waddrmgr"))
		if err := waddrmgr.PutSyncedTo(ns, &waddrmgr.BlockStamp{Height: 113}); err != nil {
			return err
		}
		return waddrmgr.PutSyncedTo(ns, &waddrmgr.BlockStamp{
			Height: 114, Hash: *tip, Timestamp: time.Unix(1796650400, 0),
		})
	})
	require.NoError(t, err)
	require.NoError(t, db.Close())

	return openWalletIn(t, dir)
}

// TestV115ListSinceBlockZeroHash pins listsinceblock on a copy of the v1.1.5 simnet wallet that stores the all-zero
// hash at height 113. The wallet treats that height as one it stores no hash for: a chain backend places block 113
// and gives its hash as lastblock, while a backend height that contradicts a hash the wallet stores is refused, and
// without a chain backend block 113 is not found and lastblock at height 113 is an error.
func TestV115ListSinceBlockZeroHash(t *testing.T) {
	notConnected := &btcjson.RPCError{Code: btcjson.ErrRPCWallet, Message: "wallet is not connected to a chain backend"}

	t.Run("no chain client", func(t *testing.T) {
		w := openV115WalletWithZeroHash(t)

		all := callListSinceBlock(t, w)
		require.Equal(t, v115Hash114, all.LastBlock)
		require.Len(t, all.Transactions, v115HistoryRows)
		require.Equal(t, withFewerConfs(all.Transactions, 3), callListSinceBlock(t, w, v115Hash112).Transactions)
		require.Equal(t, v115Hash112, callListSinceBlock(t, w, nil, 3).LastBlock)

		resp, rpcErr := callHandler(t, w, "listsinceblock", v115Hash113)
		require.Nil(t, resp)
		require.Equal(t, errBlockNotFound, rpcErr)

		resp, rpcErr = callHandler(t, w, "listsinceblock", nil, 2)
		require.Nil(t, resp)
		require.Equal(t, notConnected, rpcErr)
	})

	t.Run("spv", func(t *testing.T) {
		hash114, err := chainhash.NewHashFromStr(v115Hash114)
		require.NoError(t, err)
		hash113, err := chainhash.NewHashFromStr(v115Hash113)
		require.NoError(t, err)
		contradicting := chainhash.Hash{0x77}
		service := &olderBlocksChainService{
			heights: map[chainhash.Hash]int32{*hash113: 113, contradicting: 112},
			hashes:  map[int64]chainhash.Hash{113: *hash113, 114: *hash114},
		}
		w := openV115WalletWithZeroHash(t)
		w.Synchronize(&chain.NeutrinoClient{CS: service})

		all := callListSinceBlock(t, w)
		require.Len(t, all.Transactions, v115HistoryRows)

		// Blocks the wallet stores a hash for are found without the chain service.
		require.Equal(t, withFewerConfs(all.Transactions, 65), callListSinceBlock(t, w, v115Hash50).Transactions)
		require.Zero(t, service.asked)

		got := callListSinceBlock(t, w, v115Hash113)
		require.Equal(t, withFewerConfs(all.Transactions, 2), got.Transactions)
		require.Len(t, got.Transactions, 1)
		require.Equal(t, 1, service.asked)

		require.Equal(t, v115Hash113, callListSinceBlock(t, w, nil, 2).LastBlock)

		// The cursor works across height 113.
		for _, targetConfs := range []int64{1, 2, 3} {
			cursor := callListSinceBlock(t, w, nil, targetConfs).LastBlock
			require.Equal(t, withFewerConfs(all.Transactions, targetConfs),
				callListSinceBlock(t, w, cursor, targetConfs).Transactions, "targetconfirmations %d", targetConfs)
		}

		for _, hash := range []chainhash.Hash{contradicting, {9}} {
			resp, rpcErr := callHandler(t, w, "listsinceblock", hash.String())
			require.Nil(t, resp)
			require.Equal(t, errBlockNotFound, rpcErr, hash.String())
		}
	})
}

// Reconcile to the common parent, then make the replacement branch
// available only through the new scan's notifications.
type notifyingChainClient struct {
	chain.Interface
	ntfns     chan any
	hashes    [114]chainhash.Hash
	rescanned chan chainhash.Hash
}

func (c *notifyingChainClient) SyncProgress() (*chain.SyncProgress, error) {
	return &chain.SyncProgress{
		Connections:        1,
		HeaderHeight:       113,
		FilterHeaderHeight: 113,
		BestPeerHeight:     113,
		Current:            true,
		TipHash:            c.hashes[113],
	}, nil
}

func (c *notifyingChainClient) GetBestBlock() (*chainhash.Hash, int32, error) {
	return &c.hashes[113], 113, nil
}

func (c *notifyingChainClient) Rescan(start *chainhash.Hash, _ []btcutil.Address, _ map[wire.OutPoint][]byte) error {
	c.rescanned <- *start
	return nil
}

func (c *notifyingChainClient) Notifications() <-chan any { return c.ntfns }

func (c *notifyingChainClient) Stop() {}

func (c *notifyingChainClient) WaitForShutdown() {}

func (c *notifyingChainClient) GetBlockHeader(*chainhash.Hash) (*wire.BlockHeader, error) {
	return &wire.BlockHeader{Timestamp: time.Unix(1796650400, 0)}, nil
}

func (c *notifyingChainClient) GetBlockHeight(*chainhash.Hash) (int32, error) {
	return 0, errors.New("no block heights")
}

func (c *notifyingChainClient) GetBlockHash(height int64) (*chainhash.Hash, error) {
	if height < 0 || height >= int64(len(c.hashes)) {
		return nil, errors.New("no block hash")
	}
	return &c.hashes[height], nil
}

// TestV115ListSinceBlockAfterReorg pins listsinceblock after a reorganization that the wallet applies through its
// chain notifications: block 114 of the v1.1.5 simnet wallet is disconnected and two blocks of another branch are
// connected at heights 114 and 115. The fork point, block 113, is found from the wallet's stored hashes, and lastblock
// is a stored hash for every height from 0 to the new tip.
func TestV115ListSinceBlockAfterReorg(t *testing.T) {
	w := openV115Wallet(t)
	tip, err := chainhash.NewHashFromStr(v115Hash114)
	require.NoError(t, err)
	client := &notifyingChainClient{ntfns: make(chan any), rescanned: make(chan chainhash.Hash, 1)}
	for h := range client.hashes {
		_, client.hashes[h], err = w.ListSinceBlock(tip, int64(115-h))
		require.NoError(t, err)
	}
	w.Synchronize(client)
	w.SetChainSynced(true)

	branch114, branch115 := chainhash.Hash{0xbb, 114}, chainhash.Hash{0xbb, 115}
	block := func(hash chainhash.Hash, height int32) wtxmgr.BlockMeta {
		return wtxmgr.BlockMeta{Block: wtxmgr.Block{Hash: hash, Height: height}, Time: time.Unix(1796650400, 0)}
	}
	client.ntfns <- chain.BlockDisconnected(block(*tip, 114))
	prev, err := chainhash.NewHashFromStr(v115Hash113)
	require.NoError(t, err)
	// Installing live watches derives both branches of all three accounts.
	// Under the race detector this can take several seconds before Rescan.
	select {
	case start := <-client.rescanned:
		require.Equal(t, *prev, start)
	case <-time.After(time.Minute):
		t.Fatal("no new scan after disconnect")
	}
	b114, b115 := block(branch114, 114), block(branch115, 115)
	client.ntfns <- chain.FilteredBlockConnected{Block: &b114, PrevHash: *prev}
	client.ntfns <- chain.FilteredBlockConnected{Block: &b115, PrevHash: branch114}
	// The notifications are handled on another goroutine, so wait for listsinceblock itself to answer with the new
	// tip.
	require.Eventually(t, func() bool {
		resp, rpcErr := callHandler(t, w, "listsinceblock")
		return rpcErr == nil && resp.(btcjson.ListSinceBlockResult).LastBlock == branch115.String()
	}, 10*time.Second, time.Millisecond)

	all := callListSinceBlock(t, w)

	for _, test := range []struct {
		blockHash string
		confs     int64
	}{
		{v115Hash112, 4},
		{v115Hash113, 3},
		{branch114.String(), 2},
		{branch115.String(), 1},
	} {
		require.Equal(t, withFewerConfs(all.Transactions, test.confs),
			callListSinceBlock(t, w, test.blockHash).Transactions, test.blockHash)
	}

	for targetConfs, want := range map[int64]string{
		1: branch115.String(), 2: branch114.String(), 3: v115Hash113, 4: v115Hash112,
		116: chaincfg.SimNetParams.GenesisHash.String(), 117: zeroHash,
	} {
		require.Equal(t, want, callListSinceBlock(t, w, nil, targetConfs).LastBlock,
			"targetconfirmations %d", targetConfs)
	}
	for targetConfs := int64(1); targetConfs <= 116; targetConfs++ {
		cursor := callListSinceBlock(t, w, nil, targetConfs).LastBlock
		require.NotEqual(t, zeroHash, cursor, "targetconfirmations %d", targetConfs)
		require.Equal(t, withFewerConfs(all.Transactions, targetConfs),
			callListSinceBlock(t, w, cursor, targetConfs).Transactions, "targetconfirmations %d", targetConfs)
	}
}
