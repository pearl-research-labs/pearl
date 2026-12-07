// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// errFilterBlocksTest is the error the scripted chain client returns from FilterBlocks when told to fail.
var errFilterBlocksTest = errors.New("filter blocks test failure")

// filterScriptChainClient is a chain of blocks above a start height whose FilterBlocks answers come from a script.
type filterScriptChainClient struct {
	mockChainClient

	tip int32

	// filter answers the FilterBlocks calls in order: call is counted from 0 for each recovery run.
	filter func(call int, req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error)
	calls  int
}

func (c *filterScriptChainClient) hash(height int32) chainhash.Hash {
	return chainhash.DoubleHashH([]byte(fmt.Sprintf("recovery retry test block %d", height)))
}

func (c *filterScriptChainClient) GetBestBlock() (*chainhash.Hash, int32, error) {
	hash := c.hash(c.tip)
	return &hash, c.tip, nil
}

func (c *filterScriptChainClient) GetBlockHash(height int64) (*chainhash.Hash, error) {
	hash := c.hash(int32(height))
	return &hash, nil
}

func (c *filterScriptChainClient) GetBlockHeader(*chainhash.Hash) (*wire.BlockHeader, error) {
	return &wire.BlockHeader{Timestamp: time.Unix(1_700_000_000, 0)}, nil
}

func (c *filterScriptChainClient) FilterBlocks(req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
	call := c.calls
	c.calls++
	return c.filter(call, req)
}

// TestRecoveryRetryAfterFailedBatch runs a recovery whose batch finds an external address and then fails, then runs
// it again, as the sync retry does in the same process. The retry must store the found address and the addresses
// before it.
func TestRecoveryRetryAfterFailedBatch(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)

	scopedMgr, err := w.Manager.FetchScopedKeyManager(waddrmgr.KeyScopeBIP0086)
	require.NoError(t, err)

	const foundIndex = 5
	var foundAddr waddrmgr.ManagedAddress
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		var err error
		foundAddr, err = scopedMgr.DeriveFromKeyPath(tx.ReadBucket(waddrmgrNamespaceKey), externalKeyPath(foundIndex))
		return err
	})
	require.NoError(t, err)

	// Two blocks: the first pays to the address at foundIndex, the second is filtered after the found address
	// has been extended to and marked used.
	start := w.Manager.SyncedTo().Height
	client := &filterScriptChainClient{tip: start + 2}
	found := func(req *chain.FilterBlocksRequest) *chain.FilterBlocksResponse {
		scoped := waddrmgr.ScopedIndex{Scope: waddrmgr.KeyScopeBIP0086, Index: foundIndex}
		require.Equal(t, foundAddr.Address().String(), req.ExternalAddrs[scoped].String())
		return &chain.FilterBlocksResponse{
			BatchIndex: 0,
			BlockMeta:  req.Blocks[0],
			FoundExternalAddrs: map[waddrmgr.KeyScope]map[uint32]struct{}{
				waddrmgr.KeyScopeBIP0086: {foundIndex: {}},
			},
		}
	}

	client.filter = func(call int, req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
		if call == 0 {
			return found(req), nil
		}
		return nil, errFilterBlocksTest
	}
	birthday := &waddrmgr.BlockStamp{Height: start + 1, Hash: client.hash(start + 1)}
	require.ErrorIs(t, w.recovery(client, birthday), errFilterBlocksTest)

	client.calls = 0
	client.filter = func(call int, req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
		if call == 0 {
			return found(req), nil
		}
		return nil, nil
	}
	require.NoError(t, w.recovery(client, birthday))

	// The running wallet knows the found address, and it is marked used.
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		ma, err := scopedMgr.Address(ns, foundAddr.Address())
		if err != nil {
			return err
		}
		require.True(t, ma.Used(ns))
		return nil
	})
	assert.NoError(t, err, "the running wallet does not know the found address")

	// A manager opened from the database knows every address up to the found one.
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		mgr, err := waddrmgr.Open(ns, []byte("hello"), w.ChainParams())
		if err != nil {
			return err
		}
		defer mgr.Close()

		reopened, err := mgr.FetchScopedKeyManager(waddrmgr.KeyScopeBIP0086)
		if err != nil {
			return err
		}
		props, err := reopened.AccountProperties(ns, waddrmgr.DefaultAccountNum)
		if err != nil {
			return err
		}
		require.Equal(t, uint32(foundIndex+1), props.ExternalKeyCount)

		for i := uint32(0); i <= foundIndex; i++ {
			addr, err := reopened.DeriveFromKeyPath(ns, externalKeyPath(i))
			if err != nil {
				return err
			}
			if _, err := reopened.Address(ns, addr.Address()); err != nil {
				return fmt.Errorf("address %d: %w", i, err)
			}
		}
		return nil
	})
	require.NoError(t, err)
}
