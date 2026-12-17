// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"testing"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/database"
	_ "github.com/pearl-research-labs/pearl/node/database/ffldb"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestHandleGetBlockNilVerbosity pins that getblock without a verbosity, as a request with a JSON null verbosity
// unmarshals, answers like verbosity 1.
func TestHandleGetBlockNilVerbosity(t *testing.T) {
	t.Parallel()

	params := chaincfg.SimNetParams
	db, err := database.Create("ffldb", t.TempDir(), params.Net)
	require.NoError(t, err)
	t.Cleanup(func() { db.Close() })
	chain, err := blockchain.New(&blockchain.Config{
		DB:          db,
		ChainParams: &params,
		TimeSource:  blockchain.NewMedianTime(),
		SigCache:    txscript.NewSigCache(10),
		HashCache:   txscript.NewHashCache(10),
	})
	require.NoError(t, err)
	s := &rpcServer{cfg: rpcserverConfig{DB: db, Chain: chain, ChainParams: &params}}

	one := 1
	tests := []struct {
		name      string
		verbosity *int
	}{
		{name: "verbosity 1", verbosity: &one},
		{name: "no verbosity", verbosity: nil},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			cmd := &btcjson.GetBlockCmd{Hash: params.GenesisHash.String(), Verbosity: test.verbosity}
			result, err := handleGetBlock(s, cmd, make(chan struct{}))
			require.NoError(t, err)
			reply, ok := result.(rpcGetBlockVerboseResult)
			require.True(t, ok, "result is %T", result)
			assert.Equal(t, []string{params.GenesisBlock.Transactions[0].TxHash().String()}, reply.Tx)
		})
	}
}
