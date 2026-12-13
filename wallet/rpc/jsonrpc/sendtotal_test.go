package jsonrpc

import (
	"bytes"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/stretchr/testify/require"
)

// idleChainClient is a connected SPV client that delivers no notifications. Its other methods are not
// implemented, so a send that reaches the backend fails the test.
type idleChainClient struct {
	chain.Interface

	ntfns chan interface{}
}

func (c *idleChainClient) Notifications() <-chan interface{} { return c.ntfns }

func (c *idleChainClient) Stop() {}

func (c *idleChainClient) WaitForShutdown() {}

func (c *idleChainClient) SyncProgress() (*chain.SyncProgress, error) {
	return &chain.SyncProgress{HeaderHeight: 7, FilterHeaderHeight: 7, BestPeerHeight: 7, TipHash: chainhash.Hash{7}, Connections: 1, RelayPeers: 1, Current: true}, nil
}

// TestSendManyTotalAboveSupply checks that sendmany answers a request whose amounts together exceed the money supply
// as an invalid parameter, as it does a negative amount, and one whose amounts total the supply as insufficient funds.
func TestSendManyTotalAboveSupply(t *testing.T) {
	w := newChainTestWallet(t, &chaincfg.SimNetParams, &idleChainClient{ntfns: make(chan interface{})})
	w.SetChainSynced(true)
	require.NoError(t, w.Unlock([]byte("private"), 0))

	amounts := func(prl float64) map[string]float64 {
		m := make(map[string]float64, 2)
		for i := range 2 {
			_, pubKey := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{byte(i + 1)}, 32))
			addr, err := createTaprootAddress(pubKey, &chaincfg.SimNetParams)
			require.NoError(t, err)
			m[addr.EncodeAddress()] = prl
		}
		return m
	}
	const supply = 21e9

	resp, rpcErr := callHandler(t, w, "sendmany", defaultAccountName, amounts(supply/2+1), 0.00001)
	require.Nil(t, resp)
	require.Equal(t, &btcjson.RPCError{
		Code:    btcjson.ErrRPCInvalidParameter,
		Message: "sum of transaction output amounts exceeds maximum value",
	}, rpcErr)

	resp, rpcErr = callHandler(t, w, "sendmany", defaultAccountName, amounts(supply/2), 0.00001)
	require.Nil(t, resp)
	require.Equal(t, &btcjson.RPCError{
		Code:    btcjson.ErrRPCInternal.Code,
		Message: "insufficient funds available to construct transaction",
	}, rpcErr)
}
