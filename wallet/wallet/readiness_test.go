package wallet

import (
	"testing"

	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/stretchr/testify/require"
)

func TestSendReadiness(t *testing.T) {
	tip := waddrmgr.BlockStamp{Height: testBlockHeight, Hash: *testBlockHash}
	p := readyAt(tip.Height, tip.Hash)
	require.Empty(t, syncStatus(p, tip, true).SendUnavailable)
	require.False(t, syncStatus(p, tip, false).Synced)
	p.RelayPeers = 0
	require.True(t, syncStatus(p, tip, true).Synced)
	require.Contains(t, syncStatus(p, tip, true).SendUnavailable, "relay")
	p.Connections = 0
	require.False(t, syncStatus(p, tip, true).Synced)
	p.Incompatible = true
	require.Contains(t, syncStatus(p, tip, true).SendUnavailable, "compact filters")
	p = readyAt(tip.Height, tip.Hash)
	p.BestPeerHeight++
	require.False(t, syncStatus(p, tip, true).Synced)
	p.BestPeerHeight -= 2
	require.False(t, syncStatus(p, tip, true).Synced)
	p.BestPeerHeight++
	p.FilterHeaderHeight--
	require.False(t, syncStatus(p, tip, true).Synced)
	p.FilterHeaderHeight++
	p.TipHash[0] ^= 1
	require.False(t, syncStatus(p, tip, true).Synced)
}
