//go:build rpctest
// +build rpctest

// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package integration

import (
	"io"
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/peer"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/stretchr/testify/require"
)

// MSG_FILTERED_BLOCK and the BIP0111 service bit, neither of which the node
// supports.
const (
	invTypeFilteredBlock = wire.InvType(3)
	sfNodeBloom          = wire.ServiceFlag(1 << 2)
)

// retiredMsg is a message with a command the node does not know.
type retiredMsg struct{ command string }

func (m retiredMsg) PrlDecode(io.Reader, uint32, wire.MessageEncoding) error { return nil }

func (m retiredMsg) PrlEncode(w io.Writer, _ uint32, _ wire.MessageEncoding) error {
	_, err := w.Write([]byte{0x01})
	return err
}

func (m retiredMsg) Command() string { return m.command }

func (m retiredMsg) MaxPayloadLength(uint32) uint32 { return 1 }

// TestBloomFilteringRetired verifies that the node does not advertise bloom
// filtering and answers filtered-block requests with notfound.
func TestBloomFilteringRetired(t *testing.T) {
	h := startHarness(t, nil)

	notFound := make(chan *wire.MsgNotFound, 1)
	p := connectRawPeer(t, h.P2PAddress(), peer.Config{
		Listeners: peer.MessageListeners{
			OnNotFound: func(_ *peer.Peer, msg *wire.MsgNotFound) { notFound <- msg },
		},
	})

	services := p.Services()
	require.False(t, services.HasFlag(sfNodeBloom), "advertised %v", services)
	require.True(t, services.HasFlag(wire.SFNodeNetwork|wire.SFNodeWitness|wire.SFNodeCF|wire.SFNodeP2PV2),
		"advertised %v", services)

	info, err := h.Client.GetNetworkInfo()
	require.NoError(t, err)
	require.NotContains(t, info.LocalServicesNames, "BLOOM")

	bestHash, _, err := h.Client.GetBestBlock()
	require.NoError(t, err)
	for _, invType := range []wire.InvType{invTypeFilteredBlock, invTypeFilteredBlock | wire.InvWitnessFlag} {
		requestInv(t, p, invType, bestHash)
		got := receive(t, notFound)
		require.Len(t, got.InvList, 1)
		require.Equal(t, invType, got.InvList[0].Type)
	}
}

// TestNoPeerBloomFiltersOptionAccepted verifies that a node configured with the
// deprecated nopeerbloomfilters option still starts.
func TestNoPeerBloomFiltersOptionAccepted(t *testing.T) {
	h := startHarness(t, []string{"--nopeerbloomfilters"})

	_, _, err := h.Client.GetBestBlock()
	require.NoError(t, err)
}

// TestRetiredMessagesIgnored verifies that the node ignores the BIP0037 and
// BIP0035 messages like any other unknown message: the peer stays connected
// and its next request is still answered.
func TestRetiredMessagesIgnored(t *testing.T) {
	h := startHarness(t, nil)

	notFound := make(chan *wire.MsgNotFound, 1)
	p := connectRawPeer(t, h.P2PAddress(), peer.Config{
		Listeners: peer.MessageListeners{
			OnNotFound: func(_ *peer.Peer, msg *wire.MsgNotFound) { notFound <- msg },
		},
	})
	for _, command := range []string{"filterload", "filteradd", "filterclear", "mempool", "merkleblock"} {
		p.QueueMessage(retiredMsg{command: command}, nil)
	}

	requestInv(t, p, wire.InvTypeTx, &chainhash.Hash{0x01})
	require.Len(t, receive(t, notFound).InvList, 1)
	requireRegistered(t, h, p)
}
