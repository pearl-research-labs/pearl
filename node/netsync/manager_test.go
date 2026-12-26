// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package netsync

import (
	"bytes"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/database"
	_ "github.com/pearl-research-labs/pearl/node/database/ffldb"
	"github.com/pearl-research-labs/pearl/node/integration/rpctest"
	"github.com/pearl-research-labs/pearl/node/mempool"
	"github.com/pearl-research-labs/pearl/node/peer"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The package logger is nil until the node wires it up; handlers log unconditionally.
func TestMain(m *testing.M) {
	DisableLog()
	os.Exit(m.Run())
}

type noopPeerNotifier struct{}

func (noopPeerNotifier) AnnounceNewTransactions([]*mempool.TxDesc)            {}
func (noopPeerNotifier) UpdatePeerHeights(*chainhash.Hash, int32, *peer.Peer) {}
func (noopPeerNotifier) RelayInventory(*wire.InvVect, interface{})            {}
func (noopPeerNotifier) TransactionConfirmed(*btcutil.Tx)                     {}

// newTestSyncManager returns a sync manager over a fresh genesis-only chain. The params are copied so tests cannot
// mutate the package-level instances.
func newTestSyncManager(t *testing.T, params *chaincfg.Params) *SyncManager {
	t.Helper()

	paramsCopy := *params
	db, err := database.Create("ffldb", filepath.Join(t.TempDir(), "ffldb"), paramsCopy.Net)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })

	chain, err := blockchain.New(&blockchain.Config{
		DB:          db,
		ChainParams: &paramsCopy,
		Checkpoints: paramsCopy.Checkpoints,
		TimeSource:  blockchain.NewMedianTime(),
		SigCache:    txscript.NewSigCache(0),
		HashCache:   txscript.NewHashCache(0),
	})
	require.NoError(t, err)

	sm, err := New(&Config{
		PeerNotifier: noopPeerNotifier{},
		Chain:        chain,
		ChainParams:  &paramsCopy,
	})
	require.NoError(t, err)

	return sm
}

// remoteInbox collects the block requests the remote end of a test connection receives.
type remoteInbox struct {
	getHeaders chan *wire.MsgGetHeaders
	getData    chan *wire.MsgGetData
}

// connectedTestPeer hands back a peer with a live loopback connection; QueueMessage drops messages on peers
// without one, so nothing less lets a test see what was sent.
func connectedTestPeer(t *testing.T, params *chaincfg.Params, inbound bool) (*peer.Peer, *remoteInbox) {
	t.Helper()

	inbox := &remoteInbox{
		getHeaders: make(chan *wire.MsgGetHeaders, 8),
		getData:    make(chan *wire.MsgGetData, 8),
	}
	verack := make(chan struct{}, 2)
	newCfg := func(listeners peer.MessageListeners) *peer.Config {
		listeners.OnVerAck = func(*peer.Peer, *wire.MsgVerAck) { verack <- struct{}{} }
		return &peer.Config{
			Listeners:        listeners,
			UserAgentName:    "netsync-test",
			UserAgentVersion: "1.0",
			ChainParams:      params,
			ProtocolVersion:  wire.ProtocolVersion,
			Services:         wire.SFNodeNetwork | wire.SFNodeWitness,
			TrickleInterval:  10 * time.Second,
			AllowSelfConns:   true,
		}
	}
	localCfg := newCfg(peer.MessageListeners{})
	remoteCfg := newCfg(peer.MessageListeners{
		OnGetHeaders: func(_ *peer.Peer, msg *wire.MsgGetHeaders) { inbox.getHeaders <- msg },
		OnGetData:    func(_ *peer.Peer, msg *wire.MsgGetData) { inbox.getData <- msg },
	})

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = listener.Close() })

	var local, remote, accepting, dialing *peer.Peer
	if inbound {
		local = peer.NewInboundPeer(localCfg)
		remote, err = peer.NewOutboundPeer(remoteCfg, listener.Addr().String())
		require.NoError(t, err)
		accepting, dialing = local, remote
	} else {
		remote = peer.NewInboundPeer(remoteCfg)
		local, err = peer.NewOutboundPeer(localCfg, listener.Addr().String())
		require.NoError(t, err)
		accepting, dialing = remote, local
	}

	accepted := make(chan error, 1)
	go func() {
		conn, err := listener.Accept()
		if err != nil {
			accepted <- err
			return
		}
		accepting.AssociateConnection(conn)
		accepted <- nil
	}()
	conn, err := net.Dial("tcp", listener.Addr().String())
	require.NoError(t, err)
	dialing.AssociateConnection(conn)
	require.NoError(t, <-accepted)

	t.Cleanup(func() {
		local.Disconnect()
		remote.Disconnect()
		local.WaitForDisconnect()
		remote.WaitForDisconnect()
	})

	for i := 0; i < 2; i++ {
		select {
		case <-verack:
		case <-time.After(5 * time.Second):
			require.FailNow(t, "handshake did not complete")
		}
	}

	return local, inbox
}

func expectNone[T any](t *testing.T, ch <-chan T, what string) {
	t.Helper()

	select {
	case msg := <-ch:
		require.Failf(t, "unexpected message", "%s: %v", what, msg)
	case <-time.After(100 * time.Millisecond):
	}
}

// TestBlockInvGate pins how block announcements are handled past the last checkpoint. While catching up with a sync
// peer, only the sync peer's are acted on. With no sync peer, or once current, low-quality peers are probed with a
// cert-less getheaders and high-quality peers are served directly.
//
// Not parallel: blockchain.New mutates deployment starters shared by every copy of the same params.
func TestBlockInvGate(t *testing.T) {
	tests := []struct {
		name           string
		current        bool
		inbound        bool
		witnessInv     bool
		withSyncPeer   bool
		isSyncPeer     bool
		wantGetHeaders bool
		wantGetData    bool
	}{
		{name: "catching up without sync peer: low-quality peer is probed", inbound: true, wantGetHeaders: true},
		{
			name:    "catching up without sync peer: low-quality peer is probed for witness invs",
			inbound: true, witnessInv: true, wantGetHeaders: true,
		},
		{name: "catching up without sync peer: high-quality peer is served directly", wantGetData: true},
		{name: "catching up: non-sync peer is ignored once a sync peer exists", inbound: true, withSyncPeer: true},
		{name: "catching up: sync peer is served directly", isSyncPeer: true, wantGetData: true},
		{name: "current: low-quality peer is probed", current: true, inbound: true, wantGetHeaders: true},
		{
			name:    "current: low-quality peer is probed for witness invs",
			current: true, inbound: true, witnessInv: true, wantGetHeaders: true,
		},
		{name: "current: high-quality peer is served directly", current: true, wantGetData: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params := chaincfg.RegressionNetParams
			if tt.current {
				genesis := params.GenesisBlock.Copy()
				genesis.BlockHeader().Timestamp = time.Now().UTC().Truncate(time.Second)
				genesisHash := genesis.BlockHash()
				params.GenesisBlock = genesis
				params.GenesisHash = &genesisHash
			}
			sm := newTestSyncManager(t, &params)
			require.Equal(t, tt.current, sm.current())

			p, inbox := connectedTestPeer(t, sm.chainParams, tt.inbound)
			sm.handleNewPeerMsg(p)
			require.Nil(t, sm.syncPeer, "a peer at our height must not be picked as sync peer")

			var syncPeer *peer.Peer
			if tt.withSyncPeer {
				syncPeer, _ = connectedTestPeer(t, sm.chainParams, false)
				sm.handleNewPeerMsg(syncPeer)
				sm.syncPeer = syncPeer
			}
			if tt.isSyncPeer {
				syncPeer = p
				sm.syncPeer = p
			}

			announced := chainhash.Hash{0x01}
			invType := wire.InvTypeBlock
			if tt.witnessInv {
				invType = wire.InvTypeWitnessBlock
			}
			inv := wire.NewMsgInv()
			require.NoError(t, inv.AddInvVect(wire.NewInvVect(invType, &announced)))
			sm.handleInvMsg(&invMsg{inv: inv, peer: p})

			assert.Equal(t, syncPeer, sm.syncPeer, "the sync peer must not change")

			if tt.wantGetHeaders {
				select {
				case msg := <-inbox.getHeaders:
					assert.Equal(t, announced, msg.HashStop, "probe must stop at the announced block")
					assert.False(t, msg.IncludeCertificates, "probe must be cert-less")
				case <-time.After(5 * time.Second):
					require.FailNow(t, "expected a getheaders probe")
				}
			} else {
				expectNone(t, inbox.getHeaders, "getheaders")
			}

			_, requested := sm.requestedBlocks[announced]
			assert.Equal(t, tt.wantGetData, requested, "requestedBlocks must mirror the getdata decision")
			if tt.wantGetData {
				select {
				case msg := <-inbox.getData:
					require.Len(t, msg.InvList, 1)
					assert.Equal(t, announced, msg.InvList[0].Hash)
				case <-time.After(5 * time.Second):
					require.FailNow(t, "expected a getdata for the announced block")
				}
			} else {
				expectNone(t, inbox.getData, "getdata")
			}
		})
	}
}

// TestIsSyncCandidate pins the services a peer must advertise to be a sync candidate. Regtest gets no localhost
// exemption: an integration harness that wants to feed blocks has to advertise that it serves them.
func TestIsSyncCandidate(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		flags     wire.ServiceFlag
		lastBlock int32
		want      bool
	}{
		{name: "just node network", flags: wire.SFNodeNetwork, want: true},
		{name: "just limited network", flags: wire.SFNodeNetworkLimited, want: true},
		{
			name:      "limited network with block ahead",
			flags:     wire.SFNodeNetworkLimited,
			lastBlock: wire.NodeNetworkLimitedBlockThreshold + 1,
		},
		{
			name:  "node network and limited node network",
			flags: wire.SFNodeNetwork | wire.SFNodeNetworkLimited,
			want:  true,
		},
		{name: "no flags"},
		{name: "different flag", flags: wire.SFNodeBloom},
	}

	for _, params := range []*chaincfg.Params{&chaincfg.RegressionNetParams, &chaincfg.SimNetParams} {
		t.Run(params.Name, func(t *testing.T) {
			t.Parallel()

			sm := newTestSyncManager(t, params)
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					p := peer.NewInboundPeer(&peer.Config{ChainParams: sm.chainParams, Services: tt.flags})
					p.UpdateLastBlockHeight(tt.lastBlock)

					assert.Equal(t, tt.want, sm.isSyncCandidate(p))
				})
			}
		})
	}
}

// TestLimitAdd pins that limitAdd evicts only to make room for a key it doesn't already hold.
// TestCertificateVerifiedWithHeader checks that a block skips its certificate check only when it
// carries exactly the certificate verified with its header.
func TestCertificateVerifiedWithHeader(t *testing.T) {
	cert := func(proof byte) wire.MsgCertificate {
		return wire.MsgCertificate{Certificate: &wire.CertificateV2{PublicDataLen: 4, ProofData: []byte{1, 2, proof}}}
	}
	block := func(c wire.MsgCertificate) *btcutil.Block {
		return btcutil.NewBlock(&wire.MsgBlock{MsgHeader: wire.MsgHeader{MsgCertificate: c}})
	}
	verified := cert(3)
	node := &headerNode{certHash: certificateHash(&verified)}
	require.NotNil(t, node.certHash)

	require.True(t, certificateVerifiedWithHeader(node, block(cert(3))))
	require.False(t, certificateVerifiedWithHeader(node, block(cert(4))), "different proof")
	require.False(t, certificateVerifiedWithHeader(node, block(wire.MsgCertificate{})), "no certificate")
	require.False(t, certificateVerifiedWithHeader(&headerNode{}, block(cert(3))), "anchor node")
}

func TestLimitAdd(t *testing.T) {
	t.Parallel()

	const limit = 16
	full := func() map[chainhash.Hash]struct{} {
		m := make(map[chainhash.Hash]struct{}, limit)
		for i := byte(0); i < limit; i++ {
			m[chainhash.Hash{i}] = struct{}{}
		}
		return m
	}

	t.Run("present keys at the limit", func(t *testing.T) {
		t.Parallel()

		m := full()
		for i := byte(0); i < limit; i++ {
			limitAdd(m, chainhash.Hash{i}, limit)
		}
		assert.Equal(t, full(), m)
	})

	t.Run("new key at the limit", func(t *testing.T) {
		t.Parallel()

		m := full()
		added := chainhash.Hash{limit}
		limitAdd(m, added, limit)
		assert.Len(t, m, limit)
		assert.Contains(t, m, added)
	})
}

type testNode struct {
	t  *testing.T
	sm *SyncManager
}

type testPeer struct {
	node  *testNode
	peer  *peer.Peer
	inbox *remoteInbox
}

// newTestNode gives the genesis block a current timestamp: on a chain still syncing, handleStallSample would start a
// sync that resets the global request map and hide whether a timeout released a request.
func newTestNode(t *testing.T) *testNode {
	t.Helper()
	return newCurrentTestNode(t, chaincfg.SimNetParams)
}

func newCurrentTestNode(t *testing.T, params chaincfg.Params) *testNode {
	t.Helper()

	genesis := params.GenesisBlock.Copy()
	genesis.BlockHeader().Timestamp = time.Now().UTC().Truncate(time.Second)
	genesisHash := genesis.BlockHash()
	params.GenesisBlock = genesis
	params.GenesisHash = &genesisHash

	sm := newTestSyncManager(t, &params)
	require.True(t, sm.current())
	return &testNode{t: t, sm: sm}
}

func newCatchingUpTestNode(t *testing.T) *testNode {
	t.Helper()

	sm := newTestSyncManager(t, &chaincfg.SimNetParams)
	require.False(t, sm.current())
	return &testNode{t: t, sm: sm}
}

// outboundPeer is the default because only high-quality peers are asked for announced blocks directly.
func (n *testNode) outboundPeer() *testPeer {
	n.t.Helper()
	return n.connect(false)
}

// inboundPeer starts low-quality, so its block announcements go through the getheaders probe.
func (n *testNode) inboundPeer() *testPeer {
	n.t.Helper()
	return n.connect(true)
}

func (n *testNode) connect(inbound bool) *testPeer {
	n.t.Helper()

	p, inbox := connectedTestPeer(n.t, n.sm.chainParams, inbound)
	n.sm.handleNewPeerMsg(p)
	return &testPeer{node: n, peer: p, inbox: inbox}
}

// block pays the coinbase to a key derived from seed so siblings built on the same parent get distinct hashes.
func (n *testNode) block(parent *btcutil.Block, seed byte) *btcutil.Block {
	n.t.Helper()

	addr, err := btcutil.NewAddressTaproot(bytes.Repeat([]byte{seed}, 32), n.sm.chainParams)
	require.NoError(n.t, err)
	block, err := rpctest.CreateBlock(parent, nil, rpctest.BlockVersion, time.Time{}, addr, nil, n.sm.chainParams)
	require.NoError(n.t, err)
	return block
}

func (n *testNode) stallCheck() {
	n.sm.handleStallSample()
}

func (n *testNode) tip() chainhash.Hash {
	return n.sm.chain.BestSnapshot().Hash
}

func (n *testNode) fetching(b *btcutil.Block) bool {
	_, requested := n.sm.requestedBlocks[*b.Hash()]
	return requested
}

func (p *testPeer) announce(blocks ...*btcutil.Block) {
	p.node.t.Helper()

	inv := wire.NewMsgInv()
	for _, b := range blocks {
		require.NoError(p.node.t, inv.AddInvVect(wire.NewInvVect(wire.InvTypeBlock, b.Hash())))
	}
	p.node.sm.handleInvMsg(&invMsg{inv: inv, peer: p.peer})
}

func (p *testPeer) expectAskedFor(blocks ...*btcutil.Block) {
	p.node.t.Helper()

	select {
	case msg := <-p.inbox.getData:
		require.Len(p.node.t, msg.InvList, len(blocks))
		for i, iv := range msg.InvList {
			require.Equal(p.node.t, *blocks[i].Hash(), iv.Hash)
		}
	case <-time.After(5 * time.Second):
		require.FailNow(p.node.t, "expected a getdata for the blocks")
	}
}

// expectProbed waits for the getheaders probe a low-quality peer gets in place of a getdata.
func (p *testPeer) expectProbed() {
	p.node.t.Helper()

	select {
	case <-p.inbox.getHeaders:
	case <-time.After(5 * time.Second):
		require.FailNow(p.node.t, "expected a getheaders probe")
	}
}

func (p *testPeer) expectNotAsked(why string) {
	p.node.t.Helper()
	expectNone(p.node.t, p.inbox.getData, why)
}

func (p *testPeer) deliver(b *btcutil.Block) {
	p.node.t.Helper()
	require.NoError(p.node.t, p.node.sm.handleBlockMsg(&blockMsg{block: b, peer: p.peer}))
}

func (p *testPeer) deliverDuplicate(b *btcutil.Block) {
	p.node.t.Helper()
	p.deliverRejected(b, blockchain.ErrDuplicateBlock)
}

func (p *testPeer) deliverRejected(b *btcutil.Block, code blockchain.ErrorCode) {
	p.node.t.Helper()

	err := p.node.sm.handleBlockMsg(&blockMsg{block: b, peer: p.peer})
	var ruleErr blockchain.RuleError
	require.ErrorAs(p.node.t, err, &ruleErr)
	require.Equal(p.node.t, code, ruleErr.ErrorCode)
}

func (p *testPeer) notFound(invs ...*wire.InvVect) {
	p.node.t.Helper()

	reply := wire.NewMsgNotFound()
	for _, iv := range invs {
		require.NoError(p.node.t, reply.AddInvVect(iv))
	}
	p.node.sm.handleNotFoundMsg(&notFoundMsg{notFound: reply, peer: p.peer})
}

func (p *testPeer) sendHeaders(blocks ...*btcutil.Block) {
	p.node.t.Helper()

	msg := wire.NewMsgHeaders()
	for _, b := range blocks {
		require.NoError(p.node.t, msg.AddBlockHeader(*b.MsgBlock().BlockHeader(), nil))
	}
	p.node.sm.handleHeadersMsg(&headersMsg{headers: msg, peer: p.peer})
}

func (p *testPeer) owes(b *btcutil.Block) bool {
	_, owed := p.node.sm.peerStates[p.peer].requestedBlocks[*b.Hash()]
	return owed
}

func (p *testPeer) idleFor(d time.Duration) {
	p.node.sm.peerStates[p.peer].blockProgress = time.Now().Add(-d)
}

func (p *testPeer) missDeadline() {
	p.idleFor(blockDeliveryTimeout + time.Second)
}

func (p *testPeer) connected() bool {
	return p.peer.Connected()
}

func (p *testPeer) leave() {
	p.node.sm.handleDonePeerMsg(p.peer)
}

// TestOnlyExactBlockNotFoundSettlesRequest pins that a notfound settles a block request only when it names that
// block. Any other reply must leave the peer on the delivery deadline, or it could hold the request forever.
func TestOnlyExactBlockNotFoundSettlesRequest(t *testing.T) {
	tests := []struct {
		name    string
		reply   func(requested, other *btcutil.Block) []*wire.InvVect
		settles bool
	}{
		{
			name:  "empty",
			reply: func(_, _ *btcutil.Block) []*wire.InvVect { return nil },
		},
		{
			name: "another block",
			reply: func(_, other *btcutil.Block) []*wire.InvVect {
				return []*wire.InvVect{wire.NewInvVect(wire.InvTypeWitnessBlock, other.Hash())}
			},
		},
		{
			name: "transaction with the block's hash",
			reply: func(requested, _ *btcutil.Block) []*wire.InvVect {
				return []*wire.InvVect{wire.NewInvVect(wire.InvTypeWitnessTx, requested.Hash())}
			},
		},
		{
			name: "the requested block",
			reply: func(requested, _ *btcutil.Block) []*wire.InvVect {
				return []*wire.InvVect{wire.NewInvVect(wire.InvTypeWitnessBlock, requested.Hash())}
			},
			settles: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			node := newTestNode(t)
			p := node.outboundPeer()
			requested := node.block(nil, 0)
			other := node.block(nil, 1)
			p.announce(requested)
			p.expectAskedFor(requested)

			p.notFound(tt.reply(requested, other)...)
			assert.Equal(t, !tt.settles, node.fetching(requested))

			node.stallCheck()
			require.True(t, p.connected(), "the delivery deadline has not passed")

			p.missDeadline()
			node.stallCheck()
			assert.Equal(t, tt.settles, p.connected(), "only a peer that still owes the block is dropped")

			p.leave()
			assert.False(t, node.fetching(requested), "other announcers must be able to fetch the block")
		})
	}
}

// TestOnlyConnectingBlockResetsDeliveryDeadline pins that orphans do not count as delivery progress; a peer could
// otherwise hold a request forever by feeding them.
func TestOnlyConnectingBlockResetsDeliveryDeadline(t *testing.T) {
	tests := []struct {
		name          string
		deliverOrphan bool
	}{
		{name: "orphan", deliverOrphan: true},
		{name: "connecting block"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			node := newTestNode(t)
			p := node.outboundPeer()
			parent := node.block(nil, 0)
			child := node.block(parent, 0)
			p.announce(parent, child)
			p.expectAskedFor(parent, child)
			p.missDeadline()

			delivered, owed := parent, child
			if tt.deliverOrphan {
				delivered, owed = child, parent
			}
			p.deliver(delivered)
			require.True(t, p.owes(owed), "the peer still owes the other block")

			node.stallCheck()
			assert.Equal(t, !tt.deliverOrphan, p.connected(), "only a connecting block restarts the deadline")
		})
	}
}

// TestOnlyConnectingDuplicateResetsDeliveryDeadline pins that a peer is not dropped for losing the race to deliver a
// block that another peer was also asked for, unless the block is an orphan: colluding peers could otherwise hold a
// request forever by delivering the same orphans.
func TestOnlyConnectingDuplicateResetsDeliveryDeadline(t *testing.T) {
	tests := []struct {
		name   string
		orphan bool
	}{
		{name: "connecting block"},
		{name: "orphan", orphan: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			node := newTestNode(t)
			slow := node.outboundPeer()
			fast := node.outboundPeer()
			var missingParent *btcutil.Block
			if tt.orphan {
				missingParent = node.block(nil, 0)
			}
			raced := node.block(missingParent, 0)
			child := node.block(raced, 0)
			other := node.block(nil, 1)
			slow.announce(raced, other)
			slow.expectAskedFor(raced, other)

			fast.announce(child)
			fast.expectAskedFor(child)
			fast.deliver(child)
			fast.expectAskedFor(raced)
			fast.deliver(raced)

			slow.missDeadline()
			slow.deliverDuplicate(raced)
			require.True(t, slow.owes(other), "the slow peer still owes the other block")

			node.stallCheck()
			assert.Equal(t, !tt.orphan, slow.connected(), "only a duplicate of a connecting block restarts the deadline")
		})
	}
}

// TestPeerOwingNothingIsNotDropped pins that a peer stops owing a block once it delivers it, even when another peer
// delivered it first, so it can go idle afterwards without missing a deadline.
func TestPeerOwingNothingIsNotDropped(t *testing.T) {
	tests := []struct {
		name    string
		deliver func(node *testNode, p *testPeer, b *btcutil.Block)
	}{
		{name: "delivered", deliver: func(_ *testNode, p *testPeer, b *btcutil.Block) { p.deliver(b) }},
		{name: "lost the delivery race", deliver: func(node *testNode, slow *testPeer, raced *btcutil.Block) {
			fast := node.outboundPeer()
			child := node.block(raced, 0)
			fast.announce(child)
			fast.expectAskedFor(child)
			fast.deliver(child)
			fast.expectAskedFor(raced)
			fast.deliver(raced)
			slow.deliverDuplicate(raced)
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			node := newTestNode(t)
			p := node.outboundPeer()
			b := node.block(nil, 0)
			p.announce(b)
			p.expectAskedFor(b)
			tt.deliver(node, p, b)

			p.missDeadline()
			node.stallCheck()
			assert.True(t, p.connected(), "a peer owing nothing has no deadline")
		})
	}
}

// TestBlockDeadlineStartsAtFirstOutstandingRequest pins that idle time is not held against a new request, and that
// further requests cannot push back the deadline of one already outstanding.
func TestBlockDeadlineStartsAtFirstOutstandingRequest(t *testing.T) {
	node := newTestNode(t)
	p := node.outboundPeer()
	first := node.block(nil, 0)
	second := node.block(nil, 1)

	p.idleFor(time.Hour)
	p.announce(first)
	p.expectAskedFor(first)
	node.stallCheck()
	require.True(t, p.connected(), "idle time must not count against a new request")

	p.missDeadline()
	p.announce(second)
	p.expectAskedFor(second)
	node.stallCheck()
	assert.False(t, p.connected(), "a later request must not extend the deadline")
}

// TestWithholdingPeerIsNotPickedAsSyncPeer pins that an outbound peer dropped for withholding blocks is kept out of
// sync-peer selection, as the stall watchdog does for a stalled sync peer.
func TestWithholdingPeerIsNotPickedAsSyncPeer(t *testing.T) {
	node := newTestNode(t)
	withholder := node.outboundPeer()
	withheld := node.block(nil, 0)
	withholder.announce(withheld)
	withholder.expectAskedFor(withheld)

	withholder.missDeadline()
	node.stallCheck()
	require.False(t, withholder.connected())
	assert.Nil(t, node.sm.pickSyncCandidate(), "a peer dropped for withholding must not be a sync candidate")
}

// TestOrphanSenderIsAskedForParentHeldElsewhere pins that a peer withholding a block cannot keep the chain stuck by
// refreshing its own deadline with side-chain blocks: the sender of an orphan built on that block is asked for it.
func TestOrphanSenderIsAskedForParentHeldElsewhere(t *testing.T) {
	node := newTestNode(t)
	withholder := node.outboundPeer()
	honest := node.outboundPeer()
	base := node.block(nil, 0)
	side := node.block(nil, 1)
	withheld := node.block(base, 0)
	child := node.block(withheld, 0)

	honest.announce(base)
	honest.expectAskedFor(base)
	honest.deliver(base)
	withholder.announce(withheld)
	withholder.expectAskedFor(withheld)

	withholder.missDeadline()
	withholder.announce(side)
	withholder.expectAskedFor(side)
	withholder.deliver(side)
	require.Equal(t, *base.Hash(), node.tip(), "the side block must not become the tip")
	node.stallCheck()
	require.True(t, withholder.connected(), "a side-chain block restarts the withholder's deadline")

	honest.announce(child)
	honest.expectAskedFor(child)
	honest.deliver(child)
	honest.expectAskedFor(withheld)

	honest.deliver(withheld)
	assert.Equal(t, *child.Hash(), node.tip())
	assert.True(t, honest.connected(), "delivering the requested parent is not misbehavior")
	require.True(t, withholder.connected(), "the chain recovers without waiting for the withholder to be dropped")

	withholder.missDeadline()
	node.stallCheck()
	assert.False(t, withholder.connected(), "the withholder still owes the block it withheld")
}

// TestOrphanParentIsRequestedOncePerSender pins that asking orphan senders for a held parent does not fan out to every
// announcer: only a peer that delivered an orphan is asked, and never twice.
func TestOrphanParentIsRequestedOncePerSender(t *testing.T) {
	node := newTestNode(t)
	withholder := node.outboundPeer()
	first := node.outboundPeer()
	second := node.outboundPeer()
	third := node.outboundPeer()
	withheld := node.block(nil, 0)
	child := node.block(withheld, 0)
	grandchild := node.block(child, 0)
	greatGrandchild := node.block(grandchild, 0)
	withholder.announce(withheld)
	withholder.expectAskedFor(withheld)

	first.announce(child)
	first.expectAskedFor(child)
	second.announce(child)
	third.announce(child)
	first.deliver(child)
	first.expectAskedFor(withheld)

	second.announce(child)
	third.announce(withheld, child)
	second.expectNotAsked("getdata to a peer that only announced the orphan")
	third.expectNotAsked("getdata to a peer that only listed the parent")

	first.announce(grandchild)
	first.expectAskedFor(grandchild)
	first.deliver(grandchild)
	first.expectNotAsked("a second getdata for the parent to the same sender")

	second.announce(greatGrandchild)
	second.expectAskedFor(greatGrandchild)
	second.deliver(greatGrandchild)
	second.expectAskedFor(withheld)
	third.expectNotAsked("getdata to a peer that never delivered an orphan")
}

// TestMissingAncestorIsRequestedOnlyAtTip pins that an orphan's sender is asked for the missing ancestor only once the
// chain is current: while catching up, walking back from an orphan far ahead one block at a time thrashes the orphan
// pool. A sync peer reporting a greater height must not suppress it at the tip, since every orphan raises its
// sender's height.
func TestMissingAncestorIsRequestedOnlyAtTip(t *testing.T) {
	tests := []struct {
		name          string
		newNode       func(*testing.T) *testNode
		syncPeerAhead bool
		wantAsked     bool
	}{
		{name: "catching up", newNode: newCatchingUpTestNode},
		{name: "at tip", newNode: newTestNode, wantAsked: true},
		{name: "at tip behind a sync peer", newNode: newTestNode, syncPeerAhead: true, wantAsked: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			node := tt.newNode(t)
			sender := node.outboundPeer()
			// While catching up, only the sync peer's announcements are acted on.
			if tt.syncPeerAhead || !node.sm.current() {
				sender.peer.UpdateLastBlockHeight(10)
				node.sm.syncPeer = sender.peer
				require.False(t, node.sm.current())
			}
			parent := node.block(nil, 0)
			child := node.block(parent, 0)

			sender.announce(child)
			sender.expectAskedFor(child)
			sender.deliver(child)
			if tt.wantAsked {
				sender.expectAskedFor(parent)
			} else {
				sender.expectNotAsked("getdata for the missing ancestor while catching up")
			}
		})
	}
}

// TestReleasedBlockIsRequestedOnlyFromOutboundAnnouncers pins who is asked for a block once the peer holding its
// request leaves or answers notfound for it: an outbound peer that announced it, while the chain is current. Honest
// peers announce a block once, so nothing else would request it before the next block. Inbound peers can be opened at
// will, a peer asked for a block it lacks answers notfound and is penalized for it, the peer that answered notfound
// would only repeat itself, and while catching up the sync peer drives requests.
func TestReleasedBlockIsRequestedOnlyFromOutboundAnnouncers(t *testing.T) {
	releases := []struct {
		name    string
		release func(node *testNode, holder *testPeer, b *btcutil.Block)
	}{
		{name: "dropped", release: func(node *testNode, holder *testPeer, _ *btcutil.Block) {
			holder.missDeadline()
			node.stallCheck()
			require.False(node.t, holder.connected())
			holder.leave()
		}},
		{name: "notfound", release: func(_ *testNode, holder *testPeer, b *btcutil.Block) {
			holder.notFound(wire.NewInvVect(wire.InvTypeWitnessBlock, b.Hash()))
		}},
	}
	candidates := []struct {
		name       string
		catchingUp bool
		inbound    bool
		announced  bool
		wantAsked  bool
	}{
		{name: "outbound announcer", announced: true, wantAsked: true},
		{name: "inbound announcer", inbound: true, announced: true},
		{name: "peer that announced another block"},
		{name: "outbound announcer while catching up", catchingUp: true, announced: true},
	}

	for _, rr := range releases {
		t.Run(rr.name, func(t *testing.T) {
			for _, tt := range candidates {
				t.Run(tt.name, func(t *testing.T) {
					newNode := newTestNode
					if tt.catchingUp {
						newNode = newCatchingUpTestNode
					}
					node := newNode(t)
					holder := node.outboundPeer()
					candidate := node.connect(tt.inbound)
					// While catching up, only the sync peer's announcements are acted on.
					if tt.catchingUp {
						node.sm.syncPeer = holder.peer
					}
					b := node.block(nil, 0)
					if !tt.announced {
						other := node.block(nil, 1)
						candidate.announce(other)
						candidate.expectAskedFor(other)
						candidate.deliver(other)
					}
					holder.announce(b)
					holder.expectAskedFor(b)
					if tt.announced {
						candidate.announce(b)
						candidate.expectNotAsked("getdata while another peer holds the block")
					}

					rr.release(node, holder, b)
					holder.expectNotAsked("getdata to the peer that released the block")
					if !tt.wantAsked {
						candidate.expectNotAsked("getdata for the released block")
						return
					}
					candidate.expectAskedFor(b)
					candidate.deliver(b)
					assert.Equal(t, *b.Hash(), node.tip())
				})
			}
		})
	}
}

// TestStaleNodeFetchesBlockFromInboundAnnouncer pins that a node past the last checkpoint with a tip over a day old
// takes a new block from an inbound peer. When the whole network is that stale, the outbound peer has nothing new, so
// it is never picked as sync peer and waiting for one would lose the block.
func TestStaleNodeFetchesBlockFromInboundAnnouncer(t *testing.T) {
	node := newCatchingUpTestNode(t)
	node.outboundPeer()
	miner := node.inboundPeer()
	require.Nil(t, node.sm.syncPeer, "a peer at our height must not be picked as sync peer")

	b := node.block(nil, 0)
	miner.announce(b)
	miner.expectProbed()
	miner.sendHeaders(b)
	miner.expectAskedFor(b)
	miner.deliver(b)
	assert.Equal(t, *b.Hash(), node.tip())
}

// TestZeroHashIsNotRequestedFromSilentPeers pins that a peer which announced nothing is not taken for an announcer of
// the zero hash. Its honest notfound would be penalized and pass the request on to the next such peer.
func TestZeroHashIsNotRequestedFromSilentPeers(t *testing.T) {
	node := newTestNode(t)
	holder := node.outboundPeer()
	silent := node.outboundPeer()

	zero := wire.NewInvVect(wire.InvTypeWitnessBlock, &chainhash.Hash{})
	inv := wire.NewMsgInv()
	require.NoError(t, inv.AddInvVect(zero))
	node.sm.handleInvMsg(&invMsg{inv: inv, peer: holder.peer})
	select {
	case <-holder.inbox.getData:
	case <-time.After(5 * time.Second):
		require.FailNow(t, "expected a getdata for the announced hash")
	}

	holder.notFound(zero)
	silent.expectNotAsked("getdata for a hash the peer never announced")
}

// TestRejectedBlockIsNotRequestedWithoutLimit pins that two outbound announcers of a block the node keeps rejecting
// cannot have it fetched from each other in turn without end.
func TestRejectedBlockIsNotRequestedWithoutLimit(t *testing.T) {
	node := newTestNode(t)
	first, second := node.outboundPeer(), node.outboundPeer()

	addr, err := btcutil.NewAddressTaproot(bytes.Repeat([]byte{0}, 32), node.sm.chainParams)
	require.NoError(t, err)
	// A block ahead of our clock is rejected without punishing its sender.
	tooNew := time.Now().Add(3 * time.Hour).Truncate(time.Second)
	b, err := rpctest.CreateBlock(nil, nil, rpctest.BlockVersion, tooNew, addr, nil, node.sm.chainParams)
	require.NoError(t, err)

	first.announce(b)
	second.announce(b)

	// Each peer gets lowQualityStrikeLimit rejected blocks before its fetches come out of the shared budget.
	limit := 2*lowQualityStrikeLimit + lowQualityFetchBurst
	requests := 0
	for requests < 100 {
		sender := first
		if second.owes(b) {
			sender = second
		}
		if !sender.owes(b) {
			break
		}
		requests++

		sender.deliverRejected(b, blockchain.ErrTimeTooNew)
	}
	require.LessOrEqual(t, requests, limit, "the same rejected block was requested again and again")
}

// TestCorruptProofCopyDoesNotCancelBlockRequest pins that a peer holding the request for a block cannot cancel it by
// answering with a copy whose proof bytes are corrupted. The proof is outside the block hash, so the copy carries the
// requested hash; once it fails verification the block must be asked for from an outbound peer that announced it.
func TestCorruptProofCopyDoesNotCancelBlockRequest(t *testing.T) {
	node := newCurrentTestNode(t, chaincfg.RegressionNetParams)
	attacker := node.inboundPeer()
	honest := node.outboundPeer()
	b := node.block(nil, 0)

	attacker.announce(b)
	attacker.expectProbed()
	attacker.sendHeaders(b)
	attacker.expectAskedFor(b)
	honest.announce(b)
	honest.expectNotAsked("getdata while another peer holds the block")

	attacker.deliverCorruptProof(b)

	// The server bans the sender of a block that fails proof verification.
	attacker.leave()
	honest.expectAskedFor(b)
	honest.deliver(b)
	assert.Equal(t, *b.Hash(), node.tip())
}

// deliverCorruptProof sends a copy of b with one proof byte flipped, which keeps b's hash but fails verification.
func (p *testPeer) deliverCorruptProof(b *btcutil.Block) {
	p.node.t.Helper()

	corrupt := corruptProofCopy(p.node.t, b)
	require.Equal(p.node.t, *b.Hash(), *corrupt.Hash(), "the proof bytes must not change the block hash")
	err := p.node.sm.handleBlockMsg(&blockMsg{block: corrupt, peer: p.peer})
	var ruleErr blockchain.RuleError
	require.ErrorAs(p.node.t, err, &ruleErr)
	require.Equal(p.node.t, blockchain.ErrHighHash, ruleErr.ErrorCode, "the corrupt copy must fail proof verification")
}

// corruptProofCopy re-encodes b as a peer would send it, with one proof byte flipped.
func corruptProofCopy(t *testing.T, b *btcutil.Block) *btcutil.Block {
	t.Helper()

	var buf bytes.Buffer
	require.NoError(t, b.MsgBlock().Serialize(&buf))
	var msg wire.MsgBlock
	require.NoError(t, msg.Deserialize(bytes.NewReader(buf.Bytes())))
	proof := msg.BlockCertificate().ProofBytes()
	require.NotEmpty(t, proof)
	proof[len(proof)/2] ^= 0x01

	buf.Reset()
	require.NoError(t, msg.Serialize(&buf))
	corrupt, err := btcutil.NewBlockFromBytes(buf.Bytes())
	require.NoError(t, err)
	return corrupt
}

// TestOwedBlockIsNotRequestedAgain pins that a peer is not asked again for a block it still owes, even after another
// peer that owed it left and took it out of the global request map: the peer would send the block twice, and the
// second copy would count as unrequested.
func TestOwedBlockIsNotRequestedAgain(t *testing.T) {
	tests := []struct {
		name    string
		trigger func(announcer *testPeer, b *btcutil.Block)
	}{
		{name: "release", trigger: func(*testPeer, *btcutil.Block) {}},
		{name: "announcement", trigger: func(p *testPeer, b *btcutil.Block) { p.announce(b) }},
		{name: "headers", trigger: func(p *testPeer, b *btcutil.Block) { p.sendHeaders(b) }},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			node := newTestNode(t)
			announcer := node.outboundPeer()
			orphanSender := node.outboundPeer()
			parent := node.block(nil, 0)
			child := node.block(parent, 0)

			announcer.announce(parent)
			announcer.expectAskedFor(parent)
			orphanSender.announce(child)
			orphanSender.expectAskedFor(child)
			orphanSender.deliver(child)
			orphanSender.expectAskedFor(parent)

			orphanSender.leave()
			tt.trigger(announcer, parent)
			announcer.expectNotAsked("getdata for a block the peer already owes")

			announcer.deliver(parent)
			assert.Equal(t, *child.Hash(), node.tip())
		})
	}
}

// TestUnlinkedHeadersAreNotFetched pins that a headers batch outside headers-first mode is fetched only when every
// header builds on the one before it, so we never fetch unconnected blocks.
func TestUnlinkedHeadersAreNotFetched(t *testing.T) {
	node := newTestNode(t)
	p := node.outboundPeer()
	known := node.block(nil, 0)
	sibling := node.block(nil, 1)
	orphan := node.block(sibling, 0)

	p.sendHeaders(known, orphan)
	p.expectNotAsked("getdata for a header that does not connect to the one before it")
	assert.False(t, node.fetching(orphan))
	assert.False(t, p.connected())
}

// TestLowQualityFetchesShareOneBudget pins that blocks fetched on the word of low-quality peers draw on one
// node-wide budget, since each fetched block costs a proof verification however little work its certificate holds.
// Each extra connection must not bring its own allowance, while high-quality peers keep being served.
func TestLowQualityFetchesShareOneBudget(t *testing.T) {
	node := newTestNode(t)
	burst := node.sm.lowQualityFetches.Burst()

	// Every attacker connection walks the inv, getheaders probe, headers and getdata route for a block of its own.
	for i := 0; i <= burst; i++ {
		attacker := node.inboundPeer()
		b := node.block(nil, byte(i))
		attacker.announce(b)
		attacker.expectProbed()
		attacker.sendHeaders(b)
		if i < burst {
			attacker.expectAskedFor(b)
			continue
		}
		attacker.expectNotAsked("getdata beyond the low-quality fetch budget")
		assert.False(t, node.fetching(b))
	}

	honest := node.outboundPeer()
	b := node.block(nil, 0xff)
	honest.announce(b)
	honest.expectAskedFor(b)
	honest.deliver(b)
	assert.Equal(t, *b.Hash(), node.tip())
}

// newCheckpointedV1Chain builds an honest chain of V1 blocks under mainnet's certificate schedule (V1 below the
// MoE fork) and returns params with a checkpoint at its tip. The params keep SimNet's magic, so proofs are not
// verified: any V1 certificate passes, as a forged one does on mainnet.
func newCheckpointedV1Chain(t *testing.T, length int) (chaincfg.Params, []*btcutil.Block) {
	t.Helper()

	params := chaincfg.SimNetParams
	params.MoEForkHeight = chaincfg.MainNetParams.MoEForkHeight
	params.SaltedSeedForkHeight = chaincfg.MainNetParams.SaltedSeedForkHeight
	params.Fp8ForkHeight = chaincfg.MainNetParams.Fp8ForkHeight
	require.Equal(t, wire.CertificateVersionV1, params.RequiredCertVersion(int32(length)))

	addr, err := btcutil.NewAddressTaproot(bytes.Repeat([]byte{0x01}, 32), &params)
	require.NoError(t, err)
	blocks := make([]*btcutil.Block, 0, length)
	var parent *btcutil.Block
	for i := 0; i < length; i++ {
		parent = createV1Block(t, parent, addr, &params)
		blocks = append(blocks, parent)
	}
	params.Checkpoints = []chaincfg.Checkpoint{{Height: int32(length), Hash: blocks[length-1].Hash()}}

	return params, blocks
}

// createV1Block builds a block on parent carrying an unverified V1 certificate. The test miner only produces V4, so the
// block is mined with FP8 forced on and then recertified; SimNet's magic means the V1 proof is never checked.
func createV1Block(t *testing.T, parent *btcutil.Block, addr btcutil.Address, params *chaincfg.Params) *btcutil.Block {
	t.Helper()

	gen := *params
	gen.Fp8ForkHeight = 1
	b, err := rpctest.CreateBlock(parent, nil, rpctest.BlockVersion, time.Time{}, addr, nil, &gen)
	require.NoError(t, err)

	msg := b.MsgBlock()
	cert := &wire.CertificateV1{ProofData: []byte{0x00}}
	msg.MsgHeader.BlockHeader.ProofCommitment = cert.ProofCommitment()
	cert.Hash = msg.BlockHash()
	msg.MsgHeader.MsgCertificate = wire.MsgCertificate{Certificate: cert}

	v1 := btcutil.NewBlock(msg)
	v1.SetHeight(b.Height())
	return v1
}

// TestNodeBelowCheckpointIgnoresAnnouncedBlocks pins that a node below the last checkpoint does not fetch a block on
// a peer's word: unsolicited headers and announcements are ignored, and the announcer as sync peer only gets a
// headers-first sync toward the next checkpoint. Otherwise a forged V1 block at height 1 can become the tip; once
// the header state resets onto it, every honest sync peer's headers fail to connect and the node stalls for good.
func TestNodeBelowCheckpointIgnoresAnnouncedBlocks(t *testing.T) {
	for _, inbound := range []bool{false, true} {
		name := "outbound"
		if inbound {
			name = "inbound"
		}
		t.Run(name, func(t *testing.T) {
			params, _ := newCheckpointedV1Chain(t, 10)
			addr, err := btcutil.NewAddressTaproot(bytes.Repeat([]byte{0x02}, 32), &params)
			require.NoError(t, err)
			forged := createV1Block(t, nil, addr, &params)

			n := &testNode{t: t, sm: newTestSyncManager(t, &params)}
			attacker := n.connect(inbound)
			require.Nil(t, n.sm.syncPeer, "the attacker reports no new blocks, so the node shouldn't set a sync peer yet")

			// try toprovide unsolicited block by sending header or inv messge.
			attacker.sendHeaders(forged)
			attacker.expectNotAsked("getdata for unsolicited headers outside the sync")

			attacker.announce(forged) // send inv
			attacker.expectNotAsked("getdata for a block announced outside the sync")
			expectNone(t, attacker.inbox.getHeaders, "getheaders probe below the checkpoint")

			// trigger stall so n picks a syncPeer.
			n.stallCheck()
			require.Equal(t, attacker.peer, n.sm.syncPeer, "the announcer is a sync candidate")
			require.True(t, n.sm.headersFirstMode)
			select {
			case gh := <-attacker.inbox.getHeaders:
				assert.Equal(t, *params.Checkpoints[0].Hash, gh.HashStop, "sync must head for the checkpoint")
				assert.True(t, gh.IncludeCertificates, "headers-first sync, not a cert-less probe")
			case <-time.After(5 * time.Second):
				require.FailNow(t, "expected getheaders toward the checkpoint")
			}
			attacker.expectNotAsked("getdata for a block announced outside the sync")
			require.False(t, n.fetching(forged))
		})
	}
}

// TestCheckpointedV1SyncCompletes pins that honest V1 blocks still sync through headers-first to the checkpoint.
func TestCheckpointedV1SyncCompletes(t *testing.T) {
	params, blocks := newCheckpointedV1Chain(t, 10)
	n := &testNode{t: t, sm: newTestSyncManager(t, &params)}

	p, inbox := connectedTestPeer(t, n.sm.chainParams, false)
	p.UpdateLastBlockHeight(int32(len(blocks)))
	n.sm.handleNewPeerMsg(p)
	require.Equal(t, p, n.sm.syncPeer)
	require.True(t, n.sm.headersFirstMode)
	select {
	case <-inbox.getHeaders:
	case <-time.After(5 * time.Second):
		require.FailNow(t, "expected getheaders from the sync peer")
	}

	msg := wire.NewMsgHeaders()
	for _, b := range blocks {
		require.NoError(t, msg.AddBlockHeader(*b.MsgBlock().BlockHeader(), b.MsgBlock().BlockCertificate()))
	}
	n.sm.handleHeadersMsg(&headersMsg{headers: msg, peer: p})
	syncer := &testPeer{node: n, peer: p, inbox: inbox}
	syncer.expectAskedFor(blocks...)

	for _, b := range blocks {
		syncer.deliver(b)
	}
	require.Equal(t, *blocks[len(blocks)-1].Hash(), n.tip())
	require.False(t, n.sm.headersFirstMode, "reaching the final checkpoint must leave headers-first mode")
}

// TestOutOfOrderCheckpointKeepsHeadersFirst pins that a sync peer that delivers the checkpoint block before its
// parent cannot leave the next sync in getblocks mode below the following checkpoint, where any sync peer could feed
// forged V1 blocks.
func TestOutOfOrderCheckpointKeepsHeadersFirst(t *testing.T) {
	params, blocks := newCheckpointedV1Chain(t, 10)
	params.Checkpoints = []chaincfg.Checkpoint{
		{Height: 5, Hash: blocks[4].Hash()}, {Height: 10, Hash: blocks[9].Hash()},
	}
	n := &testNode{t: t, sm: newTestSyncManager(t, &params)}

	ap, aInbox := connectedTestPeer(t, n.sm.chainParams, false)
	ap.UpdateLastBlockHeight(10)
	n.sm.handleNewPeerMsg(ap)
	require.Equal(t, ap, n.sm.syncPeer)
	select {
	case <-aInbox.getHeaders:
	case <-time.After(5 * time.Second):
		require.FailNow(t, "expected getheaders toward checkpoint 5")
	}
	first := &testPeer{node: n, peer: ap, inbox: aInbox}

	msg := wire.NewMsgHeaders()
	for _, b := range blocks[:5] {
		require.NoError(t, msg.AddBlockHeader(*b.MsgBlock().BlockHeader(), b.MsgBlock().BlockCertificate()))
	}
	n.sm.handleHeadersMsg(&headersMsg{headers: msg, peer: ap})
	first.expectAskedFor(blocks[:5]...)
	for _, i := range []int{0, 1, 2, 4, 3} {
		first.deliver(blocks[i])
	}
	require.Equal(t, *blocks[4].Hash(), n.tip(), "the checkpoint block connects from the orphan pool")

	bp, bInbox := connectedTestPeer(t, n.sm.chainParams, false)
	bp.UpdateLastBlockHeight(20)
	n.sm.handleNewPeerMsg(bp)
	second := &testPeer{node: n, peer: bp, inbox: bInbox}

	n.sm.lastProgressTime = time.Now().Add(-maxStallDuration - time.Minute)
	n.sm.handleStallSample()
	require.Equal(t, bp, n.sm.syncPeer)
	require.True(t, n.sm.headersFirstMode, "below checkpoint 10 the next sync must be headers-first")
	select {
	case gh := <-bInbox.getHeaders:
		assert.Equal(t, *params.Checkpoints[1].Hash, gh.HashStop)
	case <-time.After(5 * time.Second):
		require.FailNow(t, "expected getheaders toward checkpoint 10")
	}

	addr, err := btcutil.NewAddressTaproot(bytes.Repeat([]byte{0x07}, 32), &params)
	require.NoError(t, err)
	forged := createV1Block(t, blocks[4], addr, &params)
	second.announce(forged)
	second.expectNotAsked("getdata for a block announced during headers-first sync")
	require.Equal(t, *blocks[4].Hash(), n.tip())
}
