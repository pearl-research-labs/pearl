package chain

import (
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	neutrino "github.com/pearl-research-labs/pearl/spv"
	"github.com/pearl-research-labs/pearl/spv/headerfs"
	"github.com/pearl-research-labs/pearl/spv/pushtx"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// maxDur is the max duration a test has to execute successfully.
var maxDur = 5 * time.Second

// verdictChainService is a mockChainService whose broadcasts all end in verdict.
type verdictChainService struct {
	*mockChainService

	verdict *pushtx.BroadcastError
}

func (m *verdictChainService) SendTransaction(*wire.MsgTx) error {
	return m.verdict
}

// TestNeutrinoClientSendRawTransactionVerdicts pins how the peer verdicts the wallet branches on reach it: by the code
// pushtx parsed, whatever the peer's wording, with the peer's reason kept. Any other verdict is the chain service's
// error itself.
func TestNeutrinoClientSendRawTransactionVerdicts(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		verdict *pushtx.BroadcastError
		wantErr error
		wantMsg string
	}{
		{
			name:    "not relayed keeps the reason",
			verdict: &pushtx.BroadcastError{Code: pushtx.NotRelayed, Reason: "no connected peers to relay transaction"},
			wantErr: ErrTxNotRelayed,
			wantMsg: "transaction not relayed to any peer: no connected peers to relay transaction",
		},
		{
			name:    "already in mempool",
			verdict: &pushtx.BroadcastError{Code: pushtx.Mempool, Reason: "rejected by peer: txn-already-in-mempool"},
			wantErr: ErrTxAlreadyInMempool,
			wantMsg: "transaction already in mempool: rejected by peer: txn-already-in-mempool",
		},
		{
			name:    "already confirmed",
			verdict: &pushtx.BroadcastError{Code: pushtx.Confirmed, Reason: "rejected by peer: txn-already-known"},
			wantErr: ErrTxAlreadyConfirmed,
			wantMsg: "transaction already confirmed: rejected by peer: txn-already-known",
		},
		{
			name: "invalid",
			verdict: &pushtx.BroadcastError{
				Code: pushtx.Invalid, Reason: "rejected by peer: transaction has no witness data",
			},
			wantMsg: "rejected by peer: transaction has no witness data",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			nc := newMockNeutrinoClient()
			nc.CS = &verdictChainService{mockChainService: &mockChainService{}, verdict: tt.verdict}

			hash, err := nc.SendRawTransaction(wire.NewMsgTx(wire.TxVersion))
			assert.Nil(t, hash)
			require.EqualError(t, err, tt.wantMsg)
			if tt.wantErr == nil {
				assert.Same(t, tt.verdict, err)
				return
			}
			assert.ErrorIs(t, err, tt.wantErr)
			var verdict *pushtx.BroadcastError
			require.ErrorAs(t, err, &verdict)
			assert.Same(t, tt.verdict, verdict)
		})
	}
}

// heightChainService is a mockChainService that knows the height of one block.
type heightChainService struct {
	*mockChainService

	hash   chainhash.Hash
	height int32
}

func (m *heightChainService) GetBlockHeight(hash *chainhash.Hash) (int32, error) {
	if *hash != m.hash {
		return 0, errNotImplemented
	}
	return m.height, nil
}

// TestNeutrinoClientGetBlockHeight pins that GetBlockHeight answers with the chain service's height for the hash, and
// with its error for a hash it does not know.
func TestNeutrinoClientGetBlockHeight(t *testing.T) {
	t.Parallel()

	nc := newMockNeutrinoClient()
	nc.CS = &heightChainService{mockChainService: &mockChainService{}, hash: chainhash.Hash{1}, height: 42}

	height, err := nc.GetBlockHeight(&chainhash.Hash{1})
	require.NoError(t, err)
	require.Equal(t, int32(42), height)

	_, err = nc.GetBlockHeight(&chainhash.Hash{2})
	require.ErrorIs(t, err, errNotImplemented)
}

// syncChainService is a mockChainService with set sync state. A set error fails the lookup it names.
type syncChainService struct {
	*mockChainService

	headerHeight, filterHeight, peerHeight, connections int32
	headerReply                                         bool
	current                                             bool
	bestBlockErr, headerErr, filterErr                  error
}

func (m *syncChainService) BestBlock() (*headerfs.BlockStamp, error) {
	if m.bestBlockErr != nil {
		return nil, m.bestBlockErr
	}
	return &headerfs.BlockStamp{Height: m.headerHeight, Hash: chainhash.Hash{byte(m.headerHeight)}}, nil
}

func (m *syncChainService) GetBlockHash(height int64) (*chainhash.Hash, error) {
	if height != int64(m.headerHeight) {
		return nil, errNotImplemented
	}
	return &chainhash.Hash{byte(height)}, nil
}

func (m *syncChainService) GetBlockHeader(hash *chainhash.Hash) (*wire.BlockHeader, error) {
	if *hash != (chainhash.Hash{byte(m.headerHeight)}) {
		return nil, errNotImplemented
	}
	return &wire.BlockHeader{Version: m.headerHeight}, nil
}

func (m *syncChainService) BlockHeaderTip() (headerfs.BlockStamp, error) {
	return headerfs.BlockStamp{Height: m.headerHeight, Hash: chainhash.Hash{byte(m.headerHeight)}}, m.headerErr
}
func (m *syncChainService) FilterHeaderTipHeight() (int32, error) { return m.filterHeight, m.filterErr }
func (m *syncChainService) PeerStatus(headerfs.BlockStamp) neutrino.PeerStatus {
	return neutrino.PeerStatus{Connections: m.connections, BestHeight: m.peerHeight, HeaderReply: m.headerReply}
}
func (m *syncChainService) IsCurrent() bool { return m.current }

// TestNeutrinoClientChainQueries pins that the SPV client's tip, sync, hash, header and currency queries answer with
// the chain service's values, and with its error where the service fails.
func TestNeutrinoClientChainQueries(t *testing.T) {
	t.Parallel()

	newClient := func(cs *syncChainService) *NeutrinoClient {
		cs.mockChainService = &mockChainService{}
		nc := newMockNeutrinoClient()
		nc.CS = cs
		return nc
	}

	t.Run("answers", func(t *testing.T) {
		t.Parallel()

		nc := newClient(&syncChainService{
			headerHeight: 9, filterHeight: 8, peerHeight: 11, connections: 3, current: true,
		})

		hash, height, err := nc.GetBestBlock()
		require.NoError(t, err)
		require.Equal(t, chainhash.Hash{9}, *hash)
		require.Equal(t, int32(9), height)

		progress, err := nc.SyncProgress()
		require.NoError(t, err)
		require.Equal(t, &SyncProgress{HeaderHeight: 9, FilterHeaderHeight: 8, BestPeerHeight: 11, Connections: 3},
			progress)

		hash, err = nc.GetBlockHash(9)
		require.NoError(t, err)
		require.Equal(t, chainhash.Hash{9}, *hash)
		_, err = nc.GetBlockHash(10)
		require.ErrorIs(t, err, errNotImplemented)

		header, err := nc.GetBlockHeader(&chainhash.Hash{9})
		require.NoError(t, err)
		require.Equal(t, int32(9), header.Version)
		_, err = nc.GetBlockHeader(&chainhash.Hash{10})
		require.ErrorIs(t, err, errNotImplemented)
	})

	t.Run("cached height waits for the first header reply", func(t *testing.T) {
		cs := &syncChainService{headerHeight: 9, filterHeight: 9, peerHeight: 9, connections: 1, current: true}
		client := newClient(cs)
		p, err := client.SyncProgress()
		require.NoError(t, err)
		require.False(t, p.Current)
		cs.headerReply = true
		p, err = client.SyncProgress()
		require.NoError(t, err)
		require.True(t, p.Current)
	})

	t.Run("errors", func(t *testing.T) {
		t.Parallel()

		errBest, errHeader, errFilter := errors.New("best"), errors.New("header"), errors.New("filter")

		hash, height, err := newClient(&syncChainService{headerHeight: 9, bestBlockErr: errBest}).GetBestBlock()
		require.ErrorIs(t, err, errBest)
		require.Nil(t, hash)
		require.Zero(t, height)

		for _, cs := range []*syncChainService{
			{headerErr: errHeader},
			{headerErr: errHeader, filterErr: errFilter},
			{filterErr: errFilter},
		} {
			want := cs.headerErr
			if want == nil {
				want = cs.filterErr
			}
			progress, err := newClient(cs).SyncProgress()
			require.ErrorIs(t, err, want)
			require.Nil(t, progress)
		}
	})
}

// TestNeutrinoClientSequentialStartStop ensures that the client
// can sequentially Start and Stop without errors or races.
func TestNeutrinoClientSequentialStartStop(t *testing.T) {
	nc := newMockNeutrinoClient()

	// Each pass starts the client, stops it at once and waits for the shutdown. The passes run one after another,
	// and all of them must finish within maxDur.
	done := make(chan struct{})
	go func() {
		defer close(done)
		for range 50 {
			if !assert.NoError(t, nc.Start(t.Context())) {
				return
			}
			nc.Stop()
			nc.WaitForShutdown()
		}
	}()
	select {
	case <-done:
	case <-time.After(maxDur):
		require.FailNow(t, "timed out")
	}
}

// Pre-sync registrations cannot start a partial scan. A replacement
// must also discard any blocks queued under the previous watch set.
func TestNeutrinoClientNotifyReceived(t *testing.T) {
	nc := newMockNeutrinoClient()
	require.NoError(t, nc.Start(t.Context()))
	t.Cleanup(nc.Stop)
	require.IsType(t, ClientConnected{}, nextNotification(t, nc))
	require.NoError(t, nc.NotifyReceived(nil))
	require.Nil(t, nc.rescan)
	start := new(wire.BlockHeader).BlockHash()
	require.NoError(t, nc.Rescan(&start, nil, nil))
	require.IsType(t, &RescanFinished{}, nextNotification(t, nc))
	require.NoError(t, nc.NotifyReceived(nil))
	require.Equal(t, 1, nc.rescan.(*mockRescanner).updateArgs.Len())
	nc.enqueueNotification <- FilteredBlockConnected{}
	nc.enqueueNotification <- BlockDisconnected{}
	require.NoError(t, nc.Rescan(&start, nil, nil))
	require.IsType(t, &RescanFinished{}, nextNotification(t, nc))
	quit := nc.rescanQuit
	nc.Stop()
	nc.WaitForShutdown()
	require.False(t, nc.scanning)
	select {
	case <-quit:
	default:
		t.Fatal("rescan still running after shutdown")
	}
	require.Error(t, nc.NotifyReceived(nil))
}

// TestNeutrinoClientNotifyReceivedRescan verifies concurrent calls to
// NotifyReceived and Rescan do not result in a data race
// and that there is no panic on replacing the rescan goroutine single instance.
func TestNeutrinoClientNotifyReceivedRescan(t *testing.T) {
	nc := newMockNeutrinoClient()
	require.NoError(t, nc.Start(t.Context()))
	t.Cleanup(func() {
		nc.Stop()
		nc.WaitForShutdown()
	})

	// Rescan starts from the hash of the empty header, which is the mock chain service's tip.
	startHash := new(wire.BlockHeader).BlockHash()
	calls := map[string]func() error{
		"rescan":          func() error { return nc.Rescan(&startHash, nil, nil) },
		"notify received": func() error { return nc.NotifyReceived(nil) },
	}

	var wg sync.WaitGroup
	for i := range 100 {
		name := "notify received"
		if i%3 == 0 {
			name = "rescan"
		}
		wg.Go(func() { assert.NoError(t, calls[name](), name) })
	}

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(maxDur):
		require.FailNow(t, "timed out")
	}
}

// TestNeutrinoClientRescanFailsBeforeStart checks that a rescan which fails before its goroutine is started leaves
// the client able to rescan again and to watch addresses. The wallet retries a failed rescan, so a client left
// marked as scanning with no rescan object would be used by that retry.
func TestNeutrinoClientRescanFailsBeforeStart(t *testing.T) {
	cs := &syncChainService{mockChainService: &mockChainService{}, bestBlockErr: errNotImplemented}
	nc := newMockNeutrinoClient()
	nc.CS = cs
	require.NoError(t, nc.Start(t.Context()))
	t.Cleanup(func() {
		nc.Stop()
		nc.WaitForShutdown()
	})

	// The mock chain service's tip is an empty header, so any other start hash skips the "already caught up" path.
	startHash := chainhash.Hash{1}
	scanning := func() bool {
		nc.clientMtx.Lock()
		defer nc.clientMtx.Unlock()
		return nc.scanning
	}

	// Twice: once from the idle state, and once more as the wallet's retry would.
	for range 2 {
		require.ErrorIs(t, nc.Rescan(&startHash, nil, nil), errNotImplemented)
		require.False(t, scanning())
	}

	require.NoError(t, nc.NotifyReceived(nil))
	require.False(t, scanning())
	cs.bestBlockErr = nil
	require.NoError(t, nc.Rescan(&startHash, nil, nil))
	cs.bestBlockErr = errNotImplemented

	// A failed restart of a running rescan is recovered from in the same way.
	require.ErrorIs(t, nc.Rescan(&startHash, nil, nil), errNotImplemented)
	require.False(t, scanning())

	cs.bestBlockErr = nil
	require.NoError(t, nc.Rescan(&startHash, nil, nil))
	require.True(t, scanning())
	require.NoError(t, nc.NotifyReceived(nil))
}
