package chain

import (
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

// queueClient is a started chain client as the notification queue tests drive it: connect and disconnect enqueue a
// block notification the way the backend's own callbacks do.
type queueClient struct {
	Interface

	connect    func(hash *chainhash.Hash, height int32, t time.Time)
	disconnect func(hash *chainhash.Hash, height int32, t time.Time)
}

// startedQueueClients returns a started client of each backend, with the ClientConnected notification of Start
// already read, so the next notification out is the first one the test enqueues.
func startedQueueClients() map[string]func(t *testing.T) queueClient {
	return map[string]func(t *testing.T) queueClient{
		"pearld": func(t *testing.T) queueClient {
			client, err := startRPCClient(t, chaincfg.SimNetParams.Net)
			require.NoError(t, err)
			require.IsType(t, ClientConnected{}, nextNotification(t, client))
			return queueClient{client, client.onBlockConnected, client.onBlockDisconnected}
		},
		"neutrino": func(t *testing.T) queueClient {
			nc := newMockNeutrinoClient()
			require.NoError(t, nc.Start(t.Context()))
			// Not waiting for the shutdown here lets a test that finds the client stuck fail instead of hang.
			t.Cleanup(nc.Stop)
			require.IsType(t, ClientConnected{}, nextNotification(t, nc))
			return queueClient{nc, nc.onBlockConnected, nc.onBlockDisconnected}
		},
	}
}

// nextNotification reads the client's next notification, failing the test if none arrives within maxDur or the
// channel is closed.
func nextNotification(t *testing.T, client Interface) interface{} {
	t.Helper()

	select {
	case n, ok := <-client.Notifications():
		require.True(t, ok, "the notification channel closed")
		return n
	case <-time.After(maxDur):
		require.FailNowf(t, "no notification", "no notification within %v", maxDur)
		return nil
	}
}

// enqueueBlocks enqueues n alternating block connected and disconnected notifications for heights 1 to n, without
// reading any, and returns them in the order they were enqueued.
func enqueueBlocks(c queueClient, n int) []interface{} {
	want := make([]interface{}, 0, n)
	for height := int32(1); height <= int32(n); height++ {
		block := wtxmgr.Block{Hash: chainhash.Hash{byte(height)}, Height: height}
		blockTime := time.Unix(int64(height), 0)
		if height%2 == 1 {
			c.connect(&block.Hash, height, blockTime)
			want = append(want, BlockConnected{Block: block, Time: blockTime})
		} else {
			c.disconnect(&block.Hash, height, blockTime)
			want = append(want, BlockDisconnected{Block: block, Time: blockTime})
		}
	}
	return want
}

// TestNotificationQueueOrder checks, for each backend, that notifications enqueued while nobody reads come out all
// of them and in the order they went in.
func TestNotificationQueueOrder(t *testing.T) {
	t.Parallel()

	for name, start := range startedQueueClients() {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			c := start(t)
			want := enqueueBlocks(c, 200)

			got := make([]interface{}, 0, len(want))
			for range want {
				got = append(got, nextNotification(t, c))
			}
			require.Equal(t, want, got)
		})
	}
}

// TestNotificationQueueStopWhileQueued checks, for each backend, that stopping a client while notifications wait in
// its queue does not block: the client shuts down, the queued notifications are dropped and the notification channel
// is closed.
func TestNotificationQueueStopWhileQueued(t *testing.T) {
	t.Parallel()

	for name, start := range startedQueueClients() {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			c := start(t)
			enqueueBlocks(c, 50)

			stopped := make(chan struct{})
			go func() {
				defer close(stopped)
				c.Stop()
				c.WaitForShutdown()
			}()
			select {
			case <-stopped:
			case <-time.After(maxDur):
				require.FailNowf(t, "stop stuck", "the client did not shut down within %v", maxDur)
			}

			_, ok := <-c.Notifications()
			require.False(t, ok, "a queued notification was delivered after Stop")
		})
	}
}
