package wallet

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/btcsuite/websocket"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// disconnectedRPCClient returns a pearld chain client that connected to a websocket server which has since gone
// away. Such a client queues requests until it reconnects, so a request made through it never returns here.
func disconnectedRPCClient(t *testing.T) *chain.RPCClient {
	t.Helper()

	upgrader := websocket.Upgrader{}
	conns := make(chan *websocket.Conn, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err == nil {
			conns <- conn
		}
	}))

	host := strings.TrimPrefix(server.URL, "http://")
	client, err := chain.NewRPCClient(&chaincfg.SimNetParams, host, "user", "pass", nil, true, 1)
	require.NoError(t, err)
	require.NoError(t, client.Connect(1))
	t.Cleanup(client.Stop)

	// Stop listening before dropping the connection, so the client cannot reconnect.
	conn := <-conns
	server.Close()
	require.NoError(t, conn.Close())
	require.Eventually(t, client.Disconnected, 10*time.Second, time.Millisecond)

	return client
}

// TestCurrentAddressWhilePearldDisconnected checks that the current receive address is still returned while the
// pearld connection is down, and that a new one is refused, and not created, once the current one has been used.
func TestCurrentAddressWhilePearldDisconnected(t *testing.T) {
	w, _ := testWallet(t)
	scope := waddrmgr.KeyScopeBIP0086

	current, err := w.CurrentAddress(0, scope)
	require.NoError(t, err)

	w.chainClientLock.Lock()
	w.chainClient = disconnectedRPCClient(t)
	w.chainClientLock.Unlock()

	// answer fails the test if CurrentAddress is still waiting for pearld after the timeout.
	type result struct {
		addr btcutil.Address
		err  error
	}
	answer := func() (btcutil.Address, error) {
		t.Helper()
		done := make(chan result, 1)
		go func() {
			addr, err := w.CurrentAddress(0, scope)
			done <- result{addr, err}
		}()
		select {
		case r := <-done:
			return r.addr, r.err
		case <-time.After(10 * time.Second):
			t.Fatal("CurrentAddress is still waiting for pearld")
			return nil, nil
		}
	}

	addr, err := answer()
	require.NoError(t, err)
	require.Equal(t, current.EncodeAddress(), addr.EncodeAddress())

	lastExternal := func() string {
		var last string
		err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
			manager, err := w.Manager.FetchScopedKeyManager(scope)
			if err != nil {
				return err
			}
			maddr, err := manager.LastExternalAddress(tx.ReadBucket(waddrmgrNamespaceKey), 0)
			if err != nil {
				return err
			}
			last = maddr.Address().EncodeAddress()
			return nil
		})
		require.NoError(t, err)
		return last
	}

	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.Manager.MarkUsed(tx.ReadWriteBucket(waddrmgrNamespaceKey), current)
	})
	require.NoError(t, err)

	addr, err = answer()
	require.ErrorIs(t, err, errChainNotConnected)
	require.Nil(t, addr)
	require.Equal(t, current.EncodeAddress(), lastExternal())
}
