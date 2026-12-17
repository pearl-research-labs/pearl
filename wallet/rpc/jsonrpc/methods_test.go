package jsonrpc

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/btcsuite/websocket"
	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/rpcclient"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/spv/pushtx"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/snacl"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txrules"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// pearldRejection is an error the pearld backend returns from a send as pearld's own *btcjson.RPCError, with
// pearld's code. The wallet's RPC must still answer with its own code.
var pearldRejection = &btcjson.RPCError{
	Code:    btcjson.ErrRPCTxRejected,
	Message: "TX rejected: output already spent in mempool: output=" + chainhash.Hash{1}.String() + ":0",
}

func TestSendTxError(t *testing.T) {
	wrapped := fmt.Errorf("%w: no peers", chain.ErrTxNotRelayed)
	for _, tt := range []struct {
		name     string
		err      error
		wantCode btcjson.RPCErrorCode
	}{
		{"preflight", chain.ErrTxNotRelayed, btcjson.ErrRPCClientNotConnected},
		{"wrapped preflight", wrapped, btcjson.ErrRPCClientNotConnected},
		{"text lookalike", errors.New("peer says not relayed"), btcjson.ErrRPCInternal.Code},
		{"other", errors.New("db closed"), btcjson.ErrRPCInternal.Code},
		{"pearld rejection", pearldRejection, btcjson.ErrRPCInternal.Code},
		{"wrapped pearld rejection", fmt.Errorf("%w: %w", chain.ErrTxAlreadyInMempool, pearldRejection),
			btcjson.ErrRPCInternal.Code},
	} {
		t.Run(tt.name, func(t *testing.T) {
			rpcErr := jsonError(sendTxError(tt.err))
			assert.Equal(t, tt.wantCode, rpcErr.Code)
			assert.Equal(t, tt.err.Error(), rpcErr.Message)
		})
	}
}

// TestPendingTxError pins the RPC codes clients branch on for the pending-transaction commands.
func TestPendingTxError(t *testing.T) {
	notRelayed := fmt.Errorf("%w: no peer requested", chain.ErrTxNotRelayed)

	tests := []struct {
		name     string
		err      error
		wantCode btcjson.RPCErrorCode
		wantMsg  string
	}{
		{
			name:     "unknown tx",
			err:      fmt.Errorf("%w: txid abc", wallet.ErrNoTx),
			wantCode: btcjson.ErrRPCNoTxInfo,
			wantMsg:  ErrNoTransactionInfo.Message,
		},
		{
			name:     "confirmed tx",
			err:      fmt.Errorf("%w: txid abc", wallet.ErrTxConfirmed),
			wantCode: btcjson.ErrRPCInvalidParameter,
			wantMsg:  "transaction is already confirmed: txid abc",
		},
		{
			name:     "not relayed keeps the reason",
			err:      notRelayed,
			wantCode: btcjson.ErrRPCInternal.Code,
			wantMsg:  notRelayed.Error(),
		},
		{
			name:     "other",
			err:      errors.New("db closed"),
			wantCode: btcjson.ErrRPCInternal.Code,
			wantMsg:  "db closed",
		},
		{
			name:     "pearld rejection",
			err:      pearldRejection,
			wantCode: btcjson.ErrRPCInternal.Code,
			wantMsg:  pearldRejection.Error(),
		},
		{
			name:     "spv rejection",
			err:      &pushtx.BroadcastError{Code: pushtx.Invalid, Reason: "rejected by peer: no witness data"},
			wantCode: btcjson.ErrRPCInternal.Code,
			wantMsg:  "rejected by peer: no witness data",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rpcErr := jsonError(pendingTxError(tt.err))
			assert.Equal(t, tt.wantCode, rpcErr.Code)
			assert.Equal(t, tt.wantMsg, rpcErr.Message)
		})
	}
}

// TestMakeOutputsNetworkCheck pins that send RPCs reject addresses for other networks, matching validateaddress.
func TestMakeOutputsNetworkCheck(t *testing.T) {
	_, pubKey := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{1}, 32))

	tests := []struct {
		name    string
		params  *chaincfg.Params
		wantErr bool
	}{
		{"mainnet destination", &chaincfg.MainNetParams, false},
		{"testnet destination", &chaincfg.TestNetParams, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			addr, err := createTaprootAddress(pubKey, tt.params)
			require.NoError(t, err)

			pairs := map[string]btcutil.Amount{addr.EncodeAddress(): 1000}
			outputs, err := makeOutputs(pairs, &chaincfg.MainNetParams)
			if !tt.wantErr {
				require.NoError(t, err)
				require.Len(t, outputs, 1)

				return
			}

			var rpcErr *btcjson.RPCError
			require.ErrorAs(t, err, &rpcErr)
			require.Equal(t, btcjson.ErrRPCInvalidAddressOrKey, rpcErr.Code)
		})
	}
}

// TestLazyApplyHandlerUnhandledMethod pins what happens to a method without a handler: a wallet method is answered
// with Method not found whatever the chain backend, and any other method is left to the chain RPC passthrough.
func TestLazyApplyHandlerUnhandledMethod(t *testing.T) {
	chainInactive := &btcjson.RPCError{Code: -1, Message: "Chain RPC is inactive"}

	backends := []struct {
		name        string
		chainClient chain.Interface
		forwards    bool
	}{
		{name: "no chain client", chainClient: nil},
		{name: "spv", chainClient: &chain.NeutrinoClient{}},
		// A zero RPCClient panics when a request is forwarded to it.
		{name: "chain rpc", chainClient: &chain.RPCClient{}, forwards: true},
	}

	tests := []struct {
		name       string
		method     string
		walletOnly bool
	}{
		{name: "wallet method", method: "importprivkey", walletOnly: true},
		{name: "wallet websocket method", method: "exportwatchingwallet", walletOnly: true},
		{name: "backupwallet", method: "backupwallet", walletOnly: true},
		{name: "dumpwallet", method: "dumpwallet", walletOnly: true},
		{name: "encryptwallet", method: "encryptwallet", walletOnly: true},
		{name: "getwalletinfo", method: "getwalletinfo", walletOnly: true},
		{name: "importwallet", method: "importwallet", walletOnly: true},
		{name: "createnewaccount", method: "createnewaccount", walletOnly: true},
		{name: "renameaccount", method: "renameaccount", walletOnly: true},
		{name: "getrawchangeaddress", method: "getrawchangeaddress", walletOnly: true},
		{name: "keypoolrefill", method: "keypoolrefill", walletOnly: true},
		{name: "listaddressgroupings", method: "listaddressgroupings", walletOnly: true},
		{name: "move", method: "move", walletOnly: true},
		{name: "setaccount", method: "setaccount", walletOnly: true},
		{name: "settxfee", method: "settxfee", walletOnly: true},
		{name: "signrawtransaction", method: "signrawtransaction", walletOnly: true},
		{name: "chain method", method: "getblockhash"},
		{name: "fee estimate method", method: "estimatefee"},
		{name: "unregistered method", method: "nosuchmethod"},
	}

	for _, tt := range tests {
		for _, backend := range backends {
			if backend.forwards && !tt.walletOnly {
				continue
			}

			t.Run(tt.name+"/"+backend.name, func(t *testing.T) {
				require.NotContains(t, rpcHandlers, tt.method)

				wantErr := chainInactive
				if tt.walletOnly {
					wantErr = btcjson.ErrRPCMethodNotFound
				}

				request := &btcjson.Request{Jsonrpc: btcjson.RpcVersion1, Method: tt.method, ID: 1}
				resp, rpcErr := lazyApplyHandler(request, nil, backend.chainClient)()
				require.Nil(t, resp)
				require.Equal(t, wantErr, rpcErr)
			})
		}
	}
}

// TestRemovedReceivedMethods pins that getunconfirmedbalance, getreceivedbyaccount, listreceivedbyaccount and
// listreceivedbyaddress are answered with Method not found with every chain backend, and are not forwarded to pearld,
// which would answer through the unconnected pearld client with a different error. help neither lists nor describes
// them.
func TestRemovedReceivedMethods(t *testing.T) {
	removed := []struct {
		method string
		params []interface{}
	}{
		{"getunconfirmedbalance", nil},
		{"getreceivedbyaccount", []interface{}{defaultAccountName}},
		{"listreceivedbyaccount", nil},
		{"listreceivedbyaddress", nil},
	}
	backends := []struct {
		name        string
		chainClient func(t *testing.T) chain.Interface
	}{
		{"no chain client", func(*testing.T) chain.Interface { return nil }},
		{"spv", func(*testing.T) chain.Interface { return &chain.NeutrinoClient{} }},
		{"chain rpc", func(t *testing.T) chain.Interface { return unconnectedRPCClient(t) }},
	}

	_, requestUsages := wantHelp(t)
	usages := make(map[string]bool)
	for _, line := range strings.Split(requestUsages, "\n") {
		usages[strings.Fields(line)[0]] = true
	}
	require.True(t, usages["getreceivedbyaddress"])

	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			w := newChainTestWallet(t, &chaincfg.SimNetParams, backend.chainClient(t))
			for _, r := range removed {
				require.NotContains(t, rpcHandlers, r.method)
				require.True(t, isWalletOnlyMethod(r.method), r.method)
				require.False(t, usages[r.method], r.method)

				resp, rpcErr := callHandler(t, w, r.method, r.params...)
				require.Nil(t, resp, r.method)
				require.Equal(t, btcjson.ErrRPCMethodNotFound, rpcErr, r.method)
			}
		})
	}

	t.Run("help", func(t *testing.T) {
		w := newChainTestWallet(t, &chaincfg.SimNetParams, nil)
		for _, r := range removed {
			resp, rpcErr := callHandler(t, w, "help", r.method)
			require.Nil(t, resp, r.method)
			require.Equal(t, &btcjson.RPCError{
				Code:    btcjson.ErrRPCInvalidParameter,
				Message: fmt.Sprintf("No help for method '%s'", r.method),
			}, rpcErr)
		}
	})
}

// TestMain makes every wallet these tests create, or whose passphrase they change, derive its keys with the fast
// scrypt parameters. The key generator is process state, so it is set once here: tests that run in parallel would
// otherwise swap and restore it under each other.
func TestMain(m *testing.M) {
	waddrmgr.SetSecretKeyGen(func(passphrase *[]byte, _ *waddrmgr.ScryptOptions) (*snacl.SecretKey, error) {
		fast := waddrmgr.FastScryptOptions
		return snacl.NewSecretKey(passphrase, fast.N, fast.R, fast.P)
	})
	os.Exit(m.Run())
}

// newChainTestWallet opens a new wallet on params, synced to height 7, with chainClient as its chain client (none when
// nil).
func newChainTestWallet(t *testing.T, params *chaincfg.Params, chainClient chain.Interface) *wallet.Wallet {
	t.Helper()

	w, _ := newChainTestWalletDB(t, params, chainClient)
	return w
}

// newChainTestWalletDB is newChainTestWallet that also returns the wallet's database.
func newChainTestWalletDB(t *testing.T, params *chaincfg.Params, chainClient chain.Interface) (*wallet.Wallet,
	walletdb.DB) {

	t.Helper()

	db, err := walletdb.Create("bdb", filepath.Join(t.TempDir(), "wallet.db"), true, time.Minute, false)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })

	pubPass := []byte("public")
	require.NoError(t, wallet.Create(db, pubPass, []byte("private"), nil, params, time.Now()))
	w, err := wallet.Open(db, pubPass, params)
	require.NoError(t, err)
	t.Cleanup(func() {
		w.Stop()
		w.WaitForShutdown()
	})

	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket([]byte("waddrmgr"))
		return w.Manager.SetSyncedTo(ns, &waddrmgr.BlockStamp{Height: 7, Hash: chainhash.Hash{7}})
	})
	require.NoError(t, err)

	if chainClient != nil {
		w.SynchronizeRPC(chainClient)
	}
	return w, db
}

// unconnectedRPCClient returns a pearld chain client that was never connected, so every request through it fails
// with rpcclient.ErrClientNotConnected.
func unconnectedRPCClient(t *testing.T) *chain.RPCClient {
	t.Helper()
	client, err := chain.NewRPCClient(&chaincfg.SimNetParams, "127.0.0.1:1", "user", "pass", nil, true)
	require.NoError(t, err)
	return client
}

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
	client, err := chain.NewRPCClient(&chaincfg.SimNetParams, host, "user", "pass", nil, true)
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

// callHandler dispatches method through lazyApplyHandler the way the server does once the wallet holds its chain
// client.
func callHandler(t *testing.T, w *wallet.Wallet, method string,
	params ...interface{}) (interface{}, *btcjson.RPCError) {

	t.Helper()
	request, err := btcjson.NewRequest(btcjson.RpcVersion1, 1, method, params)
	require.NoError(t, err)
	return lazyApplyHandler(request, w, w.ChainClient())()
}

// TestGetInfoWithoutChainRPC pins that getinfo answers from the wallet when it has no pearld chain client, leaving
// the node fields zero.
func TestGetInfoWithoutChainRPC(t *testing.T) {
	networks := []struct {
		params  *chaincfg.Params
		testnet bool
	}{
		{&chaincfg.TestNetParams, true},
		{&chaincfg.TestNet2Params, false},
		{&chaincfg.MainNetParams, false},
	}
	backends := []struct {
		name        string
		chainClient chain.Interface
	}{
		{"no chain client", nil},
		{"spv", &chain.NeutrinoClient{}},
	}

	for _, network := range networks {
		for _, backend := range backends {
			t.Run(network.params.Name+"/"+backend.name, func(t *testing.T) {
				w := newChainTestWallet(t, network.params, backend.chainClient)

				resp, rpcErr := callHandler(t, w, "getinfo")
				require.Nil(t, rpcErr)

				bal, err := w.CalculateBalance(1)
				require.NoError(t, err)
				want := &btcjson.InfoWalletResult{
					WalletVersion: 1,
					Balance:       bal.ToPRL(),
					Blocks:        7,
					TestNet:       network.testnet,
					PaytxFee:      float64(txrules.DefaultRelayFeePerKb),
				}
				require.Equal(t, want, resp)
			})
		}
	}
}

// TestGetInfoChainRPCError pins that getinfo with a pearld chain client still returns the node's getinfo error.
func TestGetInfoChainRPCError(t *testing.T) {
	w := newChainTestWallet(t, &chaincfg.SimNetParams, unconnectedRPCClient(t))

	resp, rpcErr := callHandler(t, w, "getinfo")
	require.Nil(t, resp)
	require.Equal(t, &btcjson.RPCError{Code: btcjson.ErrRPCWallet, Message: rpcclient.ErrClientNotConnected.Error()},
		rpcErr)
}

// TestListSinceBlockWithAnyChainClient pins that listsinceblock answers from the wallet's stored block hashes with
// every chain backend, and that a pearld client which cannot answer only turns a block the wallet does not store into
// Block not found.
func TestListSinceBlockWithAnyChainClient(t *testing.T) {
	backends := []struct {
		name        string
		chainClient func(t *testing.T) chain.Interface
	}{
		{"no chain client", func(*testing.T) chain.Interface { return nil }},
		{"spv", func(*testing.T) chain.Interface { return &chain.NeutrinoClient{CS: &olderBlocksChainService{}} }},
		{"chain rpc", func(t *testing.T) chain.Interface { return unconnectedRPCClient(t) }},
	}
	want := btcjson.ListSinceBlockResult{
		Transactions: []btcjson.ListTransactionsResult{},
		LastBlock:    chainhash.Hash{7}.String(),
	}

	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			w := newChainTestWallet(t, &chaincfg.SimNetParams, backend.chainClient(t))

			resp, rpcErr := callHandler(t, w, "listsinceblock")
			require.Nil(t, rpcErr)
			require.Equal(t, want, resp)

			resp, rpcErr = callHandler(t, w, "listsinceblock", chainhash.Hash{7}.String())
			require.Nil(t, rpcErr)
			require.Equal(t, want, resp)

			resp, rpcErr = callHandler(t, w, "listsinceblock", chainhash.Hash{6}.String())
			require.Nil(t, resp)
			require.Equal(t, errBlockNotFound, rpcErr)
		})
	}
}

// TestSendFromWithAnyChainClient pins that sendfrom runs with every chain backend, and that without a chain client it
// fails like sendmany.
func TestSendFromWithAnyChainClient(t *testing.T) {
	backends := []struct {
		name        string
		chainClient func(t *testing.T) chain.Interface
	}{
		{"no chain client", func(*testing.T) chain.Interface { return nil }},
		{"spv", func(*testing.T) chain.Interface { return &chain.NeutrinoClient{} }},
		{"chain rpc", func(t *testing.T) chain.Interface { return unconnectedRPCClient(t) }},
	}

	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			w := newChainTestWallet(t, &chaincfg.SimNetParams, backend.chainClient(t))

			resp, rpcErr := callHandler(t, w, "sendfrom", defaultAccountName, "addr", -1, 0)
			require.Nil(t, resp)
			require.Equal(t, jsonError(ErrNeedPositiveAmount), rpcErr)

			resp, rpcErr = callHandler(t, w, "sendfrom", "nosuchaccount", "addr", 1, 0)
			require.Nil(t, resp)
			require.Equal(t, btcjson.ErrRPCWallet, rpcErr.Code)
			require.Contains(t, rpcErr.Message, "nosuchaccount")
		})
	}

	t.Run("no chain client fails like sendmany", func(t *testing.T) {
		w := newChainTestWallet(t, &chaincfg.SimNetParams, nil)
		_, pubKey := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{1}, 32))
		addr, err := createTaprootAddress(pubKey, &chaincfg.SimNetParams)
		require.NoError(t, err)

		want := &btcjson.RPCError{
			Code:    btcjson.ErrRPCInternal.Code,
			Message: "wallet is not connected to a chain backend",
		}

		resp, rpcErr := callHandler(t, w, "sendfrom", defaultAccountName, addr.EncodeAddress(), 1, 0)
		require.Nil(t, resp)
		require.Equal(t, want, rpcErr)

		resp, rpcErr = callHandler(t, w, "sendmany", defaultAccountName, map[string]float64{addr.EncodeAddress(): 1}, 0)
		require.Nil(t, resp)
		require.Equal(t, want, rpcErr)
	})
}

// TestDisconnectedChainRPC pins that a request which needs pearld is answered at once while the pearld connection is
// down, the way it is answered with no chain client, instead of waiting for the connection to come back.
func TestDisconnectedChainRPC(t *testing.T) {
	w := newChainTestWallet(t, &chaincfg.SimNetParams, disconnectedRPCClient(t))

	chainInactive := &btcjson.RPCError{Code: -1, Message: "Chain RPC is inactive"}
	notConnected := "wallet is not connected to a chain backend"
	_, pubKey := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{1}, 32))
	addr, err := createTaprootAddress(pubKey, &chaincfg.SimNetParams)
	require.NoError(t, err)

	// answer runs the request and fails the test if it is still waiting after the timeout.
	type result struct {
		resp   interface{}
		rpcErr *btcjson.RPCError
	}
	answer := func(t *testing.T, method string, params ...interface{}) (interface{}, *btcjson.RPCError) {
		t.Helper()
		done := make(chan result, 1)
		go func() {
			resp, rpcErr := callHandler(t, w, method, params...)
			done <- result{resp, rpcErr}
		}()
		select {
		case r := <-done:
			return r.resp, r.rpcErr
		case <-time.After(10 * time.Second):
			require.FailNowf(t, "no answer", "%s is still waiting for pearld", method)
			return nil, nil
		}
	}

	t.Run("getinfo", func(t *testing.T) {
		resp, rpcErr := answer(t, "getinfo")
		require.Nil(t, rpcErr)
		require.Equal(t, &btcjson.InfoWalletResult{
			WalletVersion: 1,
			Blocks:        7,
			PaytxFee:      float64(txrules.DefaultRelayFeePerKb),
		}, resp)
	})

	t.Run("help", func(t *testing.T) {
		_, usages := wantHelp(t)
		resp, rpcErr := answer(t, "help")
		require.Nil(t, rpcErr)
		require.Equal(t, usages, resp)
	})

	t.Run("listsinceblock", func(t *testing.T) {
		resp, rpcErr := answer(t, "listsinceblock")
		require.Nil(t, rpcErr)
		require.Equal(t, btcjson.ListSinceBlockResult{
			Transactions: []btcjson.ListTransactionsResult{},
			LastBlock:    chainhash.Hash{7}.String(),
		}, resp)

		resp, rpcErr = answer(t, "listsinceblock", chainhash.Hash{6}.String())
		require.Nil(t, resp)
		require.Equal(t, errBlockNotFound, rpcErr)
	})

	t.Run("passthrough", func(t *testing.T) {
		resp, rpcErr := answer(t, "getblockhash", 1)
		require.Nil(t, resp)
		require.Equal(t, chainInactive, rpcErr)
	})

	t.Run("getnewaddress", func(t *testing.T) {
		resp, rpcErr := answer(t, "getnewaddress")
		require.Nil(t, resp)
		require.NotNil(t, rpcErr)
		require.Contains(t, rpcErr.Message, notConnected)
	})

	t.Run("sendmany", func(t *testing.T) {
		resp, rpcErr := answer(t, "sendmany", defaultAccountName, map[string]float64{addr.EncodeAddress(): 1}, 0)
		require.Nil(t, resp)
		require.Equal(t, &btcjson.RPCError{Code: btcjson.ErrRPCInternal.Code, Message: notConnected}, rpcErr)
	})

	t.Run("rebroadcasttransaction", func(t *testing.T) {
		resp, rpcErr := answer(t, "rebroadcasttransaction", chainhash.Hash{1}.String())
		require.Nil(t, resp)
		require.NotNil(t, rpcErr)
		require.Contains(t, rpcErr.Message, notConnected)
	})
}

// TestWalletPassphraseTimeoutRange checks that walletpassphrase refuses a timeout that is negative or too large for a
// time.Duration, and leaves the wallet locked, while 0 and the largest valid timeout unlock it.
func TestWalletPassphraseTimeoutRange(t *testing.T) {
	w := newChainTestWallet(t, &chaincfg.SimNetParams, nil)
	const maxTimeout = int64(math.MaxInt64 / int64(time.Second))

	for _, timeout := range []int64{-1, math.MinInt64, maxTimeout + 1, math.MaxInt64} {
		_, rpcErr := callHandler(t, w, "walletpassphrase", "private", timeout)
		require.NotNil(t, rpcErr, "timeout %d", timeout)
		require.Equal(t, btcjson.ErrRPCInvalidParameter, rpcErr.Code, "timeout %d", timeout)
		require.True(t, w.Locked(), "timeout %d", timeout)
	}

	for _, timeout := range []int64{0, maxTimeout} {
		_, rpcErr := callHandler(t, w, "walletpassphrase", "private", timeout)
		require.Nil(t, rpcErr, "timeout %d", timeout)
		require.False(t, w.Locked(), "timeout %d", timeout)
		w.Lock()
	}
}

// TestBalanceAndUnspentMethodsAgree pins getbalance for the wallet and for an account, listaccounts and listunspent on
// one wallet, synced to height 7, with an unmined output and a mined one in the default account and, in a second
// account, an output mined two blocks above the synced height, which has no confirmations. Every method counts the
// same outputs, for a minconf below zero too.
func TestBalanceAndUnspentMethodsAgree(t *testing.T) {
	w, db := newChainTestWalletDB(t, &chaincfg.SimNetParams, nil)
	require.NoError(t, w.Unlock([]byte("private"), time.Minute))
	_, err := w.NextAccount("second")
	require.NoError(t, err)

	// credit records a transaction paying value to a new address of account, mined at height or, for -1, unmined.
	// Wallet.NewAddress needs a chain client, so the address comes from the address manager.
	credit := func(account uint32, height int32, value int64) {
		var addrs []waddrmgr.ManagedAddress
		require.NoError(t, walletdb.Update(db, func(dbtx walletdb.ReadWriteTx) error {
			var err error
			addrs, err = w.Manager.ScopedKeyManager().NextExternalAddresses(
				dbtx.ReadWriteBucket([]byte("waddrmgr")), account, 1)
			return err
		}))
		pkScript, err := txscript.PayToAddrScript(addrs[0].Address())
		require.NoError(t, err)
		tx := &wire.MsgTx{
			Version: 1,
			TxIn:    []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Hash: chainhash.Hash{byte(value >> 16)}}}},
			TxOut:   []*wire.TxOut{wire.NewTxOut(value, pkScript)},
		}
		rec, err := wtxmgr.NewTxRecordFromMsgTx(tx, time.Now())
		require.NoError(t, err)
		var block *wtxmgr.BlockMeta
		if height != -1 {
			block = &wtxmgr.BlockMeta{Block: wtxmgr.Block{Hash: chainhash.Hash{byte(height)}, Height: height}}
		}
		require.NoError(t, walletdb.Update(db, func(dbtx walletdb.ReadWriteTx) error {
			ns := dbtx.ReadWriteBucket([]byte("wtxmgr"))
			if err := w.TxStore.InsertTx(ns, rec, block); err != nil {
				return err
			}
			return w.TxStore.AddCredit(ns, rec, block, 0, false)
		}))
	}
	credit(0, -1, 100_000)
	credit(0, 7, 200_000)
	credit(1, 9, 400_000)

	tests := []struct {
		minConf  int
		balance  float64
		accounts map[string]float64
		listed   int
	}{
		{-1, 0.007, map[string]float64{"default": 0.003, "second": 0.004}, 3}, // getbalance "*" was 0.006
		{0, 0.007, map[string]float64{"default": 0.003, "second": 0.004}, 3},  // getbalance "*" was 0.003
		{1, 0.002, map[string]float64{"default": 0.002, "second": 0}, 1},
		{2, 0, map[string]float64{"default": 0, "second": 0}, 0},
	}
	for _, test := range tests {
		t.Run(fmt.Sprintf("minconf %d", test.minConf), func(t *testing.T) {
			resp, rpcErr := callHandler(t, w, "getbalance", "*", test.minConf)
			require.Nil(t, rpcErr)
			assert.InDelta(t, test.balance, resp, 1e-9, "getbalance *")

			for name, balance := range test.accounts {
				resp, rpcErr = callHandler(t, w, "getbalance", name, test.minConf)
				require.Nil(t, rpcErr)
				assert.InDelta(t, balance, resp, 1e-9, "getbalance %s", name)
			}

			resp, rpcErr = callHandler(t, w, "listaccounts", test.minConf)
			require.Nil(t, rpcErr)
			assert.InDeltaMapValues(t, test.accounts, resp, 1e-9, "listaccounts")

			resp, rpcErr = callHandler(t, w, "listunspent", test.minConf)
			require.Nil(t, rpcErr)
			unspent := resp.([]*btcjson.ListUnspentResult)
			assert.Len(t, unspent, test.listed, "listunspent")
			var listed float64
			for _, result := range unspent {
				listed += result.Amount
			}
			assert.InDelta(t, test.balance, listed, 1e-9, "listunspent")
		})
	}
}

func createTaprootAddress(pubKey *btcec.PublicKey, params *chaincfg.Params) (*btcutil.AddressTaproot, error) {
	tapKey := txscript.ComputeTaprootKeyNoScript(pubKey)
	return btcutil.NewAddressTaproot(schnorr.SerializePubKey(tapKey), params)
}
