package jsonrpc

import (
	"bytes"
	"errors"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/rpcclient"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/snacl"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txrules"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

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
	} {
		t.Run(tt.name, func(t *testing.T) {
			rpcErr := sendTxError(tt.err)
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
		{name: "keypoolrefill", method: "keypoolrefill", walletOnly: true},
		{name: "listaddressgroupings", method: "listaddressgroupings", walletOnly: true},
		{name: "move", method: "move", walletOnly: true},
		{name: "setaccount", method: "setaccount", walletOnly: true},
		{name: "settxfee", method: "settxfee", walletOnly: true},
		{name: "signrawtransaction", method: "signrawtransaction", walletOnly: true},
		{name: "chain method", method: "getblockhash"},
		// btcjson registers estimatefee as a wallet method, but pearld answers it.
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

// newChainTestWallet opens a new wallet on params, synced to height 7, with chainClient as its chain client (none when
// nil).
func newChainTestWallet(t *testing.T, params *chaincfg.Params, chainClient chain.Interface) *wallet.Wallet {
	t.Helper()

	fastKeyGen := func(passphrase *[]byte, _ *waddrmgr.ScryptOptions) (*snacl.SecretKey, error) {
		fast := waddrmgr.FastScryptOptions
		return snacl.NewSecretKey(passphrase, fast.N, fast.R, fast.P)
	}
	oldKeyGen := waddrmgr.SetSecretKeyGen(fastKeyGen)
	t.Cleanup(func() { waddrmgr.SetSecretKeyGen(oldKeyGen) })

	db, err := walletdb.Create("bdb", filepath.Join(t.TempDir(), "wallet.db"), true, time.Minute, false)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })

	pubPass := []byte("public")
	require.NoError(t, wallet.Create(db, pubPass, []byte("private"), nil, params, time.Now()))
	w, err := wallet.Open(db, pubPass, params, 0)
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
	return w
}

// unconnectedRPCClient returns a pearld chain client that was never connected, so every request through it fails
// with rpcclient.ErrClientNotConnected.
func unconnectedRPCClient(t *testing.T) *chain.RPCClient {
	t.Helper()
	client, err := chain.NewRPCClient(&chaincfg.SimNetParams, "127.0.0.1:1", "user", "pass", nil, true, 0)
	require.NoError(t, err)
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
					WalletVersion: int32(waddrmgr.LatestMgrVersion),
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

// TestListSinceBlockNeedsChainRPC pins that listsinceblock answers Chain RPC is inactive unless the wallet's chain
// client is a pearld one, which it then uses.
func TestListSinceBlockNeedsChainRPC(t *testing.T) {
	chainInactive := &btcjson.RPCError{Code: -1, Message: "Chain RPC is inactive"}
	notConnected := &btcjson.RPCError{Code: btcjson.ErrRPCWallet, Message: rpcclient.ErrClientNotConnected.Error()}

	tests := []struct {
		name        string
		chainClient func(t *testing.T) chain.Interface
		wantErr     *btcjson.RPCError
	}{
		{"no chain client", func(*testing.T) chain.Interface { return nil }, chainInactive},
		{"spv", func(*testing.T) chain.Interface { return &chain.NeutrinoClient{} }, chainInactive},
		{"chain rpc", func(t *testing.T) chain.Interface { return unconnectedRPCClient(t) }, notConnected},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := newChainTestWallet(t, &chaincfg.SimNetParams, tt.chainClient(t))

			resp, rpcErr := callHandler(t, w, "listsinceblock")
			require.Nil(t, resp)
			require.Equal(t, tt.wantErr, rpcErr)
		})
	}
}

// TestHelpWithoutChainRPC pins that help returns the wallet's own help when there is no pearld chain client.
func TestHelpWithoutChainRPC(t *testing.T) {
	backends := []struct {
		name        string
		chainClient chain.Interface
	}{
		{"no chain client", nil},
		{"spv", &chain.NeutrinoClient{}},
	}

	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			w := newChainTestWallet(t, &chaincfg.SimNetParams, backend.chainClient)

			resp, rpcErr := callHandler(t, w, "help")
			require.Nil(t, rpcErr)
			require.Equal(t, requestUsages, resp)

			resp, rpcErr = callHandler(t, w, "help", "sendfrom")
			require.Nil(t, rpcErr)
			require.Equal(t, localeHelpDescs["en_US"]()["sendfrom"], resp)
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
