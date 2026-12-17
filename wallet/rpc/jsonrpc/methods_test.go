package jsonrpc

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/spv/pushtx"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/snacl"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txrules"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSendRate(t *testing.T) {
	for _, rate := range []float64{-1, 0, 0.00000999, math.Inf(1)} {
		_, err := validateAndConvertFeeRate(rate)
		require.Error(t, err)
		assert.Equal(t, btcjson.ErrRPCInvalidParameter, jsonError(err).Code)
	}
	rate, err := validateAndConvertFeeRate(0.00001)
	require.NoError(t, err)
	assert.Equal(t, txrules.DefaultRelayFeePerKb, rate)
}

func TestPaymentError(t *testing.T) {
	wrapped := fmt.Errorf("%w: no peers", wallet.ErrSendUnavailable)
	for _, tt := range []struct {
		name     string
		err      error
		wantCode btcjson.RPCErrorCode
	}{
		{"insufficient", txauthor.ErrInsufficientFunds, btcjson.ErrRPCWalletInsufficientFunds},
		{"dust", txrules.ErrOutputIsDust, btcjson.ErrRPCInvalidParameter},
		{"review", wallet.ErrReviewRequired, btcjson.ErrRPCInvalidParameter},
		{"relay", chain.ErrTxNotRelayed, btcjson.ErrRPCInternal.Code},
		{"wrapped preflight", wrapped, btcjson.ErrRPCClientNotConnected},
		{"text lookalike", errors.New("peer says not relayed"), btcjson.ErrRPCInternal.Code},
		{"other", errors.New("db closed"), btcjson.ErrRPCInternal.Code},
	} {
		t.Run(tt.name, func(t *testing.T) {
			rpcErr := jsonError(paymentError(tt.err))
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

func TestNoNodePassthrough(t *testing.T) {
	for _, method := range []string{"getrawmempool", "sendrawtransaction", "estimatefee", "notamethod"} {
		_, err := lazyApplyHandler(&btcjson.Request{Method: method}, nil)()
		require.Equal(t, btcjson.ErrRPCMethodNotFound, err)
	}
}

func TestRemovedReceivedMethods(t *testing.T) {
	removed := []struct {
		method string
		params []any
	}{
		{"getunconfirmedbalance", nil},
		{"getreceivedbyaccount", []any{"default"}},
		{"listreceivedbyaccount", nil},
		{"listreceivedbyaddress", nil},
	}
	backends := []struct {
		name        string
		chainClient func(t *testing.T) chain.Interface
	}{
		{"no chain client", func(*testing.T) chain.Interface { return nil }},
		{"spv", func(*testing.T) chain.Interface { return &chain.NeutrinoClient{} }},
	}

	_, requestUsages := wantHelp(t)
	usages := make(map[string]bool)
	for line := range strings.SplitSeq(requestUsages, "\n") {
		usages[strings.Fields(line)[0]] = true
	}
	require.True(t, usages["getreceivedbyaddress"])

	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			w := newChainTestWallet(t, &chaincfg.SimNetParams, backend.chainClient(t))
			for _, r := range removed {
				require.NotContains(t, rpcHandlers, r.method)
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

// TestRemovedSendMethods checks that sendtoaddress and sendfrom answer what any unknown wallet method answers, with
// or without their former parameters, and that help no longer lists them.
func TestRemovedSendMethods(t *testing.T) {
	removed := []struct {
		method string
		params []any
	}{
		{"sendtoaddress", nil},
		{"sendtoaddress", []any{"addr", 1.5, 0.0001}},
		{"sendfrom", nil},
		{"sendfrom", []any{"default", "addr", 1.5, 0.0001}},
	}

	_, requestUsages := wantHelp(t)
	usages := make(map[string]bool)
	for line := range strings.SplitSeq(requestUsages, "\n") {
		usages[strings.Fields(line)[0]] = true
	}
	require.True(t, usages["sendmany"])

	w := newChainTestWallet(t, &chaincfg.SimNetParams, &chain.NeutrinoClient{})
	for _, r := range removed {
		t.Run(fmt.Sprintf("%s/%d params", r.method, len(r.params)), func(t *testing.T) {
			require.NotContains(t, rpcHandlers, r.method)
			require.False(t, usages[r.method])

			resp, rpcErr := callHandler(t, w, r.method, r.params...)
			require.Nil(t, resp)
			require.Equal(t, btcjson.ErrRPCMethodNotFound, rpcErr)
			require.Equal(t, btcjson.RPCErrorCode(-32601), rpcErr.Code)

			resp, rpcErr = callHandler(t, w, "help", r.method)
			require.Nil(t, resp)
			require.Equal(t, &btcjson.RPCError{
				Code:    btcjson.ErrRPCInvalidParameter,
				Message: fmt.Sprintf("No help for method '%s'", r.method),
			}, rpcErr)
		})
	}
}

// TestRemovedCreateNewAccount checks that createnewaccount answers what any unknown wallet method answers, with or
// without a name, and that help no longer lists it. Existing accounts keep working; only creating one is gone.
func TestRemovedCreateNewAccount(t *testing.T) {
	tests := []struct {
		name   string
		params []any
	}{
		{"no params", nil},
		{"new name", []any{"fourth"}},
		{"reserved name", []any{"*"}},
		{"empty name", []any{""}},
	}

	_, requestUsages := wantHelp(t)
	usages := make(map[string]bool)
	for line := range strings.SplitSeq(requestUsages, "\n") {
		usages[strings.Fields(line)[0]] = true
	}
	require.True(t, usages["listaccounts"])
	require.False(t, usages["createnewaccount"])
	require.NotContains(t, rpcHandlers, "createnewaccount")

	w := newChainTestWallet(t, &chaincfg.SimNetParams, &chain.NeutrinoClient{})
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			resp, rpcErr := callHandler(t, w, "createnewaccount", tt.params...)
			require.Nil(t, resp)
			require.Equal(t, btcjson.ErrRPCMethodNotFound, rpcErr)
			require.Equal(t, btcjson.RPCErrorCode(-32601), rpcErr.Code)
		})
	}

	resp, rpcErr := callHandler(t, w, "help", "createnewaccount")
	require.Nil(t, resp)
	require.Equal(t, &btcjson.RPCError{
		Code:    btcjson.ErrRPCInvalidParameter,
		Message: "No help for method 'createnewaccount'",
	}, rpcErr)
}

// TestRemovedAccountMethods checks that retired account and change RPCs answer what any unknown wallet
// method answers, with or without their former parameters, and that help no longer lists them. listaccounts and
// getaddressesbyaccount stay.
func TestRemovedAccountMethods(t *testing.T) {
	removed := []struct {
		method string
		params []any
	}{
		{"getrawchangeaddress", nil},
		{"getrawchangeaddress", []any{"default", "bech32"}},
		{"renameaccount", nil},
		{"renameaccount", []any{"default", "main"}},
		{"getaccount", nil},
		{"getaccount", []any{"rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3"}},
		{"getaccountaddress", nil},
		{"getaccountaddress", []any{"default"}},
	}

	_, requestUsages := wantHelp(t)
	usages := make(map[string]bool)
	for line := range strings.SplitSeq(requestUsages, "\n") {
		usages[strings.Fields(line)[0]] = true
	}
	require.True(t, usages["listaccounts"])
	require.True(t, usages["getaddressesbyaccount"])

	w := newChainTestWallet(t, &chaincfg.SimNetParams, &chain.NeutrinoClient{})
	for _, r := range removed {
		t.Run(fmt.Sprintf("%s/%d params", r.method, len(r.params)), func(t *testing.T) {
			require.NotContains(t, rpcHandlers, r.method)
			require.False(t, usages[r.method])

			resp, rpcErr := callHandler(t, w, r.method, r.params...)
			require.Nil(t, resp)
			require.Equal(t, btcjson.ErrRPCMethodNotFound, rpcErr)
			require.Equal(t, btcjson.RPCErrorCode(-32601), rpcErr.Code)

			resp, rpcErr = callHandler(t, w, "help", r.method)
			require.Nil(t, resp)
			require.Equal(t, &btcjson.RPCError{
				Code:    btcjson.ErrRPCInvalidParameter,
				Message: fmt.Sprintf("No help for method '%s'", r.method),
			}, rpcErr)
		})
	}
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
		w.Synchronize(chainClient)
	}
	return w, db
}

// callHandler dispatches method through lazyApplyHandler the way the server does once the wallet holds its chain
// client.
func callHandler(t *testing.T, w *wallet.Wallet, method string,
	params ...any) (any, *btcjson.RPCError) {

	t.Helper()
	request, err := btcjson.NewRequest(btcjson.RpcVersion1, 1, method, params)
	require.NoError(t, err)
	return lazyApplyHandler(request, w)()
}

// getinfo includes compatible P2P connections when a backend is available.
func TestGetInfoWalletFields(t *testing.T) {
	networks := []struct {
		params  *chaincfg.Params
		testnet bool
	}{
		{&chaincfg.TestNetParams, true},
		{&chaincfg.TestNet2Params, true},
		{&chaincfg.MainNetParams, false},
	}
	backends := []struct {
		name        string
		chainClient chain.Interface
		connections int32
	}{
		{"no chain client", nil, 0},
		{"spv", &idleChainClient{}, 1},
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
					Connections:   backend.connections,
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

// Stored block hashes remain usable offline.
func TestListSinceBlockWithAnyChainClient(t *testing.T) {
	backends := []struct {
		name        string
		chainClient func(t *testing.T) chain.Interface
	}{
		{"no chain client", func(*testing.T) chain.Interface { return nil }},
		{"spv", func(*testing.T) chain.Interface { return &chain.NeutrinoClient{CS: &olderBlocksChainService{}} }},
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

// TestSendManyWithAnyChainClient pins that sendmany names an unknown account with every chain backend, and that
// without a chain client it answers that sending is unavailable.
func TestSendManyWithAnyChainClient(t *testing.T) {
	backends := []struct {
		name        string
		chainClient func(t *testing.T) chain.Interface
	}{
		{"no chain client", func(*testing.T) chain.Interface { return nil }},
		{"spv", func(*testing.T) chain.Interface { return &chain.NeutrinoClient{} }},
	}

	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			w := newChainTestWallet(t, &chaincfg.SimNetParams, backend.chainClient(t))

			resp, rpcErr := callHandler(t, w, "sendmany", "nosuchaccount", map[string]float64{"addr": 1}, 0.00001)
			require.Nil(t, resp)
			require.Equal(t, btcjson.ErrRPCWallet, rpcErr.Code)
			require.Contains(t, rpcErr.Message, "nosuchaccount")
		})
	}

	t.Run("no chain client", func(t *testing.T) {
		w := newChainTestWallet(t, &chaincfg.SimNetParams, nil)
		_, pubKey := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{1}, 32))
		addr, err := createTaprootAddress(pubKey, &chaincfg.SimNetParams)
		require.NoError(t, err)

		resp, rpcErr := callHandler(t, w, "sendmany", "default", map[string]float64{addr.EncodeAddress(): 1}, 0.00001)
		require.Nil(t, resp)
		require.Equal(t, &btcjson.RPCError{
			Code:    btcjson.ErrRPCClientNotConnected,
			Message: "sending unavailable: wallet is not connected to a chain backend",
		}, rpcErr)
	})
}

// TestWalletPassphraseTimeoutRange checks that walletpassphrase refuses a timeout that is negative or too large for a
// time.Duration, and leaves the wallet locked, while 0 and the largest valid timeout unlock it.
func TestWalletPassphraseTimeoutRange(t *testing.T) {
	w := newChainTestWallet(t, &chaincfg.SimNetParams, nil)
	const maxTimeout = math.MaxInt64 / int64(time.Second)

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

// idleChainClient is a connected SPV client that delivers no notifications. Its other methods are not
// implemented, so a send that reaches the backend fails the test.
type idleChainClient struct {
	chain.Interface

	ntfns chan any
}

func (c *idleChainClient) Notifications() <-chan any { return c.ntfns }

func (c *idleChainClient) Stop() {}

func (c *idleChainClient) WaitForShutdown() {}

func (c *idleChainClient) SyncProgress() (*chain.SyncProgress, error) {
	return &chain.SyncProgress{
		HeaderHeight:       7,
		FilterHeaderHeight: 7,
		BestPeerHeight:     7,
		TipHash:            chainhash.Hash{7},
		Connections:        1,
		RelayPeers:         1,
		Current:            true,
	}, nil
}

// TestSendManyTotalAboveSupply checks that sendmany answers a request whose amounts together exceed the money supply
// as an invalid parameter, as it does a negative or zero amount, and one whose amounts total the supply as
// insufficient funds.
func TestSendManyTotalAboveSupply(t *testing.T) {
	w := newChainTestWallet(t, &chaincfg.SimNetParams, &idleChainClient{ntfns: make(chan any)})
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

	resp, rpcErr := callHandler(t, w, "sendmany", "default", amounts(supply/2+1), 0.00001)
	require.Nil(t, resp)
	require.Equal(t, &btcjson.RPCError{
		Code:    btcjson.ErrRPCInvalidParameter,
		Message: "sum of transaction output amounts exceeds maximum value",
	}, rpcErr)

	resp, rpcErr = callHandler(t, w, "sendmany", "default", amounts(supply/2), 0.00001)
	require.Nil(t, resp)
	require.NotNil(t, rpcErr)
	require.Equal(t, btcjson.ErrRPCWalletInsufficientFunds, rpcErr.Code)

	for prl, message := range map[float64]string{-1: "amount must be positive", 0: "transaction output is dust"} {
		resp, rpcErr = callHandler(t, w, "sendmany", "default", amounts(prl), 0.00001)
		require.Nil(t, resp, "amount %v", prl)
		require.Equal(t, &btcjson.RPCError{Code: btcjson.ErrRPCInvalidParameter, Message: message}, rpcErr,
			"amount %v", prl)
	}
}

func createTaprootAddress(pubKey *btcec.PublicKey, params *chaincfg.Params) (*btcutil.AddressTaproot, error) {
	tapKey := txscript.ComputeTaprootKeyNoScript(pubKey)
	return btcutil.NewAddressTaproot(schnorr.SerializePubKey(tapKey), params)
}
