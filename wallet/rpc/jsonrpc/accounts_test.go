// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package jsonrpc

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/stretchr/testify/require"
)

// openV115Wallet opens a copy of the wallet package's testdata/v1.1.5_simnet/wallet.db, a locked simnet wallet with
// the accounts "default", "second" (1) and "renamed" (2) and history up to height 114, whose private passphrase is
// "t-pass". It sets the package-level key scopes of the address manager to the simnet coin type until the test ends,
// so tests that call it must not run in parallel.
func openV115Wallet(t *testing.T) *wallet.Wallet {
	t.Helper()
	dir, _ := copyV115Wallet(t)
	return openWalletIn(t, dir)
}

// copyV115Wallet copies the v1.1.5 simnet wallet into a new directory, which it returns with the path of the copy,
// and sets the package-level key scopes as openV115Wallet does.
func copyV115Wallet(t *testing.T) (string, string) {
	t.Helper()

	savedScope := waddrmgr.KeyScopeBIP0086
	waddrmgr.InitKeyScopes(chaincfg.SimNetParams.HDCoinType)
	t.Cleanup(func() { waddrmgr.KeyScopeBIP0086 = savedScope })

	db, err := os.ReadFile(filepath.Join("..", "..", "wallet", "testdata", "v1.1.5_simnet", wallet.WalletDBName))
	require.NoError(t, err)
	dir := t.TempDir()
	path := filepath.Join(dir, wallet.WalletDBName)
	require.NoError(t, os.WriteFile(path, db, 0o600))
	return dir, path
}

// openWalletIn opens the simnet wallet in dir with the insecure public passphrase and unloads it when the test ends.
func openWalletIn(t *testing.T, dir string) *wallet.Wallet {
	t.Helper()

	loader := wallet.NewLoader(&chaincfg.SimNetParams, dir, time.Minute)
	w, err := loader.OpenExistingWallet([]byte(wallet.InsecurePubPassphrase))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })
	return w
}

// TestV115AccountRequests pins the JSON results and errors of the account requests on a copy of the v1.1.5 simnet
// wallet: listings and balances by account, account lookups by address, unknown accounts, and account creation and
// renaming with reserved, duplicate and empty names and a locked wallet. It does not run in parallel, since it sets
// the package-level key scopes.
func TestV115AccountRequests(t *testing.T) {
	const secondAddr = "rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3"
	w := openV115Wallet(t)

	_, pubKey := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{1}, 32))
	foreign, err := createTaprootAddress(pubKey, &chaincfg.SimNetParams)
	require.NoError(t, err)

	walletErr := func(msg string) *btcjson.RPCError {
		return &btcjson.RPCError{Code: btcjson.ErrRPCWallet, Message: msg}
	}
	notFound := walletErr("account name 'nosuch' not found")
	duplicate := walletErr("account with the same name already exists")
	emptyName := walletErr("accounts may not be named the empty string")
	unlockNeeded := &btcjson.RPCError{
		Code: btcjson.ErrRPCWalletUnlockNeeded,
		Message: "Creating an account requires the wallet to be unlocked. " +
			"Enter the wallet passphrase with walletpassphrase to unlock",
	}

	type request struct {
		method  string
		params  []interface{}
		want    string
		wantErr *btcjson.RPCError
	}
	run := func(t *testing.T, requests []request) {
		t.Helper()
		for _, r := range requests {
			resp, rpcErr := callHandler(t, w, r.method, r.params...)
			require.Equal(t, r.wantErr, rpcErr, "%s %v", r.method, r.params)
			if r.wantErr != nil {
				require.Nil(t, resp, "%s %v", r.method, r.params)
				continue
			}
			got, err := json.Marshal(resp)
			require.NoError(t, err)
			require.Equal(t, r.want, string(got), "%s %v", r.method, r.params)
		}
	}

	t.Run("read", func(t *testing.T) {
		run(t, []request{
			{method: "listaccounts", want: `{"default":48440.57698065,"renamed":0.9999845,"second":1.9999787}`},
			{
				method: "listaccounts", params: []interface{}{5},
				want: `{"default":29065.87803703,"renamed":0,"second":0}`,
			},
			{method: "getbalance", params: []interface{}{"second"}, want: `1.9999787`},
			{method: "getbalance", params: []interface{}{"nosuch"}, wantErr: notFound},
			{
				method: "getaddressesbyaccount", params: []interface{}{"renamed"},
				want: `["rprl1p6jhxj0uh0dqsm8lp4c26v32z8f7c7cuf8a5aum5rczwyag8vegcqcwka6d",` +
					`"rprl1plsdx3rnq5e4c8nswkkyn6tmfy527exst670pem8rzlhy9ey8ug9q5htgvs"]`,
			},
			{method: "getaddressesbyaccount", params: []interface{}{"nosuch"}, wantErr: notFound},
			{method: "getaccountaddress", params: []interface{}{"nosuch"}, wantErr: notFound},
			{method: "getnewaddress", params: []interface{}{"nosuch"}, wantErr: notFound},
			{method: "getrawchangeaddress", params: []interface{}{"nosuch"}, wantErr: notFound},
			{
				method: "getaccount", params: []interface{}{secondAddr},
				want: `"second"`,
			},
			{method: "getaccount", params: []interface{}{foreign.EncodeAddress()}, wantErr: &ErrAddressNotInWallet},
			{
				method: "validateaddress",
				params: []interface{}{secondAddr},
				want: `{"isvalid":true,"address":"rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3",` +
					`"ismine":true,"pubkey":"022e0646f8916751d1ddc2874d7d46b70ad4958a4682e4a53e659559da81973321",` +
					`"iscompressed":true,"account":"second"}`,
			},
			{
				method: "gettransaction",
				params: []interface{}{"84115a71d750d150bbf844ac44896c60c110508540d92c126b4410a641660749"},
				want: `{"amount":1,"fee":0.0000155,"confirmations":2,` +
					`"blockhash":"628ea749b145c0e6f87a8256012162c4aed7fa3674c2593982f72b40571352f1","blockindex":0,` +
					`"blocktime":1796650310,` +
					`"txid":"84115a71d750d150bbf844ac44896c60c110508540d92c126b4410a641660749",` +
					`"walletconflicts":[],"time":1796650208,"timereceived":1796650208,` +
					`"details":[{"account":"","amount":-2,"category":"send","fee":0.0000155,"vout":0},` +
					`{"account":"second","address":"` + secondAddr + `",` +
					`"amount":1,"category":"receive","vout":0}],` +
					`"hex":"01000000000101c1176b2272c3725cbd9a1aa31b754e62a44ff936ae5ab9cb4d8ab1cec1949c0b0000000000` +
					`ffffffff0200e1f505000000002251207a2982122f546be5f9d482dc0c37a92cacff841dff3d1ad2f0eb4df7ff92c73d` +
					`f2daf50500000000225120fc1a688e60a66b83ce0eb5893d2f692515ec9a0bd79e1cece317ee42e487e20a0140262899` +
					`b5a62b97a3f07b8d2fe82fabdf745583aa961a84326660441d69a58ad3e11899dcace25461fc1febc8965af24754e8c5` +
					`92059db2ae09da1f9115cc897000000000"}`,
			},
		})
	})

	t.Run("rename", func(t *testing.T) {
		run(t, []request{
			{method: "renameaccount", params: []interface{}{"renamed", "*"}, wantErr: &ErrReservedAccountName},
			{method: "renameaccount", params: []interface{}{"nosuch", "x"}, wantErr: notFound},
			{method: "renameaccount", params: []interface{}{"second", "default"}, wantErr: duplicate},
			{
				method: "renameaccount", params: []interface{}{"second", waddrmgr.ImportedAddrAccountName},
				wantErr: duplicate,
			},
			{method: "renameaccount", params: []interface{}{"second", ""}, wantErr: emptyName},
			{method: "renameaccount", params: []interface{}{"renamed", "third"}, want: `null`},
			{
				method: "getbalance", params: []interface{}{"renamed"},
				wantErr: walletErr("account name 'renamed' not found"),
			},
			{method: "listaccounts", want: `{"default":48440.57698065,"second":1.9999787,"third":0.9999845}`},
		})
	})

	t.Run("create", func(t *testing.T) {
		run(t, []request{
			{method: "createnewaccount", params: []interface{}{"fourth"}, wantErr: unlockNeeded},
			{method: "createnewaccount", params: []interface{}{"*"}, wantErr: &ErrReservedAccountName},
		})
		require.NoError(t, w.Unlock([]byte("t-pass"), time.Minute))
		run(t, []request{
			{method: "createnewaccount", params: []interface{}{"fourth"}, want: `null`},
			{method: "createnewaccount", params: []interface{}{"fourth"}, wantErr: duplicate},
			{
				method: "createnewaccount", params: []interface{}{waddrmgr.ImportedAddrAccountName},
				wantErr: walletErr("reserved account name"),
			},
			{method: "createnewaccount", params: []interface{}{""}, wantErr: emptyName},
			{
				method: "listaccounts",
				want:   `{"default":48440.57698065,"fourth":0,"second":1.9999787,"third":0.9999845}`,
			},
			{method: "getaddressesbyaccount", params: []interface{}{"fourth"}, want: `[]`},
		})
		w.Lock()
	})
}

// TestV115GetReceivedByAddress pins the totals getreceivedbyaddress returns on a copy of the v1.1.5 simnet wallet,
// which is synced to height 114, for an address of the account "second" and for the address that received the
// coinbase rewards. The total only counts transactions with at least minconf confirmations, so it is 0 once minconf
// is above 115, the confirmations of the genesis block. It does not run in parallel, since it sets the package-level
// key scopes.
func TestV115GetReceivedByAddress(t *testing.T) {
	const (
		secondAddr = "rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3"
		miningAddr = "rprl1p3kz7makwkzuugwtrzsv2g3ky8q6h0hxr9mm3aelg9n3wcx7f4ussxywqx5"
	)
	w := openV115Wallet(t)
	require.Equal(t, int32(114), w.Manager.SyncedTo().Height)

	for _, test := range []struct {
		minConf int
		second  string
		mining  string
	}{
		{-1, `3`, `368118.13990226`},
		{0, `3`, `368118.13990226`},
		{1, `3`, `368118.13990226`},
		{2, `3`, `364889.62079937`},
		{3, `2`, `361658.09173093`},
		{4, `2`, `358429.55277051`},
		{5, `0`, `355201.00378825`},
		{50, `0`, `209906.02668622`},
		{113, `0`, `6459.27274739`},
		{114, `0`, `3229.64134063`},
		{115, `0`, `0`},
		{116, `0`, `0`},
		{1000, `0`, `0`},
		{math.MaxInt32, `0`, `0`},
	} {
		for addr, want := range map[string]string{secondAddr: test.second, miningAddr: test.mining} {
			resp, rpcErr := callHandler(t, w, "getreceivedbyaddress", addr, test.minConf)
			require.Nil(t, rpcErr, "%s minconf %d", addr, test.minConf)
			got, err := json.Marshal(resp)
			require.NoError(t, err)
			require.Equal(t, want, string(got), "%s minconf %d", addr, test.minConf)
		}
	}

	// The default minconf is 1.
	resp, rpcErr := callHandler(t, w, "getreceivedbyaddress", secondAddr)
	require.Nil(t, rpcErr)
	require.Equal(t, 3.0, resp)
}

// TestConfirmations pins that a confirmation count outside the int32 range becomes the nearest end of that range,
// and that a count inside it is unchanged.
func TestConfirmations(t *testing.T) {
	t.Parallel()
	if strconv.IntSize < 64 {
		t.Skip("an int cannot hold a count outside the int32 range")
	}
	for _, test := range []struct {
		count int64
		want  int32
	}{
		{0, 0},
		{1, 1},
		{-1, -1},
		{math.MaxInt32, math.MaxInt32},
		{math.MaxInt32 + 1, math.MaxInt32},
		{1 << 32, math.MaxInt32},
		{1<<32 + 1, math.MaxInt32},
		{math.MaxInt64, math.MaxInt32},
		{math.MinInt32, math.MinInt32},
		{math.MinInt32 - 1, math.MinInt32},
		{-(1<<32 - 1), math.MinInt32},
		{math.MinInt64, math.MinInt32},
	} {
		require.Equal(t, test.want, confirmations(int(test.count)), "count %d", test.count)
	}
}

// TestV115ConfirmationCountsOutOfRange pins, on a copy of the v1.1.5 simnet wallet, how requests read a minconf or
// maxconf outside the int32 range: as more, or fewer, confirmations than any transaction has, and not as the value
// the count wraps to (1<<32 wraps to 0, 1<<32+1 to 1, and -(1<<32-1) to 1). It does not run in parallel, since it
// sets the package-level key scopes.
func TestV115ConfirmationCountsOutOfRange(t *testing.T) {
	if strconv.IntSize < 64 {
		t.Skip("an int cannot hold a count outside the int32 range")
	}
	const (
		secondAddr = "rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3"
		feeRate    = 0.0001
	)
	w := openV115Wallet(t)

	answer := func(method string, params ...interface{}) string {
		resp, rpcErr := callHandler(t, w, method, params...)
		require.Nil(t, rpcErr, "%s %v", method, params)
		got, err := json.Marshal(resp)
		require.NoError(t, err)
		return string(got)
	}
	sendError := func(method string, minConf int64) *btcjson.RPCError {
		params := []interface{}{"second", map[string]float64{secondAddr: 0.5}, feeRate, minConf}
		if method == "sendfrom" {
			params = []interface{}{"second", secondAddr, 0.5, feeRate, minConf}
		}
		resp, rpcErr := callHandler(t, w, method, params...)
		require.Nil(t, resp, "%s minconf %d", method, minConf)
		require.NotNil(t, rpcErr, "%s minconf %d", method, minConf)
		return rpcErr
	}
	needPositive := &btcjson.RPCError{Code: btcjson.ErrRPCInvalidParameter, Message: "minconf must be positive"}

	// What the wallet holds, and the answers for one confirmation and for a negative count.
	require.Equal(t, `48443.57694385`, answer("getbalance", "*"))
	require.Equal(t, `1.9999787`, answer("getbalance", "second"))
	require.Equal(t, `3`, answer("getreceivedbyaddress", secondAddr))
	unspent := answer("listunspent")
	require.NotEqual(t, `[]`, unspent)
	accounts := answer("listaccounts")
	require.Equal(t, `{"default":48440.57698065,"renamed":0.9999845,"second":1.9999787}`, accounts)
	sendWithOne := map[string]*btcjson.RPCError{
		"sendmany": sendError("sendmany", 1), "sendfrom": sendError("sendfrom", 1),
	}
	for method, rpcErr := range sendWithOne {
		require.NotEqual(t, needPositive, rpcErr, method)
		require.Equal(t, needPositive, sendError(method, -1), method)
	}

	for _, tooMany := range []int64{math.MaxInt32 + 1, 1 << 32, 1<<32 + 1, math.MaxInt64} {
		require.Equal(t, `0`, answer("getbalance", "*", tooMany), "minconf %d", tooMany)
		require.Equal(t, `0`, answer("getbalance", "second", tooMany), "minconf %d", tooMany)
		require.Equal(t, `{"default":0,"renamed":0,"second":0}`, answer("listaccounts", tooMany), "minconf %d", tooMany)
		require.Equal(t, `0`, answer("getreceivedbyaddress", secondAddr, tooMany), "minconf %d", tooMany)
		require.Equal(t, `[]`, answer("listunspent", tooMany), "minconf %d", tooMany)
		require.Equal(t, unspent, answer("listunspent", 1, tooMany), "maxconf %d", tooMany)
		for method, rpcErr := range sendWithOne {
			require.Equal(t, rpcErr, sendError(method, tooMany), "%s minconf %d", method, tooMany)
		}
	}

	for _, tooFew := range []int64{math.MinInt32 - 1, -(1<<32 - 1), -(1 << 32), math.MinInt64} {
		require.Equal(t, answer("getbalance", "*", -1), answer("getbalance", "*", tooFew), "minconf %d", tooFew)
		require.Equal(t, answer("getbalance", "second", -1), answer("getbalance", "second", tooFew),
			"minconf %d", tooFew)
		require.Equal(t, answer("listaccounts", -1), answer("listaccounts", tooFew), "minconf %d", tooFew)
		require.Equal(t, answer("getreceivedbyaddress", secondAddr, -1),
			answer("getreceivedbyaddress", secondAddr, tooFew), "minconf %d", tooFew)
		require.Equal(t, answer("listunspent", -1), answer("listunspent", tooFew), "minconf %d", tooFew)
		require.Equal(t, `[]`, answer("listunspent", 1, tooFew), "maxconf %d", tooFew)
		for method := range sendWithOne {
			require.Equal(t, needPositive, sendError(method, tooFew), "%s minconf %d", method, tooFew)
		}
	}
}
