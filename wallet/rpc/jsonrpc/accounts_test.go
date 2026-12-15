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
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/stretchr/testify/require"
)

// openV115Wallet opens a copy of the wallet package's testdata/v1.1.5_simnet/wallet.db, a locked simnet wallet with
// the accounts "default", "second" (1) and "renamed" (2) and history up to height 114, whose private passphrase is
// "t-pass".
func openV115Wallet(t *testing.T) *wallet.Wallet {
	t.Helper()
	dir, _ := copyV115Wallet(t)
	return openWalletIn(t, dir)
}

// copyV115Wallet copies the v1.1.5 simnet wallet into a new directory, which it returns with the path of the copy.
func copyV115Wallet(t *testing.T) (string, string) {
	t.Helper()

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
// wallet: listings and balances by account, account lookups by address, unknown accounts, the wallet's balance as the
// sum of its accounts' balances, and account renaming with reserved, duplicate and empty names.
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

	type request struct {
		method  string
		params  []any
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
				method: "listaccounts", params: []any{5},
				want: `{"default":29065.87803703,"renamed":0,"second":0}`,
			},
			{method: "getbalance", params: []any{"second"}, want: `1.9999787`},
			{method: "getbalance", params: []any{"nosuch"}, wantErr: notFound},
			{
				method: "getaddressesbyaccount", params: []any{"renamed"},
				want: `["rprl1pq37p9k96uy407hmtnaqd66zruc62z9w49pyraf2cyq6pee6chfdsg6j0zt",` +
					`"rprl1plsdx3rnq5e4c8nswkkyn6tmfy527exst670pem8rzlhy9ey8ug9q5htgvs"]`,
			},
			{method: "getaddressesbyaccount", params: []any{"nosuch"}, wantErr: notFound},
			{method: "getaccountaddress", params: []any{"nosuch"}, wantErr: notFound},
			{method: "getnewaddress", params: []any{"nosuch"}, wantErr: notFound},
			{method: "getrawchangeaddress", params: []any{"nosuch"}, wantErr: notFound},
			{
				method: "getaccount", params: []any{secondAddr},
				want: `"second"`,
			},
			{method: "getaccount", params: []any{foreign.EncodeAddress()}, wantErr: &ErrAddressNotInWallet},
			{
				method: "validateaddress",
				params: []any{secondAddr},
				want: `{"isvalid":true,"address":"rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3",` +
					`"ismine":true,"pubkey":"022e0646f8916751d1ddc2874d7d46b70ad4958a4682e4a53e659559da81973321",` +
					`"iscompressed":true,"account":"second"}`,
			},
		})

		// A transfer between the wallet's accounts only costs the fee.
		resp, rpcErr := callHandler(t, w, "gettransaction",
			"84115a71d750d150bbf844ac44896c60c110508540d92c126b4410a641660749")
		require.Nil(t, rpcErr)
		got := resp.(btcjson.GetTransactionResult)
		require.Zero(t, got.Amount)
		require.Zero(t, got.AmountGrains)
		require.Equal(t, -0.0000155, got.Fee)
		require.Equal(t, int64(-1550), got.FeeGrains)
		require.Equal(t, []btcjson.GetTransactionDetailsResult{
			{
				Address:      secondAddr,
				Amount:       -1,
				AmountGrains: -100_000_000,
				Category:     "send",
				Fee:          &got.Fee,
				FeeGrains:    -1550,
			},
			{Address: secondAddr, Account: "second", Amount: 1, AmountGrains: 100_000_000, Category: "receive"},
		}, got.Details)
	})

	// Every account of an existing wallet counts: the wallet's balance is the sum of the three accounts' balances, and
	// each account keeps its funds and its addresses.
	t.Run("accounts", func(t *testing.T) {
		accounts := []struct {
			name    string
			balance btcutil.Amount
			addrs   []string
		}{
			{"default", 4844057698065, []string{
				"rprl1p3kz7makwkzuugwtrzsv2g3ky8q6h0hxr9mm3aelg9n3wcx7f4ussxywqx5",
				"rprl1p4r62hvl0y6ga987vrxpc9jsffpk5sr85ewezdqaevnwuhmr8a0rqhdcjql",
				"rprl1p88hjuku05d07lj2k55j2lwpypnkap4mhmudrmlhlnp2tmqae8a6s4q2c9f",
				"rprl1p97gz67xwsvwt4gjy48f5vkt9dyz9whfc6h590styf7g0kd8ax05qzuwgdg",
				"rprl1pdqcm4y4mj5z6arpdr5a2pwwf5yclza28wn7j9a4pd7quj0796jfsdhuj26",
				"rprl1pgvx635kpez2e8rughqf0a39vuuvgm07st2skp6rwd9agnlrawqsq6dwaxf",
				"rprl1pk0pe7meewv48nhs4khwm3l3jt0m7q3ru69n0kaj4a4un7562tppqt633v2",
				"rprl1pq8v9rs887js4yakdkxfwcn5effcks7lpfm0lsd2y4t6m7n5gj5tsfrjg27",
				"rprl1pqfvxwrchf67excvtfgma0wspc54gh7d6l5h4uqlg805x08zm3frss6jewt",
				"rprl1prwmv5557c7cmgq8yr2l2pe4y2z3mc6dktqzhd6032c8ad8ave50s5hzg4l",
				"rprl1ptmgfaql28ekfsdvgnu2e8xk2x7dmmtld4hjur6jrn7qwz6kks0zsm7j7mc",
			}},
			{"second", 199997870, []string{
				"rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3",
				"rprl1p2v3qr5ttqnm42stal86s80f7khyl2p077awaqkvxyyqu8d3qfaeqexwq0y",
				"rprl1pwt5z8tv7a9upurwvs4dqfl0sr3mrk7q7jcclc42sdafcrjceea0q8es89s",
			}},
			{"renamed", 99998450, []string{
				"rprl1plsdx3rnq5e4c8nswkkyn6tmfy527exst670pem8rzlhy9ey8ug9q5htgvs",
				"rprl1pq37p9k96uy407hmtnaqd66zruc62z9w49pyraf2cyq6pee6chfdsg6j0zt",
			}},
		}
		amount := func(resp any) btcutil.Amount {
			t.Helper()
			a, err := btcutil.NewAmount(resp.(float64))
			require.NoError(t, err)
			return a
		}
		for _, minConf := range []int{0, 1} {
			resp, rpcErr := callHandler(t, w, "listaccounts", minConf)
			require.Nil(t, rpcErr)
			listed := resp.(map[string]float64)
			require.Len(t, listed, len(accounts), "minconf %d", minConf)

			var sum btcutil.Amount
			for _, account := range accounts {
				require.Equal(t, account.balance, amount(listed[account.name]), "%s minconf %d", account.name,
					minConf)
				resp, rpcErr = callHandler(t, w, "getbalance", account.name, minConf)
				require.Nil(t, rpcErr)
				require.Equal(t, account.balance, amount(resp), "%s minconf %d", account.name, minConf)
				sum += account.balance
			}
			resp, rpcErr = callHandler(t, w, "getbalance", "*", minConf)
			require.Nil(t, rpcErr)
			require.Equal(t, sum, amount(resp), "minconf %d", minConf)
		}

		for _, account := range accounts {
			resp, rpcErr := callHandler(t, w, "getaddressesbyaccount", account.name)
			require.Nil(t, rpcErr)
			require.ElementsMatch(t, account.addrs, resp, account.name)
		}
	})

	t.Run("rename", func(t *testing.T) {
		run(t, []request{
			{method: "renameaccount", params: []any{"renamed", "*"}, wantErr: &ErrReservedAccountName},
			{method: "renameaccount", params: []any{"nosuch", "x"}, wantErr: notFound},
			{method: "renameaccount", params: []any{"second", "default"}, wantErr: duplicate},
			{
				method: "renameaccount", params: []any{"second", waddrmgr.ImportedAddrAccountName},
				wantErr: walletErr("reserved account name"),
			},
			{method: "renameaccount", params: []any{"second", ""}, wantErr: emptyName},
			{method: "renameaccount", params: []any{"renamed", "third"}, want: `null`},
			{
				method: "getbalance", params: []any{"renamed"},
				wantErr: walletErr("account name 'renamed' not found"),
			},
			{method: "listaccounts", want: `{"default":48440.57698065,"second":1.9999787,"third":0.9999845}`},
		})
	})
}

// TestV115GetReceivedByAddress pins the totals getreceivedbyaddress returns on a copy of the v1.1.5 simnet wallet,
// which is synced to height 114, for an address of the account "second" and for the address that received the
// coinbase rewards. The total only counts transactions with at least minconf confirmations, so it is 0 once minconf
// is above 115, the confirmations of the genesis block.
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
// the count wraps to (1<<32 wraps to 0, 1<<32+1 to 1, and -(1<<32-1) to 1).
func TestV115ConfirmationCountsOutOfRange(t *testing.T) {
	if strconv.IntSize < 64 {
		t.Skip("an int cannot hold a count outside the int32 range")
	}
	const (
		secondAddr = "rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3"
		feeRate    = 0.0001
	)
	w := openV115Wallet(t)

	answer := func(method string, params ...any) string {
		resp, rpcErr := callHandler(t, w, method, params...)
		require.Nil(t, rpcErr, "%s %v", method, params)
		got, err := json.Marshal(resp)
		require.NoError(t, err)
		return string(got)
	}
	sendError := func(method string, minConf int64) *btcjson.RPCError {
		params := []any{"second", map[string]float64{secondAddr: 0.5}, feeRate, minConf}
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
		"sendmany": sendError("sendmany", 1),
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
