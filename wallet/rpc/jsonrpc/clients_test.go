// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package jsonrpc

import (
	"bytes"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/spv/pushtx"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/stretchr/testify/require"
)

// Addresses and transactions of the v1.1.5 simnet wallet that openV115Wallet opens.
const (
	v115SecondAddr  = "rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3"
	v115RenamedAddr = "rprl1plsdx3rnq5e4c8nswkkyn6tmfy527exst670pem8rzlhy9ey8ug9q5htgvs"
	v115MinedTx     = "84115a71d750d150bbf844ac44896c60c110508540d92c126b4410a641660749"
	v115TipHash     = "3996114a8dddf4540c8638e4f53371defc839124f4fd38e57288454dc560940c"
)

// v115ListTransactions is the answer to listtransactions for the two newest transactions of the v1.1.5 wallet, which
// list three entries.
const v115ListTransactions = `[` +
	`{"abandoned":false,"account":"default",` +
	`"address":"rprl1p3kz7makwkzuugwtrzsv2g3ky8q6h0hxr9mm3aelg9n3wcx7f4ussxywqx5",` +
	`"amount":3228.51910289,"amount_grains":322851910289,` +
	`"blockhash":"` + v115TipHash + `","blocktime":1796650311,"category":"immature",` +
	`"confirmations":1,"generated":true,"time":1796650208,"timereceived":1796650208,"trusted":false,` +
	`"txid":"54ca102176c7910e3731e0d2a9d526ec8b58b2e88fafe6082404b81aabf45b25","vout":0,"walletconflicts":[]},` +
	`{"abandoned":false,"account":"","address":"rprl1p3kz7makwkzuugwtrzsv2g3ky8q6h0hxr9mm3aelg9n3wcx7f4ussxywqx5",` +
	`"amount":-3,"amount_grains":-300000000,` +
	`"blockhash":"628ea749b145c0e6f87a8256012162c4aed7fa3674c2593982f72b40571352f1",` +
	`"blocktime":1796650310,"category":"send","confirmations":2,` +
	`"fee":-0.0000213,"fee_grains":-2130,"time":1796650208,` +
	`"timereceived":1796650208,"trusted":false,` +
	`"txid":"050484df4fb103f330a40b08ed9d48c5cfd5c222dbdd61a8e3b5d76f5ec04c5f","vout":0,"walletconflicts":[]},` +
	`{"abandoned":false,"account":"default",` +
	`"address":"rprl1p3kz7makwkzuugwtrzsv2g3ky8q6h0hxr9mm3aelg9n3wcx7f4ussxywqx5",` +
	`"amount":3,"amount_grains":300000000,` +
	`"blockhash":"628ea749b145c0e6f87a8256012162c4aed7fa3674c2593982f72b40571352f1",` +
	`"blocktime":1796650310,"category":"receive","confirmations":2,"time":1796650208,"timereceived":1796650208,` +
	`"trusted":false,"txid":"050484df4fb103f330a40b08ed9d48c5cfd5c222dbdd61a8e3b5d76f5ec04c5f","vout":0,` +
	`"walletconflicts":[]}]`

// rpcRequest is one request of a table test and the JSON answer, or the error, it must get.
type rpcRequest struct {
	name    string
	method  string
	params  []any
	want    string
	wantErr *btcjson.RPCError
}

// Decode both sides without losing integer grains or depending on object key order.
func decodeRPCResult(t *testing.T, b []byte) any {
	t.Helper()
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	var result any
	require.NoError(t, dec.Decode(&result))
	require.ErrorIs(t, dec.Decode(&result), io.EOF)
	return result
}

// runRequests sends each request through the handler table in order and checks its answer.
func runRequests(t *testing.T, w *wallet.Wallet, requests []rpcRequest) {
	t.Helper()
	for _, r := range requests {
		resp, rpcErr := callHandler(t, w, r.method, r.params...)
		require.Equal(t, r.wantErr, rpcErr, "%s: %s %v", r.name, r.method, r.params)
		if r.wantErr != nil {
			require.Nil(t, resp, "%s", r.name)
			continue
		}
		got, err := json.Marshal(resp)
		require.NoError(t, err)
		require.Equal(t, decodeRPCResult(t, []byte(r.want)), decodeRPCResult(t, got),
			"%s: %s %v", r.name, r.method, r.params)
	}
}

// answer returns the JSON answer to a request that must succeed.
func answer(t *testing.T, w *wallet.Wallet, method string, params ...any) string {
	t.Helper()
	resp, rpcErr := callHandler(t, w, method, params...)
	require.Nil(t, rpcErr, "%s %v", method, params)
	got, err := json.Marshal(resp)
	require.NoError(t, err)
	return string(got)
}

// TestV115ClientReads pins, on a copy of the v1.1.5 simnet wallet, the read requests oystercli and the desktop app
// send that no other test reaches, with the parameters those clients send.
func TestV115ClientReads(t *testing.T) {
	w := openV115Wallet(t)

	runRequests(t, w, []rpcRequest{
		{name: "best block", method: "getbestblock", want: `{"hash":"` + v115TipHash + `","height":114}`},
		{name: "block count", method: "getblockcount", want: `114`},
		{name: "best block hash", method: "getbestblockhash", want: `"` + v115TipHash + `"`},
		{name: "no chain client", method: "chainsynced", want: `false`},
		{name: "locked", method: "walletislocked", want: `true`},
		{name: "nothing locked", method: "listlockunspent", want: `[]`},
		// The desktop app sends [undefined, count, from], which JSON encodes as a null account.
		{name: "desktop", method: "listtransactions", params: []any{nil, 2, 0}, want: v115ListTransactions},
		{name: "default count", method: "listtransactions", params: []any{"*"}, want: answer(t, w,
			"listtransactions", "*", 10, 0)},
		{
			name: "account", method: "listtransactions", params: []any{"second"},
			wantErr: &btcjson.RPCError{
				Code: btcjson.ErrRPCWallet, Message: "Transactions are not yet grouped by account",
			},
		},
		{
			name: "all accounts only", method: "listalltransactions", params: []any{"second"},
			wantErr: &btcjson.RPCError{
				Code:    btcjson.ErrRPCInvalidParameter,
				Message: "Listing all transactions may only be done for all accounts",
			},
		},
		{
			name: "invalid parameters", method: "listtransactions", params: []any{"*", "ten"},
			wantErr: btcjson.ErrRPCInvalidRequest,
		},
	})

	// listtransactions pages by transaction, newest first: from 1 skips the first transaction and its one entry.
	var page, all []json.RawMessage
	require.NoError(t, json.Unmarshal([]byte(answer(t, w, "listtransactions", "*", 1, 1)), &page))
	require.NoError(t, json.Unmarshal([]byte(v115ListTransactions), &all))
	require.Equal(t, all[1:], page)

	// listalltransactions lists every entry, newest first, as listtransactions does.
	require.NoError(t, json.Unmarshal([]byte(answer(t, w, "listalltransactions")), &all))
	require.Len(t, all, v115HistoryRows)
	require.NoError(t, json.Unmarshal([]byte(v115ListTransactions), &page))
	require.Equal(t, page, all[:len(page)])
}

// TestV115LockAndPassphrase pins, on a copy of the v1.1.5 simnet wallet, walletpassphrase, walletlock, walletislocked
// and walletpassphrasechange as both clients use them, with the wrong-passphrase answer -14 of each.
func TestV115LockAndPassphrase(t *testing.T) {
	w := openV115Wallet(t)

	wrongUnlock := &btcjson.RPCError{
		Code: btcjson.ErrRPCWalletPassphraseIncorrect, Message: "invalid passphrase for master private key",
	}
	wrongChange := &btcjson.RPCError{Code: btcjson.ErrRPCWalletPassphraseIncorrect, Message: "Incorrect passphrase"}

	runRequests(t, w, []rpcRequest{
		{
			name: "wrong passphrase", method: "walletpassphrase", params: []any{"wrong", 60},
			wantErr: wrongUnlock,
		},
		{name: "still locked", method: "walletislocked", want: `true`},
		{name: "unlock", method: "walletpassphrase", params: []any{"t-pass", 3600}, want: `null`},
		{name: "unlocked", method: "walletislocked", want: `false`},
		{name: "lock", method: "walletlock", want: `null`},
		{name: "locked", method: "walletislocked", want: `true`},
		{name: "lock again", method: "walletlock", want: `null`},
		{
			name: "wrong old passphrase", method: "walletpassphrasechange", params: []any{"wrong", "n-pass"},
			wantErr: wrongChange,
		},
		{name: "unlock to change", method: "walletpassphrase", params: []any{"t-pass", 3600}, want: `null`},
		{name: "change", method: "walletpassphrasechange", params: []any{"t-pass", "n-pass"}, want: `null`},
		// The change leaves the wallet unlocked, although walletPassphraseChange's comment says it locks it.
		{name: "still unlocked after the change", method: "walletislocked", want: `false`},
		{name: "lock after the change", method: "walletlock", want: `null`},
		{name: "old passphrase", method: "walletpassphrase", params: []any{"t-pass", 60}, wantErr: wrongUnlock},
		{
			name: "old passphrase to change", method: "walletpassphrasechange", params: []any{"t-pass", "x"},
			wantErr: wrongChange,
		},
		{name: "new passphrase", method: "walletpassphrase", params: []any{"n-pass", 60}, want: `null`},
		{name: "unlocked by the new", method: "walletislocked", want: `false`},
		{name: "lock at the end", method: "walletlock", want: `null`},
	})
}

// TestV115LockUnspent pins lockunspent and listlockunspent, which oystercli's coin control sends, on a copy of the
// v1.1.5 simnet wallet.
func TestV115LockUnspent(t *testing.T) {
	w := openV115Wallet(t)

	output := func(txid string, vout int) []map[string]any {
		return []map[string]any{{"txid": txid, "vout": vout}}
	}
	runRequests(t, w, []rpcRequest{
		{name: "lock", method: "lockunspent", params: []any{false, output(v115MinedTx, 0)}, want: `true`},
		{name: "lock twice", method: "lockunspent", params: []any{false, output(v115MinedTx, 0)}, want: `true`},
		{
			name: "lock another", method: "lockunspent", params: []any{false, output(v115MinedTx, 1)},
			want: `true`,
		},
		{
			name: "unlock one", method: "lockunspent", params: []any{true, output(v115MinedTx, 1)},
			want: `true`,
		},
		{name: "one locked", method: "listlockunspent", want: `[{"txid":"` + v115MinedTx + `","vout":0}]`},
		{
			name: "bad txid", method: "lockunspent", params: []any{false, output("zz", 0)},
			wantErr: &btcjson.RPCError{
				Code: btcjson.ErrRPCParse.Code, Message: "encoding/hex: invalid byte: U+007A 'z'",
			},
		},
		{name: "unlock all", method: "lockunspent", params: []any{true, []any{}}, want: `true`},
		{name: "none locked", method: "listlockunspent", want: `[]`},
	})
}

// sendingChainService records each relay attempt and returns the configured peer response.
type sendingChainService struct {
	chain.NeutrinoChainService

	sent  []chainhash.Hash
	reply error
}

func (s *sendingChainService) SendTransaction(tx *wire.MsgTx) error {
	s.sent = append(s.sent, tx.TxHash())
	return s.reply
}

// sendingClient is an SPV chain client on a sendingChainService that does not watch addresses for new transactions:
// the wallet asks it to after a send, which would start a rescan of the chain service.
type sendingClient struct {
	*chain.NeutrinoClient
}

func (c sendingClient) NotifyReceived([]btcutil.Address) error { return nil }

func (c sendingClient) SyncProgress() (*chain.SyncProgress, error) {
	hash, err := chainhash.NewHashFromStr(v115Hash114)
	return &chain.SyncProgress{
		HeaderHeight:       114,
		FilterHeaderHeight: 114,
		TipHash:            *hash,
		BestPeerHeight:     114,
		Connections:        3,
		RelayPeers:         3,
		Current:            true,
	}, err
}

func TestV115PendingTransaction(t *testing.T) {
	w := openV115Wallet(t)

	runRequests(t, w, []rpcRequest{
		{
			name: "no chain client", method: "getsyncprogress",
			wantErr: &btcjson.RPCError{Code: btcjson.ErrRPCWallet, Message: "chain client not available"},
		},
	})

	service := &sendingChainService{}
	w.Synchronize(sendingClient{&chain.NeutrinoClient{CS: service}})
	balance := answer(t, w, "getbalance", "default", 0)

	notPending := &btcjson.RPCError{
		Code:    btcjson.ErrRPCInvalidParameter,
		Message: "transaction is already confirmed: txid " + v115MinedTx,
	}
	runRequests(t, w, []rpcRequest{
		{
			name: "progress", method: "getsyncprogress",
			want: `{"header_height":114,"filter_header_height":114,"block_height":114,"best_peer_height":114,` +
				`"connections":3,"synced":false,"relay_peers":3,"send_unavailable":"synchronizing wallet history"}`,
		},
		{name: "mined remove", method: "removetransaction", params: []any{v115MinedTx}, wantErr: notPending},
		{
			name: "mined rebroadcast", method: "rebroadcasttransaction", params: []any{v115MinedTx},
			wantErr: notPending,
		},
		{
			name: "unknown", method: "removetransaction", params: []any{chainhash.Hash{1}.String()},
			wantErr: &ErrNoTransactionInfo,
		},
		{
			name: "bad txid", method: "removetransaction", params: []any{"zz"},
			wantErr: &btcjson.RPCError{
				Code:    btcjson.ErrRPCDecodeHexString,
				Message: "Transaction hash string decode failed: encoding/hex: invalid byte: U+007A 'z'",
			},
		},
	})

	w.SetChainSynced(true)
	// The desktop app sends from the default account with minconf 0.
	require.NoError(t, w.Unlock([]byte("t-pass"), time.Minute))
	resp, rpcErr := callHandler(t, w, "sendmany", "default", map[string]float64{v115SecondAddr: 1.5}, 0.0001, 0)
	require.Nil(t, rpcErr)
	txid, ok := resp.(string)
	require.True(t, ok, "sendmany answers %T", resp)
	w.Lock()
	require.Len(t, service.sent, 1)
	require.Equal(t, txid, service.sent[0].String())

	var entries []btcjson.ListTransactionsResult
	require.NoError(t, json.Unmarshal([]byte(answer(t, w, "listtransactions", nil, 1, 0)), &entries))
	require.NotEmpty(t, entries)
	for _, entry := range entries {
		require.Equal(t, txid, entry.TxID)
		require.Zero(t, entry.Confirmations)
		require.Empty(t, entry.BlockHash)
	}
	require.NotEqual(t, balance, answer(t, w, "getbalance", "default", 0))

	// A peer that already received the bytes can ignore a repeat announcement.
	service.reply = chain.ErrTxNotRelayed
	result, rpcErr := callHandler(t, w, "rebroadcasttransaction", txid)
	require.Nil(t, rpcErr)
	silent := result.(*btcjson.RebroadcastTransactionResult)
	require.Empty(t, silent.Announced)
	require.Contains(t, silent.Warning, "No peer requested")
	require.NotEqual(t, balance, answer(t, w, "getbalance", "default", 0))
	service.reply = &pushtx.BroadcastError{Code: pushtx.InsufficientFee, Reason: "low fee"}
	result, rpcErr = callHandler(t, w, "rebroadcasttransaction", txid)
	require.Nil(t, rpcErr)
	rejected := result.(*btcjson.RebroadcastTransactionResult)
	require.Equal(t, []string{txid}, rejected.Announced)
	require.Contains(t, rejected.Warning, "low fee")
	service.reply = nil

	runRequests(t, w, []rpcRequest{
		{
			name: "rebroadcast", method: "rebroadcasttransaction", params: []any{txid},
			want: `{"announced":["` + txid + `"]}`,
		},
		{
			name: "remove", method: "removetransaction", params: []any{txid},
			want: `{"removed":["` + txid + `"]}`,
		},
		{name: "removed", method: "removetransaction", params: []any{txid}, wantErr: &ErrNoTransactionInfo},
		{name: "balance back", method: "getbalance", params: []any{"default", 0}, want: balance},
	})
	require.Len(t, service.sent, 4)
}

// TestV115SignVerifyMessage pins signmessage and verifymessage, which oystercli offers, on a copy of the v1.1.5 simnet
// wallet. Signing is deterministic, so the signature of a fixed message by a fixed address is pinned: signatures users
// have kept must keep verifying.
func TestV115SignVerifyMessage(t *testing.T) {
	const helloSig = "AUAavhW0kL1u425eDPWT+DaN1k1PbieQBIXzewQs97ejHKdzkxU+iTp8TTdrIubTSjKZGtnLdlQNXbXpa4NnAcR8"
	w := openV115Wallet(t)

	runRequests(t, w, []rpcRequest{
		{
			name: "locked", method: "signmessage", params: []any{v115SecondAddr, "hello"},
			wantErr: &btcjson.RPCError{
				Code:    btcjson.ErrRPCInvalidAddressOrKey,
				Message: "Private key not available for address: address manager is locked",
			},
		},
		{
			name: "verify while locked", method: "verifymessage",
			params: []any{v115SecondAddr, helloSig, "hello"},
			want:   `true`,
		},
	})

	require.NoError(t, w.Unlock([]byte("t-pass"), time.Minute))
	t.Cleanup(w.Lock)
	_, pubKey := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{1}, 32))
	foreign, err := createTaprootAddress(pubKey, &chaincfg.SimNetParams)
	require.NoError(t, err)
	long80 := strings.Repeat("m", 80)
	sig80 := answer(t, w, "signmessage", v115SecondAddr, long80)
	const legacy = "rprl1pwt5z8tv7a9upurwvs4dqfl0sr3mrk7q7jcclc42sdafcrjceea0q8es89s"
	legacySig := answer(t, w, "signmessage", legacy, "hello")
	runRequests(t, w, []rpcRequest{
		{
			name: "sign", method: "signmessage", params: []any{v115SecondAddr, "hello"},
			want: `"` + helloSig + `"`,
		},
		{
			name: "legacy Taproot commitment", method: "verifymessage",
			params: []any{legacy, json.RawMessage(legacySig), "hello"}, want: "true",
		},
		{
			name: "other message", method: "verifymessage", params: []any{v115SecondAddr, helloSig, "hello!"},
			want: `false`,
		},
		{
			name: "other address", method: "verifymessage", params: []any{v115RenamedAddr, helloSig, "hello"},
			want: `false`,
		},
		{
			name: "80 bytes", method: "verifymessage",
			params: []any{v115SecondAddr, json.RawMessage(sig80), long80},
			want:   `true`,
		},
		{
			name: "not the wallet's", method: "signmessage", params: []any{foreign.EncodeAddress(), "hello"},
			wantErr: &btcjson.RPCError{
				Code: btcjson.ErrRPCInvalidAddressOrKey,
				Message: "Private key not available for address: unable to find key for addr " +
					foreign.EncodeAddress(),
			},
		},
	})
}

// TestV115HTTP sends requests the way the desktop app does, as JSON-RPC 2.0 POST bodies with Basic credentials, to
// a server for a copy of the v1.1.5 simnet wallet, and pins the response bodies, errors included.
func TestV115HTTP(t *testing.T) {
	w := openV115Wallet(t)
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	srv := NewServer(&Options{Username: "user", Password: "pass", MaxPOSTClients: 10}, w, []net.Listener{lis})
	srv.Start()
	t.Cleanup(srv.Stop)

	tests := []struct {
		name string
		body string
		want string
	}{
		{
			name: "balance",
			body: `{"jsonrpc":"2.0","method":"getbalance","params":["default",1],"id":1}`,
			want: `{"jsonrpc":"1.0","result":48440.57698065,"error":null,"id":1}`,
		},
		{
			name: "null account",
			body: `{"jsonrpc":"2.0","method":"listtransactions","params":[null,2,0],"id":2}`,
			want: `{"jsonrpc":"1.0","result":` + v115ListTransactions + `,"error":null,"id":2}`,
		},
		{
			name: "wrong passphrase",
			body: `{"jsonrpc":"2.0","method":"walletpassphrase","params":["wrong",3600],"id":3}`,
			want: `{"jsonrpc":"1.0","result":null,` +
				`"error":{"code":-14,"message":"invalid passphrase for master private key"},"id":3}`,
		},
		{
			name: "invalid parameters",
			body: `{"jsonrpc":"2.0","method":"getbalance","params":["default","one"],"id":4}`,
			want: `{"jsonrpc":"1.0","result":null,"error":{"code":-32600,"message":"Invalid request"},"id":4}`,
		},
		{
			name: "unknown wallet method",
			body: `{"jsonrpc":"2.0","method":"importprivkey","params":["x"],"id":5}`,
			want: `{"jsonrpc":"1.0","result":null,"error":{"code":-32601,"message":"Method not found"},"id":5}`,
		},
		{
			name: "chain method without pearld",
			body: `{"jsonrpc":"2.0","method":"getpeerinfo","params":[],"id":6}`,
			want: `{"jsonrpc":"1.0","result":null,"error":{"code":-32601,"message":"Method not found"},"id":6}`,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			url := "http://" + lis.Addr().String() + "/"
			req, err := http.NewRequest(http.MethodPost, url, strings.NewReader(test.body))
			require.NoError(t, err)
			req.Header.Set("Authorization", basicAuth("pass"))
			req.Header.Set("Content-Type", "application/json")
			// A wrong passphrase costs a full key derivation, which takes well over ten seconds on a loaded
			// machine under the race detector.
			resp, err := (&http.Client{Timeout: 2 * time.Minute}).Do(req)
			require.NoError(t, err)
			defer resp.Body.Close()
			body, err := io.ReadAll(resp.Body)
			require.NoError(t, err)
			require.Equal(t, http.StatusOK, resp.StatusCode)
			require.JSONEq(t, test.want, string(body))
		})
	}
}

func TestV115ReviewedPayment(t *testing.T) {
	w := openV115Wallet(t)
	service := &sendingChainService{}
	w.Synchronize(sendingClient{&chain.NeutrinoClient{CS: service}})
	w.SetChainSynced(true)
	var before, after btcjson.GetBalanceSnapshotResult
	read := func(to *btcjson.GetBalanceSnapshotResult) {
		require.NoError(t, json.Unmarshal([]byte(answer(t, w, "getbalancesnapshot", 0)), to))
	}
	read(&before)
	require.True(t, before.Status.Synced)
	require.Positive(t, before.Available)
	var q btcjson.GetPaymentQuoteResult
	quote := answer(t, w, "getpaymentquote", v115SecondAddr, 150_000_000, 10_000, 0, false)
	require.NoError(t, json.Unmarshal([]byte(quote), &q))
	require.Equal(t, int64(150000000), q.Amount)
	require.Equal(t, []string{}, q.Ancestors, "independent payments encode ancestors as []")
	require.Equal(t, q.Amount+q.Fee, q.TotalDebit)
	require.Equal(t, before.BlockHash, q.BlockHash)
	require.True(t, w.Locked())
	require.Empty(t, service.sent)
	require.NoError(t, w.Unlock([]byte("t-pass"), time.Minute))
	send := func(amount, fee int64) (any, *btcjson.RPCError) {
		review := btcjson.PaymentReview{FeeLimit: fee, Ancestors: q.Ancestors, Inputs: q.Inputs}
		return callHandler(t, w, "sendpayment", v115SecondAddr, amount, 10_000, 0, review)
	}
	amount := before.Available + 1
	_, quoteErr := callHandler(t, w, "getpaymentquote", v115SecondAddr, amount, 10_000, 0, false)
	_, sendErr := send(amount, q.Fee)
	for _, err := range []*btcjson.RPCError{quoteErr, sendErr} {
		require.NotNil(t, err)
		require.Equal(t, btcjson.ErrRPCWalletInsufficientFunds, err.Code)
	}
	_, rpcErr := send(q.Amount, q.Fee-1)
	require.NotNil(t, rpcErr)
	require.Equal(t, btcjson.ErrRPCInvalidParameter, rpcErr.Code)
	require.Empty(t, service.sent)
	resp, rpcErr := send(q.Amount, q.Fee)
	require.Nil(t, rpcErr)
	require.Len(t, service.sent, 1)
	require.Equal(t, service.sent[0].String(), resp.(*btcjson.ReviewedSendResult).TxID)
	read(&after)
	require.Equal(t, before.Available-q.TotalDebit, after.Available)
	require.Equal(t, q.Change, after.VerifiedChange)
	require.Equal(t, q.Change+q.TotalDebit, after.Reserved)
}

// A reviewed sendpayment request sent twice, as after a lost reply, records and announces one payment.
func TestV115ReviewedPaymentSendsOnce(t *testing.T) {
	w := openV115Wallet(t)
	service := &sendingChainService{}
	w.Synchronize(sendingClient{&chain.NeutrinoClient{CS: service}})
	w.SetChainSynced(true)
	quote := answer(t, w, "getpaymentquote", v115SecondAddr, 150_000_000, 10_000, 1, false)
	var raw map[string]json.RawMessage
	require.NoError(t, json.Unmarshal([]byte(quote), &raw))
	require.Contains(t, string(raw["inputs"]), `[{"txid":"`)
	var q btcjson.GetPaymentQuoteResult
	require.NoError(t, json.Unmarshal([]byte(quote), &q))
	require.Len(t, q.Inputs, q.InputCount)
	require.NoError(t, w.Unlock([]byte("t-pass"), time.Minute))
	review := btcjson.PaymentReview{FeeLimit: q.Fee, Ancestors: q.Ancestors, Inputs: q.Inputs}
	resp, rpcErr := callHandler(t, w, "sendpayment", v115SecondAddr, q.Amount, 10_000, 1, review)
	require.Nil(t, rpcErr)
	require.Len(t, service.sent, 1)
	require.Equal(t, service.sent[0].String(), resp.(*btcjson.ReviewedSendResult).TxID)
	history := answer(t, w, "listalltransactions")
	snapshot := answer(t, w, "getbalancesnapshot", 1)

	_, rpcErr = callHandler(t, w, "sendpayment", v115SecondAddr, q.Amount, 10_000, 1, review)
	require.NotNil(t, rpcErr)
	require.Equal(t, btcjson.ErrRPCInvalidParameter, rpcErr.Code)
	require.Contains(t, rpcErr.Message, "review a new quote")
	require.Len(t, service.sent, 1)
	require.Equal(t, history, answer(t, w, "listalltransactions"))
	require.Equal(t, snapshot, answer(t, w, "getbalancesnapshot", 1))
}

// openV115Sender opens the v1.1.5 simnet wallet unlocked, synced and connected to a service that records sends.
func openV115Sender(t *testing.T) (*wallet.Wallet, *sendingChainService) {
	t.Helper()
	w := openV115Wallet(t)
	service := &sendingChainService{}
	w.Synchronize(sendingClient{&chain.NeutrinoClient{CS: service}})
	w.SetChainSynced(true)
	require.NoError(t, w.Unlock([]byte("t-pass"), time.Minute))
	return w, service
}

// accountAvailable sums, for each account, the coins listunspent lists at minconf 1.
func accountAvailable(t *testing.T, w *wallet.Wallet) map[string]int64 {
	t.Helper()
	var unspent []btcjson.ListUnspentResult
	require.NoError(t, json.Unmarshal([]byte(answer(t, w, "listunspent", 1)), &unspent))
	sums := make(map[string]int64)
	for _, u := range unspent {
		amount, err := btcutil.NewAmount(u.Amount)
		require.NoError(t, err)
		sums[u.Account] += int64(amount)
	}
	return sums
}

// quoteInputAccounts quotes a payment from the whole wallet and returns the quote with the sorted, distinct names of
// the accounts of its inputs.
func quoteInputAccounts(t *testing.T, w *wallet.Wallet, amount int64) (btcjson.GetPaymentQuoteResult, []string) {
	t.Helper()
	var unspent []btcjson.ListUnspentResult
	require.NoError(t, json.Unmarshal([]byte(answer(t, w, "listunspent", 1)), &unspent))
	owner := make(map[btcjson.TransactionInput]string, len(unspent))
	for _, u := range unspent {
		owner[btcjson.TransactionInput{Txid: u.TxID, Vout: u.Vout}] = u.Account
	}
	var q btcjson.GetPaymentQuoteResult
	require.NoError(t, json.Unmarshal([]byte(answer(t, w, "getpaymentquote", v115SecondAddr, amount,
		10_000, 1, false)), &q))
	var names []string
	for _, in := range q.Inputs {
		name, ok := owner[in]
		require.True(t, ok, "input %v", in)
		if !slices.Contains(names, name) {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	return q, names
}

// TestV115WholeWalletPayment checks, on the v1.1.5 wallet with coins in three accounts, that getbalancesnapshot
// reports the whole wallet, and that getpaymentquote and sendpayment pay from one account when one can, the default
// account first, join the coins of several accounts only when no single account can pay, and return change to the
// default account. sendmany with an account name still pays from that account only.
func TestV115WholeWalletPayment(t *testing.T) {
	snapshot := func(w *wallet.Wallet) btcjson.GetBalanceSnapshotResult {
		var b btcjson.GetBalanceSnapshotResult
		require.NoError(t, json.Unmarshal([]byte(answer(t, w, "getbalancesnapshot", 1)), &b))
		return b
	}
	review := func(q btcjson.GetPaymentQuoteResult) btcjson.PaymentReview {
		return btcjson.PaymentReview{FeeLimit: q.Fee, Ancestors: q.Ancestors, Inputs: q.Inputs}
	}
	// changeAccount returns the account of the change output of the transaction. The recipient, v115SecondAddr, is
	// an address of the wallet too, so it is left out.
	changeAccount := func(t *testing.T, w *wallet.Wallet, txid string, change int64) string {
		t.Helper()
		var unspent []btcjson.ListUnspentResult
		require.NoError(t, json.Unmarshal([]byte(answer(t, w, "listunspent", 0)), &unspent))
		var accounts []string
		for _, u := range unspent {
			if u.TxID == txid && u.Address != v115SecondAddr {
				amount, err := btcutil.NewAmount(u.Amount)
				require.NoError(t, err)
				require.Equal(t, change, int64(amount))
				accounts = append(accounts, u.Account)
			}
		}
		require.Len(t, accounts, 1)
		return accounts[0]
	}

	t.Run("snapshot covers every account", func(t *testing.T) {
		w, _ := openV115Sender(t)
		sums := accountAvailable(t, w)
		require.Len(t, sums, 3)
		var total int64
		for _, sum := range sums {
			total += sum
		}
		require.Equal(t, total, snapshot(w).Available)
	})

	t.Run("the default account pays alone", func(t *testing.T) {
		w, service := openV115Sender(t)
		q, names := quoteInputAccounts(t, w, 50_000_000)
		require.Equal(t, []string{"default"}, names)
		resp, rpcErr := callHandler(t, w, "sendpayment", v115SecondAddr, q.Amount, 10_000, 1, review(q))
		require.Nil(t, rpcErr)
		require.Len(t, service.sent, 1)
		txid := resp.(*btcjson.ReviewedSendResult).TxID
		require.Equal(t, "default", changeAccount(t, w, txid, q.Change))
	})

	t.Run("no single account can pay", func(t *testing.T) {
		w, service := openV115Sender(t)
		before := snapshot(w)
		amount := accountAvailable(t, w)["default"] + 100_000_000
		q, names := quoteInputAccounts(t, w, amount)
		require.Equal(t, []string{"default", "renamed", "second"}, names)

		resp, rpcErr := callHandler(t, w, "sendpayment", v115SecondAddr, amount, 10_000, 1, review(q))
		require.Nil(t, rpcErr)
		require.Len(t, service.sent, 1)
		txid := resp.(*btcjson.ReviewedSendResult).TxID
		require.Equal(t, service.sent[0].String(), txid)
		require.Equal(t, before.Available-q.TotalDebit-q.Change, snapshot(w).Available)
		require.Equal(t, "default", changeAccount(t, w, txid, q.Change), "change goes to the default account")
	})

	t.Run("sendmany", func(t *testing.T) {
		w, service := openV115Sender(t)
		available := btcutil.Amount(accountAvailable(t, w)["default"])
		amounts := map[string]float64{v115SecondAddr: available.ToPRL(), v115RenamedAddr: 1}
		for _, account := range []string{"", "default"} {
			_, rpcErr := callHandler(t, w, "sendmany", account, amounts, 0.0001)
			require.NotNil(t, rpcErr, "account %q", account)
		}
		require.Empty(t, service.sent)
		resp, rpcErr := callHandler(t, w, "sendmany", "*", amounts, 0.0001)
		require.Nil(t, rpcErr)
		require.Len(t, service.sent, 1)
		require.Equal(t, service.sent[0].String(), resp)
		sums := accountAvailable(t, w)
		require.Zero(t, sums["default"])
		require.Less(t, sums["second"], int64(199997870))
	})
}

// TestWholeWalletPaymentOldForm checks that a request in the form these methods took before they dropped their
// account argument, with an account string first, is refused as undecodable before it reaches the wallet, and is never
// read with every argument shifted by one.
func TestWholeWalletPaymentOldForm(t *testing.T) {
	w, service := openV115Sender(t)
	var q btcjson.GetPaymentQuoteResult
	require.NoError(t, json.Unmarshal([]byte(answer(t, w, "getpaymentquote", v115SecondAddr, 50_000_000,
		10_000, 1, false)), &q))
	review := btcjson.PaymentReview{FeeLimit: q.Fee, Ancestors: q.Ancestors, Inputs: q.Inputs}
	for _, tc := range []struct {
		name   string
		method string
		params []any
	}{
		{"quote", "getpaymentquote", []any{"*", v115SecondAddr, 50_000_000, 10_000}},
		{"quote with minconf", "getpaymentquote", []any{"", v115SecondAddr, 50_000_000, 10_000, 1}},
		{"quote with max", "getpaymentquote", []any{"default", v115SecondAddr, 50_000_000, 10_000, 1, false}},
		{"snapshot", "getbalancesnapshot", []any{"*"}},
		{"snapshot with minconf", "getbalancesnapshot", []any{"*", 1}},
		{"send", "sendpayment", []any{"*", v115SecondAddr, q.Amount, 10_000, 1, review}},
		{"send from the default account", "sendpayment", []any{"", v115SecondAddr, q.Amount, 10_000, 1, review}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resp, rpcErr := callHandler(t, w, tc.method, tc.params...)
			require.Nil(t, resp)
			require.Equal(t, btcjson.ErrRPCInvalidRequest, rpcErr)
		})
	}
	require.Empty(t, service.sent)
}

func TestReviewedPaymentInputEntries(t *testing.T) {
	w := openV115Wallet(t)
	service := &sendingChainService{}
	w.Synchronize(sendingClient{&chain.NeutrinoClient{CS: service}})
	w.SetChainSynced(true)
	var q btcjson.GetPaymentQuoteResult
	require.NoError(t, json.Unmarshal([]byte(answer(t, w, "getpaymentquote", v115SecondAddr, 150_000_000,
		10_000, 1, false)), &q))
	require.NoError(t, w.Unlock([]byte("t-pass"), time.Minute))
	txid := q.Inputs[0].Txid
	entry := func(id string, vout int) []any { return []any{map[string]any{"txid": id, "vout": vout}} }
	invalid, undecodable := btcjson.ErrRPCInvalidParameter, btcjson.ErrRPCInvalidRequest.Code
	for _, tc := range []struct {
		name   string
		inputs any
		code   btcjson.RPCErrorCode
	}{
		{"short txid", entry(txid[:62], int(q.Inputs[0].Vout)), invalid},
		{"not hex", entry(strings.Repeat("z", 64), 0), btcjson.ErrRPCDecodeHexString},
		{"negative vout", entry(txid, -1), undecodable},
		{"not a list", map[string]any{"txid": txid, "vout": 0}, undecodable},
		{"missing", nil, invalid},
		{"other input", entry(strings.Repeat("0", 64), 0), invalid},
	} {
		t.Run(tc.name, func(t *testing.T) {
			review := map[string]any{"fee_limit": q.Fee, "max": false, "ancestors": q.Ancestors}
			if tc.inputs != nil {
				review["inputs"] = tc.inputs
			}
			_, rpcErr := callHandler(t, w, "sendpayment", v115SecondAddr, q.Amount, 10_000, 1, review)
			require.NotNil(t, rpcErr)
			require.Equal(t, tc.code, rpcErr.Code, rpcErr.Message)
		})
	}
	require.Empty(t, service.sent)
}

func TestQuoteInputsEncodeAsList(t *testing.T) {
	for _, ops := range [][]wire.OutPoint{nil, {}} {
		got, err := json.Marshal(btcjson.GetPaymentQuoteResult{Ancestors: []string{}, Inputs: outPointInputs(ops)})
		require.NoError(t, err)
		require.Contains(t, string(got), `"inputs":[]`)
	}
}
