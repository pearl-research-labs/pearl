// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package jsonrpc

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

// TestGetTransaction pins the result of gettransaction, as a struct and as JSON, on a new simnet wallet synced to
// height 7 that records a plain receive mined at height 5, a send with change mined at height 7 that spends it, an
// unmined receive, a coinbase mined at height 6 and a receive mined at height 9, above the synced height. It also pins
// the errors for a txid the wallet does not have and for malformed txids, and that confirmations and the coinbase
// category follow the wallet's synced height.
func TestGetTransaction(t *testing.T) {
	params := &chaincfg.SimNetParams
	require.Equal(t, uint16(100), params.CoinbaseMaturity)
	w, db := newChainTestWalletDB(t, params, nil)

	// Wallet.NewAddress needs a chain client, so the addresses come from the address manager.
	var external []waddrmgr.ManagedAddress
	var change btcutil.Address
	require.NoError(t, walletdb.Update(db, func(dbtx walletdb.ReadWriteTx) error {
		ns := dbtx.ReadWriteBucket([]byte("waddrmgr"))
		sm := w.Manager.ScopedKeyManager()
		var err error
		external, err = sm.NextExternalAddresses(ns, waddrmgr.DefaultAccountNum, 4)
		if err != nil {
			return err
		}
		internal, err := sm.NextInternalAddresses(ns, waddrmgr.DefaultAccountNum, 1)
		if err != nil {
			return err
		}
		change = internal[0].Address()
		return nil
	}))
	payTo := func(addr btcutil.Address) []byte {
		pkScript, err := txscript.PayToAddrScript(addr)
		require.NoError(t, err)
		return pkScript
	}
	_, foreignKey := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{1}, 32))
	foreign, err := createTaprootAddress(foreignKey, params)
	require.NoError(t, err)

	// record stores tx as received at received and, unless height is -1, mined at height in a block with the hash
	// chainhash.Hash{height} and the time blockTime, with a credit for each output in credits, true for change.
	record := func(tx *wire.MsgTx, received time.Time, height int32, blockTime time.Time, credits map[uint32]bool) {
		t.Helper()
		rec, err := wtxmgr.NewTxRecordFromMsgTx(tx, received)
		require.NoError(t, err)
		var block *wtxmgr.BlockMeta
		if height != -1 {
			block = &wtxmgr.BlockMeta{Block: wtxmgr.Block{Hash: chainhash.Hash{byte(height)}, Height: height},
				Time: blockTime}
		}
		require.NoError(t, walletdb.Update(db, func(dbtx walletdb.ReadWriteTx) error {
			ns := dbtx.ReadWriteBucket([]byte("wtxmgr"))
			if err := w.TxStore.InsertTx(ns, rec, block); err != nil {
				return err
			}
			for index, isChange := range credits {
				if err := w.TxStore.AddCredit(ns, rec, block, index, isChange); err != nil {
					return err
				}
			}
			return nil
		}))
	}
	spending := func(prev wire.OutPoint) []*wire.TxIn {
		return []*wire.TxIn{{PreviousOutPoint: prev, Sequence: wire.MaxTxInSequenceNum}}
	}
	foreignIn := func(b byte) []*wire.TxIn { return spending(wire.OutPoint{Hash: chainhash.Hash{b}}) }
	txHex := func(tx *wire.MsgTx) string {
		var buf bytes.Buffer
		require.NoError(t, tx.Serialize(&buf))
		return hex.EncodeToString(buf.Bytes())
	}

	const (
		receivedAt = 1796650000
		blockTime  = 1796650100
	)
	receive := &wire.MsgTx{Version: 1, TxIn: foreignIn(0x11),
		TxOut: []*wire.TxOut{wire.NewTxOut(100_000_000, payTo(external[0].Address()))}}
	record(receive, time.Unix(receivedAt+5, 0), 5, time.Unix(blockTime+5, 0), map[uint32]bool{0: false})

	send := &wire.MsgTx{Version: 1,
		TxIn: spending(wire.OutPoint{Hash: receive.TxHash()}),
		TxOut: []*wire.TxOut{
			wire.NewTxOut(60_000_000, payTo(foreign)),
			wire.NewTxOut(39_000_000, payTo(change)),
		}}
	record(send, time.Unix(receivedAt+7, 0), 7, time.Unix(blockTime+7, 0), map[uint32]bool{1: true})

	unmined := &wire.MsgTx{Version: 1, TxIn: foreignIn(0x22),
		TxOut: []*wire.TxOut{wire.NewTxOut(50_000_000, payTo(external[1].Address()))}}
	record(unmined, time.Unix(receivedAt+1, 0), -1, time.Time{}, map[uint32]bool{0: false})

	coinbase := &wire.MsgTx{Version: 1,
		TxIn:  spending(wire.OutPoint{Index: wire.MaxPrevOutIndex}),
		TxOut: []*wire.TxOut{wire.NewTxOut(5_000_000_000, payTo(external[2].Address()))}}
	record(coinbase, time.Unix(receivedAt+6, 0), 6, time.Unix(blockTime+6, 0), map[uint32]bool{0: false})

	aboveTip := &wire.MsgTx{Version: 1, TxIn: foreignIn(0x33),
		TxOut: []*wire.TxOut{wire.NewTxOut(20_000_000, payTo(external[3].Address()))}}
	record(aboveTip, time.Unix(receivedAt+9, 0), 9, time.Unix(blockTime+9, 0), map[uint32]bool{0: false})

	require.Equal(t, int32(7), w.Manager.SyncedTo().Height)
	fee := 0.01

	t.Run("errors", func(t *testing.T) {
		for _, test := range []struct {
			name    string
			txid    string
			wantErr *btcjson.RPCError
		}{
			{"unknown txid", chainhash.Hash{0xde}.String(), &ErrNoTransactionInfo},
			// An empty txid decodes to the all-zero hash, which the wallet does not have.
			{"empty txid", "", &ErrNoTransactionInfo},
			{
				"malformed txid", "zz",
				&btcjson.RPCError{
					Code:    btcjson.ErrRPCDecodeHexString,
					Message: "Transaction hash string decode failed: encoding/hex: invalid byte: U+007A 'z'",
				},
			},
			{
				"too long txid", strings.Repeat("ab", 33),
				&btcjson.RPCError{
					Code:    btcjson.ErrRPCDecodeHexString,
					Message: "Transaction hash string decode failed: " + chainhash.ErrHashStrSize.Error(),
				},
			},
		} {
			t.Run(test.name, func(t *testing.T) {
				resp, rpcErr := callHandler(t, w, "gettransaction", test.txid)
				require.Nil(t, resp)
				require.Equal(t, test.wantErr, rpcErr)
			})
		}
		require.Equal(t, btcjson.ErrRPCNoTxInfo, ErrNoTransactionInfo.Code)
		require.Equal(t, "No information for transaction", ErrNoTransactionInfo.Message)
	})

	t.Run("synced to 7", func(t *testing.T) {
		for _, test := range []struct {
			name     string
			tx       *wire.MsgTx
			want     btcjson.GetTransactionResult
			wantJSON string
		}{
			{
				name: "mined receive",
				tx:   receive,
				want: btcjson.GetTransactionResult{
					Amount: 1, Confirmations: 3, BlockHash: chainhash.Hash{5}.String(), BlockTime: blockTime + 5,
					TxID: receive.TxHash().String(), WalletConflicts: []string{},
					Time: receivedAt + 5, TimeReceived: receivedAt + 5,
					Details: []btcjson.GetTransactionDetailsResult{{
						Account: "default", Address: external[0].Address().String(), Amount: 1, Category: "receive",
					}},
					Hex: txHex(receive),
				},
				wantJSON: `{"amount":1,"confirmations":3,"blockhash":"` + chainhash.Hash{5}.String() + `",` +
					`"blockindex":0,"blocktime":1796650105,"txid":"` + receive.TxHash().String() + `",` +
					`"walletconflicts":[],"time":1796650005,"timereceived":1796650005,` +
					`"details":[{"account":"default","address":"` + external[0].Address().String() + `",` +
					`"amount":1,"category":"receive","vout":0}],"hex":"` + txHex(receive) + `"}`,
			},
			{
				// The send detail has no account, address or vout, and the change output lists nothing.
				name: "mined send with change",
				tx:   send,
				want: btcjson.GetTransactionResult{
					Amount: 0, Fee: fee, Confirmations: 1, BlockHash: chainhash.Hash{7}.String(),
					BlockTime: blockTime + 7, TxID: send.TxHash().String(), WalletConflicts: []string{},
					Time: receivedAt + 7, TimeReceived: receivedAt + 7,
					Details: []btcjson.GetTransactionDetailsResult{{Amount: -1, Category: "send", Fee: &fee}},
					Hex:     txHex(send),
				},
				wantJSON: `{"amount":0,"fee":0.01,"confirmations":1,"blockhash":"` + chainhash.Hash{7}.String() +
					`","blockindex":0,"blocktime":1796650107,"txid":"` + send.TxHash().String() + `",` +
					`"walletconflicts":[],"time":1796650007,"timereceived":1796650007,` +
					`"details":[{"account":"","amount":-1,"category":"send","fee":0.01,"vout":0}],` +
					`"hex":"` + txHex(send) + `"}`,
			},
			{
				name: "unmined receive",
				tx:   unmined,
				want: btcjson.GetTransactionResult{
					Amount: 0.5, TxID: unmined.TxHash().String(), WalletConflicts: []string{},
					Time: receivedAt + 1, TimeReceived: receivedAt + 1,
					Details: []btcjson.GetTransactionDetailsResult{{
						Account: "default", Address: external[1].Address().String(), Amount: 0.5, Category: "receive",
					}},
					Hex: txHex(unmined),
				},
				wantJSON: `{"amount":0.5,"confirmations":0,"blockhash":"","blockindex":0,"blocktime":0,` +
					`"txid":"` + unmined.TxHash().String() + `","walletconflicts":[],` +
					`"time":1796650001,"timereceived":1796650001,` +
					`"details":[{"account":"default","address":"` + external[1].Address().String() + `",` +
					`"amount":0.5,"category":"receive","vout":0}],"hex":"` + txHex(unmined) + `"}`,
			},
			{
				name: "immature coinbase",
				tx:   coinbase,
				want: btcjson.GetTransactionResult{
					Amount: 50, Confirmations: 2, BlockHash: chainhash.Hash{6}.String(), BlockTime: blockTime + 6,
					TxID: coinbase.TxHash().String(), WalletConflicts: []string{},
					Time: receivedAt + 6, TimeReceived: receivedAt + 6,
					Details: []btcjson.GetTransactionDetailsResult{{
						Account: "default", Address: external[2].Address().String(), Amount: 50, Category: "immature",
					}},
					Hex: txHex(coinbase),
				},
				wantJSON: `{"amount":50,"confirmations":2,"blockhash":"` + chainhash.Hash{6}.String() + `",` +
					`"blockindex":0,"blocktime":1796650106,"txid":"` + coinbase.TxHash().String() + `",` +
					`"walletconflicts":[],"time":1796650006,"timereceived":1796650006,` +
					`"details":[{"account":"default","address":"` + external[2].Address().String() + `",` +
					`"amount":50,"category":"immature","vout":0}],"hex":"` + txHex(coinbase) + `"}`,
			},
			{
				// Mined above the synced height: the block is given, with no confirmations.
				name: "mined above the synced height",
				tx:   aboveTip,
				want: btcjson.GetTransactionResult{
					Amount: 0.2, BlockHash: chainhash.Hash{9}.String(), BlockTime: blockTime + 9,
					TxID: aboveTip.TxHash().String(), WalletConflicts: []string{},
					Time: receivedAt + 9, TimeReceived: receivedAt + 9,
					Details: []btcjson.GetTransactionDetailsResult{{
						Account: "default", Address: external[3].Address().String(), Amount: 0.2, Category: "receive",
					}},
					Hex: txHex(aboveTip),
				},
				wantJSON: `{"amount":0.2,"confirmations":0,"blockhash":"` + chainhash.Hash{9}.String() + `",` +
					`"blockindex":0,"blocktime":1796650109,"txid":"` + aboveTip.TxHash().String() + `",` +
					`"walletconflicts":[],"time":1796650009,"timereceived":1796650009,` +
					`"details":[{"account":"default","address":"` + external[3].Address().String() + `",` +
					`"amount":0.2,"category":"receive","vout":0}],"hex":"` + txHex(aboveTip) + `"}`,
			},
		} {
			t.Run(test.name, func(t *testing.T) {
				resp, rpcErr := callHandler(t, w, "gettransaction", test.tx.TxHash().String())
				require.Nil(t, rpcErr)
				require.Equal(t, test.want, resp)
				got, err := json.Marshal(resp)
				require.NoError(t, err)
				require.Equal(t, test.wantJSON, string(got))
			})
		}
	})

	// The coinbase has 100 confirmations, and is mature, once the wallet is synced to height 105.
	t.Run("confirmations follow the synced height", func(t *testing.T) {
		for _, test := range []struct {
			tip                                        int32
			receive, send, unmined, coinbase, aboveTip int64
			coinbaseCategory                           string
		}{
			{8, 4, 2, 0, 3, 0, "immature"},
			{9, 5, 3, 0, 4, 1, "immature"},
			{104, 100, 98, 0, 99, 96, "immature"},
			{105, 101, 99, 0, 100, 97, "generate"},
			{1000, 996, 994, 0, 995, 992, "generate"},
		} {
			t.Run(strconv.Itoa(int(test.tip)), func(t *testing.T) {
				require.NoError(t, walletdb.Update(db, func(dbtx walletdb.ReadWriteTx) error {
					return w.Manager.SetSyncedTo(dbtx.ReadWriteBucket([]byte("waddrmgr")),
						&waddrmgr.BlockStamp{Height: test.tip, Hash: chainhash.Hash{byte(test.tip), 0xcc}})
				}))
				for tx, want := range map[*wire.MsgTx]int64{
					receive: test.receive, send: test.send, unmined: test.unmined, coinbase: test.coinbase,
					aboveTip: test.aboveTip,
				} {
					resp, rpcErr := callHandler(t, w, "gettransaction", tx.TxHash().String())
					require.Nil(t, rpcErr)
					result := resp.(btcjson.GetTransactionResult)
					require.Equal(t, want, result.Confirmations, tx.TxHash().String())
					if tx == coinbase {
						require.Len(t, result.Details, 1)
						require.Equal(t, test.coinbaseCategory, result.Details[0].Category)
					}
				}
			})
		}
	})
}
