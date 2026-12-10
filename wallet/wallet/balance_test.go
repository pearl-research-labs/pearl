// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

// TestBalanceMatchesUnspentOutputs checks that, for a wallet whose coins all pay its own addresses,
// Wallet.CalculateBalance returns the total of the transaction store's unspent outputs with enough confirmations,
// leaving out immature coinbase outputs. Each case fills a transaction store with random mined, coinbase and unmined
// credits, credits spent by mined and by unmined transactions, and blocks above the synced height, then compares both
// for several confirmation targets and synced heights. TestStoredMinedBalanceRandom in wtxmgr checks that the balance
// released binaries compute from the stored mined balance gives the same total.
func TestBalanceMatchesUnspentOutputs(t *testing.T) {
	const tipHeight = 1000

	for seed := int64(1); seed <= 8; seed++ {
		t.Run(fmt.Sprintf("seed %d", seed), func(t *testing.T) {
			w, _ := testWallet(t)
			rng := rand.New(rand.NewSource(seed))

			var scripts [][]byte
			for i := 0; i < 4; i++ {
				addr, err := w.NewAddress(waddrmgr.DefaultAccountNum)
				require.NoError(t, err)
				script, err := txscript.PayToAddrScript(addr)
				require.NoError(t, err)
				scripts = append(scripts, script)
			}

			// credits holds the outpoints credited so far, which later transactions may spend.
			var credits []wire.OutPoint
			nonce := uint32(0)

			// insert stores tx, mined at height or unmined when height is -1, and credits each of its outputs.
			insert := func(tx *wire.MsgTx, height int32) {
				rec, err := wtxmgr.NewTxRecordFromMsgTx(tx, time.Now())
				require.NoError(t, err)

				var block *wtxmgr.BlockMeta
				if height != -1 {
					var b [4]byte
					binary.LittleEndian.PutUint32(b[:], uint32(height))
					block = &wtxmgr.BlockMeta{
						Block: wtxmgr.Block{Hash: chainhash.HashH(b[:]), Height: height},
						Time:  time.Unix(1387737310+int64(height), 0),
					}
				}
				require.NoError(t, walletdb.Update(w.db, func(dbtx walletdb.ReadWriteTx) error {
					ns := dbtx.ReadWriteBucket(wtxmgrNamespaceKey)
					if err := w.TxStore.InsertTx(ns, rec, block); err != nil {
						return err
					}
					for i := range tx.TxOut {
						if err := w.TxStore.AddCredit(ns, rec, block, uint32(i), false); err != nil {
							return err
						}
					}
					return nil
				}))
				for i := range tx.TxOut {
					credits = append(credits, wire.OutPoint{Hash: tx.TxHash(), Index: uint32(i)})
				}
			}

			// newTx returns a transaction with one to three outputs to wallet addresses that spends the given
			// outpoints, or that is a coinbase transaction when coinbase is set.
			newTx := func(coinbase bool, spends []wire.OutPoint) *wire.MsgTx {
				nonce++
				tx := &wire.MsgTx{Version: 2, LockTime: nonce}
				if coinbase {
					prevOut := wire.OutPoint{Index: math.MaxUint32}
					tx.TxIn = append(tx.TxIn, &wire.TxIn{
						PreviousOutPoint: prevOut,
						SignatureScript:  binary.LittleEndian.AppendUint32([]byte{4}, nonce),
					})
				}
				for _, op := range spends {
					tx.TxIn = append(tx.TxIn, &wire.TxIn{PreviousOutPoint: op})
				}
				if len(tx.TxIn) == 0 {
					// An input from outside the wallet.
					tx.TxIn = append(tx.TxIn, &wire.TxIn{PreviousOutPoint: wire.OutPoint{Index: nonce}})
				}
				for n := 1 + rng.Intn(3); n > 0; n-- {
					value := int64(1000 + rng.Intn(1000000))
					tx.TxOut = append(tx.TxOut, wire.NewTxOut(value, scripts[rng.Intn(len(scripts))]))
				}
				return tx
			}

			// takeCredit removes a random credited outpoint from credits and returns it.
			takeCredit := func() []wire.OutPoint {
				if len(credits) == 0 {
					return nil
				}
				i := rng.Intn(len(credits))
				op := credits[i]
				credits = append(credits[:i], credits[i+1:]...)
				return []wire.OutPoint{op}
			}

			// Mined transactions in increasing block order, some at or above the tip, some coinbase, some
			// spending earlier credits.
			heights := make([]int32, 40)
			for i := range heights {
				heights[i] = tipHeight - 150 + int32(rng.Intn(155))
			}
			for h := tipHeight - 150; h <= tipHeight+5; h++ {
				for _, height := range heights {
					if height != int32(h) {
						continue
					}
					switch rng.Intn(4) {
					case 0:
						insert(newTx(true, nil), height)
					case 1:
						insert(newTx(false, takeCredit()), height)
					default:
						insert(newTx(false, nil), height)
					}
				}
			}

			// Unmined transactions: some pay the wallet from outside, some spend mined or unmined credits.
			for i := 0; i < 10; i++ {
				if rng.Intn(2) == 0 {
					insert(newTx(false, nil), -1)
				} else {
					insert(newTx(false, takeCredit()), -1)
				}
			}

			for _, syncHeight := range []int32{tipHeight - 3, tipHeight, tipHeight + 50} {
				setSyncedTip(t, w, syncHeight)
				for _, minConf := range []int32{0, 1, 2, 6, 100} {
					// An unmined output and one in a block above syncHeight have no confirmations.
					maturity := int32(w.chainParams.CoinbaseMaturity)
					var want btcutil.Amount
					err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
						unspent, err := w.TxStore.UnspentOutputs(tx.ReadBucket(wtxmgrNamespaceKey))
						for _, c := range unspent {
							var confs int32
							if c.Height != -1 && c.Height <= syncHeight {
								confs = syncHeight - c.Height + 1
							}
							if confs >= minConf && (!c.FromCoinBase || confs >= maturity) {
								want += c.Amount
							}
						}
						return err
					})
					require.NoError(t, err)
					got, err := w.CalculateBalance(minConf)
					require.NoError(t, err)
					require.Equal(t, want, got, "syncHeight %d, minConf %d", syncHeight, minConf)
				}
			}
		})
	}
}
