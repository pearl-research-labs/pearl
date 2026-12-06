// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"sync"
	"testing"

	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/stretchr/testify/require"
)

// TestConcurrentSendsDoNotDoubleSpend sends twice at once from a wallet with a single eligible output that covers
// only one of the payments. The second send must not select the output the first one is spending: every output may
// be spent by at most one successful send. Each round funds the wallet with one new confirmed output; the change of
// earlier rounds is unconfirmed and so not eligible at minconf 1.
func TestConcurrentSendsDoNotDoubleSpend(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	w.chainClient = &scriptedChainClient{}

	addr, err := w.CurrentAddress(0, waddrmgr.KeyScopeBIP0086)
	require.NoError(t, err)
	pkScript, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)

	const rounds = 50
	spentBy := make(map[wire.OutPoint]int)
	doubleSpends := 0
	for round := range rounds {
		// A distinct previous outpoint gives each funding transaction its own hash.
		funding := &wire.MsgTx{
			TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Index: uint32(round)}}},
			TxOut: []*wire.TxOut{wire.NewTxOut(100_000, pkScript)},
		}
		addUtxo(t, w, funding)

		var (
			wg   sync.WaitGroup
			sent [2]*wire.MsgTx
		)
		for i := range sent {
			wg.Add(1)
			go func() {
				defer wg.Done()
				tx, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 60_000)}, 0, 1, 1000)
				if err == nil {
					sent[i] = tx
				}
			}()
		}
		wg.Wait()

		succeeded := 0
		for _, tx := range sent {
			if tx == nil {
				continue
			}
			succeeded++
			for _, txIn := range tx.TxIn {
				spentBy[txIn.PreviousOutPoint]++
			}
		}
		require.NotZero(t, succeeded, "round %d: neither send succeeded", round)
		if succeeded == 2 {
			doubleSpends++
		}
	}

	require.Zero(t, doubleSpends, "%d of %d rounds let both sends spend the same output", doubleSpends, rounds)
	for outPoint, spends := range spentBy {
		require.Equal(t, 1, spends, "output %v was spent by %d successful sends", outPoint, spends)
	}
}
