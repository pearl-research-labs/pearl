// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

// TestTxDetails pins the stored details the wallet returns for one transaction: those the transaction store holds for
// a mined and for an unmined transaction, and nil, with no error, for a transaction the wallet does not have.
func TestTxDetails(t *testing.T) {
	w, _ := testWallet(t)
	setSyncedTip(t, w, 60)
	mined := addCredit(t, w, 50, false, 1_000)
	pending := addCredit(t, w, unmined, false, 2_000)

	// stored reads the details straight from the transaction store.
	stored := func(t *testing.T, hash chainhash.Hash) *wtxmgr.TxDetails {
		t.Helper()
		var details *wtxmgr.TxDetails
		require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
			var err error
			details, err = w.TxStore.TxDetails(tx.ReadBucket(wtxmgrNamespaceKey), &hash)
			return err
		}))
		return details
	}

	tests := []struct {
		name      string
		hash      chainhash.Hash
		wantNil   bool
		wantBlock wtxmgr.BlockMeta
		wantValue btcutil.Amount
	}{
		{
			name: "mined",
			hash: mined.Hash,
			wantBlock: wtxmgr.BlockMeta{
				Block: wtxmgr.Block{Hash: blockHashAt(50), Height: 50}, Time: time.Unix(1387737310, 0),
			},
			wantValue: 1_000,
		},
		{
			name:      "unmined",
			hash:      pending.Hash,
			wantBlock: wtxmgr.BlockMeta{Block: wtxmgr.Block{Height: -1}},
			wantValue: 2_000,
		},
		{name: "unknown", hash: chainhash.Hash{0xde}, wantNil: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			// txDetails fails the test on an error.
			got := txDetails(t, w, test.hash)
			if test.wantNil {
				require.Nil(t, got)
				require.Nil(t, stored(t, test.hash))
				return
			}
			require.NotNil(t, got)
			require.Equal(t, stored(t, test.hash), got)
			require.Equal(t, test.hash, got.Hash)
			require.Equal(t, test.wantBlock, got.Block)
			require.Empty(t, got.Debits)
			require.Equal(t, []wtxmgr.CreditRecord{{Amount: test.wantValue, Index: 0}}, got.Credits)
			require.Equal(t, test.wantValue, btcutil.Amount(got.MsgTx.TxOut[0].Value))
		})
	}
}
