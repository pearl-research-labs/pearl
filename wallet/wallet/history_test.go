package wallet

import (
	"bytes"
	"testing"

	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

func TestResetPreservesPendingPackage(t *testing.T) {
	w := testWallet(t)
	fundWallet(t, w, 100000)
	parent := sendTo(t, w, 50000, 1)
	child := sendTo(t, w, 10000, 0)
	before := txDetails(t, w, child.TxHash())
	require.NoError(t, DropTransactionHistory(w.db))
	pending, credits := walletTxState(t, w)
	require.Len(t, pending, 2)
	for i, original := range []*wire.MsgTx{parent, child} {
		var want, got bytes.Buffer
		require.NoError(t, original.Serialize(&want))
		require.NoError(t, pending[i].Serialize(&got))
		require.Equal(t, want.Bytes(), got.Bytes())
	}
	require.Equal(t, before.Received, txDetails(t, w, child.TxHash()).Received)
	require.Len(t, credits, 1)
	require.Equal(t, child.TxHash(), credits[0].Hash)
	require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		stamp, err := waddrmgr.FetchSyncedTo(tx.ReadBucket(waddrmgrNamespaceKey))
		if err != nil {
			return err
		}
		require.Zero(t, stamp.Height)
		return nil
	}))
}
