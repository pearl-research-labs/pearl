package wallet

import (
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/mempool"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

func TestIncomingPaymentToChangeAddress(t *testing.T) {
	w := testWallet(t)
	addr, err := w.NewChangeAddress(0)
	require.NoError(t, err)
	script, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)
	addCreditTo(t, w, script, unmined, false, 100000)
	listed, err := w.ListUnspent(0, 0)
	require.NoError(t, err)
	require.Len(t, listed, 1)
	require.False(t, listed[0].Spendable)
	require.Empty(t, eligibleOutputs(t, w, 0, 0))
}

func TestPendingChangeRequiresVerifiedAncestry(t *testing.T) {
	pc := newPendingChain(t)
	parent, child := pc.parent.TxHash(), pc.child.TxHash()
	w := pc.w
	w.Lock()
	coins := eligibleOutputs(t, w, 0, 0)
	require.Len(t, coins, 1)
	require.Equal(t, child, coins[0].OutPoint.Hash)
	require.Empty(t, eligibleOutputs(t, w, 0, 1))
	for name, change := range map[string]func(*spendView){
		"valid":                   func(*spendView) {},
		"bad signature":           func(v *spendView) { v.pending[parent].TxIn[0].SetWitness(wire.TxWitness{make([]byte, 64)}) },
		"missing payment":         func(v *spendView) { delete(v.pending, parent) },
		"missing previous output": func(v *spendView) { delete(v.outputs, pc.funding) },
		"unreserved":              func(v *spendView) { delete(v.reserved, pc.funding) },
		"conflict":                func(v *spendView) { v.reserved[pc.funding] = append(v.reserved[pc.funding], child) },
		"submitting":              func(v *spendView) { v.submitting = map[chainhash.Hash]bool{parent: true} },
		"immature":                func(v *spendView) { v.outputs[pc.funding].FromCoinBase = true },
		"locked":                  func(v *spendView) { v.locked = map[wire.OutPoint]struct{}{coins[0].OutPoint: {}} },
		"too many descendants": func(v *spendView) {
			for i := range mempool.DefaultDescendantCountLimit {
				v.children[parent] = append(v.children[parent], chainhash.Hash{byte(i)})
			}
		},
	} {
		t.Run(name, func(t *testing.T) {
			require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
				v, err := w.spendView(tx, w.spendingLocks())
				if err != nil {
					return err
				}
				change(v)
				require.Equal(t, name == "valid", w.eligible(v, v.outputs[coins[0].OutPoint], 0))
				if name == "valid" {
					require.Equal(t, []chainhash.Hash{parent, child}, v.verified[child])
				}
				return nil
			}))
		})
	}
}

func TestSpendConfirmedBeforePendingChange(t *testing.T) {
	pc := newPendingChain(t)
	confirmed := fundWallet(t, pc.w, 12000)
	tx := sendTo(t, pc.w, 10000, 0)
	require.Equal(t, confirmed, tx.TxIn[0].PreviousOutPoint)
}
