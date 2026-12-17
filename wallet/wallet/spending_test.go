package wallet

import (
	"slices"
	"testing"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/mempool"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

func TestIncomingPaymentToChangeAddress(t *testing.T) {
	w := testWallet(t)
	addr, err := testChangeAddress(w, 0)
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
		"valid": func(*spendView) {},
		"bad signature": func(v *spendView) {
			v.pending[parent].TxIn[0].SetWitness(wire.TxWitness{make([]byte, 64)})
		},
		"missing payment":         func(v *spendView) { delete(v.pending, parent) },
		"missing previous output": func(v *spendView) { delete(v.outputs, pc.funding) },
		"unreserved":              func(v *spendView) { delete(v.reserved, pc.funding) },
		"conflict": func(v *spendView) {
			v.reserved[pc.funding] = append(v.reserved[pc.funding], child)
		},
		"submitting": func(v *spendView) { v.submitting = map[chainhash.Hash]bool{parent: true} },
		"confirmed while submitting": func(v *spendView) {
			out := v.outputs[coins[0].OutPoint]
			out.Height, out.Confs = v.tip.Height, 1
			v.submitting = map[chainhash.Hash]bool{child: true}
		},
		"immature": func(v *spendView) { v.outputs[pc.funding].FromCoinBase = true },
		"locked":   func(v *spendView) { v.locked = map[wire.OutPoint]struct{}{coins[0].OutPoint: {}} },
		"no space for a child": func(v *spendView) {
			v.verified[child] = []chainhash.Hash{parent, child}
			for _, id := range v.verified[child] {
				v.pending[id].AddTxOut(wire.NewTxOut(1, make([]byte, 50_300)))
			}
			require.True(t, v.fits(v.verified[child], 0))
		},
		"too many descendants": func(v *spendView) {
			for i := range mempool.DefaultDescendantCountLimit {
				v.children[parent] = append(v.children[parent], chainhash.Hash{byte(i)})
			}
		},
	} {
		t.Run(name, func(t *testing.T) {
			v, err := w.spendSnapshot()
			require.NoError(t, err)
			change(v)
			require.Equal(t, name == "valid", w.eligible(v, v.outputs[coins[0].OutPoint], 0))
			if name == "valid" {
				require.Equal(t, []chainhash.Hash{parent, child}, v.verified[child])
			}
		})
	}
}

// Use the same credit and ancestry with a different witness budget.
type largerSigner struct{ txauthor.InputSigner }

func (s largerSigner) WitnessSize() int {
	return s.InputSigner.WitnessSize() + blockchain.WitnessScaleFactor
}

func TestPendingChangeUsesSelectedSigner(t *testing.T) {
	pc := newPendingChain(t)
	w := pc.w
	v, err := w.spendSnapshot()
	require.NoError(t, err)
	coins, err := w.candidates(v, nil, 0)
	require.NoError(t, err)
	require.Len(t, coins, 1)
	coin := coins[0]
	ids := v.verified[coin.Hash]
	// Pad both verified parents in the snapshot, leaving exactly enough
	// room for one input paying a single recipient without change.
	want := mempool.DefaultAncestorSizeLimit - txauthor.MinimumPaymentVSize(coin.signer)
	padding := want - v.ancestorSize(ids)
	for i, id := range ids {
		size := padding / int64(len(ids)-i)
		// Each added output has an 8-byte value and a 3-byte script length.
		v.pending[id].AddTxOut(wire.NewTxOut(0, make([]byte, size-8-3)))
		padding -= size
	}
	require.Equal(t, want, v.ancestorSize(ids))
	require.True(t, w.eligible(v, coin, 0))
	outputs := []*wire.TxOut{externalTaprootOutput(t, 10_000)}
	template := changeForAccount(0).template
	maximum, err := v.authorPayment(coins, outputs, template, 1000, true)
	require.NoError(t, err)
	require.Equal(t, txauthor.MinimumPaymentVSize(coin.signer), maximum.VSize)
	// The change output alone would put an ordinary payment over the limit.
	_, err = v.authorPayment(coins, outputs, template, 1000, false)
	require.ErrorIs(t, err, txauthor.ErrInsufficientFunds)

	coin.signer = largerSigner{coin.signer}
	require.False(t, w.eligible(v, coin, 0))
	_, err = v.authorPayment(coins, outputs, template, 1000, true)
	require.ErrorIs(t, err, txauthor.ErrInsufficientFunds)
	coin.signer = nil
	require.False(t, w.eligible(v, coin, 0))
}

func TestSpendConfirmedBeforePendingChange(t *testing.T) {
	pc := newPendingChain(t)
	confirmed := fundWallet(t, pc.w, 12000)
	tx := sendTo(t, pc.w, 10000, 0)
	require.Equal(t, confirmed, tx.TxIn[0].PreviousOutPoint)
}

func TestSelectionSkipsIncompatiblePendingPackages(t *testing.T) {
	w := testWallet(t)
	v := &spendView{verified: make(map[chainhash.Hash][]chainhash.Hash), pending: make(map[chainhash.Hash]*wire.MsgTx)}
	script := make([]byte, 34)
	script[0], script[1] = txscript.OP_1, txscript.OP_DATA_32
	addr, err := receiveAddress(w, 0)
	require.NoError(t, err)
	owner, err := w.AddressInfo(addr)
	require.NoError(t, err)
	coin := func(count int, amount btcutil.Amount) *ownedOutput {
		var ids []chainhash.Hash
		for range count {
			id := chainhash.Hash{byte(len(v.pending) + 1)}
			v.pending[id] = wire.NewMsgTx(wire.TxVersion)
			ids = append(ids, id)
		}
		id := ids[len(ids)-1]
		v.verified[id] = ids
		c := wtxmgr.Credit{OutPoint: wire.OutPoint{Hash: id}, PkScript: script, Amount: amount}
		c.Height = -1
		return &ownedOutput{Credit: c, ManagedAddress: owner, signer: signerForAddress(owner)}
	}
	credits := []*ownedOutput{coin(13, 100_000), coin(12, 90_000), coin(1, 80_000)}

	atLimit := slices.Concat(v.verified[credits[0].Hash], v.verified[credits[1].Hash])
	require.False(t, v.fits(atLimit, 100))
	atLimit = atLimit[:len(atLimit)-1]
	remaining := int64(mempool.DefaultAncestorSizeLimit)
	for _, id := range atLimit {
		remaining -= blockchain.GetTransactionVsize(btcutil.NewTx(v.pending[id]))
	}
	require.True(t, v.fits(atLimit, remaining))
	require.False(t, v.fits(atLimit, remaining+1))

	inputs := v.inputCandidates(credits)
	outputs := []*wire.TxOut{wire.NewTxOut(150_000, script)}
	ordinary, err := txauthor.NewUnsignedTransaction(outputs, 1000, inputs, script)
	require.NoError(t, err)
	maximum, err := txauthor.NewMaxTransaction(script, 1000, inputs)
	require.NoError(t, err)
	for _, a := range []*txauthor.AuthoredTx{ordinary, maximum} {
		require.EqualValues(t, 180_000, a.TotalInput)
		require.Len(t, v.ancestors(a.Tx.TxIn), 14)
	}

	// With the count limit, a slightly larger parent should not
	// crowd out a more valuable coin of the same depth.
	mixed := []*ownedOutput{coin(13, 100_000), coin(12, 90_000), coin(12, 80_000), coin(12, 10_000)}
	v.pending[mixed[1].Hash].AddTxOut(wire.NewTxOut(1, script))
	// Taking the largest, shallowest or highest-value-per-slot coin
	// leaves too little room for the two 12-parent chains.
	deep := []*ownedOutput{coin(24, 100_000), coin(12, 90_000), coin(12, 80_000), coin(1, 18_000)}
	for _, pool := range [][]*ownedOutput{mixed, deep} {
		for _, amount := range []int64{0, 150_000} {
			outputs := []*wire.TxOut{wire.NewTxOut(amount, script)}
			selected, err := v.authorPayment(slices.Clone(pool), outputs, changeForAccount(0).template, 1000, amount == 0)
			require.NoError(t, err)
			require.EqualValues(t, 170_000, selected.TotalInput)
		}
	}

	// Three single parents, only the smaller two fit together by size.
	for i, coin := range credits {
		v.verified[coin.Hash] = []chainhash.Hash{coin.Hash}
		size := []int{51_849, 50_124, 50_124}[i]
		v.pending[coin.Hash].AddTxOut(wire.NewTxOut(1, make([]byte, size-21)))
	}
	selected, err := v.authorPayment(credits, []*wire.TxOut{wire.NewTxOut(0, script)}, changeForAccount(0).template, 1000, true)
	require.NoError(t, err)
	require.EqualValues(t, 170_000, selected.TotalInput)
}

func TestPendingChangeRequiresRelayFee(t *testing.T) {
	for _, short := range []int64{0, 1} {
		w := testWallet(t)
		fundWallet(t, w, 100_000)
		out := externalTaprootOutput(t, 50_000)
		p, err := w.planPayment([]*wire.TxOut{out}, new(uint32(0)), 1, mempool.DefaultMinRelayTxFee, false)
		require.NoError(t, err)
		// Mimic a signed payment retained from an older release.
		out.Value += short
		p.authored.Fee -= btcutil.Amount(short)
		require.NoError(t, w.finalizePayment(p))
		require.NoError(t, p.authored.Sign())
		_, err = w.recordTransaction(p, readyAt(testBlockHeight, *testBlockHash))
		require.NoError(t, err)
		w.finishSubmission(p.authored.Tx.TxHash())
		b, err := w.BalanceSnapshot(0)
		require.NoError(t, err)
		require.EqualValues(t, 100_000, b.Reserved)
		require.NotNil(t, txDetails(t, w, p.authored.Tx.TxHash()))
		require.Equal(t, short == 0, b.Available > 0)
		require.Equal(t, b.VerifiedChange, b.Available)
	}
}

func TestSelectionAlternatives(t *testing.T) {
	for _, tc := range []struct {
		name                  string
		chains                []int
		confirmed, rate, want int64
	}{
		{"package", []int{24, 1, 1}, 0, 1000, 169831},
		{"marginal confirmed coin", []int{1}, 571, 10_000, 98890},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := testWallet(t)
			for i, n := range tc.chains {
				// One P2TR input, recipient and change cost 154 grains.
				fundWallet(t, w, int64(100_000-10_000*i+n*10_154))
				sendTo(t, w, 10_000, 1)
				for j := 1; j < n; j++ {
					sendTo(t, w, 10_000, 0)
				}
			}
			if tc.confirmed != 0 {
				fundWallet(t, w, tc.confirmed)
			}
			dest := externalTaprootOutput(t, 0)
			maximum, err := w.QuotePayment(dest, 0, btcutil.Amount(tc.rate), true)
			require.NoError(t, err)
			require.EqualValues(t, tc.want, maximum.Amount)
			dest.Value = tc.want
			ordinary, err := w.QuotePayment(dest, 0, btcutil.Amount(tc.rate), false)
			require.NoError(t, err)
			require.Equal(t, maximum.Ancestors, ordinary.Ancestors)
			review := &PaymentReview{Ancestors: ordinary.Ancestors, FeeLimit: ordinary.Fee, Inputs: ordinary.Inputs}
			_, _, err = w.SendPayment([]*wire.TxOut{dest}, new(uint32(0)), 0, btcutil.Amount(tc.rate), review)
			require.NoError(t, err)
		})
	}
}

func TestSelectionBeyondConfirmedSizeLimit(t *testing.T) {
	w := testWallet(t)
	fundWallet(t, w, 2_010_154)
	sendTo(t, w, 10_000, 1)
	v, err := w.spendSnapshot()
	require.NoError(t, err)
	pending, err := w.candidates(v, new(uint32(0)), 0)
	require.NoError(t, err)
	require.Len(t, pending, 1)
	// 1,738 Taproot inputs fit only without change. Another input or a
	// change output exceeds 100,000 vB before reaching the pending coin.
	coins := make([]*ownedOutput, 1738)
	for i := range coins {
		c := *pending[0]
		c.Height, c.Hash, c.Index, c.Amount = 1, chainhash.Hash{}, uint32(i), 1000
		coins[i] = &c
	}
	for _, amount := range []int64{1_999_889, 1_637_500} {
		outputs := []*wire.TxOut{externalTaprootOutput(t, amount)}
		selected, err := v.authorPayment(append(coins, pending...), outputs, changeForAccount(0).template, 1000, false)
		require.NoError(t, err)
		require.Len(t, selected.Tx.TxIn, 1)
		if selected.ChangeIndex < 0 {
			require.Equal(t, txauthor.MinimumPaymentVSize(pending[0].signer), selected.VSize)
		}
		require.Equal(t, pending[0].OutPoint, selected.Tx.TxIn[0].PreviousOutPoint)
	}
}
