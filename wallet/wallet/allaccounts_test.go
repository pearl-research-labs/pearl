// Copyright (c) 2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"maps"
	"slices"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txrules"
	"github.com/stretchr/testify/require"
)

// openV115Payer opens a copy of the v1.1.5 simnet wallet, unlocked and ready to send. At minconf 1 its eligible coins
// are nine mature coinbase outputs of about 3,229 PRL in account 0, 1 and 0.9999787 PRL in account 1 ("second") and
// 0.9999845 PRL in account 2 ("renamed").
func openV115Payer(t *testing.T) (*Wallet, *countingChainClient) {
	t.Helper()

	loader := NewLoader(&chaincfg.SimNetParams, copyV115Wallet(t), defaultDBTimeout)
	w, err := loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, loader.UnloadWallet()) })
	v, err := w.spendSnapshot()
	require.NoError(t, err)
	client := &countingChainClient{mockChainClient: mockChainClient{progress: readyAt(v.tip.Height, v.tip.Hash)}}
	w.chainClient = client
	w.SetChainSynced(true)
	require.NoError(t, w.Unlock([]byte(v115PrivPassphrase), time.Minute))
	return w, client
}

// eligibleByAccount maps each eligible outpoint of the wallet at minconf to its account.
func eligibleByAccount(t *testing.T, w *Wallet, minconf int32) map[wire.OutPoint]uint32 {
	t.Helper()

	v, err := w.spendSnapshot()
	require.NoError(t, err)
	eligible, err := w.candidates(v, nil, minconf)
	require.NoError(t, err)
	accounts := make(map[wire.OutPoint]uint32, len(eligible))
	for _, out := range eligible {
		accounts[out.OutPoint] = out.InternalAccount()
	}
	return accounts
}

// inputAccounts returns the sorted, distinct accounts of the inputs.
func inputAccounts(t *testing.T, accounts map[wire.OutPoint]uint32, inputs []wire.OutPoint) []uint32 {
	t.Helper()

	var ids []uint32
	for _, op := range inputs {
		id, ok := accounts[op]
		require.True(t, ok, "input %v is not eligible", op)
		if !slices.Contains(ids, id) {
			ids = append(ids, id)
		}
	}
	slices.Sort(ids)
	return ids
}

// quoteAccount quotes a payment from one account only, as sendmany pays from a named account.
func quoteAccount(w *Wallet, out *wire.TxOut, account uint32, minconf int32) (*PaymentQuote, error) {
	plan, err := w.planPayment([]*wire.TxOut{out}, &account, minconf, 1000, false)
	if err != nil {
		return nil, err
	}
	return &plan.PaymentQuote, nil
}

// lockCoins locks every eligible output that matches.
func lockCoins(t *testing.T, w *Wallet, match func(*ownedOutput) bool) {
	t.Helper()

	v, err := w.spendSnapshot()
	require.NoError(t, err)
	eligible, err := w.candidates(v, nil, 0)
	require.NoError(t, err)
	for _, out := range eligible {
		if match(out) {
			w.LockOutpoint(out.OutPoint)
		}
	}
}

// requireChange checks that the change output of tx pays an internal address of the account.
func requireChange(t *testing.T, w *Wallet, tx *wire.MsgTx, recipient []byte, account uint32) {
	t.Helper()

	var change []*wire.TxOut
	for _, out := range tx.TxOut {
		if string(out.PkScript) != string(recipient) {
			change = append(change, out)
		}
	}
	require.Len(t, change, 1)
	_, addrs, _, err := txscript.ExtractPkScriptAddrs(change[0].PkScript, w.chainParams)
	require.NoError(t, err)
	require.Len(t, addrs, 1)
	info, err := w.AddressInfo(addrs[0])
	require.NoError(t, err)
	require.True(t, info.Internal())
	require.Equal(t, account, info.InternalAccount())
}

// TestAllAccountsSelection checks that a payment from all accounts is funded by one account when one can pay it,
// account 0 first and then the lowest-numbered other account, and joins the coins of several accounts only when no
// single account can.
func TestAllAccountsSelection(t *testing.T) {
	for _, tc := range []struct {
		name     string
		locked   []uint32
		lockCoin btcutil.Amount
		amount   btcutil.Amount
		accounts []uint32
	}{
		{"account 0 can pay", nil, 0, 100 * btcutil.GrainPerPearl, []uint32{0}},
		{"only account 1 can pay", []uint32{0}, 0, 150_000_000, []uint32{1}},
		// Account 2 now holds the largest coin, but account 1 is tried before it.
		{"the lowest-numbered account that can pay", []uint32{0}, btcutil.GrainPerPearl, 50_000_000, []uint32{1}},
		{"only account 2 can pay", []uint32{0, 1}, 0, 50_000_000, []uint32{2}},
		{"no single account can pay", []uint32{0}, 0, 250_000_000, []uint32{1, 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w, client := openV115Payer(t)
			lockCoins(t, w, func(out *ownedOutput) bool {
				return slices.Contains(tc.locked, out.InternalAccount()) || out.Amount == tc.lockCoin
			})
			accounts := eligibleByAccount(t, w, 1)
			out := externalTaprootOutput(t, int64(tc.amount))
			q, err := w.QuotePayment(out, 1, 1000, false)
			require.NoError(t, err)
			require.Equal(t, tc.accounts, inputAccounts(t, accounts, q.Inputs))
			if len(tc.accounts) == 1 {
				single, err := quoteAccount(w, out, tc.accounts[0], 1)
				require.NoError(t, err)
				require.Equal(t, single.Inputs, q.Inputs)
			}

			review := &PaymentReview{FeeLimit: q.Fee, Inputs: q.Inputs}
			tx, _, err := w.SendPayment([]*wire.TxOut{out}, nil, 1, 1000, review)
			require.NoError(t, err)
			require.Equal(t, tx.TxHash(), client.sent[0])
			require.NotNil(t, txDetails(t, w, tx.TxHash()))
			requireChange(t, w, tx, out.PkScript, waddrmgr.DefaultAccountNum)
		})
	}
}

func TestAllAccountsSkipsOversizedPayment(t *testing.T) {
	w, _ := openV115Payer(t)
	v, err := w.spendSnapshot()
	require.NoError(t, err)
	first, err := w.candidates(v, new(uint32(0)), 1)
	require.NoError(t, err)
	second, err := w.candidates(v, new(uint32(1)), 1)
	require.NoError(t, err)

	// Account zero hits the size limit before it reaches the amount.
	v.outputs = map[wire.OutPoint]*ownedOutput{second[0].OutPoint: second[0]}
	for i := range 1800 {
		coin := *first[0]
		coin.Index, coin.Amount = uint32(i), 1000
		v.outputs[coin.OutPoint] = &coin
	}
	outputs := []*wire.TxOut{externalTaprootOutput(t, 3_000_000)}
	template := changeForAccount(0).template
	_, err = w.selectPayment(v, outputs, template, new(uint32(0)), 1, 1000, false)
	require.ErrorIs(t, err, txauthor.ErrTxTooLarge)
	payment, err := w.selectPayment(v, outputs, template, nil, 1, 1000, false)
	require.NoError(t, err)
	require.Len(t, payment.Tx.TxIn, 1)
	require.Equal(t, second[0].OutPoint, payment.Tx.TxIn[0].PreviousOutPoint)
}

func TestAllAccountsPrefersConfirmedFunds(t *testing.T) {
	w, _ := openV115Payer(t)
	out := externalTaprootOutput(t, 10_000)
	_, _, err := w.SendPayment([]*wire.TxOut{out}, new(uint32(0)), 1, 1000, nil)
	require.NoError(t, err)
	lockCoins(t, w, func(out *ownedOutput) bool { return out.InternalAccount() == 0 && out.Height >= 0 })
	change, err := quoteAccount(w, out, 0, 0)
	require.NoError(t, err)
	require.Len(t, change.Ancestors, 1)

	quote, err := w.QuotePayment(out, 0, 1000, false)
	require.NoError(t, err)
	require.Empty(t, quote.Ancestors)
	require.Equal(t, []uint32{1}, inputAccounts(t, eligibleByAccount(t, w, 0), quote.Inputs))
	// Legacy sends cannot approve pending ancestors. Even when a single
	// account has enough change, use confirmed coins from other accounts.
	out.Value = 250_000_000
	accounts := eligibleByAccount(t, w, 1)
	payment, _, err := w.SendPayment([]*wire.TxOut{out}, nil, 0, 1000, nil)
	require.NoError(t, err)
	var inputs []wire.OutPoint
	for _, in := range payment.TxIn {
		inputs = append(inputs, in.PreviousOutPoint)
	}
	require.Equal(t, []uint32{1, 2}, inputAccounts(t, accounts, inputs))
}

// TestAllAccountsErrors checks that a payment from all accounts fails as a payment from one account does: with
// insufficient funds above the wallet's total, and with the first non-funding error.
func TestAllAccountsErrors(t *testing.T) {
	w, client := openV115Payer(t)
	snapshot, err := w.BalanceSnapshot(1)
	require.NoError(t, err)
	for _, tc := range []struct {
		name   string
		amount int64
		want   error
	}{
		{"above the wallet's total", snapshot.Available + 1, txauthor.ErrInsufficientFunds},
		{"dust output", 1, txrules.ErrOutputIsDust},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := externalTaprootOutput(t, tc.amount)
			_, allErr := w.QuotePayment(out, 1, 1000, false)
			require.ErrorIs(t, allErr, tc.want)
			_, singleErr := quoteAccount(w, out, 0, 1)
			require.Equal(t, singleErr, allErr)
			_, _, err := w.SendPayment([]*wire.TxOut{out}, nil, 1, 1000, nil)
			require.ErrorIs(t, err, tc.want)
		})
	}
	require.Empty(t, client.sent)
}

// TestAllAccountsMax checks that Max from all accounts spends every eligible output of the wallet, which is the
// all-accounts snapshot's available amount.
func TestAllAccountsMax(t *testing.T) {
	for _, minconf := range []int32{0, 1} {
		w, client := openV115Payer(t)
		snapshot, err := w.BalanceSnapshot(minconf)
		require.NoError(t, err)
		accounts := eligibleByAccount(t, w, minconf)
		require.Equal(t, []uint32{0, 1, 2}, slices.Compact(slices.Sorted(maps.Values(accounts))), "minconf %d", minconf)

		out := externalTaprootOutput(t, 0)
		q, err := w.QuotePayment(out, minconf, 1000, true)
		require.NoError(t, err)
		require.ElementsMatch(t, slices.Collect(maps.Keys(accounts)), q.Inputs, "minconf %d", minconf)
		require.Equal(t, snapshot.Available, int64(q.Amount+q.Fee), "minconf %d", minconf)
		require.Zero(t, q.Change)

		out.Value = int64(q.Amount)
		review := &PaymentReview{Max: true, FeeLimit: q.Fee, Inputs: q.Inputs}
		_, _, err = w.SendPayment([]*wire.TxOut{out}, nil, minconf, 1000, review)
		require.NoError(t, err)
		require.Len(t, client.sent, 1)
		after, err := w.BalanceSnapshot(minconf)
		require.NoError(t, err)
		require.Zero(t, after.Available, "minconf %d", minconf)
	}
}

// TestOneAccountPayment checks that a payment from one account still spends that account's coins only, and pays its
// change back to that account.
func TestOneAccountPayment(t *testing.T) {
	w, _ := openV115Payer(t)
	second := uint32(1)
	out := externalTaprootOutput(t, 250_000_000)
	_, err := quoteAccount(w, out, second, 1)
	require.ErrorIs(t, err, txauthor.ErrInsufficientFunds)
	_, err = w.QuotePayment(out, 1, 1000, false)
	require.NoError(t, err, "the wallet can pay it")

	accounts := eligibleByAccount(t, w, 1)
	out = externalTaprootOutput(t, 150_000_000)
	q, err := quoteAccount(w, out, second, 1)
	require.NoError(t, err)
	require.Equal(t, []uint32{second}, inputAccounts(t, accounts, q.Inputs))
	tx, _, err := w.SendPayment([]*wire.TxOut{out}, &second, 1, 1000, &PaymentReview{FeeLimit: q.Fee, Inputs: q.Inputs})
	require.NoError(t, err)
	requireChange(t, w, tx, out.PkScript, second)
}
