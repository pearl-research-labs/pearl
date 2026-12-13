// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// unspentFixtureSynced is the height the wallet of newUnspentFixture is synced to.
const unspentFixtureSynced = 1000

// fixtureOutput is an output newUnspentFixture records.
type fixtureOutput struct {
	label    string
	amount   btcutil.Amount
	outPoint wire.OutPoint
	script   []byte
	address  string
}

// unspentFixture is a wallet with two accounts whose transaction store holds an output at each edge the balances,
// listunspent and coin selection have to agree on.
type unspentFixture struct {
	w       *Wallet
	outputs []*fixtureOutput
}

// newUnspentFixture returns a wallet synced to unspentFixtureSynced with the accounts "default" and "second" and these
// unspent outputs, each with its own power-of-two amount so that a sum names the outputs it adds up:
//
//   - unmined: account 0, not mined
//   - tip: account 0, mined at the synced height (1 confirmation)
//   - conf2: account 1, 2 confirmations
//   - conf10: account 0, 10 confirmations
//   - above1: account 0, mined one block above the synced height
//   - above2: account 1, mined two blocks above the synced height
//   - cbMature: account 0, coinbase with exactly coinbase maturity confirmations
//   - cbImmature: account 1, coinbase one confirmation short of maturity
//   - locked: account 1, 21 confirmations, locked
//   - unknown: an address the address manager does not know, 6 confirmations
//   - noAddr: a script that yields no address, 7 confirmations
//   - old: account 1, 501 confirmations
//
// It also records spent: account 0, 31 confirmations, spent by an unmined transaction, which no view lists.
func newUnspentFixture(t *testing.T) *unspentFixture {
	t.Helper()

	w := testWallet(t)
	setSyncedTip(t, w, unspentFixtureSynced)
	account, err := w.NextAccount("second")
	require.NoError(t, err)
	require.Equal(t, uint32(1), account)

	maturity := int32(w.chainParams.CoinbaseMaturity)
	const h = unspentFixtureSynced
	f := &unspentFixture{w: w}
	add := func(label string, script []byte, height int32, coinbase bool) *fixtureOutput {
		amount := btcutil.Amount(1024 << len(f.outputs))
		out := &fixtureOutput{label: label, amount: amount, script: script}
		_, addrs, _, err := txscript.ExtractPkScriptAddrs(script, w.chainParams)
		require.NoError(t, err)
		if len(addrs) == 1 {
			out.address = addrs[0].EncodeAddress()
		}
		out.outPoint = addCreditTo(t, w, script, height, coinbase, int64(amount))
		f.outputs = append(f.outputs, out)
		return out
	}
	accountScript := func(account uint32) []byte {
		addr, err := w.NewAddress(account)
		require.NoError(t, err)
		script, err := txscript.PayToAddrScript(addr)
		require.NoError(t, err)
		return script
	}

	add("unmined", accountScript(0), unmined, false)
	add("tip", accountScript(0), h, false)
	add("conf2", accountScript(1), h-1, false)
	add("conf10", accountScript(0), h-9, false)
	add("above1", accountScript(0), h+1, false)
	add("above2", accountScript(1), h+2, false)
	add("cbMature", accountScript(0), h-maturity+1, true)
	add("cbImmature", accountScript(1), h-maturity+2, true)
	locked := add("locked", accountScript(1), h-20, false)
	w.LockOutpoint(locked.outPoint)
	add("unknown", externalTaprootOutput(t, 1).PkScript, h-5, false)
	add("noAddr", []byte{txscript.OP_TRUE}, h-6, false)
	add("old", accountScript(1), h-500, false)

	// spent is not in outputs: an unmined transaction spends it.
	spentPoint := addCreditTo(t, w, accountScript(0), h-30, false, 1024<<len(f.outputs))
	spend := &wire.MsgTx{
		Version: 1,
		TxIn:    []*wire.TxIn{{PreviousOutPoint: spentPoint}},
		TxOut:   []*wire.TxOut{externalTaprootOutput(t, 1000)},
	}
	rec, err := wtxmgr.NewTxRecordFromMsgTx(spend, time.Now())
	require.NoError(t, err)
	require.NoError(t, walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.TxStore.InsertTx(tx.ReadWriteBucket(wtxmgrNamespaceKey), rec, nil)
	}))

	return f
}

// labels returns the labels of the outputs whose amounts add up to amount, in fixture order.
func (f *unspentFixture) labels(t *testing.T, amount btcutil.Amount) string {
	t.Helper()

	var labels []string
	for _, out := range f.outputs {
		if amount&out.amount != 0 {
			labels = append(labels, out.label)
			amount -= out.amount
		}
	}
	require.Zero(t, amount, "the amount is not a sum of fixture outputs")
	return strings.Join(labels, " ")
}

// output returns the fixture output at outPoint.
func (f *unspentFixture) output(t *testing.T, outPoint wire.OutPoint) *fixtureOutput {
	t.Helper()

	for _, out := range f.outputs {
		if out.outPoint == outPoint {
			return out
		}
	}
	require.Failf(t, "unknown outpoint", "%v", outPoint)
	return nil
}

// creditLabels returns the labels of credits, in fixture order.
func (f *unspentFixture) creditLabels(t *testing.T, credits []wtxmgr.Credit) string {
	t.Helper()

	var amount btcutil.Amount
	for _, credit := range credits {
		require.Equal(t, f.output(t, credit.OutPoint).amount, credit.Amount)
		amount += credit.Amount
	}
	return f.labels(t, amount)
}

// accountBalance returns the balance getbalance gives for account.
func accountBalance(t *testing.T, w *Wallet, account uint32, minconf int32) btcutil.Amount {
	t.Helper()

	balance, err := w.CalculateAccountBalance(account, minconf)
	require.NoError(t, err)
	return balance
}

// listUnspent returns ListUnspent(minconf, maxconf) as "label:account:confirmations" in result order, with
// ":unspendable" appended to an output listed as not spendable. It checks the fields the rendering leaves out against
// the fixture.
func (f *unspentFixture) listUnspent(t *testing.T, minconf, maxconf int32) string {
	t.Helper()

	results, err := f.w.ListUnspent(minconf, maxconf)
	require.NoError(t, err)
	var rendered []string
	for _, result := range results {
		hash, err := chainhash.NewHashFromStr(result.TxID)
		require.NoError(t, err)
		out := f.output(t, wire.OutPoint{Hash: *hash, Index: result.Vout})
		require.Equal(t, out.address, result.Address)
		require.Equal(t, hex.EncodeToString(out.script), result.ScriptPubKey)
		require.Equal(t, out.amount.ToPRL(), result.Amount)
		require.Empty(t, result.RedeemScript)
		s := fmt.Sprintf("%s:%s:%d", out.label, result.Account, result.Confirmations)
		if !result.Spendable {
			s += ":unspendable"
		}
		rendered = append(rendered, s)
	}
	return strings.Join(rendered, " ")
}

// unspentView is what each entry point returns for one minconf, as fixture labels.
type unspentView struct {
	balance      string            // CalculateBalance, getbalance "*"
	account      [2]string         // the per-account balance, getbalance <account>
	listAccounts map[string]string // AccountBalances, listaccounts
	listUnspent  string            // ListUnspent(minconf, max), listunspent
	eligible     [2]string         // findEligibleOutputs, per account
}

// view returns what each entry point returns for minconf.
func (f *unspentFixture) view(t *testing.T, minconf int32) unspentView {
	t.Helper()

	var v unspentView
	balance, err := f.w.CalculateBalance(minconf)
	require.NoError(t, err)
	v.balance = f.labels(t, balance)

	for account := range v.account {
		v.account[account] = f.labels(t, accountBalance(t, f.w, uint32(account), minconf))
	}

	accounts, err := f.w.AccountBalances(minconf)
	require.NoError(t, err)
	v.listAccounts = make(map[string]string)
	for i, account := range accounts {
		require.Equal(t, uint32(i), account.AccountNumber)
		v.listAccounts[account.AccountName] = f.labels(t, account.AccountBalance)
	}

	v.listUnspent = f.listUnspent(t, minconf, math.MaxInt32)

	for account := range v.eligible {
		v.eligible[account] = f.creditLabels(t, eligibleOutputs(t, f.w, uint32(account), minconf))
	}
	return v
}

// unspentMinConfs are the minconf values the tests ask each entry point for: below zero, zero, the confirmations of
// the fixture's outputs and one more, coinbase maturity, and above the synced height.
var unspentMinConfs = []int32{math.MinInt32, -1, 0, 1, 2, 10, 11, 100, 101, 501, 502, unspentFixtureSynced + 2}

func TestBalanceSnapshot(t *testing.T) {
	f := newUnspentFixture(t)
	s, err := f.w.BalanceSnapshot(nil, 0)
	require.NoError(t, err)
	labels := func(n int64) string { return f.labels(t, btcutil.Amount(n)) }
	assert.Equal(t, "tip conf2 conf10 cbMature locked old", labels(s.Confirmed))
	assert.Equal(t, "tip conf2 conf10 cbMature old", labels(s.Available))
	assert.Equal(t, "locked", labels(s.Locked))
	assert.Equal(t, "cbImmature", labels(s.Immature))
	assert.Equal(t, "unmined above1 above2", labels(s.Pending))
	assert.Zero(t, s.VerifiedChange)
	assert.Equal(t, int64(1024<<len(f.outputs)), s.Reserved)

	second := uint32(1)
	s, err = f.w.BalanceSnapshot(&second, 3)
	require.NoError(t, err)
	assert.Equal(t, "conf2 locked old", labels(s.Confirmed))
	assert.Equal(t, "old", labels(s.Available))
	assert.Zero(t, s.Reserved)
}

// TestOwnedUnspentEntryPoints pins what getbalance "*", getbalance <account>, listaccounts, listunspent and coin
// selection return for the outputs of newUnspentFixture, for each minconf.
func TestOwnedUnspentEntryPoints(t *testing.T) {
	t.Parallel()

	// noAddr was listed under the default account, as unspendable, and counted in account 0's balance; the wallet
	// balance left out unmined at a minconf below 0 and above2 at minconf 0.
	const (
		allListed = "unmined:default:0:unspendable above2:second:0:unspendable above1:default:0:unspendable tip:default:1 conf2:second:2 " +
			"conf10:default:10 cbMature:default:100 old:second:501"
		minedListed = "tip:default:1 conf2:second:2 conf10:default:10 cbMature:default:100 old:second:501"
	)
	upTo0 := unspentView{
		balance: "unmined tip conf2 conf10 above1 above2 cbMature locked old",
		account: [2]string{"unmined tip conf10 above1 cbMature", "conf2 above2 locked old"},
		listAccounts: map[string]string{
			"default": "unmined tip conf10 above1 cbMature",
			"second":  "conf2 above2 locked old",
		},
		listUnspent: allListed,
		eligible:    [2]string{"tip conf10 cbMature", "conf2 old"},
	}
	from11 := unspentView{
		balance:      "cbMature locked old",
		account:      [2]string{"cbMature", "locked old"},
		listAccounts: map[string]string{"default": "cbMature", "second": "locked old"},
		listUnspent:  "cbMature:default:100 old:second:501",
		eligible:     [2]string{"cbMature", "old"},
	}
	from101 := unspentView{
		balance:      "old",
		account:      [2]string{"", "old"},
		listAccounts: map[string]string{"default": "", "second": "old"},
		listUnspent:  "old:second:501",
		eligible:     [2]string{"", "old"},
	}
	none := unspentView{listAccounts: map[string]string{"default": "", "second": ""}}
	tests := map[int32]unspentView{
		math.MinInt32: upTo0, // balance was "tip conf2 conf10 above1 above2 cbMature locked old"
		-1:            upTo0, // balance was "tip conf2 conf10 above1 above2 cbMature locked old"
		0:             upTo0, // balance was "unmined tip conf2 conf10 above1 cbMature locked old"
		1: {
			balance:      "tip conf2 conf10 cbMature locked old",
			account:      [2]string{"tip conf10 cbMature", "conf2 locked old"},
			listAccounts: map[string]string{"default": "tip conf10 cbMature", "second": "conf2 locked old"},
			listUnspent:  minedListed,
			eligible:     [2]string{"tip conf10 cbMature", "conf2 old"},
		},
		2: {
			balance:      "conf2 conf10 cbMature locked old",
			account:      [2]string{"conf10 cbMature", "conf2 locked old"},
			listAccounts: map[string]string{"default": "conf10 cbMature", "second": "conf2 locked old"},
			listUnspent:  "conf2:second:2 conf10:default:10 cbMature:default:100 old:second:501",
			eligible:     [2]string{"conf10 cbMature", "conf2 old"},
		},
		10: {
			balance:      "conf10 cbMature locked old",
			account:      [2]string{"conf10 cbMature", "locked old"},
			listAccounts: map[string]string{"default": "conf10 cbMature", "second": "locked old"},
			listUnspent:  "conf10:default:10 cbMature:default:100 old:second:501",
			eligible:     [2]string{"conf10 cbMature", "old"},
		},
		11: from11,
		100: {
			balance:      "cbMature old",
			account:      [2]string{"cbMature", "old"},
			listAccounts: map[string]string{"default": "cbMature", "second": "old"},
			listUnspent:  from11.listUnspent,
			eligible:     from11.eligible,
		},
		101:                      from101,
		501:                      from101,
		502:                      none,
		unspentFixtureSynced + 2: none,
	}

	f := newUnspentFixture(t)
	require.Equal(t, int32(100), int32(f.w.chainParams.CoinbaseMaturity))
	require.Len(t, tests, len(unspentMinConfs))
	for _, minconf := range unspentMinConfs {
		t.Run(fmt.Sprintf("minconf %d", minconf), func(t *testing.T) {
			require.Equal(t, tests[minconf], f.view(t, minconf))
		})
	}
}

// TestOwnedUnspentListUnspentMaxConf pins the confirmation window of listunspent for the outputs of
// newUnspentFixture.
func TestOwnedUnspentListUnspentMaxConf(t *testing.T) {
	t.Parallel()

	tests := []struct {
		minconf, maxconf int32
		want             string
	}{
		{0, 0, "unmined:default:0:unspendable above2:second:0:unspendable above1:default:0:unspendable"},
		{-1, 0, "unmined:default:0:unspendable above2:second:0:unspendable above1:default:0:unspendable"},
		{-1, -1, ""},
		{1, 1, "tip:default:1"},
		{0, 2, "unmined:default:0:unspendable above2:second:0:unspendable above1:default:0:unspendable tip:default:1 conf2:second:2"},
		// Both listed noAddr:default:7:unspendable.
		{2, 100, "conf2:second:2 conf10:default:10 cbMature:default:100"},
		{7, 7, ""},   // noAddr
		{21, 21, ""}, // locked
		{99, 99, ""}, // immature coinbase
		{5, 3, ""},
	}

	f := newUnspentFixture(t)
	for _, test := range tests {
		t.Run(fmt.Sprintf("%d to %d", test.minconf, test.maxconf), func(t *testing.T) {
			require.Equal(t, test.want, f.listUnspent(t, test.minconf, test.maxconf))
		})
	}
}

// bip86ScopeBucket returns the bucket of key scopes in the address manager namespace of tx, and the key of BIP0086's.
func bip86ScopeBucket(tx walletdb.ReadWriteTx) (scopes walletdb.ReadWriteBucket, key []byte) {
	var scopeKey [8]byte
	scope := waddrmgr.TaprootScope(&chaincfg.TestNetParams)
	binary.LittleEndian.PutUint32(scopeKey[:4], scope.Purpose)
	binary.LittleEndian.PutUint32(scopeKey[4:], scope.Coin)
	return tx.ReadWriteBucket(waddrmgrNamespaceKey).NestedReadWriteBucket([]byte("scope")), scopeKey[:]
}

// TestOwnedUnspentAgree checks that, for each minconf, the wallet balance is the sum of the account balances and of
// listaccounts, and that listunspent marks only outputs eligible for selection as spendable.
func TestOwnedUnspentAgree(t *testing.T) {
	t.Parallel()

	f := newUnspentFixture(t)
	for _, minconf := range unspentMinConfs {
		t.Run(fmt.Sprintf("minconf %d", minconf), func(t *testing.T) {
			balance, err := f.w.CalculateBalance(minconf)
			require.NoError(t, err)

			var accounts btcutil.Amount
			for account := range uint32(2) {
				accounts += accountBalance(t, f.w, account, minconf)
			}
			require.Equal(t, balance, accounts, "getbalance and the account balances")

			results, err := f.w.AccountBalances(minconf)
			require.NoError(t, err)
			var listed btcutil.Amount
			for _, result := range results {
				listed += result.AccountBalance
			}
			require.Equal(t, balance, listed, "getbalance and listaccounts")

			unspent, err := f.w.ListUnspent(minconf, math.MaxInt32)
			require.NoError(t, err)
			var unspentPoints []wire.OutPoint
			var unspentTotal btcutil.Amount
			for _, result := range unspent {
				hash, err := chainhash.NewHashFromStr(result.TxID)
				require.NoError(t, err)
				op := wire.OutPoint{Hash: *hash, Index: result.Vout}
				unspentTotal += f.output(t, op).amount
				if result.Spendable {
					unspentPoints = append(unspentPoints, op)
				}
			}

			var eligiblePoints []wire.OutPoint
			for account := range uint32(2) {
				for _, credit := range eligibleOutputs(t, f.w, account, minconf) {
					eligiblePoints = append(eligiblePoints, credit.OutPoint)
				}
			}
			require.ElementsMatch(t, unspentPoints, eligiblePoints, "listunspent and coin selection")

			// The locked output has 21 confirmations.
			locked := f.outputs[8]
			require.Equal(t, "locked", locked.label)
			if minconf <= 21 {
				unspentTotal += locked.amount
			}
			require.Equal(t, balance, unspentTotal, "getbalance and listunspent with the locked output")
		})
	}
}

// TestOwnedUnspentCommittedSyncHeight checks that every entry point counts confirmations from the sync height of its
// own database transaction. A committed transaction that lowers the sync height, as one that disconnects a block
// does, leaves the manager's in-memory height ahead of the database until its commit callbacks run.
func TestOwnedUnspentCommittedSyncHeight(t *testing.T) {
	t.Parallel()

	f := newUnspentFixture(t)
	want := make(map[int32]unspentView)
	for _, minconf := range unspentMinConfs {
		want[minconf] = f.view(t, minconf)
	}

	synced := f.w.Manager.SyncedTo()
	setSyncedTip(t, f.w, unspentFixtureSynced+1)
	setSyncedToHeld(t, f.w, synced)
	require.Equal(t, int32(unspentFixtureSynced+1), f.w.Manager.SyncedTo().Height, "memory is ahead of the database")

	for _, minconf := range unspentMinConfs {
		t.Run(fmt.Sprintf("minconf %d", minconf), func(t *testing.T) {
			require.Equal(t, want[minconf], f.view(t, minconf))
		})
	}
}

// TestOwnedUnspentAddrAccountError checks that a database error looking up the account of an output's address is
// returned by every entry point, rather than leaving the output out or filing it under the default account. Removing
// the key scope's bucket makes the lookup fail with ErrScopeNotFound while the addresses stay in the manager's cache.
func TestOwnedUnspentAddrAccountError(t *testing.T) {
	t.Parallel()

	f := newUnspentFixture(t)
	require.NoError(t, walletdb.Update(f.w.db, func(tx walletdb.ReadWriteTx) error {
		scopes, key := bip86ScopeBucket(tx)
		return scopes.DeleteNestedBucket(key)
	}))
	requireScopeNotFound := func(t *testing.T, err error, call string) {
		t.Helper()
		assert.True(t, waddrmgr.IsError(err, waddrmgr.ErrScopeNotFound), "%s: want ErrScopeNotFound, got %v", call, err)
	}

	// A cache miss must surface the same storage failure. Reporting it as
	// a foreign address would let a block commit without its credits.
	uncached, err := btcutil.NewAddressTaproot(make([]byte, 32), f.w.ChainParams())
	require.NoError(t, err)
	_, err = f.w.AddressInfo(uncached)
	requireScopeNotFound(t, err, "AddressInfo")

	for _, minconf := range []int32{0, 1} {
		t.Run(fmt.Sprintf("minconf %d", minconf), func(t *testing.T) {
			_, err := f.w.CalculateBalance(minconf)
			requireScopeNotFound(t, err, "CalculateBalance")
			for account := range uint32(2) {
				_, err = f.w.CalculateAccountBalance(account, minconf)
				requireScopeNotFound(t, err, fmt.Sprintf("account %d balance", account))
			}
			// AccountBalances already fails reading the last account, before it walks the outputs.
			_, err = f.w.AccountBalances(minconf)
			requireScopeNotFound(t, err, "AccountBalances")
			err = walletdb.View(f.w.db, func(tx walletdb.ReadTx) error {
				_, err := f.w.ownedUnspent(tx)
				return err
			})
			requireScopeNotFound(t, err, "ownedUnspent")
			_, err = f.w.ListUnspent(minconf, math.MaxInt32)
			requireScopeNotFound(t, err, "ListUnspent")
			for account := range uint32(2) {
				err = walletdb.View(f.w.db, func(tx walletdb.ReadTx) error {
					_, err := f.w.findEligibleOutputs(tx, account, minconf)
					return err
				})
				requireScopeNotFound(t, err, fmt.Sprintf("account %d coin selection", account))
			}
		})
	}
}

// TestListUnspentAccountNameError checks that listunspent returns the error of looking up the name of an output's
// account, rather than listing the output under the default account.
func TestListUnspentAccountNameError(t *testing.T) {
	t.Parallel()

	f := newUnspentFixture(t)
	require.NoError(t, walletdb.Update(f.w.db, func(tx walletdb.ReadWriteTx) error {
		scopes, key := bip86ScopeBucket(tx)
		return scopes.NestedReadWriteBucket(key).NestedReadWriteBucket([]byte("acctididx")).Delete([]byte{1, 0, 0, 0})
	}))

	_, err := f.w.ListUnspent(0, math.MaxInt32)
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAccountNotFound), "want ErrAccountNotFound, got %v", err)
}
