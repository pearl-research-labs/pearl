// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const unspentFixtureSynced = 1000

// Distinct amounts in grains make omitted or double-counted coins visible
// in the totals. The same coins exercise balance, listing and selection.
const (
	pendingValue = 1024 << iota
	tipValue
	twoConfValue
	tenConfValue
	aboveTipValue
	aboveTipSecondValue
	matureValue
	immatureValue
	lockedValue
	oldValue
	reservedValue
)

type unspentFixture struct {
	w         *Wallet
	tipScript []byte
	listed    []*btcjson.ListUnspentResult
}

func newUnspentFixture(t *testing.T) *unspentFixture {
	t.Helper()
	const h = unspentFixtureSynced
	w := testWallet(t)
	setSyncedTip(t, w, h)
	account, err := w.NextAccount("second")
	require.NoError(t, err)
	require.Equal(t, uint32(1), account)
	maturity := int32(w.chainParams.CoinbaseMaturity)
	f := &unspentFixture{w: w}

	// The expected rows are supplied in listing order. Heights above
	// this reader's tip count as pending. None of these receipts is change.
	add := func(account uint32, height int32, value, confs int64, coinbase bool) []byte {
		t.Helper()
		addr, err := w.NewAddress(account)
		require.NoError(t, err)
		script, err := txscript.PayToAddrScript(addr)
		require.NoError(t, err)
		op := addCreditTo(t, w, script, height, coinbase, value)
		f.listed = append(f.listed, &btcjson.ListUnspentResult{
			TxID: op.Hash.String(), Vout: op.Index,
			Address: addr.EncodeAddress(), ScriptPubKey: hex.EncodeToString(script),
			Account: [2]string{"default", "second"}[account],
			Amount:  btcutil.Amount(value).ToPRL(), Confirmations: confs, Spendable: confs > 0,
		})
		return script
	}
	add(0, unmined, pendingValue, 0, false)
	add(1, h+2, aboveTipSecondValue, 0, false)
	add(0, h+1, aboveTipValue, 0, false)
	f.tipScript = add(0, h, tipValue, 1, false)
	add(1, h-1, twoConfValue, 2, false)
	add(0, h-9, tenConfValue, 10, false)
	add(0, h-maturity+1, matureValue, int64(maturity), true)
	add(1, h-500, oldValue, 501, false)

	// Neither listunspent nor coin selection should include these.
	second, err := w.NewAddress(1)
	require.NoError(t, err)
	script, err := txscript.PayToAddrScript(second)
	require.NoError(t, err)
	addCreditTo(t, w, script, h-maturity+2, true, immatureValue)
	w.LockOutpoint(addCreditTo(t, w, script, h-20, false, lockedValue))
	addCreditTo(t, w, externalTaprootOutput(t, 1).PkScript, h-5, false, 1<<24)
	addCreditTo(t, w, []byte{txscript.OP_TRUE}, h-6, false, 1<<25)

	spentPoint := addCredit(t, w, h-30, false, reservedValue)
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

func TestBalanceSnapshot(t *testing.T) {
	f := newUnspentFixture(t)
	s, err := f.w.BalanceSnapshot(nil, 0)
	require.NoError(t, err)
	const available = tipValue + twoConfValue + tenConfValue + matureValue + oldValue
	assert.Equal(t, int64(available+lockedValue), s.Confirmed)
	assert.Equal(t, int64(available), s.Available)
	assert.Equal(t, int64(lockedValue), s.Locked)
	assert.Equal(t, int64(immatureValue), s.Immature)
	assert.Equal(t, int64(pendingValue+aboveTipValue+aboveTipSecondValue), s.Pending)
	assert.Zero(t, s.VerifiedChange)
	assert.Equal(t, int64(reservedValue), s.Reserved)

	second := uint32(1)
	s, err = f.w.BalanceSnapshot(&second, 3)
	require.NoError(t, err)
	assert.Equal(t, int64(twoConfValue+lockedValue+oldValue), s.Confirmed)
	assert.Equal(t, int64(oldValue), s.Available)
	assert.Zero(t, s.Reserved)
}

func TestOwnedUnspentEntryPoints(t *testing.T) {
	t.Parallel()
	f := newUnspentFixture(t)
	w := f.w
	maturity := int32(w.chainParams.CoinbaseMaturity)
	const (
		firstConfirmed  = tipValue + tenConfValue + matureValue
		secondConfirmed = twoConfValue + lockedValue + oldValue
	)

	// A detach commits before the manager's in-memory tip is updated.
	// All readers must use the committed height even in that window.
	synced := w.Manager.SyncedTo()
	setSyncedTip(t, w, unspentFixtureSynced+1)
	release := setSyncedToHeld(t, w, synced)
	defer release()
	require.Equal(t, int32(unspentFixtureSynced+1), w.Manager.SyncedTo().Height)

	for _, tc := range []struct {
		minconf       int32
		first, second btcutil.Amount
	}{
		{-1, firstConfirmed + pendingValue + aboveTipValue, secondConfirmed + aboveTipSecondValue},
		{0, firstConfirmed + pendingValue + aboveTipValue, secondConfirmed + aboveTipSecondValue},
		{1, firstConfirmed, secondConfirmed},
		{2, tenConfValue + matureValue, secondConfirmed},
		{10, tenConfValue + matureValue, lockedValue + oldValue},
		{11, matureValue, lockedValue + oldValue},
		{21, matureValue, lockedValue + oldValue},
		{22, matureValue, oldValue},
		{maturity, matureValue, oldValue},
		{maturity + 1, 0, oldValue},
		{501, 0, oldValue},
		{502, 0, 0},
	} {
		t.Run(fmt.Sprintf("minconf %d", tc.minconf), func(t *testing.T) {
			total, err := w.CalculateBalance(tc.minconf)
			require.NoError(t, err)
			require.Equal(t, tc.first+tc.second, total)
			accounts, err := w.AccountBalances(tc.minconf)
			require.NoError(t, err)
			want := []AccountBalanceResult{
				{AccountNumber: 0, AccountName: "default", AccountBalance: tc.first},
				{AccountNumber: 1, AccountName: "second", AccountBalance: tc.second},
			}
			require.Equal(t, want, accounts)
			listed := f.checkList(t, tc.minconf, math.MaxInt32)
			for _, acct := range want {
				balance, err := w.CalculateAccountBalance(acct.AccountNumber, tc.minconf)
				require.NoError(t, err)
				require.Equal(t, acct.AccountBalance, balance)
				type coin struct {
					txid   string
					index  uint32
					amount float64
				}
				var spendable, selected []coin
				for _, row := range listed {
					if row.Account == acct.AccountName && row.Spendable {
						spendable = append(spendable, coin{row.TxID, row.Vout, row.Amount})
					}
				}
				for _, c := range eligibleOutputs(t, w, acct.AccountNumber, tc.minconf) {
					selected = append(selected, coin{c.OutPoint.Hash.String(), c.OutPoint.Index, c.Amount.ToPRL()})
				}
				require.ElementsMatch(t, spendable, selected, acct.AccountName)
			}
		})
	}
}

func (f *unspentFixture) checkList(t *testing.T, minconf, maxconf int32) []*btcjson.ListUnspentResult {
	t.Helper()
	want := make([]*btcjson.ListUnspentResult, 0)
	for _, row := range f.listed {
		if int64(minconf) <= row.Confirmations && row.Confirmations <= int64(maxconf) {
			want = append(want, row)
		}
	}
	got, err := f.w.ListUnspent(minconf, maxconf)
	require.NoError(t, err)
	require.Equal(t, want, got)
	return got
}

func TestListUnspentConfirmationRange(t *testing.T) {
	t.Parallel()
	f := newUnspentFixture(t)
	f.checkList(t, 0, 0)
	f.checkList(t, 1, 1)
	f.checkList(t, 0, 2)
	f.checkList(t, 2, 100)
	f.checkList(t, 5, 3)
	f.checkList(t, -1, -1)
}

// bip86ScopeBucket returns the bucket of key scopes in the address manager namespace of tx, and the key of BIP0086's.
func bip86ScopeBucket(tx walletdb.ReadWriteTx) (scopes walletdb.ReadWriteBucket, key []byte) {
	var scopeKey [8]byte
	scope := waddrmgr.TaprootScope(&chaincfg.TestNetParams)
	binary.LittleEndian.PutUint32(scopeKey[:4], scope.Purpose)
	binary.LittleEndian.PutUint32(scopeKey[4:], scope.Coin)
	return tx.ReadWriteBucket(waddrmgrNamespaceKey).NestedReadWriteBucket([]byte("scope")), scopeKey[:]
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
				_, err = f.w.findEligibleOutputs(account, minconf)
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
