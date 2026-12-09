// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

var (
	testBlockHash, _ = chainhash.NewHashFromStr(
		"00000000000000017188b968a371bab95aa43522665353b646e41865abae" +
			"02a4",
	)
	testBlockHeight int32 = 276425
)

// syncToBlock moves the wallet's sync height up to block, as the wallet that records a transaction mined in block has
// synced at least that far. A wallet synced further is left as it is.
func syncToBlock(t *testing.T, w *Wallet, dbTx walletdb.ReadWriteTx, block *wtxmgr.BlockMeta) {
	t.Helper()

	if w.Manager.SyncedTo().Height >= block.Height {
		return
	}
	bs := waddrmgr.BlockStamp{Height: block.Height, Hash: block.Hash, Timestamp: block.Time}
	require.NoError(t, w.Manager.SetSyncedTo(dbTx.ReadWriteBucket(waddrmgrNamespaceKey), &bs))
}

// addUtxo add the given transaction to the wallet's database marked as a
// confirmed UTXO .
func addUtxo(t *testing.T, w *Wallet, incomingTx *wire.MsgTx) {
	var b bytes.Buffer
	if err := incomingTx.Serialize(&b); err != nil {
		t.Fatalf("unable to serialize tx: %v", err)
	}
	txBytes := b.Bytes()

	rec, err := wtxmgr.NewTxRecord(txBytes, time.Now())
	if err != nil {
		t.Fatalf("unable to create tx record: %v", err)
	}

	// The block meta will be inserted to tell the wallet this is a
	// confirmed transaction.
	block := &wtxmgr.BlockMeta{
		Block: wtxmgr.Block{
			Hash:   *testBlockHash,
			Height: testBlockHeight,
		},
		Time: time.Unix(1387737310, 0),
	}

	if err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(wtxmgrNamespaceKey)
		err = w.TxStore.InsertTx(ns, rec, block)
		if err != nil {
			return err
		}
		// Add all tx outputs as credits.
		for i := 0; i < len(incomingTx.TxOut); i++ {
			err = w.TxStore.AddCredit(
				ns, rec, block, uint32(i), false,
			)
			if err != nil {
				return err
			}
		}
		syncToBlock(t, w, tx, block)
		return nil
	}); err != nil {
		t.Fatalf("failed inserting tx: %v", err)
	}
}

// addTxAndCredit adds the given transaction to the wallet's database marked as
// a confirmed UTXO specified by the creditIndex.
func addTxAndCredit(t *testing.T, w *Wallet, tx *wire.MsgTx,
	creditIndex uint32) {

	var b bytes.Buffer
	require.NoError(t, tx.Serialize(&b), "unable to serialize tx")

	txBytes := b.Bytes()

	rec, err := wtxmgr.NewTxRecord(txBytes, time.Now())
	require.NoError(t, err)

	// The block meta will be inserted to tell the wallet this is a
	// confirmed transaction.
	block := &wtxmgr.BlockMeta{
		Block: wtxmgr.Block{
			Hash:   *testBlockHash,
			Height: testBlockHeight,
		},
		Time: time.Unix(1387737310, 0),
	}

	err = walletdb.Update(w.db, func(dbTx walletdb.ReadWriteTx) error {
		ns := dbTx.ReadWriteBucket(wtxmgrNamespaceKey)
		err = w.TxStore.InsertTx(ns, rec, block)
		if err != nil {
			return err
		}

		// Add the specified output as credit.
		err = w.TxStore.AddCredit(ns, rec, block, creditIndex, false)
		if err != nil {
			return err
		}
		syncToBlock(t, w, dbTx, block)

		return nil
	})
	require.NoError(t, err, "failed inserting tx")
}

// TestCreateTxSpendsLargestFirst checks that coin selection spends the largest eligible outputs first, so a send that
// one output covers spends only the largest one and a send that needs two spends the two largest, and that change
// goes to a BIP0086 internal address of the same account.
func TestCreateTxSpendsLargestFirst(t *testing.T) {
	t.Parallel()

	w, cleanup := testWallet(t)
	defer cleanup()

	addr, err := w.CurrentAddress(0)
	require.NoError(t, err)
	pkScript, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)

	incomingTx := &wire.MsgTx{
		TxIn: []*wire.TxIn{{}},
		TxOut: []*wire.TxOut{
			wire.NewTxOut(10_000, pkScript),
			wire.NewTxOut(50_000, pkScript),
			wire.NewTxOut(30_000, pkScript),
			wire.NewTxOut(40_000, pkScript),
		},
	}
	addUtxo(t, w, incomingTx)
	outPoint := func(index uint32) wire.OutPoint {
		return wire.OutPoint{Hash: incomingTx.TxHash(), Index: index}
	}

	tests := []struct {
		name   string
		amount int64
		inputs []wire.OutPoint
	}{
		{name: "one input", amount: 35_000, inputs: []wire.OutPoint{outPoint(1)}},
		{name: "two inputs", amount: 80_000, inputs: []wire.OutPoint{outPoint(1), outPoint(3)}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			tx, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, test.amount)}, 0, 1, 1000, nil)
			require.NoError(t, err)

			inputs := make([]wire.OutPoint, 0, len(tx.Tx.TxIn))
			for _, txIn := range tx.Tx.TxIn {
				inputs = append(inputs, txIn.PreviousOutPoint)
			}
			require.Equal(t, test.inputs, inputs)

			require.GreaterOrEqual(t, tx.ChangeIndex, 0)
			_, changeAddrs, _, err := txscript.ExtractPkScriptAddrs(
				tx.Tx.TxOut[tx.ChangeIndex].PkScript, w.chainParams,
			)
			require.NoError(t, err)
			require.Len(t, changeAddrs, 1)
			changeInfo, err := w.AddressInfo(changeAddrs[0])
			require.NoError(t, err)
			require.True(t, changeInfo.Internal())
			require.Equal(t, uint32(0), changeInfo.InternalAccount())
			scope, _ := changeInfo.(waddrmgr.ManagedPubKeyAddress).DerivationInfo()
			require.Equal(t, waddrmgr.KeyScopeBIP0086, scope)
		})
	}
}

// chainReadClient is a chain backend whose best block is at tip. Each call that reads the backend's chain reports its
// name to onChainRead, if set.
type chainReadClient struct {
	scriptedChainClient

	tip         int32
	onChainRead func(method string)
}

var _ chain.Interface = (*chainReadClient)(nil)

func (c *chainReadClient) chainRead(method string) {
	if c.onChainRead != nil {
		c.onChainRead(method)
	}
}

func (c *chainReadClient) GetBestBlock() (*chainhash.Hash, int32, error) {
	c.chainRead("GetBestBlock")
	hash := blockHashAt(c.tip)
	return &hash, c.tip, nil
}

func (c *chainReadClient) GetBlockHash(height int64) (*chainhash.Hash, error) {
	c.chainRead("GetBlockHash")
	hash := blockHashAt(int32(height))
	return &hash, nil
}

func (c *chainReadClient) GetBlockHeader(*chainhash.Hash) (*wire.BlockHeader, error) {
	c.chainRead("GetBlockHeader")
	return &wire.BlockHeader{}, nil
}

func (c *chainReadClient) GetBlockHeight(*chainhash.Hash) (int32, error) {
	c.chainRead("GetBlockHeight")
	return c.tip, nil
}

func (c *chainReadClient) IsCurrent() bool {
	c.chainRead("IsCurrent")
	return true
}

func (c *chainReadClient) SyncProgress() (*chain.SyncProgress, error) {
	c.chainRead("SyncProgress")
	return &chain.SyncProgress{
		HeaderHeight: c.tip, FilterHeaderHeight: c.tip, BestPeerHeight: c.tip, Connections: 1,
	}, nil
}

// blockHashAt returns the hash the tests give the block at height.
func blockHashAt(height int32) chainhash.Hash {
	return chainhash.Hash{byte(height), byte(height >> 8), byte(height >> 16), byte(height >> 24), 0xbb}
}

// setSyncedTip sets the block the wallet is synced to.
func setSyncedTip(t *testing.T, w *Wallet, height int32) {
	t.Helper()

	bs := waddrmgr.BlockStamp{Height: height, Hash: blockHashAt(height), Timestamp: time.Unix(1387737310, 0)}
	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		return w.Manager.SetSyncedTo(tx.ReadWriteBucket(waddrmgrNamespaceKey), &bs)
	})
	require.NoError(t, err)
}

// unmined is the height addCredit takes for an output of a transaction that is not mined.
const unmined = -1

// addCredit records a transaction with one output of value to the wallet's current address of account 0, mined at
// height, or not mined for height unmined, and returns the output. A coinbase transaction is recorded for coinbase.
// Each call must pass a different height or value, so that the transactions differ.
func addCredit(t *testing.T, w *Wallet, height int32, coinbase bool, value int64) wire.OutPoint {
	t.Helper()

	addr, err := w.CurrentAddress(0)
	require.NoError(t, err)
	pkScript, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)
	return addCreditTo(t, w, pkScript, height, coinbase, value)
}

// addCreditTo is addCredit for an output that pays pkScript.
func addCreditTo(t *testing.T, w *Wallet, pkScript []byte, height int32, coinbase bool, value int64) wire.OutPoint {
	t.Helper()

	// Each transaction spends its own outpoint, so that the store does not drop an unmined one as a double spend of a
	// mined one.
	sigScript := []byte(fmt.Sprintf("%d/%d", height, value))
	txIn := &wire.TxIn{
		PreviousOutPoint: wire.OutPoint{Hash: chainhash.HashH(sigScript)},
		SignatureScript:  sigScript,
	}
	if coinbase {
		txIn.PreviousOutPoint = wire.OutPoint{Index: wire.MaxPrevOutIndex}
	}
	msgTx := &wire.MsgTx{Version: 1, TxIn: []*wire.TxIn{txIn}, TxOut: []*wire.TxOut{wire.NewTxOut(value, pkScript)}}
	require.Equal(t, coinbase, blockchain.IsCoinBaseTx(msgTx))

	rec, err := wtxmgr.NewTxRecordFromMsgTx(msgTx, time.Now())
	require.NoError(t, err)
	var block *wtxmgr.BlockMeta
	if height != unmined {
		block = &wtxmgr.BlockMeta{
			Block: wtxmgr.Block{Hash: blockHashAt(height), Height: height},
			Time:  time.Unix(1387737310, 0),
		}
	}
	err = walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(wtxmgrNamespaceKey)
		if err := w.TxStore.InsertTx(ns, rec, block); err != nil {
			return err
		}
		return w.TxStore.AddCredit(ns, rec, block, 0, false)
	})
	require.NoError(t, err)

	return wire.OutPoint{Hash: msgTx.TxHash(), Index: 0}
}

// eligibleOutputs returns the outputs of account that coin selection may spend with minconf confirmations.
func eligibleOutputs(t *testing.T, w *Wallet, account uint32, minconf int32) []wtxmgr.Credit {
	t.Helper()

	var eligible []wtxmgr.Credit
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		var err error
		eligible, err = w.findEligibleOutputs(tx, account, minconf)
		return err
	})
	require.NoError(t, err)
	return eligible
}

// eligibleOutPoints returns the outpoints of eligibleOutputs.
func eligibleOutPoints(t *testing.T, w *Wallet, minconf int32) []wire.OutPoint {
	t.Helper()

	var outPoints []wire.OutPoint
	for _, credit := range eligibleOutputs(t, w, 0, minconf) {
		outPoints = append(outPoints, credit.OutPoint)
	}
	return outPoints
}

// requireSelectionMatchesBalance checks that coin selection with minconf confirmations may spend exactly the outputs
// that listunspent lists and that the balance counts as spendable for the same number of confirmations.
func requireSelectionMatchesBalance(t *testing.T, w *Wallet, minconf int32) {
	t.Helper()

	eligible := eligibleOutputs(t, w, 0, minconf)
	var (
		outPoints []wire.OutPoint
		total     btcutil.Amount
	)
	for _, credit := range eligible {
		outPoints = append(outPoints, credit.OutPoint)
		total += credit.Amount
	}

	unspent, err := w.ListUnspent(minconf, math.MaxInt32)
	require.NoError(t, err)
	var listed []wire.OutPoint
	for _, result := range unspent {
		hash, err := chainhash.NewHashFromStr(result.TxID)
		require.NoError(t, err)
		listed = append(listed, wire.OutPoint{Hash: *hash, Index: result.Vout})
	}
	require.ElementsMatch(t, listed, outPoints, "listunspent and coin selection disagree")

	balance, err := w.CalculateAccountBalance(0, minconf)
	require.NoError(t, err)
	require.Equal(t, balance, total, "the balance and coin selection disagree")
}

// createTxInputs creates a transaction paying amount from account 0 with minconf confirmations and returns the
// outputs it spends.
func createTxInputs(t *testing.T, w *Wallet, amount int64, minconf int32) ([]wire.OutPoint, error) {
	t.Helper()

	tx, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, amount)}, 0, minconf, 1000, nil)
	if err != nil {
		require.Nil(t, tx)
		return nil, err
	}
	inputs := make([]wire.OutPoint, 0, len(tx.Tx.TxIn))
	for _, txIn := range tx.Tx.TxIn {
		inputs = append(inputs, txIn.PreviousOutPoint)
	}
	return inputs, nil
}

// requireInsufficientFunds checks that err is coin selection's refusal for lack of eligible outputs.
func requireInsufficientFunds(t *testing.T, err error) {
	t.Helper()

	var inputErr txauthor.InputSourceError
	require.ErrorAs(t, err, &inputErr)
}

// TestCreateTxBackendAheadOfWallet covers a chain backend that is far ahead of the wallet, as an SPV chain service is
// while the wallet catches up: confirmations and coinbase maturity are counted from the block the wallet is synced
// to, so an immature coinbase output and an output below minconf are not spent, as the balance and listunspent do not
// count them either.
func TestCreateTxBackendAheadOfWallet(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	const (
		synced  = 1000
		minconf = 6
	)
	maturity := int32(w.chainParams.CoinbaseMaturity)
	w.chainClient = &chainReadClient{tip: synced + 10*maturity}
	setSyncedTip(t, w, synced)

	spendable := addCredit(t, w, synced-10, false, 20_000)
	immature := addCredit(t, w, synced-maturity+2, true, 100_000)
	recent := addCredit(t, w, synced-minconf+2, false, 80_000)

	require.Equal(t, []wire.OutPoint{spendable}, eligibleOutPoints(t, w, minconf))
	requireSelectionMatchesBalance(t, w, minconf)
	// The coinbase output is immature at the wallet's sync height, so no balance counts it.
	balance, err := w.CalculateAccountBalance(0, 0)
	require.NoError(t, err)
	require.Equal(t, btcutil.Amount(20_000+80_000), balance)

	// The largest outputs would be spent first, were they eligible.
	inputs, err := createTxInputs(t, w, 10_000, minconf)
	require.NoError(t, err)
	require.Equal(t, []wire.OutPoint{spendable}, inputs)
	require.NotContains(t, inputs, immature)
	require.NotContains(t, inputs, recent)

	_, err = createTxInputs(t, w, 50_000, minconf)
	requireInsufficientFunds(t, err)
}

// TestCreateTxBackendBehindWallet covers a chain backend whose tip is behind the wallet's, as a cached height that
// missed blocks or a backend on a shorter chain is: an output with minconf confirmations and a coinbase output that is
// mature by the wallet's sync height are spent.
func TestCreateTxBackendBehindWallet(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	const (
		synced  = 1000
		minconf = 6
	)
	maturity := int32(w.chainParams.CoinbaseMaturity)
	w.chainClient = &chainReadClient{tip: synced - 2*maturity}
	setSyncedTip(t, w, synced)

	confirmed := addCredit(t, w, synced-minconf+1, false, 30_000)
	mature := addCredit(t, w, synced-maturity+1, true, 40_000)

	require.ElementsMatch(t, []wire.OutPoint{confirmed, mature}, eligibleOutPoints(t, w, minconf))
	requireSelectionMatchesBalance(t, w, minconf)

	inputs, err := createTxInputs(t, w, 60_000, minconf)
	require.NoError(t, err)
	require.ElementsMatch(t, []wire.OutPoint{confirmed, mature}, inputs)
}

// TestCreateTxConfirmationBoundaries pins the minconf and coinbase maturity boundaries, counted from the block the
// wallet is synced to, with the chain backend's tip both behind and ahead of it.
func TestCreateTxConfirmationBoundaries(t *testing.T) {
	t.Parallel()

	const synced = 1000
	maturity := int32(chaincfg.TestNetParams.CoinbaseMaturity)
	tests := []struct {
		name     string
		height   int32
		coinbase bool
		minconf  int32
		eligible bool
	}{
		{name: "minconf 0 unmined", height: unmined, minconf: 0, eligible: true},
		{name: "minconf 1 unmined", height: unmined, minconf: 1, eligible: false},
		{name: "minconf 1 at the sync height", height: synced, minconf: 1, eligible: true},
		{name: "minconf 6 exactly", height: synced - 5, minconf: 6, eligible: true},
		{name: "minconf 6 one short", height: synced - 4, minconf: 6, eligible: false},
		{name: "coinbase one block short", height: synced - maturity + 2, coinbase: true, minconf: 1, eligible: false},
		{name: "coinbase exactly mature", height: synced - maturity + 1, coinbase: true, minconf: 1, eligible: true},
		{
			name: "coinbase mature, minconf one short", height: synced - maturity + 1, coinbase: true,
			minconf: maturity + 1, eligible: false,
		},
	}
	backends := map[string]int32{"backend behind": synced - 2*maturity, "backend ahead": synced + 2*maturity}
	for _, test := range tests {
		for backend, tip := range backends {
			t.Run(test.name+", "+backend, func(t *testing.T) {
				t.Parallel()

				w, _ := testWallet(t)
				w.chainClient = &chainReadClient{tip: tip}
				setSyncedTip(t, w, synced)
				outPoint := addCredit(t, w, test.height, test.coinbase, 50_000)

				requireSelectionMatchesBalance(t, w, test.minconf)
				inputs, err := createTxInputs(t, w, 10_000, test.minconf)
				if !test.eligible {
					require.Empty(t, eligibleOutPoints(t, w, test.minconf))
					requireInsufficientFunds(t, err)
					return
				}
				require.Equal(t, []wire.OutPoint{outPoint}, eligibleOutPoints(t, w, test.minconf))
				require.NoError(t, err)
				require.Equal(t, []wire.OutPoint{outPoint}, inputs)
			})
		}
	}
}

// TestCreateTxMakesNoChainBackendCalls checks that creating and sending a transaction does not ask the chain backend
// for its tip or any other chain data, so that a slow backend cannot hold up a creation and, with it, a wallet lock.
func TestCreateTxMakesNoChainBackendCalls(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	const synced = 1000
	client := &chainReadClient{
		tip: synced,
		onChainRead: func(method string) {
			t.Errorf("creating a transaction called the chain backend's %s", method)
		},
	}
	client.backEnd = "pearld"
	w.chainClient = client
	setSyncedTip(t, w, synced)
	funding := addCredit(t, w, synced, false, 100_000)

	inputs, err := createTxInputs(t, w, 10_000, 1)
	require.NoError(t, err)
	require.Equal(t, []wire.OutPoint{funding}, inputs)

	tx, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 10_000)}, 0, 1, 1000)
	require.NoError(t, err)
	require.Equal(t, funding, tx.TxIn[0].PreviousOutPoint)
}

// TestCreateTxCountsFromCommittedSyncHeight checks that coin selection counts confirmations from the sync height of
// its own database transaction. A write transaction that advanced the sync height and then failed leaves the
// manager's in-memory height ahead of the database, and the outputs that transaction would have recorded are not in
// the database either.
func TestCreateTxCountsFromCommittedSyncHeight(t *testing.T) {
	t.Parallel()

	w, _ := testWallet(t)
	const (
		synced  = 1000
		minconf = 2
	)
	w.chainClient = &chainReadClient{tip: synced + 1}
	setSyncedTip(t, w, synced)
	addCredit(t, w, synced, false, 100_000)

	errAbort := errors.New("abort")
	next := waddrmgr.BlockStamp{Height: synced + 1, Hash: blockHashAt(synced + 1)}
	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		if err := w.Manager.SetSyncedTo(tx.ReadWriteBucket(waddrmgrNamespaceKey), &next); err != nil {
			return err
		}
		return errAbort
	})
	require.ErrorIs(t, err, errAbort)
	require.Equal(t, next.Height, w.Manager.SyncedTo().Height, "the failed write no longer leaves memory ahead")

	require.Empty(t, eligibleOutPoints(t, w, minconf))
	_, err = createTxInputs(t, w, 10_000, minconf)
	requireInsufficientFunds(t, err)
}
