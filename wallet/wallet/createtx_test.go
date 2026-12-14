// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"fmt"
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
	"github.com/stretchr/testify/assert"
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

// addUtxo records incomingTx in the wallet as mined at testBlockHeight, with every output a credit.
func addUtxo(t *testing.T, w *Wallet, incomingTx *wire.MsgTx) {
	t.Helper()

	rec, err := wtxmgr.NewTxRecordFromMsgTx(incomingTx, time.Now())
	require.NoError(t, err)
	block := &wtxmgr.BlockMeta{
		Block: wtxmgr.Block{Hash: *testBlockHash, Height: testBlockHeight},
		Time:  time.Unix(1387737310, 0),
	}
	require.NoError(t, walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(wtxmgrNamespaceKey)
		if err := w.TxStore.InsertTx(ns, rec, block); err != nil {
			return err
		}
		for i := range incomingTx.TxOut {
			if err := w.TxStore.AddCredit(ns, rec, block, uint32(i), false); err != nil {
				return err
			}
		}
		syncToBlock(t, w, tx, block)
		return nil
	}))
}

// TestCreateTxSpendsLargestFirst checks that coin selection spends the largest eligible outputs first, so a send that
// one output covers spends only the largest one and a send that needs two spends the two largest, and that change
// goes to a BIP0086 internal address of the same account.
func TestCreateTxSpendsLargestFirst(t *testing.T) {
	t.Parallel()

	w := testWallet(t)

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
			tx, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, test.amount)}, 0, 1, 1000)
			require.NoError(t, err)

			inputs := make([]wire.OutPoint, 0, len(tx.Tx.TxIn))
			for _, txIn := range tx.Tx.TxIn {
				inputs = append(inputs, txIn.PreviousOutPoint)
			}
			require.Equal(t, test.inputs, inputs)
			total, err := txauthor.SumOutputValues(tx.Tx.TxOut)
			require.NoError(t, err)
			require.Equal(t, blockchain.GetTransactionVsize(btcutil.NewTx(tx.Tx)), int64(tx.TotalInput-total))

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
			scope, _ := changeInfo.DerivationInfo()
			require.Equal(t, waddrmgr.TaprootScope(w.ChainParams()), scope)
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

func (c *chainReadClient) SyncProgress() (*chain.SyncProgress, error) {
	return &chain.SyncProgress{
		HeaderHeight: c.tip, FilterHeaderHeight: c.tip, BestPeerHeight: c.tip, Connections: 1, RelayPeers: 1, Current: true, TipHash: blockHashAt(c.tip),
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

func eligibleOutputs(t *testing.T, w *Wallet, account uint32, minconf int32) []*ownedOutput {
	t.Helper()
	view, err := w.spendSnapshot()
	require.NoError(t, err)
	outputs, err := w.candidates(view, account, minconf)
	require.NoError(t, err)
	return outputs
}

// createTxInputs creates a transaction paying amount from account 0 with minconf confirmations and returns the
// outputs it spends.
func createTxInputs(t *testing.T, w *Wallet, amount int64, minconf int32) ([]wire.OutPoint, error) {
	t.Helper()

	tx, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, amount)}, 0, minconf, 1000)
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

// The backend can be ahead during sync or behind after a disconnect.
// Only the wallet's committed tip determines input eligibility.
func TestCreateTxConfirmationBoundaries(t *testing.T) {
	t.Parallel()
	const synced = 1000
	maturity := int32(chaincfg.TestNetParams.CoinbaseMaturity)
	for name, tip := range map[string]int32{"backend behind": synced - 2*maturity, "backend ahead": synced + 2*maturity} {
		t.Run(name, func(t *testing.T) {
			w := testWallet(t)
			w.chainClient = &chainReadClient{tip: tip}
			setSyncedTip(t, w, synced)
			confirmed := addCredit(t, w, synced-5, false, 30_000)
			recent := addCredit(t, w, synced-4, false, 80_000)
			mature := addCredit(t, w, synced-maturity+1, true, 40_000)
			addCredit(t, w, synced-maturity+2, true, 100_000)
			addCredit(t, w, unmined, false, 200_000)

			// At six confirmations only the exact-boundary coins qualify.
			inputs, err := createTxInputs(t, w, 60_000, 6)
			require.NoError(t, err)
			require.ElementsMatch(t, []wire.OutPoint{confirmed, mature}, inputs)
			_, err = createTxInputs(t, w, 80_000, 6)
			require.ErrorIs(t, err, txauthor.ErrInsufficientFunds)
			_, err = createTxInputs(t, w, 10_000, maturity+1)
			require.ErrorIs(t, err, txauthor.ErrInsufficientFunds)

			// Neither an incoming unconfirmed payment nor a reward one
			// block short of maturity can fund even a minconf=0 payment.
			for _, minconf := range []int32{0, 1} {
				inputs, err = createTxInputs(t, w, 140_000, minconf)
				require.NoError(t, err)
				require.ElementsMatch(t, []wire.OutPoint{confirmed, recent, mature}, inputs)
				_, err = createTxInputs(t, w, 160_000, minconf)
				require.ErrorIs(t, err, txauthor.ErrInsufficientFunds)
			}
		})
	}
}

func TestCreateTxRejectsNegativeMinConf(t *testing.T) {
	w := testWallet(t)
	setSyncedTip(t, w, 100)
	addCredit(t, w, 100, false, 50_000)
	_, err := createTxInputs(t, w, 10_000, 0)
	require.NoError(t, err)
	_, err = createTxInputs(t, w, 10_000, -1)
	require.Error(t, err)
	require.NotErrorIs(t, err, txauthor.ErrInsufficientFunds)
}

// TestCreateTxMakesNoChainBackendCalls checks that creating and sending a transaction does not ask the chain backend
// for its tip or any other chain data, so that a slow backend cannot hold up a creation and, with it, a wallet lock.
func TestCreateTxMakesNoChainBackendCalls(t *testing.T) {
	t.Parallel()

	w := testWallet(t)
	const synced = 1000
	client := &chainReadClient{
		tip: synced,
		onChainRead: func(method string) {
			assert.Fail(t, "creating a transaction called the chain backend", method)
		},
	}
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
// its own database transaction. A committed transaction that lowers the sync height, as one that disconnects a block
// does, leaves the manager's in-memory height ahead of the database until its commit callbacks run.
func TestCreateTxCountsFromCommittedSyncHeight(t *testing.T) {
	t.Parallel()

	w := testWallet(t)
	const (
		synced  = 1000
		minconf = 2
	)
	w.chainClient = &chainReadClient{tip: synced + 1}
	setSyncedTip(t, w, synced)
	addCredit(t, w, synced, false, 100_000)

	stamp := w.Manager.SyncedTo()
	setSyncedTip(t, w, synced+1)
	setSyncedToHeld(t, w, stamp)
	require.Equal(t, int32(synced+1), w.Manager.SyncedTo().Height, "memory is ahead of the database")

	_, err := createTxInputs(t, w, 10_000, minconf)
	require.ErrorIs(t, err, txauthor.ErrInsufficientFunds)
}

func TestExactPaymentConsumesNoChangeAddress(t *testing.T) {
	w := testWallet(t)
	w.chainClient = &scriptedChainClient{}
	fundWallet(t, w, 100_000)
	before := internalKeyCount(t, w)
	tx, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 99_889)}, 0, 1, 1000)
	require.NoError(t, err)
	require.Len(t, tx.Tx.TxOut, 1)
	require.Equal(t, blockchain.GetTransactionVsize(btcutil.NewTx(tx.Tx)), int64(tx.TotalInput)-tx.Tx.TxOut[0].Value)
	require.Equal(t, before, internalKeyCount(t, w))
}

// createTx prepares a signed proposal without submitting it to a peer.
func (w *Wallet) createTx(outputs []*wire.TxOut, account uint32, minconf int32, rate btcutil.Amount) (*txauthor.AuthoredTx, error) {
	var tx *txauthor.AuthoredTx
	err := w.withUnlocked(func() error {
		plan, err := w.planPayment(outputs, account, minconf, rate, false)
		if err != nil {
			return err
		}
		if err := w.signPayment(plan, account); err != nil {
			return err
		}
		tx = plan.authored
		return nil
	})
	if err != nil {
		return nil, err
	}
	return tx, nil
}
