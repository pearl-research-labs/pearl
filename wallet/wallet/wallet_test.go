package wallet

import (
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/sync/errgroup"
)

// TestLocateBirthdayBlock ensures we can properly map a block in the chain to a
// timestamp.
func TestLocateBirthdayBlock(t *testing.T) {
	t.Parallel()

	// We'll use test chains of 30 blocks with a duration between two
	// consecutive blocks being slightly greater than the largest margin
	// allowed by locateBirthdayBlock. Doing so lets us test the method more
	// effectively as there is only one block within the chain that can map
	// to a timestamp (this does not apply to the first and last blocks,
	// which can map to many timestamps beyond either end of chain).
	const (
		numBlocks     = 30
		blockInterval = birthdayBlockDelta + 1
	)

	genesisTimestamp := chainParams.GenesisBlock.BlockHeader().Timestamp

	testCases := []struct {
		name           string
		birthday       time.Time
		birthdayHeight int32
	}{
		{
			name:           "left-right-left-left",
			birthday:       genesisTimestamp.Add(8 * blockInterval),
			birthdayHeight: 8,
		},
		{
			name:           "right-right-right-left",
			birthday:       genesisTimestamp.Add(27 * blockInterval),
			birthdayHeight: 27,
		},
		{
			name:           "before start height",
			birthday:       genesisTimestamp.Add(-blockInterval),
			birthdayHeight: 0,
		},
		{
			name:           "start height",
			birthday:       genesisTimestamp,
			birthdayHeight: 0,
		},
		{
			name:           "end height",
			birthday:       genesisTimestamp.Add(numBlocks * blockInterval),
			birthdayHeight: numBlocks - 1,
		},
		{
			name:           "after end height",
			birthday:       genesisTimestamp.Add(2 * numBlocks * blockInterval),
			birthdayHeight: numBlocks - 1,
		},
	}

	chainConn := createMockChainConn(chainParams.GenesisBlock, numBlocks, blockInterval)
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			birthdayBlock, err := locateBirthdayBlock(chainConn, testCase.birthday)
			require.NoError(t, err)
			require.Equal(t, testCase.birthdayHeight, birthdayBlock.Height)
		})
	}
}

// TestCalcConf tests that confirmations are counted from the transaction's block up to the best block, and that an
// unmined transaction or one in a block above the best block has none.
func TestCalcConf(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string

		// Block height where transaction is mined (-1 for unmined).
		txBlockHeight int32

		// Current wallet sync height.
		currentHeight int32

		// Expected confirmations.
		expectedConfirmations int32
	}{
		{
			name:                  "unconfirmed tx",
			txBlockHeight:         -1,
			currentHeight:         100,
			expectedConfirmations: 0,
		},
		{
			name:                  "tx with 1 confirmation",
			txBlockHeight:         100,
			currentHeight:         100,
			expectedConfirmations: 1,
		},
		{
			name:                  "tx with 3 confirmations",
			txBlockHeight:         8,
			currentHeight:         10,
			expectedConfirmations: 3,
		},
		{
			name:                  "old tx with many confirmations",
			txBlockHeight:         1,
			currentHeight:         1000,
			expectedConfirmations: 1000,
		},
		{
			name:                  "tx in future block",
			txBlockHeight:         105,
			currentHeight:         100,
			expectedConfirmations: 0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			require.Equal(t, tt.expectedConfirmations, calcConf(tt.txBlockHeight, tt.currentHeight))
		})
	}
}

// TestDuplicateAddressDerivation tests that duplicate addresses are not
// derived when multiple goroutines are concurrently requesting new addresses.
func TestDuplicateAddressDerivation(t *testing.T) {
	w := testWallet(t)

	var (
		m           sync.Mutex
		globalAddrs = make(map[string]btcutil.Address)
	)

	for o := 0; o < 10; o++ {
		var eg errgroup.Group

		for n := 0; n < 10; n++ {
			eg.Go(func() error {
				addrs := make([]btcutil.Address, 10)
				for i := range addrs {
					addr, err := w.NewAddress(0)
					if err != nil {
						return err
					}

					addrs[i] = addr
				}

				m.Lock()
				defer m.Unlock()

				for idx := range addrs {
					addrStr := addrs[idx].String()
					if a, ok := globalAddrs[addrStr]; ok {
						return fmt.Errorf("duplicate address: already have %v, want to add %v", a, addrs[idx])
					}

					globalAddrs[addrStr] = addrs[idx]
				}

				return nil
			})
		}

		require.NoError(t, eg.Wait())
	}
}

func TestGetTransaction(t *testing.T) {
	w := testWallet(t)
	setSyncedTip(t, w, 60)
	mined := addCredit(t, w, 50, false, 1_000)
	pending := addCredit(t, w, unmined, false, 2_000)

	receive, err := w.GetTransaction(&mined.Hash)
	require.NoError(t, err)
	require.NotNil(t, receive)
	assert.Equal(t, mined.Hash.String(), receive.TxID)
	assert.EqualValues(t, 1_000, receive.AmountGrains)
	assert.EqualValues(t, 11, receive.Confirmations)
	assert.Equal(t, blockHashAt(50).String(), receive.BlockHash)
	assert.EqualValues(t, 1387737310, receive.BlockTime)

	receive, err = w.GetTransaction(&pending.Hash)
	require.NoError(t, err)
	require.NotNil(t, receive)
	assert.Equal(t, pending.Hash.String(), receive.TxID)
	assert.EqualValues(t, 2_000, receive.AmountGrains)
	assert.Zero(t, receive.Confirmations)
	assert.Empty(t, receive.BlockHash)
	assert.Zero(t, receive.BlockTime)

	unknown, err := w.GetTransaction(&chainhash.Hash{})
	require.NoError(t, err)
	require.Nil(t, unknown)
}

func TestLargePaymentHistoryInGrains(t *testing.T) {
	const amount int64 = 7_010_000_000_000_005
	w := testWallet(t)
	fundWallet(t, w, amount+10_000)
	id := sendTo(t, w, amount, 1).TxHash()
	result, err := w.GetTransaction(&id)
	require.NoError(t, err)
	require.Equal(t, -amount, result.AmountGrains)
	require.EqualValues(t, -154, result.FeeGrains)
	require.Len(t, result.Details, 1)
	require.Equal(t, -amount, result.Details[0].AmountGrains)
	list, err := w.ListAllTransactions()
	require.NoError(t, err)
	require.NotEmpty(t, list)
	require.Equal(t, -amount, list[0].AmountGrains)
	require.Equal(t, result.FeeGrains, list[0].FeeGrains)
}

// TestListTransactions pins the listing rules and paging. Callers page by the transactions they were shown, so a
// transaction listing several entries or none must not shift what from and count select.
func TestListTransactions(t *testing.T) {
	w := testWallet(t)

	var receives []string
	for i := range 3 {
		receives = append(receives, fundWallet(t, w, 100_000+int64(i)).Hash.String())
	}

	changeAddr, err := testChangeAddress(w, 0)
	require.NoError(t, err)
	changeScript, err := txscript.PayToAddrScript(changeAddr)
	require.NoError(t, err)
	changePayment := &wire.MsgTx{TxIn: []*wire.TxIn{{}}, TxOut: []*wire.TxOut{wire.NewTxOut(50_000, changeScript)}}
	rec, err := wtxmgr.NewTxRecordFromMsgTx(changePayment, time.Now())
	require.NoError(t, err)
	block := &wtxmgr.BlockMeta{
		Block: wtxmgr.Block{Hash: *testBlockHash, Height: testBlockHeight},
		Time:  time.Unix(1387737310, 0),
	}
	require.NoError(t, walletdb.Update(w.db, func(dbtx walletdb.ReadWriteTx) error {
		_, err := w.addRelevantTx(dbtx, rec, block, nil)
		return err
	}))

	twoOutputs, err := w.SendOutputs(
		[]*wire.TxOut{externalTaprootOutput(t, 20_000), externalTaprootOutput(t, 10_000)}, 0, 1, 1000,
	)
	require.NoError(t, err)
	oneOutput := sendTo(t, w, 30_000, 1)
	consolidation, err := w.SendOutputs(
		[]*wire.TxOut{wire.NewTxOut(20_000, changeScript)}, 0, 1, 1000,
	)
	require.NoError(t, err)

	all, err := w.ListTransactions(0, 100)
	require.NoError(t, err)
	txids := listedTxids(all)
	require.Len(t, txids, 7)
	assert.ElementsMatch(t, []string{
		twoOutputs.TxHash().String(), oneOutput.TxHash().String(), consolidation.TxHash().String(),
	}, txids[:3],
		"unmined first")
	assert.Equal(t, []string{changePayment.TxHash().String(), receives[2], receives[1], receives[0]}, txids[3:],
		"then mined, newest first")

	t.Run("entries", func(t *testing.T) {
		categories := make(map[string][]string)
		feeRows := 0
		for _, entry := range all {
			categories[entry.TxID] = append(categories[entry.TxID], entry.Category)
			if entry.TxID == twoOutputs.TxHash().String() && entry.Fee != nil {
				assert.Negative(t, *entry.Fee)
				feeRows++
			}
		}
		assert.Equal(t, 1, feeRows, "charge a shared fee only once")
		assert.Equal(t, []string{"receive"}, categories[changePayment.TxHash().String()])
		assert.Equal(t, []string{"send", "send"}, categories[twoOutputs.TxHash().String()])
		assert.Equal(t, []string{"send"}, categories[oneOutput.TxHash().String()])
		assert.Equal(t, []string{"send"}, categories[consolidation.TxHash().String()])
		id := consolidation.TxHash()
		details, err := w.TransactionDetails(&id, true)
		require.NoError(t, err)
		require.Len(t, details.Details, 1)
		require.Zero(t, details.Details[0].Amount)
		require.Negative(t, details.Fee)
		require.Equal(t, details.Fee, *details.Details[0].Fee)
		for _, txid := range receives {
			assert.Equal(t, []string{"receive"}, categories[txid], "spent receive %s", txid)
		}
	})

	t.Run("count", func(t *testing.T) {
		for count := 1; count <= len(txids)+1; count++ {
			page, err := w.ListTransactions(0, count)
			require.NoError(t, err)
			assert.Len(t, listedTxids(page), min(count, len(txids)), "count %d", count)
		}
	})

	t.Run("paging", func(t *testing.T) {
		for size := 1; size <= len(txids); size++ {
			var paged []string
			for from := 0; from < len(txids); from += size {
				page, err := w.ListTransactions(from, size)
				require.NoError(t, err)
				paged = append(paged, listedTxids(page)...)
			}
			assert.Equal(t, txids, paged, "pages of %d", size)
		}
	})
}

// listedTxids compacts consecutive repeats only, since a transaction's entries arrive together.
func listedTxids(entries []btcjson.ListTransactionsResult) []string {
	var txids []string
	for _, entry := range entries {
		txids = append(txids, entry.TxID)
	}
	return slices.Compact(txids)
}

// testChangeAddress derives an internal address without making a payment.
func testChangeAddress(w *Wallet, account uint32) (btcutil.Address, error) {
	var addr btcutil.Address
	err := walletdb.Update(w.db, func(tx walletdb.ReadWriteTx) error {
		var err error
		addr, err = w.newChangeAddress(tx.ReadWriteBucket(waddrmgrNamespaceKey), account)
		return err
	})
	return addr, err
}
