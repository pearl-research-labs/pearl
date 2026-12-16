package wallet

import (
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

func recoveryTransaction(t *testing.T, addr btcutil.Address) *wire.MsgTx {
	t.Helper()
	script, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)
	return &wire.MsgTx{
		TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Index: 7}}},
		TxOut: []*wire.TxOut{wire.NewTxOut(100_000, script)},
	}
}

func recoveryPayment(t *testing.T, req *chain.FilterBlocksRequest, addr btcutil.Address) *chain.FilterBlocksResponse {
	t.Helper()
	tx := recoveryTransaction(t, addr)
	require.True(t, req.Matches(tx))
	return &chain.FilterBlocksResponse{Block: &wire.MsgBlock{Transactions: []*wire.MsgTx{tx}}}
}

func TestRecoveryAcrossAccountsAndWindow(t *testing.T) {
	w := testWallet(t)
	w.recoveryWindow = 3
	second, err := w.NextAccount("second")
	require.NoError(t, err)
	a, err := w.CurrentAddress(second)
	require.NoError(t, err)
	// The second account and the default account can both have index zero.
	// Put the output outside the initial window before the one expanding it.
	txs := []*wire.MsgTx{recoveryTransaction(t, a)}
	require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		for _, i := range []uint32{5, 3, 2, 0} {
			addr, err := w.Manager.ScopedKeyManager().DeriveFromKeyPath(tx.ReadBucket(waddrmgrNamespaceKey), waddrmgr.DerivationPath{Index: i})
			require.NoError(t, err)
			txs = append(txs, recoveryTransaction(t, addr.Address()))
		}
		return nil
	}))
	child := &wire.MsgTx{
		TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Hash: txs[1].TxHash()}}},
		TxOut: []*wire.TxOut{externalTaprootOutput(t, 50_000)},
	}
	recoverBlock(t, w, append(txs, child))
	for _, tx := range txs {
		require.NotNil(t, txDetails(t, w, tx.TxHash()))
	}
	require.NotNil(t, txDetails(t, w, child.TxHash()))
}

func TestRecoveryConfirmsPendingWithoutChange(t *testing.T) {
	w := testWallet(t)
	fundWallet(t, w, 100_000)
	tx := sendTo(t, w, 99_845, 1)
	require.Len(t, tx.TxOut, 1)
	height := w.SyncedTo().Height + 1
	recoverBlock(t, w, []*wire.MsgTx{tx})
	require.Equal(t, height, txDetails(t, w, tx.TxHash()).Block.Height)
}

func recoverBlock(t *testing.T, w *Wallet, txs []*wire.MsgTx) {
	t.Helper()
	start := w.SyncedTo()
	c := &filterScriptChainClient{prev: start.Hash, tip: start.Height + 2}
	c.filter = func(call int, req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
		// Filtering runs without the wallet's writer lock.
		require.NoError(t, walletdb.Update(w.db, func(walletdb.ReadWriteTx) error { return nil }))
		if call > 0 {
			return nil, nil
		}
		// Locking during the scan must not abort public address discovery.
		w.Lock()
		require.True(t, req.Matches(txs[0]))
		return &chain.FilterBlocksResponse{Block: &wire.MsgBlock{Transactions: txs}}, nil
	}
	require.NoError(t, w.recovery(c, testBirthdayStamp()))
	require.Equal(t, c.tip, w.SyncedTo().Height)
}

func TestRecoveryFindsOutOfOrderReceipts(t *testing.T) {
	for _, tc := range []struct {
		distance int32
		index    uint32
		received int64
	}{
		{1, 2, 200_000},
		{recoveryBatchSize, 2, 200_000},
		// Index four is only in the additional historical check. It
		// must neither trigger a rewind nor extend the real gap limit.
		{recoveryBatchSize, 4, 100_000},
	} {
		w := testWallet(t)
		w.recoveryWindow = 2
		var payments [2]*wire.MsgTx
		require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
			for i, index := range []uint32{tc.index, 1} {
				addr, err := w.Manager.ScopedKeyManager().DeriveFromKeyPath(
					tx.ReadBucket(waddrmgrNamespaceKey), waddrmgr.DerivationPath{Index: index},
				)
				require.NoError(t, err)
				payments[i] = recoveryTransaction(t, addr.Address())
				payments[i].TxIn[0].PreviousOutPoint.Index = index
			}
			return nil
		}))
		start := w.SyncedTo()
		first := start.Height + 1
		c := &filterScriptChainClient{prev: start.Hash, tip: first + tc.distance}
		c.filter = func(_ int, req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
			for i, b := range req.Blocks {
				for j, h := range []int32{first, c.tip} {
					if b.Height == h && req.Matches(payments[j]) {
						return &chain.FilterBlocksResponse{
							BatchIndex: uint32(i),
							Block:      &wire.MsgBlock{Transactions: []*wire.MsgTx{payments[j]}},
						}, nil
					}
				}
			}
			return nil, nil
		}
		require.NoError(t, w.recovery(c, &waddrmgr.BlockStamp{Height: first}))
		balance, err := w.CalculateAccountBalance(0, 1)
		require.NoError(t, err)
		require.EqualValues(t, tc.received, balance, "index %d paid %d blocks earlier", tc.index, tc.distance)
	}
}

func TestRecoveryRewindRestoresConfirmedSpenderWatch(t *testing.T) {
	w := testWallet(t)
	w.recoveryWindow = 2
	var txs [4]*wire.MsgTx
	require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		for i, index := range map[int]uint32{0: 0, 1: 3, 3: 2} {
			addr, err := w.Manager.ScopedKeyManager().DeriveFromKeyPath(
				tx.ReadBucket(waddrmgrNamespaceKey), waddrmgr.DerivationPath{Index: index},
			)
			require.NoError(t, err)
			txs[i] = recoveryTransaction(t, addr.Address())
			txs[i].TxIn[0].PreviousOutPoint.Index = index
		}
		return nil
	}))
	txs[2] = &wire.MsgTx{
		TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Hash: txs[0].TxHash()}}},
		TxOut: []*wire.TxOut{externalTaprootOutput(t, 99_000)},
	}
	start := w.SyncedTo()
	first := start.Height + 1
	c := &filterScriptChainClient{prev: start.Hash, tip: first + 2}
	c.filter = func(_ int, req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
		for i, b := range req.Blocks {
			tx := txs[b.Height-first]
			if req.Matches(tx) {
				return &chain.FilterBlocksResponse{
					BatchIndex: uint32(i),
					Block:      &wire.MsgBlock{Transactions: []*wire.MsgTx{tx}},
				}, nil
			}
		}
		return nil, nil
	}
	// The second sync starts with a fully spent credit. Discovering index
	// two exposes index three and rewinds across the no-change spend.
	for range 2 {
		require.NoError(t, w.recovery(c, &waddrmgr.BlockStamp{Height: first}))
		require.Equal(t, first+2, txDetails(t, w, txs[2].TxHash()).Block.Height)
		c.tip++
	}
	require.NotNil(t, txDetails(t, w, txs[1].TxHash()))
}

func TestRecoveryAmortizesHistoricalChecks(t *testing.T) {
	w := testWallet(t)
	scan, err := w.newRecoveryScan()
	require.NoError(t, err)
	require.NoError(t, scan.expand(w))
	branch := scan.branches[0]
	var checked int
	c := &filterScriptChainClient{}
	c.filter = func(_ int, req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
		checked += len(req.Blocks)
		return nil, nil
	}
	// Discover one new address per batch. The earlier part of the chain
	// need not be fetched again for every single address.
	const batches = 100
	for i := range int32(batches) {
		branch.next++
		branch.lookahead = branch.lookahead[1:]
		scan.added = make(map[string]struct{})
		require.NoError(t, scan.expand(w))
		target, err := scan.replayTarget(w, c, 1, i*recoveryBatchSize)
		require.NoError(t, err)
		require.Nil(t, target)
		branch.stored = branch.next
	}
	require.LessOrEqual(t, checked, batches*recoveryBatchSize)
	t.Logf("checked %d historical filters", checked)
}
