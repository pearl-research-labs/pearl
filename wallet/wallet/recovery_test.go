package wallet

import (
	"encoding/hex"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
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
	a, err := receiveAddress(w, second)
	require.NoError(t, err)
	// The second account and the default account can both have index zero.
	// Put the output outside the initial window before the one expanding it.
	txs := []*wire.MsgTx{recoveryTransaction(t, a)}
	require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		for _, i := range []uint32{5, 3, 2, 0} {
			addr, err := w.Manager.ScopedKeyManager().DeriveFromKeyPath(
				tx.ReadBucket(waddrmgrNamespaceKey), waddrmgr.DerivationPath{Index: i},
			)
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

func TestRestoreSecondAccountBeforeFirstScan(t *testing.T) {
	seed := make([]byte, 32)
	pub, priv := []byte("public"), []byte("private")
	newLoader := func() *Loader {
		loader := NewLoader(&chaincfg.TestNetParams, t.TempDir(), defaultDBTimeout)
		t.Cleanup(func() { _ = loader.UnloadWallet() })
		return loader
	}
	original, err := newLoader().CreateNewWallet(pub, priv, seed, time.Unix(0, 0))
	require.NoError(t, err)
	original.chainClient = &mockChainClient{}
	require.NoError(t, original.Unlock(priv, 0))
	id, err := original.NextAccount("savings")
	require.NoError(t, err)
	addr, err := original.NewAddress(id)
	require.NoError(t, err)
	loader := newLoader()
	w, err := loader.CreateWithAccounts(pub, priv, seed, time.Unix(0, 0), 2)
	require.NoError(t, err)
	require.True(t, w.Locked())
	w.recoveryWindow = 3
	recoverBlock(t, w, []*wire.MsgTx{recoveryTransaction(t, addr)})
	require.NoError(t, loader.UnloadWallet())
	w, err = loader.OpenExistingWallet(pub)
	require.NoError(t, err)
	name, err := w.AccountName(id)
	require.NoError(t, err)
	require.Equal(t, "account-1", name)
	balance, err := w.CalculateAccountBalance(id, 1)
	require.NoError(t, err)
	require.Equal(t, btcutil.Amount(100000), balance)
	require.NoError(t, w.Unlock(priv, 0))
	next, err := w.NextAccount("third")
	require.NoError(t, err)
	require.Equal(t, uint32(2), next)
}

// TestRestoreFindsEveryAccount restores the seed of the v1.1.5 simnet wallet, whose accounts 0 to 2 hold funds, from
// a block that pays the first external address of each account a different amount. A restore with an account count of
// three finds each payment in its own account. A restore with a count of one finds only the default account's payment:
// recovery scans only the accounts the restore created, and a seed does not record how many accounts there were.
// That is today's documented limit, and the count-of-one case pins it.
func TestRestoreFindsEveryAccount(t *testing.T) {
	scope := waddrmgr.TaprootScope(&chaincfg.SimNetParams)
	seed, err := hex.DecodeString(v115Seed)
	require.NoError(t, err)

	amounts := []btcutil.Amount{100_000, 200_000, 300_000}
	payments := make([]*wire.MsgTx, len(amounts))
	for account, amount := range amounts {
		addr := deriveV115Addr(t, scope, uint32(account), waddrmgr.ExternalBranch, 0)
		script, err := txscript.PayToAddrScript(addr)
		require.NoError(t, err)
		payments[account] = &wire.MsgTx{
			TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Index: uint32(account)}}},
			TxOut: []*wire.TxOut{wire.NewTxOut(int64(amount), script)},
		}
	}

	tests := []struct {
		name  string
		count uint32
		want  []AccountBalanceResult
	}{
		{"three accounts", 3, []AccountBalanceResult{
			{AccountNumber: 0, AccountName: "default", AccountBalance: amounts[0]},
			{AccountNumber: 1, AccountName: "account-1", AccountBalance: amounts[1]},
			{AccountNumber: 2, AccountName: "account-2", AccountBalance: amounts[2]},
		}},
		// A count above the number of used accounts finds the same funds and leaves the extra accounts empty.
		{"more accounts than used", 5, []AccountBalanceResult{
			{AccountNumber: 0, AccountName: "default", AccountBalance: amounts[0]},
			{AccountNumber: 1, AccountName: "account-1", AccountBalance: amounts[1]},
			{AccountNumber: 2, AccountName: "account-2", AccountBalance: amounts[2]},
			{AccountNumber: 3, AccountName: "account-3"},
			{AccountNumber: 4, AccountName: "account-4"},
		}},
		{"default account only", 1, []AccountBalanceResult{
			{AccountNumber: 0, AccountName: "default", AccountBalance: amounts[0]},
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			loader := NewLoader(&chaincfg.SimNetParams, t.TempDir(), defaultDBTimeout)
			t.Cleanup(func() { _ = loader.UnloadWallet() })
			w, err := loader.CreateWithAccounts([]byte("public"), []byte("private"), seed, time.Unix(0, 0), tt.count)
			require.NoError(t, err)
			w.recoveryWindow = 3
			recoverBlock(t, w, payments)

			balances, err := w.AccountBalances(1)
			require.NoError(t, err)
			require.Equal(t, tt.want, balances)
			var sum btcutil.Amount
			for _, balance := range tt.want {
				sum += balance.AccountBalance
			}
			total, err := w.CalculateBalance(1)
			require.NoError(t, err)
			require.Equal(t, sum, total)
			for account, payment := range payments {
				found := txDetails(t, w, payment.TxHash()) != nil
				require.Equal(t, account < int(tt.count), found, "payment to account %d", account)
			}
		})
	}
}

func TestRecoveryTracksSpendsBeforeLookaheadExpands(t *testing.T) {
	w := testWallet(t)
	w.recoveryWindow = 2
	var scripts [5][]byte
	require.NoError(t, walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		for i := range scripts {
			ma, err := w.Manager.ScopedKeyManager().DeriveFromKeyPath(
				tx.ReadBucket(waddrmgrNamespaceKey), waddrmgr.DerivationPath{Index: uint32(i)},
			)
			require.NoError(t, err)
			scripts[i], err = txscript.PayToAddrScript(ma.Address())
			require.NoError(t, err)
		}
		return nil
	}))
	pay := func(i, j int) *wire.MsgTx {
		return &wire.MsgTx{TxIn: []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Index: uint32(j)}}},
			TxOut: []*wire.TxOut{wire.NewTxOut(100_000, scripts[i]), wire.NewTxOut(50_000, scripts[j])}}
	}
	first := pay(0, 3)
	spend := &wire.MsgTx{
		TxIn:  []*wire.TxIn{{PreviousOutPoint: wire.OutPoint{Hash: first.TxHash(), Index: 1}}},
		TxOut: []*wire.TxOut{externalTaprootOutput(t, 49_000)},
	}
	txs := []*wire.MsgTx{first, spend, pay(2, 4)}
	start := w.SyncedTo()
	c := &filterScriptChainClient{prev: start.Hash, tip: start.Height + 3}
	c.filter = func(_ int, req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
		for i, block := range req.Blocks {
			tx := txs[block.Height-start.Height-1]
			if req.Matches(tx) {
				return &chain.FilterBlocksResponse{
					BatchIndex: uint32(i),
					Block:      &wire.MsgBlock{Transactions: []*wire.MsgTx{tx}},
				}, nil
			}
		}
		return nil, nil
	}
	require.NoError(t, w.recovery(c, &start))
	balance, err := w.CalculateAccountBalance(0, 1)
	require.NoError(t, err)
	require.EqualValues(t, 250_000, balance)
	require.NotNil(t, txDetails(t, w, spend.TxHash()))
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
