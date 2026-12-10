package wallet

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/btcsuite/btclog"
	"github.com/btcsuite/websocket"
	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/rpcclient"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	neutrino "github.com/pearl-research-labs/pearl/spv"
	"github.com/pearl-research-labs/pearl/spv/pushtx"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// scriptedChainClient is the plain mock backend with a scripted broadcast verdict and backend name.
type scriptedChainClient struct {
	mockChainClient

	send     func(*wire.MsgTx) error
	notify   func([]btcutil.Address) error
	progress func() (*chain.SyncProgress, error)
	backEnd  string
}

var _ chain.Interface = (*scriptedChainClient)(nil)

func (c *scriptedChainClient) SendRawTransaction(tx *wire.MsgTx) (*chainhash.Hash, error) {
	if c.send != nil {
		if err := c.send(tx); err != nil {
			return nil, err
		}
	}
	hash := tx.TxHash()
	return &hash, nil
}

func (c *scriptedChainClient) BackEnd() string {
	if c.backEnd != "" {
		return c.backEnd
	}
	return c.mockChainClient.BackEnd()
}

func (c *scriptedChainClient) NotifyReceived(addrs []btcutil.Address) error {
	if c.notify != nil {
		return c.notify(addrs)
	}
	return c.mockChainClient.NotifyReceived(addrs)
}

func (c *scriptedChainClient) SyncProgress() (*chain.SyncProgress, error) {
	if c.progress != nil {
		return c.progress()
	}
	return &chain.SyncProgress{Connections: 1}, nil
}

// neutrinoSendClient routes broadcast and sync progress through a real Neutrino client. The other backend calls stay
// mocked so that NotifyReceived never starts a rescan, which would wait on peers this harness does not have.
type neutrinoSendClient struct {
	mockChainClient

	neutrino *chain.NeutrinoClient
}

var _ chain.Interface = (*neutrinoSendClient)(nil)

func (c *neutrinoSendClient) SendRawTransaction(tx *wire.MsgTx) (*chainhash.Hash, error) {
	return c.neutrino.SendRawTransaction(tx)
}

func (c *neutrinoSendClient) BackEnd() string {
	return "neutrino"
}

func (c *neutrinoSendClient) SyncProgress() (*chain.SyncProgress, error) {
	return c.neutrino.SyncProgress()
}

// pearldReject returns the error pearld's sendrawtransaction answers for a mempool rejection with text desc, as
// handleSendRawTransaction in node/rpcserver.go builds it.
func pearldReject(code btcjson.RPCErrorCode, desc string) *btcjson.RPCError {
	return &btcjson.RPCError{Code: code, Message: "TX rejected: " + desc}
}

// pearld's sendrawtransaction errors, with the texts of node/mempool and node/blockchain.
var (
	pearldInMempool = pearldReject(btcjson.ErrRPCTxRejected,
		"already have transaction in mempool "+chainhash.Hash{0xaa}.String())
	pearldConfirmed = pearldReject(btcjson.ErrRPCTxAlreadyInChain, "transaction already exists in blockchain")

	// pearldDatabaseAssertion is the corrupt UTXO database assertion of dbFetchUtxoEntry, which is not a rule error.
	pearldDatabaseAssertion = pearldReject(btcjson.ErrRPCTxError,
		"assertion failed: database contains entry for spent tx output "+chainhash.Hash{0xbb}.String()+":1")
	pearldDoubleSpend = pearldReject(btcjson.ErrRPCTxRejected, "output already spent in mempool: output="+
		chainhash.Hash{0xbb}.String()+":1, tx="+chainhash.Hash{0xcc}.String())
)

// pearldSendError returns the error the pearld backend returns when pearld answers sendrawtransaction with reply. It
// sends through a real chain.RPCClient connected to a local fake of pearld.
func pearldSendError(t *testing.T, reply *btcjson.RPCError) error {
	t.Helper()

	client := connectFakePearld(t, reply)
	_, err := client.SendRawTransaction(wire.NewMsgTx(wire.TxVersion))
	require.Error(t, err)
	return err
}

// connectFakePearld returns a real chain.RPCClient connected to a local fake of pearld that answers sendrawtransaction
// with reply.
func connectFakePearld(t *testing.T, reply *btcjson.RPCError) *chain.RPCClient {
	t.Helper()

	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		var request btcjson.Request
		if err := conn.ReadJSON(&request); err != nil || request.Method != "sendrawtransaction" {
			return
		}
		_ = conn.WriteJSON(btcjson.Response{ID: &request.ID, Error: reply})
	}))
	t.Cleanup(server.Close)

	client, err := chain.NewRPCClient(&chaincfg.SimNetParams, strings.TrimPrefix(server.URL, "http://"), "user",
		"pass", nil, true)
	require.NoError(t, err)
	require.NoError(t, client.Connect(1))
	t.Cleanup(client.Stop)
	return client
}

// verdictChainService is an SPV chain service whose broadcasts all end in err. Only SendTransaction is implemented.
type verdictChainService struct {
	chain.NeutrinoChainService

	err error
}

func (s verdictChainService) SendTransaction(*wire.MsgTx) error {
	return s.err
}

// spvSendError returns the error the SPV backend returns when its chain service's broadcast ends in verdict.
func spvSendError(t *testing.T, verdict error) error {
	t.Helper()

	nc := &chain.NeutrinoClient{CS: verdictChainService{err: verdict}}
	_, err := nc.SendRawTransaction(wire.NewMsgTx(wire.TxVersion))
	require.Error(t, err)
	return err
}

// spvPeerReject returns the error the SPV backend returns when every peer that requested the transaction sent a
// reject message with code and reason, the way a pearld peer does.
func spvPeerReject(t *testing.T, code wire.RejectCode, reason string) error {
	t.Helper()

	msg := wire.NewMsgReject(wire.CmdTx, code, reason)
	return spvSendError(t, pushtx.ParseBroadcastError(msg, "10.0.0.1:44108"))
}

// spvNotRelayed returns the error the SPV backend returns when no peer requested the transaction.
func spvNotRelayed(t *testing.T) error {
	t.Helper()

	return spvSendError(t, &pushtx.BroadcastError{
		Code: pushtx.NotRelayed, Reason: "none of 3 connected peers requested transaction",
	})
}

// spvInvalid returns the error the SPV backend returns when every requesting peer found the transaction invalid.
func spvInvalid(t *testing.T) error {
	t.Helper()

	return spvPeerReject(t, wire.RejectNonstandard, "transaction has no witness data")
}

// fundWallet credits the wallet with one confirmed taproot output and returns its outpoint.
func fundWallet(t *testing.T, w *Wallet, value int64) wire.OutPoint {
	t.Helper()

	addr, err := w.CurrentAddress(0)
	require.NoError(t, err)
	pkScript, err := txscript.PayToAddrScript(addr)
	require.NoError(t, err)

	fundingTx := &wire.MsgTx{
		TxIn:  []*wire.TxIn{{}},
		TxOut: []*wire.TxOut{wire.NewTxOut(value, pkScript)},
	}
	addUtxo(t, w, fundingTx)

	return wire.OutPoint{Hash: fundingTx.TxHash(), Index: 0}
}

// externalTaprootOutput pays a key the wallet does not own.
func externalTaprootOutput(t *testing.T, value int64) *wire.TxOut {
	t.Helper()

	privKey, err := btcec.NewPrivateKey()
	require.NoError(t, err)
	pkScript, err := txscript.PayToTaprootScript(txscript.ComputeTaprootKeyNoScript(privKey.PubKey()))
	require.NoError(t, err)

	return wire.NewTxOut(value, pkScript)
}

// sendTo spends from the wallet to an external output. minconf 0 lets a second call chain onto the first one's
// unconfirmed change.
func sendTo(t *testing.T, w *Wallet, value int64, minconf int32) *wire.MsgTx {
	t.Helper()

	tx, err := w.SendOutputs(
		[]*wire.TxOut{externalTaprootOutput(t, value)}, 0, minconf, 1000,
	)
	require.NoError(t, err)
	return tx
}

// walletTxState reads the unmined transactions and unspent outputs straight from the transaction store.
func walletTxState(t *testing.T, w *Wallet) ([]*wire.MsgTx, []wtxmgr.Credit) {
	t.Helper()

	var (
		unmined []*wire.MsgTx
		unspent []wtxmgr.Credit
	)
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(wtxmgrNamespaceKey)
		var err error
		unmined, err = w.TxStore.UnminedTxs(ns)
		if err != nil {
			return err
		}
		unspent, err = w.TxStore.UnspentOutputs(ns)
		return err
	})
	require.NoError(t, err)

	return unmined, unspent
}

func hasOutPoint(credits []wtxmgr.Credit, op wire.OutPoint) bool {
	return slices.ContainsFunc(credits, func(credit wtxmgr.Credit) bool {
		return credit.OutPoint == op
	})
}

// TestGhostPendingSendRegression covers the Desktop "ghost pending" send: a peerless SPV backend must fail before
// signing and leave no pending record.
func TestGhostPendingSendRegression(t *testing.T) {
	w, cleanup := testWalletWithParams(t, &chaincfg.SimNetParams)
	t.Cleanup(cleanup)

	// Simnet is a dev network, so the chain service never DNS-seeds and stays peerless.
	dir := t.TempDir()
	db, err := walletdb.Create("bdb", filepath.Join(dir, "neutrino.db"), true, defaultDBTimeout, false)
	require.NoError(t, err)
	t.Cleanup(func() { assert.NoError(t, db.Close()) })

	cs, err := neutrino.NewChainService(neutrino.Config{
		DataDir: dir, Database: db, ChainParams: chaincfg.SimNetParams,
	})
	require.NoError(t, err)
	require.NoError(t, cs.Start(context.Background()))
	t.Cleanup(func() { assert.NoError(t, cs.Stop()) })

	w.chainClient = &neutrinoSendClient{neutrino: chain.NewNeutrinoClient(&chaincfg.SimNetParams, cs)}
	funding := fundWallet(t, w, 100_000)

	tx, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000)
	require.ErrorIs(t, err, chain.ErrTxNotRelayed)
	assert.ErrorContains(t, err, "no connected peers")
	assert.Nil(t, tx)

	unmined, unspent := walletTxState(t, w)
	assert.Empty(t, unmined)
	require.Len(t, unspent, 1)
	assert.Equal(t, funding, unspent[0].OutPoint)
}

func TestSPVSendPreflight(t *testing.T) {
	progressErr := errors.New("SPV sync state unavailable")
	for _, test := range []struct {
		name    string
		err     error
		wantErr error
	}{
		{"offline", nil, chain.ErrTxNotRelayed},
		{"unavailable", progressErr, progressErr},
	} {
		t.Run(test.name, func(t *testing.T) {
			w, cleanup := testWallet(t)
			t.Cleanup(cleanup)
			funding := fundWallet(t, w, 100_000)
			w.chainClient = &scriptedChainClient{
				backEnd: "neutrino",
				progress: func() (*chain.SyncProgress, error) {
					return &chain.SyncProgress{}, test.err
				},
				notify: func([]btcutil.Address) error {
					t.Error("preflight failure must not reach change registration after signing")
					return nil
				},
				send: func(*wire.MsgTx) error {
					t.Error("preflight failure must not reach broadcast")
					return nil
				},
			}
			tx, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000)
			require.ErrorIs(t, err, test.wantErr)
			assert.Nil(t, tx)
			unmined, unspent := walletTxState(t, w)
			assert.Empty(t, unmined)
			require.Len(t, unspent, 1)
			assert.Equal(t, funding, unspent[0].OutPoint)
		})
	}
}

// TestResendAfterRescanBackendGate checks that the post-rescan resend reaches a full-node backend and never an SPV one.
func TestResendAfterRescanBackendGate(t *testing.T) {
	tests := []struct {
		backEnd     string
		wantResends int
	}{
		{backEnd: "pearld", wantResends: 1},
		{backEnd: "neutrino", wantResends: 0},
	}
	for _, tt := range tests {
		t.Run(tt.backEnd, func(t *testing.T) {
			w, cleanup := testWallet(t)
			t.Cleanup(cleanup)
			fundWallet(t, w, 100_000)
			sendTo(t, w, 50_000, 1)

			var resends int
			w.chainClient = &scriptedChainClient{
				backEnd: tt.backEnd,
				send: func(*wire.MsgTx) error {
					resends++
					return nil
				},
			}
			w.resendUnminedTxsAfterRescan()

			assert.Equal(t, tt.wantResends, resends)
		})
	}
}

// A peer's rejection or claimed confirmation cannot erase a signed payment or return a send failure that encourages the
// caller to create a second payment.
func TestSPVSendRetainsPayment(t *testing.T) {
	// The package logger is shared, so this test must remain serial.
	var logOutput bytes.Buffer
	originalLog := log
	log = btclog.NewBackend(&logOutput).Logger("WLLT")
	log.SetLevel(btclog.LevelWarn)
	t.Cleanup(func() { log = originalLog })

	verdicts := []error{
		spvNotRelayed(t),
		spvInvalid(t),
		spvPeerReject(t, wire.RejectInsufficientFee,
			"transaction has 100 fees which is under the required amount of 200"),
		spvPeerReject(t, wire.RejectInvalid, "rejected: assertion failed: database contains entry for spent tx output"),
		spvPeerReject(t, wire.RejectDuplicate, "transaction already exists in blockchain"),
		spvPeerReject(t, wire.RejectDuplicate, "already have transaction in mempool"),
		errors.New("unknown peer rejection\nforged log\r\x1b[31m"),
	}
	for _, verdict := range verdicts {
		t.Run(verdict.Error(), func(t *testing.T) {
			logOutput.Reset()
			w, cleanup := testWallet(t)
			t.Cleanup(func() {
				w.Stop()
				w.WaitForShutdown()
				cleanup()
			})
			funding := fundWallet(t, w, 300_000_000)
			fundWallet(t, w, 200_000_000)
			var published *wire.MsgTx
			w.chainClient = &scriptedChainClient{backEnd: "neutrino", send: func(tx *wire.MsgTx) error {
				published = tx.Copy()
				return verdict
			}}

			tx, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 111_111_100)}, 0, 1, 1000)
			require.NoError(t, err,
				"an uncertain broadcast must return its txid instead of a fresh-send failure")
			require.NotNil(t, tx)
			output := logOutput.String()
			assert.Equal(t, 1, strings.Count(output, "\n"),
				"a peer rejection must produce only one physical log line")
			assert.Contains(t, output, "[WRN] WLLT: Retaining pending transaction "+tx.TxHash().String())
			assert.Contains(t, output, strconv.Quote(verdict.Error()))
			assert.NotContains(t, output, "\r")
			assert.NotContains(t, output, "\x1b")
			require.NotNil(t, published)
			assert.Equal(t, published.TxHash(), tx.TxHash())
			assert.Equal(t, funding, tx.TxIn[0].PreviousOutPoint)
			assert.NotEmpty(t, tx.TxIn[0].DecodeWitness())

			unmined, unspent := walletTxState(t, w)
			require.Len(t, unmined, 1)
			assert.Equal(t, tx.TxHash(), unmined[0].TxHash())
			assert.False(t, hasOutPoint(unspent, funding))

			// The next queue item cannot consume the first payment's input.
			w.chainClient = &scriptedChainClient{backEnd: "neutrino"}
			next := sendTo(t, w, 77_777_700, 1)
			assert.NotEqual(t, funding, next.TxIn[0].PreviousOutPoint)
			var rebroadcast []*wire.MsgTx
			w.chainClient = &scriptedChainClient{backEnd: "neutrino", send: func(tx *wire.MsgTx) error {
				rebroadcast = append(rebroadcast, tx.Copy())
				return nil
			}}
			_, err = w.RebroadcastTransaction(tx.TxHash())
			require.NoError(t, err)
			require.Len(t, rebroadcast, 1)
			assert.Equal(t, tx, rebroadcast[0], "retry by txid must reuse the original signed transaction")
		})
	}
}

func TestSPVRepublishKeepsPendingDescendants(t *testing.T) {
	verdicts := []error{
		spvNotRelayed(t),
		spvInvalid(t),
		spvPeerReject(t, wire.RejectDuplicate, "transaction already exists in blockchain"),
	}
	for _, verdict := range verdicts {
		t.Run(verdict.Error(), func(t *testing.T) {
			pc := newPendingChain(t)
			pc.client.backEnd = "neutrino"
			pc.client.send = func(*wire.MsgTx) error { return verdict }

			require.NoError(t, pc.w.PublishTransaction(pc.parent))
			unmined, unspent := walletTxState(t, pc.w)
			require.Len(t, unmined, 2)
			assert.False(t, hasOutPoint(unspent, pc.funding))
			assert.False(t, hasOutPoint(unspent, pc.child.TxIn[0].PreviousOutPoint))
		})
	}
}

func TestSPVPublishExternalTransactionNotRelayed(t *testing.T) {
	w, cleanup := testWallet(t)
	t.Cleanup(cleanup)
	funding := fundWallet(t, w, 100_000)
	created, err := w.createTx([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000, nil)
	require.NoError(t, err)

	// The raw caller already has the signed bytes and may have relayed them elsewhere, even though this wallet has
	// no transaction record yet.
	w.chainClient = &scriptedChainClient{backEnd: "neutrino", send: func(*wire.MsgTx) error {
		return chain.ErrTxNotRelayed
	}}
	require.NoError(t, w.PublishTransaction(created.Tx))
	unmined, unspent := walletTxState(t, w)
	require.Len(t, unmined, 1)
	assert.Equal(t, created.Tx.TxHash(), unmined[0].TxHash())
	assert.False(t, hasOutPoint(unspent, funding))
}

func TestFullNodeSendRejection(t *testing.T) {
	w, cleanup := testWallet(t)
	t.Cleanup(cleanup)
	funding := fundWallet(t, w, 100_000)
	rejection := pearldSendError(t, pearldDoubleSpend)
	w.chainClient = &scriptedChainClient{backEnd: "pearld", send: func(*wire.MsgTx) error {
		return rejection
	}}
	tx, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000)
	require.ErrorIs(t, err, rejection)
	assert.Nil(t, tx)
	unmined, unspent := walletTxState(t, w)
	assert.Empty(t, unmined)
	assert.True(t, hasOutPoint(unspent, funding))
}

// TestFullNodePublishOutcomes pins what a send does with each kind of pearld answer, as the pearld backend returns
// it: a duplicate in the mempool succeeds and stays pending, a duplicate in the chain succeeds and leaves the unmined
// store, and any other rejection fails with pearld's message and leaves the unmined store.
func TestFullNodePublishOutcomes(t *testing.T) {
	tests := []struct {
		name        string
		reply       *btcjson.RPCError
		wantErr     bool
		wantPending bool
	}{
		{name: "in mempool", reply: pearldInMempool, wantPending: true},
		{name: "already confirmed", reply: pearldConfirmed},
		{
			// The wallet used to read this assertion as already confirmed: it removed the record the same way but
			// reported success. It is now an ordinary rejection.
			name:    "database assertion",
			reply:   pearldDatabaseAssertion,
			wantErr: true,
		},
		{name: "double spend", reply: pearldDoubleSpend, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w, cleanup := testWallet(t)
			t.Cleanup(cleanup)
			funding := fundWallet(t, w, 100_000)
			sendErr := pearldSendError(t, tt.reply)
			w.chainClient = &scriptedChainClient{backEnd: "pearld", send: func(*wire.MsgTx) error {
				return sendErr
			}}

			tx, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000)
			if tt.wantErr {
				require.ErrorIs(t, err, sendErr)
				require.ErrorContains(t, err, tt.reply.Message)
				assert.Nil(t, tx)
			} else {
				require.NoError(t, err)
				require.NotNil(t, tx)
			}

			unmined, unspent := walletTxState(t, w)
			if tt.wantPending {
				require.Len(t, unmined, 1)
				assert.Equal(t, tx.TxHash(), unmined[0].TxHash())
				assert.False(t, hasOutPoint(unspent, funding))
			} else {
				assert.Empty(t, unmined)
				assert.True(t, hasOutPoint(unspent, funding))
			}
		})
	}
}

// pearldShutdownError returns the error the pearld backend returns for a send through a connected client that is then
// stopped, as the wallet's shutdown does.
func pearldShutdownError(t *testing.T) error {
	t.Helper()

	client := connectFakePearld(t, nil)
	client.Stop()

	_, err := client.SendRawTransaction(wire.NewMsgTx(wire.TxVersion))
	require.ErrorIs(t, err, rpcclient.ErrClientShutdown)
	return err
}

// pearldNoAnswerErrors are send failures in which pearld gave no verdict on the transaction.
func pearldNoAnswerErrors(t *testing.T) []error {
	t.Helper()

	return []error{
		pearldShutdownError(t),
		context.DeadlineExceeded,
		io.EOF,
		fmt.Errorf("post failed: %w", io.ErrUnexpectedEOF),
	}
}

// captureWarnings sends the package log at warning level to the returned buffer for the rest of the test. The
// package logger is shared, so a test that calls it must remain serial.
func captureWarnings(t *testing.T) *bytes.Buffer {
	t.Helper()

	var logOutput bytes.Buffer
	originalLog := log
	log = btclog.NewBackend(&logOutput).Logger("WLLT")
	log.SetLevel(btclog.LevelWarn)
	t.Cleanup(func() { log = originalLog })
	return &logOutput
}

// TestFullNodeSendWithoutAnswerKeepsPayment checks that a send whose broadcast gets no answer from pearld returns the
// payment's txid and keeps it pending, so that its inputs cannot fund a conflicting second payment.
func TestFullNodeSendWithoutAnswerKeepsPayment(t *testing.T) {
	logOutput := captureWarnings(t)
	for _, sendErr := range pearldNoAnswerErrors(t) {
		t.Run(sendErr.Error(), func(t *testing.T) {
			logOutput.Reset()
			w, cleanup := testWallet(t)
			t.Cleanup(cleanup)
			funding := fundWallet(t, w, 100_000)
			var published *wire.MsgTx
			w.chainClient = &scriptedChainClient{backEnd: "pearld", send: func(tx *wire.MsgTx) error {
				published = tx.Copy()
				return sendErr
			}}

			tx, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000)
			require.NoError(t, err, "a broadcast without an answer must return its txid instead of a send failure")
			require.NotNil(t, tx)
			require.NotNil(t, published)
			assert.Equal(t, published.TxHash(), tx.TxHash())
			assert.Contains(t, logOutput.String(), "[WRN] WLLT: Retaining pending transaction "+tx.TxHash().String())
			assert.Contains(t, logOutput.String(), sendErr.Error())

			unmined, unspent := walletTxState(t, w)
			require.Len(t, unmined, 1)
			assert.Equal(t, tx.TxHash(), unmined[0].TxHash())
			assert.False(t, hasOutPoint(unspent, funding))

			// The next send cannot spend the kept payment's input.
			w.chainClient = &scriptedChainClient{backEnd: "pearld"}
			_, err = w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 40_000)}, 0, 1, 1000)
			require.Error(t, err)
		})
	}
}

// TestFullNodeResendOutcomes checks the resend after a rescan: a transaction that gets no answer from pearld stays
// pending and does not stop the resend of the next one, and one that pearld rejects leaves the store.
func TestFullNodeResendOutcomes(t *testing.T) {
	logOutput := captureWarnings(t)
	type resendCase struct {
		err         error
		wantPending bool
	}
	tests := []resendCase{{err: pearldSendError(t, pearldDoubleSpend)}}
	for _, err := range pearldNoAnswerErrors(t) {
		tests = append(tests, resendCase{err: err, wantPending: true})
	}
	for _, tt := range tests {
		t.Run(tt.err.Error(), func(t *testing.T) {
			logOutput.Reset()
			pc := newPendingChain(t)
			pc.client.backEnd = "pearld"
			var resent []chainhash.Hash
			pc.client.send = func(tx *wire.MsgTx) error {
				resent = append(resent, tx.TxHash())
				if tx.TxHash() == pc.parent.TxHash() {
					return tt.err
				}
				return nil
			}

			pc.w.resendUnminedTxsAfterRescan()

			assert.Equal(t, []chainhash.Hash{pc.parent.TxHash(), pc.child.TxHash()}, resent,
				"a failed resend must not stop the next one")
			unmined, unspent := walletTxState(t, pc.w)
			if tt.wantPending {
				require.Len(t, unmined, 2)
				assert.False(t, hasOutPoint(unspent, pc.funding))
				assert.Contains(t, logOutput.String(),
					"[WRN] WLLT: Retaining pending transaction "+pc.parent.TxHash().String())
			} else {
				assert.Empty(t, unmined)
				assert.True(t, hasOutPoint(unspent, pc.funding))
				assert.NotContains(t, logOutput.String(), "Retaining pending transaction")
			}
		})
	}
}

func TestSPVPendingPaymentSurvivesReopen(t *testing.T) {
	w, cleanup := testWallet(t)
	t.Cleanup(cleanup)
	funding := fundWallet(t, w, 100_000)
	rejection := spvInvalid(t)
	w.chainClient = &scriptedChainClient{backEnd: "neutrino", send: func(*wire.MsgTx) error {
		return rejection
	}}
	sent := sendTo(t, w, 50_000, 1)

	// Reopen a committed database snapshot with fresh wallet and store objects.
	path := filepath.Join(t.TempDir(), "wallet.db")
	file, err := os.Create(path)
	require.NoError(t, err)
	require.NoError(t, w.db.Copy(file))
	require.NoError(t, file.Close())
	db, err := walletdb.Open("bdb", path, true, defaultDBTimeout, false)
	require.NoError(t, err)
	t.Cleanup(func() { assert.NoError(t, db.Close()) })
	reopened, err := Open(db, []byte("hello"), w.chainParams)
	require.NoError(t, err)
	t.Cleanup(reopened.Manager.Close)
	reopened.chainClient = &scriptedChainClient{backEnd: "neutrino", send: func(*wire.MsgTx) error {
		return chain.ErrTxNotRelayed
	}}
	require.NoError(t, reopened.PublishTransaction(sent))
	unmined, unspent := walletTxState(t, reopened)
	require.Len(t, unmined, 1)
	var originalBytes, restoredBytes bytes.Buffer
	require.NoError(t, sent.Serialize(&originalBytes))
	require.NoError(t, unmined[0].Serialize(&restoredBytes))
	assert.Equal(t, originalBytes.Bytes(), restoredBytes.Bytes())
	assert.False(t, hasOutPoint(unspent, funding))
}

func TestSPVRebroadcastDuringInitialSend(t *testing.T) {
	w, cleanup := testWallet(t)
	t.Cleanup(cleanup)
	funding := fundWallet(t, w, 100_000)
	initialTx := make(chan *wire.MsgTx, 1)
	release := make(chan struct{})
	var releaseOnce sync.Once
	finishInitial := func() { releaseOnce.Do(func() { close(release) }) }
	t.Cleanup(finishInitial)
	var broadcasts atomic.Int32
	w.chainClient = &scriptedChainClient{backEnd: "neutrino", send: func(tx *wire.MsgTx) error {
		if broadcasts.Add(1) == 1 {
			initialTx <- tx.Copy()
			<-release
			return chain.ErrTxNotRelayed
		}
		return nil
	}}
	output := externalTaprootOutput(t, 50_000)
	sendResult := make(chan error, 1)
	go func() {
		_, err := w.SendOutputs([]*wire.TxOut{output}, 0, 1, 1000)
		sendResult <- err
	}()
	var tx *wire.MsgTx
	select {
	case tx = <-initialTx:
	case <-time.After(5 * time.Second):
		t.Fatal("initial send did not reach backend")
	}
	rebroadcastResult := make(chan error, 1)
	go func() {
		_, err := w.RebroadcastTransaction(tx.TxHash())
		rebroadcastResult <- err
	}()
	// A concurrent rebroadcast hands the bytes to a peer before the initial attempt reports no relay. Neither
	// attempt can erase the payment.
	select {
	case err := <-rebroadcastResult:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("rebroadcast did not finish")
	}
	finishInitial()
	require.NoError(t, <-sendResult)
	assert.EqualValues(t, 2, broadcasts.Load())
	unmined, unspent := walletTxState(t, w)
	require.Len(t, unmined, 1)
	assert.Equal(t, tx.TxHash(), unmined[0].TxHash())
	assert.False(t, hasOutPoint(unspent, funding))
}

// The signed payment is committed to the transaction store before the backend is asked to relay it, so a relay
// verdict that arrives afterwards cannot decide whether the payment exists.
func TestSPVPaymentStoredBeforeRelayResult(t *testing.T) {
	w, cleanup := testWallet(t)
	t.Cleanup(cleanup)
	funding := fundWallet(t, w, 100_000)
	var storedAtBroadcast []*wire.MsgTx
	w.chainClient = &scriptedChainClient{backEnd: "neutrino", send: func(*wire.MsgTx) error {
		storedAtBroadcast, _ = walletTxState(t, w)
		return chain.ErrTxNotRelayed
	}}
	sent := sendTo(t, w, 50_000, 1)
	require.Len(t, storedAtBroadcast, 1, "the payment must be stored before its relay result is known")
	assert.Equal(t, sent.TxHash(), storedAtBroadcast[0].TxHash())
	assert.NotEmpty(t, storedAtBroadcast[0].TxIn[0].DecodeWitness(), "the stored transaction must be signed")
	unmined, unspent := walletTxState(t, w)
	require.Len(t, unmined, 1)
	assert.Equal(t, sent.TxHash(), unmined[0].TxHash())
	assert.False(t, hasOutPoint(unspent, funding))
}

func TestSPVNotificationRegistrationFailure(t *testing.T) {
	w, cleanup := testWallet(t)
	t.Cleanup(cleanup)
	funding := fundWallet(t, w, 100_000)
	var notified, broadcasts int
	w.chainClient = &scriptedChainClient{
		backEnd: "neutrino",
		notify: func([]btcutil.Address) error {
			notified++
			// Losing the active backend after storing the transaction must not turn a retained payment into
			// an ordinary send failure.
			w.chainClientLock.Lock()
			w.chainClient = nil
			w.chainClientLock.Unlock()
			return errors.New("rescan stopped after transaction was recorded")
		},
		send: func(*wire.MsgTx) error {
			broadcasts++
			return chain.ErrTxNotRelayed
		},
	}
	sent, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000)
	require.NoError(t, err)
	require.NotNil(t, sent)
	assert.Equal(t, 1, notified)
	assert.Equal(t, 1, broadcasts, "use the captured SPV backend for the retained payment")
	unmined, unspent := walletTxState(t, w)
	require.Len(t, unmined, 1)
	assert.Equal(t, sent.TxHash(), unmined[0].TxHash())
	assert.False(t, hasOutPoint(unspent, funding))
}

// TestNotificationRegistrationFailure checks that a full-node send whose watch registration fails reports the failure
// and leaves no recorded payment behind for a later rebroadcast, since nothing was broadcast.
func TestNotificationRegistrationFailure(t *testing.T) {
	w, cleanup := testWallet(t)
	t.Cleanup(cleanup)
	funding := fundWallet(t, w, 100_000)
	notifyErr := errors.New("registration failed")
	w.chainClient = &scriptedChainClient{
		backEnd: "pearld",
		notify:  func([]btcutil.Address) error { return notifyErr },
		send: func(*wire.MsgTx) error {
			t.Error("a failed registration must not reach broadcast")
			return nil
		},
	}
	tx, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000)
	require.ErrorIs(t, err, notifyErr)
	assert.Nil(t, tx)
	unmined, unspent := walletTxState(t, w)
	assert.Empty(t, unmined)
	require.Len(t, unspent, 1)
	assert.Equal(t, funding, unspent[0].OutPoint)
}

// updateHookDB calls onUpdate before each read-write transaction it opens.
type updateHookDB struct {
	walletdb.DB

	onUpdate func()
}

func (d *updateHookDB) Update(f func(walletdb.ReadWriteTx) error, reset func()) error {
	d.onUpdate()
	return d.DB.Update(f, reset)
}

// dropChainClient removes the wallet's chain client, as Stop does.
func dropChainClient(w *Wallet) {
	w.chainClientLock.Lock()
	w.chainClient = nil
	w.chainClientLock.Unlock()
}

// internalKeyCount returns the number of change addresses of account 0 committed to the database.
func internalKeyCount(t *testing.T, w *Wallet) uint32 {
	t.Helper()

	var count uint32
	err := walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		props, err := w.Manager.ScopedKeyManager().AccountProperties(tx.ReadBucket(waddrmgrNamespaceKey), 0)
		if err != nil {
			return err
		}
		count = props.InternalKeyCount
		return nil
	})
	require.NoError(t, err)
	return count
}

// TestSendOutputsWithoutChainClientRecordsNothing checks that a send whose wallet loses its chain client while the
// transaction is created fails without recording or broadcasting the transaction.
func TestSendOutputsWithoutChainClientRecordsNothing(t *testing.T) {
	w, cleanup := testWallet(t)
	t.Cleanup(cleanup)
	funding := fundWallet(t, w, 100_000)
	before := internalKeyCount(t, w)
	client := &scriptedChainClient{
		notify: func([]btcutil.Address) error {
			t.Error("an unrecorded transaction must not be watched")
			return nil
		},
		send: func(*wire.MsgTx) error {
			t.Error("an unrecorded transaction must not be broadcast")
			return nil
		},
	}
	w.chainClient = client
	// Remove the chain client when the creation opens its database transaction, which is after it checked for a
	// chain client, as Stop does to a wallet that is stopped while a send is in progress.
	w.db = &updateHookDB{DB: w.db, onUpdate: func() { dropChainClient(w) }}

	tx, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000)
	require.ErrorIs(t, err, errChainNotConnected)
	assert.Nil(t, tx)
	// The creation got past its own check for a chain client: it committed a change address.
	require.Equal(t, before+1, internalKeyCount(t, w))
	unmined, unspent := walletTxState(t, w)
	assert.Empty(t, unmined)
	require.Len(t, unspent, 1)
	assert.Equal(t, funding, unspent[0].OutPoint)
}

// TestSendOutputsWithoutChainClientCommitsNoChangeAddress checks that a send whose wallet has lost its chain client
// by the time the creation starts fails before a change address is committed.
func TestSendOutputsWithoutChainClientCommitsNoChangeAddress(t *testing.T) {
	w, cleanup := testWallet(t)
	t.Cleanup(cleanup)
	funding := fundWallet(t, w, 100_000)
	before := internalKeyCount(t, w)
	// The SPV peer check is the send's last call before the creation, and the creation makes none.
	w.chainClient = &scriptedChainClient{
		backEnd: "neutrino",
		progress: func() (*chain.SyncProgress, error) {
			dropChainClient(w)
			return &chain.SyncProgress{Connections: 1}, nil
		},
	}

	tx, err := w.SendOutputs([]*wire.TxOut{externalTaprootOutput(t, 50_000)}, 0, 1, 1000)
	require.ErrorIs(t, err, errChainNotConnected)
	assert.Nil(t, tx)
	require.Equal(t, before, internalKeyCount(t, w))
	unmined, unspent := walletTxState(t, w)
	assert.Empty(t, unmined)
	require.Len(t, unspent, 1)
	assert.Equal(t, funding, unspent[0].OutPoint)
}
