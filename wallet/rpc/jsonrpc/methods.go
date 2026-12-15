// Copyright (c) 2025-2026 The Pearl Research Labs
// Copyright (c) 2016 The Decred developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package jsonrpc

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"sync"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/internal/rpchelp"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txauthor"
	"github.com/pearl-research-labs/pearl/wallet/wallet/txrules"
)

// Account zero can be renamed, and another account can then take its
// old name. The empty selector cannot collide with a stored name.
func accountID(w *wallet.Wallet, name string) (uint32, error) {
	if name == "" {
		return waddrmgr.DefaultAccountNum, nil
	}
	return w.AccountNumber(name)
}

// requestHandler is a handler function to handle an unmarshaled and parsed
// request into a marshalable response.  If the error is a *btcjson.RPCError
// or any of the above special error classes, the server will respond with
// the JSON-RPC appropriate error code.  All other errors use the wallet
// catch-all error code, btcjson.ErrRPCWallet.
type requestHandler func(any, *wallet.Wallet) (any, error)

var rpcHandlers = map[string]requestHandler{
	// Reference implementation wallet methods
	"dumpprivkey":            dumpPrivKey,
	"getaccount":             getAccount,
	"getaccountaddress":      getAccountAddress,
	"getaddressesbyaccount":  getAddressesByAccount,
	"getpaymentquote":        getPaymentQuote,
	"getbalancesnapshot":     getBalanceSnapshot,
	"getbalance":             getBalance,
	"getbestblockhash":       getBestBlockHash,
	"getblockcount":          getBlockCount,
	"getinfo":                getInfo,
	"getnewaddress":          getNewAddress,
	"getrawchangeaddress":    getRawChangeAddress,
	"getreceivedbyaddress":   getReceivedByAddress,
	"gettransaction":         getTransaction,
	"help":                   help,
	"listaccounts":           listAccounts,
	"listlockunspent":        listLockUnspent,
	"listsinceblock":         listSinceBlock,
	"listtransactions":       listTransactions,
	"listunspent":            listUnspent,
	"lockunspent":            lockUnspent,
	"sendfrom":               sendFrom,
	"sendmany":               sendMany,
	"sendpayment":            sendPayment,
	"sendtoaddress":          sendToAddress,
	"signmessage":            signMessage,
	"validateaddress":        validateAddress,
	"verifymessage":          verifyMessage,
	"walletlock":             walletLock,
	"walletpassphrase":       walletPassphrase,
	"walletpassphrasechange": walletPassphraseChange,

	// Extensions to the reference client JSON-RPC API
	"chainsynced":             chainSynced,
	"getsyncprogress":         getSyncProgress,
	"removetransaction":       removeTransaction,
	"rebroadcasttransaction":  rebroadcastTransaction,
	"createnewaccount":        createNewAccount,
	"getbestblock":            getBestBlock,
	"listaddresstransactions": listAddressTransactions,
	"listalltransactions":     listAllTransactions,
	"renameaccount":           renameAccount,
	"walletislocked":          walletIsLocked,
}

type lazyHandler func() (any, *btcjson.RPCError)

func lazyApplyHandler(request *btcjson.Request, w *wallet.Wallet) lazyHandler {
	handler, ok := rpcHandlers[request.Method]
	if ok {
		return func() (any, *btcjson.RPCError) {
			cmd, err := btcjson.UnmarshalCmd(request)
			if err != nil {
				return nil, btcjson.ErrRPCInvalidRequest
			}
			defaultNullParams(request, cmd)
			resp, err := handler(cmd, w)
			if err != nil {
				return nil, jsonError(err)
			}
			return resp, nil
		}
	}

	return func() (any, *btcjson.RPCError) {
		return nil, btcjson.ErrRPCMethodNotFound
	}
}

// defaultNullParams gives each optional parameter that request sets to JSON null the value it has when omitted, as
// Bitcoin Core does. btcjson.UnmarshalCmd leaves such a parameter nil, where an omitted one gets its jsonrpcdefault,
// and the handlers rely on that default. Optional parameters are the pointer fields of cmd, so a pointer field that is
// still nil although its parameter was given was given as null. A null required parameter is left as it is.
func defaultNullParams(request *btcjson.Request, cmd any) {
	fields := reflect.ValueOf(cmd).Elem()
	for i := range request.Params {
		field := fields.Field(i)
		if field.Kind() != reflect.Ptr || !field.IsNil() {
			continue
		}

		// Unmarshalling only the parameters before this one fills it, and every later one, with its default. It
		// cannot fail, since the same parameters already unmarshalled as part of the whole request.
		omitted, err := btcjson.UnmarshalCmd(&btcjson.Request{
			Jsonrpc: request.Jsonrpc, Method: request.Method, Params: request.Params[:i], ID: request.ID,
		})
		if err != nil {
			return
		}
		field.Set(reflect.ValueOf(omitted).Elem().Field(i))
	}
}

// confirmations converts a confirmation count from a request to the int32 the wallet counts confirmations in. A count
// outside the int32 range becomes the nearest end of that range, so it keeps its sign and stays above, or below,
// the confirmations any transaction can have. A plain conversion would wrap around: 4294967296 would become 0.
func confirmations(count int) int32 {
	if count > math.MaxInt32 {
		return math.MaxInt32
	}
	if count < math.MinInt32 {
		return math.MinInt32
	}
	return int32(count)
}

// jsonError creates a JSON-RPC error from the Go error.
func jsonError(err error) *btcjson.RPCError {
	if err == nil {
		return nil
	}

	code := btcjson.ErrRPCWallet
	switch e := err.(type) {
	case btcjson.RPCError:
		return &e
	case *btcjson.RPCError:
		return e
	case DeserializationError:
		code = btcjson.ErrRPCDeserialization
	case InvalidParameterError:
		code = btcjson.ErrRPCInvalidParameter
	case ParseError:
		code = btcjson.ErrRPCParse.Code
	case waddrmgr.ManagerError:
		if e.ErrorCode == waddrmgr.ErrWrongPassphrase {
			code = btcjson.ErrRPCWalletPassphraseIncorrect
		}
	}
	return &btcjson.RPCError{
		Code:    code,
		Message: err.Error(),
	}
}

// dumpPrivKey handles a dumpprivkey request with the private key
// for a single address, or an appropriate error if the wallet
// is locked.
func dumpPrivKey(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.DumpPrivKeyCmd)

	addr, err := decodeAddress(cmd.Address, w.ChainParams())
	if err != nil {
		return nil, err
	}

	key, err := w.DumpWIFPrivateKey(addr)
	if waddrmgr.IsError(err, waddrmgr.ErrLocked) {
		// Address was found, but the private key isn't
		// accessible.
		return nil, &ErrWalletUnlockNeeded
	}
	return key, err
}

// getAddressesByAccount handles a getaddressesbyaccount request by returning
// all addresses for an account, or an error if the requested account does
// not exist.
func getAddressesByAccount(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.GetAddressesByAccountCmd)

	account, err := accountID(w, cmd.Account)
	if err != nil {
		return nil, err
	}

	addrs, err := w.AccountAddresses(account)
	if err != nil {
		return nil, err
	}

	addrStrs := make([]string, len(addrs))
	for i, a := range addrs {
		addrStrs[i] = a.EncodeAddress()
	}
	return addrStrs, nil
}

// getBalance handles a getbalance request by returning the balance for an
// account (wallet), or an error if the requested account does not
// exist.
func getBalance(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.GetBalanceCmd)

	var balance btcutil.Amount
	var err error
	accountName := "*"
	if cmd.Account != nil {
		accountName = *cmd.Account
	}
	if accountName == "*" {
		balance, err = w.CalculateBalance(confirmations(*cmd.MinConf))
		if err != nil {
			return nil, err
		}
	} else {
		var account uint32
		account, err = accountID(w, accountName)
		if err != nil {
			return nil, err
		}
		balance, err = w.CalculateAccountBalance(account, confirmations(*cmd.MinConf))
		if err != nil {
			return nil, err
		}
	}
	return balance.ToPRL(), nil
}

// getBestBlock handles a getbestblock request by returning a JSON object
// with the height and hash of the most recently processed block.
func getBestBlock(icmd any, w *wallet.Wallet) (any, error) {
	blk := w.Manager.SyncedTo()
	result := &btcjson.GetBestBlockResult{
		Hash:   blk.Hash.String(),
		Height: blk.Height,
	}
	return result, nil
}

// getBestBlockHash handles a getbestblockhash request by returning the hash
// of the most recently processed block.
func getBestBlockHash(icmd any, w *wallet.Wallet) (any, error) {
	blk := w.Manager.SyncedTo()
	return blk.Hash.String(), nil
}

// getBlockCount handles a getblockcount request by returning the chain height
// of the most recently processed block.
func getBlockCount(icmd any, w *wallet.Wallet) (any, error) {
	blk := w.Manager.SyncedTo()
	return blk.Height, nil
}

// getSyncProgress handles a getsyncprogress request by returning the current
// SPV sync progress across headers, filter headers, and blocks.
func getSyncProgress(icmd any, w *wallet.Wallet) (any, error) {
	chainClient := w.ChainClient()
	if chainClient == nil {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCWallet,
			Message: "chain client not available",
		}
	}
	return w.SyncProgress()
}

func decodeTxHash(txID string) (*chainhash.Hash, error) {
	txHash, err := chainhash.NewHashFromStr(txID)
	if err != nil {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCDecodeHexString,
			Message: "Transaction hash string decode failed: " + err.Error(),
		}
	}
	return txHash, nil
}

func internalError(err error) *btcjson.RPCError {
	return &btcjson.RPCError{Code: btcjson.ErrRPCInternal.Code, Message: err.Error()}
}

// paymentError keeps quote and submission errors consistent. Relay warnings
// after recording must never be mistaken for a refusal before signing.
func paymentError(err error) error {
	switch {
	case errors.Is(err, wallet.ErrSendUnavailable):
		return &btcjson.RPCError{Code: btcjson.ErrRPCClientNotConnected, Message: err.Error()}
	case errors.Is(err, txauthor.ErrInsufficientFunds):
		return &btcjson.RPCError{Code: btcjson.ErrRPCWalletInsufficientFunds, Message: err.Error()}
	case errors.Is(err, txrules.ErrAmountNegative):
		return ErrNeedPositiveAmount
	case errors.Is(err, txrules.ErrAmountExceedsMax), errors.Is(err, txrules.ErrOutputIsDust),
		errors.Is(err, txauthor.ErrOutputValueOverflow), errors.Is(err, txauthor.ErrNoOutputs),
		errors.Is(err, txauthor.ErrTxTooLarge), errors.Is(err, wallet.ErrReviewRequired),
		errors.Is(err, wallet.ErrFeeRateTooLow):
		return InvalidParameterError{err}
	case waddrmgr.IsError(err, waddrmgr.ErrLocked):
		return &ErrWalletUnlockNeeded
	}
	if rpcErr, ok := errors.AsType[btcjson.RPCError](err); ok {
		return rpcErr
	}
	return internalError(err)
}

// pendingTxError maps the wallet's pending-transaction errors to RPC errors.
func pendingTxError(err error) error {
	switch {
	case errors.Is(err, wallet.ErrNoTx):
		return &ErrNoTransactionInfo
	case errors.Is(err, wallet.ErrTxConfirmed), errors.Is(err, wallet.ErrDependenciesChanged):
		return InvalidParameterError{err}
	default:
		return internalError(err)
	}
}

func decodeIDs(ids *[]string) ([]chainhash.Hash, error) {
	if ids == nil {
		return nil, nil
	}
	hashes := make([]chainhash.Hash, len(*ids))
	for i, id := range *ids {
		if len(id) != chainhash.MaxHashStringSize {
			return nil, InvalidParameterError{errors.New("approval requires full transaction IDs")}
		}
		h, err := decodeTxHash(id)
		if err != nil {
			return nil, err
		}
		hashes[i] = *h
	}
	return hashes, nil
}

// removeTransaction handles a removetransaction request by forgetting a pending transaction and its pending dependents
// so their inputs can be spent again.
func removeTransaction(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.RemoveTransactionCmd)

	txHash, err := decodeTxHash(cmd.TxID)
	if err != nil {
		return nil, err
	}

	expected, err := decodeIDs(cmd.Descendants)
	if err != nil {
		return nil, err
	}
	removed, err := w.RemoveTransaction(*txHash, expected...)
	if err != nil {
		return nil, pendingTxError(err)
	}

	log.Infof("Removed pending transaction %v and %d dependents", txHash, len(removed)-1)

	return &btcjson.RemoveTransactionResult{
		Removed: hashStrings(removed),
	}, nil
}

// rebroadcastTransaction handles a rebroadcasttransaction request by announcing a pending transaction, and its pending
// ancestors, to the network again.
func rebroadcastTransaction(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.RebroadcastTransactionCmd)

	txHash, err := decodeTxHash(cmd.TxID)
	if err != nil {
		return nil, err
	}

	expected, err := decodeIDs(cmd.Ancestors)
	if err != nil {
		return nil, err
	}
	announced, err := w.RebroadcastTransaction(*txHash, expected...)
	result := &btcjson.RebroadcastTransactionResult{Announced: hashStrings(announced)}
	switch {
	case errors.Is(err, chain.ErrTxNotRelayed):
		// A peer that already holds the payment need not request it again.
		result.Warning = "No peer requested this transaction. It remains pending and peers may already have it."
	case err != nil && len(announced) == 0:
		return nil, pendingTxError(err)
	case err != nil:
		result.Warning = err.Error()
	}
	log.Infof("Rebroadcast pending transaction %v (%d requested by peers)", txHash, len(announced))
	return result, nil
}

// outPointInputs never returns nil, so an empty list encodes as [].
func outPointInputs(ops []wire.OutPoint) []btcjson.TransactionInput {
	inputs := make([]btcjson.TransactionInput, len(ops))
	for i, op := range ops {
		inputs[i] = btcjson.TransactionInput{Txid: op.Hash.String(), Vout: op.Index}
	}
	return inputs
}

// decodeOutPoints applies the full transaction ID rule of decodeIDs.
func decodeOutPoints(inputs []btcjson.TransactionInput) ([]wire.OutPoint, error) {
	ids := make([]string, len(inputs))
	for i, in := range inputs {
		ids[i] = in.Txid
	}
	hashes, err := decodeIDs(&ids)
	if err != nil {
		return nil, err
	}
	ops := make([]wire.OutPoint, len(inputs))
	for i, in := range inputs {
		ops[i] = wire.OutPoint{Hash: hashes[i], Index: in.Vout}
	}
	return ops, nil
}

func hashStrings(hashes []chainhash.Hash) []string {
	strs := make([]string, len(hashes))
	for i := range hashes {
		strs[i] = hashes[i].String()
	}
	return strs
}

// getInfo remains readable offline. Use getsyncprogress for send readiness.
func getInfo(icmd any, w *wallet.Wallet) (any, error) {
	info := &btcjson.InfoWalletResult{
		Blocks:  w.Manager.SyncedTo().Height,
		TestNet: w.ChainParams().Net == wire.TestNet || w.ChainParams().Net == wire.TestNet2,
	}
	if c := w.ChainClient(); c != nil {
		if progress, err := c.SyncProgress(); err == nil {
			info.Connections = progress.Connections
		}
	}
	bal, err := w.CalculateBalance(1)
	if err != nil {
		return nil, err
	}

	info.WalletVersion = int32(waddrmgr.LatestMgrVersion)
	info.Balance = bal.ToPRL()
	info.PaytxFee = float64(txrules.DefaultRelayFeePerKb)
	// We don't set the following since they don't make much sense in the
	// wallet architecture:
	//  - unlocked_until
	//  - errors

	return info, nil
}

func decodeAddress(s string, params *chaincfg.Params) (btcutil.Address, error) {
	addr, err := btcutil.DecodeAddress(s, params)
	if err != nil {
		msg := fmt.Sprintf("Invalid address %q: decode failed with %#q", s, err)
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInvalidAddressOrKey,
			Message: msg,
		}
	}
	return addr, nil
}

// getAccount handles a getaccount request by returning the account name
// associated with a single address.
func getAccount(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.GetAccountCmd)

	addr, err := decodeAddress(cmd.Address, w.ChainParams())
	if err != nil {
		return nil, err
	}

	// Fetch the associated account
	account, err := w.AccountOfAddress(addr)
	if err != nil {
		return nil, &ErrAddressNotInWallet
	}

	acctName, err := w.AccountName(account)
	if err != nil {
		return nil, &ErrAccountNameNotFound
	}
	return acctName, nil
}

// getAccountAddress reuses the latest external address until the wallet
// records a payment to it. SPV does not monitor the mempool.
func getAccountAddress(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.GetAccountAddressCmd)

	account, err := accountID(w, cmd.Account)
	if err != nil {
		return nil, err
	}
	addr, err := w.CurrentAddress(account)
	if err != nil {
		return nil, err
	}

	return addr.EncodeAddress(), err
}

// createNewAccount handles a createnewaccount request by creating and
// returning a new account. If the last account has no transaction history
// as per BIP 0044 a new account cannot be created so an error will be returned.
func createNewAccount(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.CreateNewAccountCmd)

	// The wildcard * is reserved by the rpc server with the special meaning
	// of "all accounts", so disallow naming accounts to this string.
	if cmd.Account == "*" {
		return nil, &ErrReservedAccountName
	}

	_, err := w.NextAccount(cmd.Account)
	if waddrmgr.IsError(err, waddrmgr.ErrLocked) {
		return nil, &btcjson.RPCError{
			Code: btcjson.ErrRPCWalletUnlockNeeded,
			Message: "Creating an account requires the wallet to be unlocked. " +
				"Enter the wallet passphrase with walletpassphrase to unlock",
		}
	}
	return nil, err
}

// renameAccount handles a renameaccount request by renaming an account.
// If the account does not exist an appropriate error will be returned.
func renameAccount(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.RenameAccountCmd)

	// The wildcard * is reserved by the rpc server with the special meaning
	// of "all accounts", so disallow naming accounts to this string.
	if cmd.NewAccount == "*" {
		return nil, &ErrReservedAccountName
	}

	// Check that given account exists
	account, err := w.AccountNumber(cmd.OldAccount)
	if err != nil {
		return nil, err
	}
	return nil, w.RenameAccount(account, cmd.NewAccount)
}

// getNewAddress handles a getnewaddress request by returning a new
// address for an account.  If the account does not exist an appropriate
// error is returned.
// TODO: Follow BIP 0044 and warn if number of unused addresses exceeds
// the gap limit.
func getNewAddress(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.GetNewAddressCmd)

	var acctName string
	if cmd.Account != nil {
		acctName = *cmd.Account
	}
	// We only support bech32 addresses for now.
	if cmd.AddressType != nil && *cmd.AddressType != "bech32" {
		return nil, &ErrAddressTypeUnknown
	}
	account, err := accountID(w, acctName)
	if err != nil {
		return nil, err
	}
	addr, err := w.NewAddress(account)
	if err != nil {
		return nil, err
	}

	// Return the new payment address string.
	return addr.EncodeAddress(), nil
}

// getRawChangeAddress handles a getrawchangeaddress request by creating
// and returning a new change address for an account.
//
// Note: bitcoind allows specifying the account as an optional parameter,
// but ignores the parameter.
func getRawChangeAddress(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.GetRawChangeAddressCmd)

	var acctName string
	if cmd.Account != nil {
		acctName = *cmd.Account
	}
	// We only support bech32 addresses for now.
	if cmd.AddressType != nil && *cmd.AddressType != "bech32" {
		return nil, &ErrAddressTypeUnknown
	}
	account, err := accountID(w, acctName)
	if err != nil {
		return nil, err
	}
	addr, err := w.NewChangeAddress(account)
	if err != nil {
		return nil, err
	}

	// Return the new payment address string.
	return addr.EncodeAddress(), nil
}

// getReceivedByAddress handles a getreceivedbyaddress request by returning
// the total amount received by a single address.
func getReceivedByAddress(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.GetReceivedByAddressCmd)

	addr, err := decodeAddress(cmd.Address, w.ChainParams())
	if err != nil {
		return nil, err
	}
	total, err := w.TotalReceivedForAddr(addr, confirmations(*cmd.MinConf))
	if err != nil {
		return nil, err
	}

	return total.ToPRL(), nil
}

// getTransaction handles a gettransaction request by returning details about a single transaction saved by wallet.
func getTransaction(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.GetTransactionCmd)

	txHash, err := decodeTxHash(cmd.Txid)
	if err != nil {
		return nil, err
	}

	result, err := w.TransactionDetails(txHash, cmd.Dependencies != nil && *cmd.Dependencies)
	if err != nil {
		return nil, err
	}
	if result == nil {
		return nil, &ErrNoTransactionInfo
	}
	return *result, nil
}

// walletHelp is the wallet's help: the text of each method, keyed by method name, and the one-line usages of all of
// them.
type walletHelp struct {
	texts  map[string]string
	usages string
}

// loadHelp builds the wallet's help on the first help request and keeps it, so concurrent requests share one table and
// a wallet that is never asked for help never builds it.
var loadHelp = sync.OnceValues(func() (walletHelp, error) {
	texts, usages, err := rpchelp.Generate()
	return walletHelp{texts: texts, usages: usages}, err
})

// help lists wallet methods or describes a single method.
func help(icmd any, _ *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.HelpCmd)

	h, err := loadHelp()
	if err != nil {
		// TestHelpTable rules this out; still answer the request with an error rather than panic in the server.
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInternal.Code,
			Message: fmt.Sprintf("Cannot build help: %v", err),
		}
	}

	if cmd.Command == nil || *cmd.Command == "" {
		return h.usages, nil
	}
	if text, ok := h.texts[*cmd.Command]; ok {
		return text, nil
	}
	return nil, &btcjson.RPCError{
		Code:    btcjson.ErrRPCInvalidParameter,
		Message: fmt.Sprintf("No help for method '%s'", *cmd.Command),
	}
}

// listAccounts handles a listaccounts request by returning a map of account
// names to their balances.
func listAccounts(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.ListAccountsCmd)

	accountBalances := map[string]float64{}
	results, err := w.AccountBalances(confirmations(*cmd.MinConf))
	if err != nil {
		return nil, err
	}
	for _, result := range results {
		accountBalances[result.AccountName] = result.AccountBalance.ToPRL()
	}
	// Return the map.  This will be marshaled into a JSON object.
	return accountBalances, nil
}

// listLockUnspent handles a listlockunspent request by returning an slice of
// all locked outpoints.
func listLockUnspent(icmd any, w *wallet.Wallet) (any, error) {
	return w.LockedOutpoints(), nil
}

// listSinceBlock handles a listsinceblock request by returning an array of maps with details of sent and received
// wallet transactions mined in blocks above the given block, or of all of them when no block is given, plus the
// unmined ones. lastblock is the hash of the block with targetconfirmations confirmations, which a later request
// passes as its block hash to list what was mined after it, and is the all-zero hash when no block has that many
// confirmations. The all-zero block hash lists every transaction.
//
// Wallet.ListSinceBlock checks the starting hash and derives lastblock
// from the same chain view as the results. Older, pruned hashes require a
// backend that agrees with the wallet's tip.
func listSinceBlock(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.ListSinceBlockCmd)

	targetConf := int64(*cmd.TargetConfirmations)
	if targetConf < 1 {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInvalidParameter,
			Message: "targetconfirmations must be 1 or greater",
		}
	}

	var after *chainhash.Hash
	if cmd.BlockHash != nil {
		hash, err := chainhash.NewHashFromStr(*cmd.BlockHash)
		if err != nil {
			return nil, DeserializationError{err}
		}
		after = hash
	}
	entries, cursor, err := w.ListSinceBlock(after, targetConf)
	if errors.Is(err, wallet.ErrBlockNotFound) {
		return nil, &btcjson.RPCError{Code: btcjson.ErrRPCInvalidAddressOrKey, Message: "Block not found"}
	}
	if err != nil {
		return nil, err
	}
	return btcjson.ListSinceBlockResult{Transactions: entries, LastBlock: cursor.String()}, nil
}

// listTransactions handles a listtransactions request by returning an
// array of maps with details of sent and recevied wallet transactions.
func listTransactions(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.ListTransactionsCmd)

	// TODO: ListTransactions does not currently understand the difference
	// between transactions pertaining to one account from another.  This
	// will be resolved when wtxmgr is combined with the waddrmgr namespace.

	if cmd.Account != nil && *cmd.Account != "*" {
		// For now, don't bother trying to continue if the user
		// specified an account, since this can't be (easily or
		// efficiently) calculated.
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCWallet,
			Message: "Transactions are not yet grouped by account",
		}
	}

	return w.ListTransactions(*cmd.From, *cmd.Count)
}

// listAddressTransactions handles a listaddresstransactions request by
// returning an array of maps with details of spent and received wallet
// transactions.  The form of the reply is identical to listtransactions,
// but the array elements are limited to transaction details which are
// about the addresses included in the request.
func listAddressTransactions(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.ListAddressTransactionsCmd)

	if cmd.Account != nil && *cmd.Account != "*" {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInvalidParameter,
			Message: "Listing transactions for addresses may only be done for all accounts",
		}
	}

	// Decode addresses.
	scripts := make(map[string]struct{})
	for _, addrStr := range cmd.Addresses {
		addr, err := decodeAddress(addrStr, w.ChainParams())
		if err != nil {
			return nil, err
		}
		script, err := txscript.PayToAddrScript(addr)
		if err != nil {
			return nil, err
		}
		scripts[string(script)] = struct{}{}
	}

	return w.ListAddressTransactions(scripts)
}

// listAllTransactions handles a listalltransactions request by returning
// a map with details of sent and recevied wallet transactions.  This is
// similar to ListTransactions, except it takes only a single optional
// argument for the account name and replies with all transactions.
func listAllTransactions(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.ListAllTransactionsCmd)

	if cmd.Account != nil && *cmd.Account != "*" {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInvalidParameter,
			Message: "Listing all transactions may only be done for all accounts",
		}
	}

	return w.ListAllTransactions()
}

// listUnspent handles the listunspent command.
func listUnspent(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.ListUnspentCmd)

	if cmd.Addresses != nil && len(*cmd.Addresses) > 0 {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInvalidParameter,
			Message: "Filtering by addresses has been deprecated",
		}
	}

	return w.ListUnspent(confirmations(*cmd.MinConf), confirmations(*cmd.MaxConf))
}

// lockUnspent handles the lockunspent command.
func lockUnspent(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.LockUnspentCmd)

	switch {
	case cmd.Unlock && len(cmd.Transactions) == 0:
		w.ResetLockedOutpoints()
	default:
		for _, input := range cmd.Transactions {
			txHash, err := chainhash.NewHashFromStr(input.Txid)
			if err != nil {
				return nil, ParseError{err}
			}
			op := wire.OutPoint{Hash: *txHash, Index: input.Vout}
			if cmd.Unlock {
				w.UnlockOutpoint(op)
			} else {
				w.LockOutpoint(op)
			}
		}
	}
	return true, nil
}

// makeOutputs creates a slice of transaction outputs from a pair of address
// strings to amounts.  This is used to create the outputs to include in newly
// created transactions from a JSON object describing the output destinations
// and amounts.
func makeOutputs(pairs map[string]btcutil.Amount, chainParams *chaincfg.Params) ([]*wire.TxOut, error) {
	outputs := make([]*wire.TxOut, 0, len(pairs))
	for addrStr, amt := range pairs {
		addr, err := decodeAddress(addrStr, chainParams)
		if err != nil {
			return nil, err
		}

		pkScript, err := txscript.PayToAddrScript(addr)
		if err != nil {
			return nil, fmt.Errorf("cannot create txout script: %w", err)
		}

		outputs = append(outputs, wire.NewTxOut(int64(amt), pkScript))
	}
	return outputs, nil
}

func getBalanceSnapshot(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.GetBalanceSnapshotCmd)
	var account *uint32
	if cmd.Account != "*" {
		id, err := accountID(w, cmd.Account)
		if err != nil {
			return nil, err
		}
		account = &id
	}
	if *cmd.MinConf < 0 {
		return nil, ErrNeedPositiveMinconf
	}
	return w.BalanceSnapshot(account, confirmations(*cmd.MinConf))
}

func getPaymentQuote(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.GetPaymentQuoteCmd)
	id, err := accountID(w, cmd.Account)
	if err != nil {
		return nil, err
	}
	if *cmd.MinConf < 0 {
		return nil, ErrNeedPositiveMinconf
	}
	if *cmd.Max && cmd.Amount != 0 {
		return nil, InvalidParameterError{errors.New("use zero amount for Max")}
	}
	outputs, err := makeOutputs(map[string]btcutil.Amount{cmd.Address: btcutil.Amount(cmd.Amount)}, w.ChainParams())
	if err != nil {
		return nil, err
	}
	q, err := w.QuotePayment(outputs[0], id, confirmations(*cmd.MinConf), btcutil.Amount(cmd.FeeRate), *cmd.Max)
	if err != nil {
		return nil, paymentError(err)
	}
	return &btcjson.GetPaymentQuoteResult{
		Amount:      int64(q.Amount),
		Fee:         int64(q.Fee),
		TotalDebit:  int64(q.Amount + q.Fee),
		Change:      int64(q.Change),
		InputCount:  q.InputCount,
		VSize:       q.VSize,
		BlockHeight: q.Tip.Height,
		BlockHash:   q.Tip.Hash.String(),
		Ancestors:   hashStrings(q.Ancestors),
		Inputs:      outPointInputs(q.Inputs),
	}, nil
}

func sendPayment(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.SendPaymentCmd)
	id, err := accountID(w, cmd.Account)
	if err != nil {
		return nil, err
	}
	if cmd.MinConf < 0 {
		return nil, ErrNeedPositiveMinconf
	}
	return sendPairs(w, map[string]btcutil.Amount{cmd.Address: btcutil.Amount(cmd.Amount)},
		id, confirmations(cmd.MinConf), btcutil.Amount(cmd.FeeRate), &cmd.Review, true)
}

// sendPairs keeps the historical txid reply for calls without a review, unless verbose asks for the reply of a
// reviewed send, which carries the relay warning. A send without a review also logs its warning, since the caller
// may not have asked for it.
func sendPairs(w *wallet.Wallet, amounts map[string]btcutil.Amount, account uint32, minconf int32,
	feeRate btcutil.Amount, approval *btcjson.PaymentReview, verbose bool) (any, error) {

	outputs, err := makeOutputs(amounts, w.ChainParams())
	if err != nil {
		return "", err
	}
	var review *wallet.PaymentReview
	if approval != nil {
		ids, err := decodeIDs(&approval.Ancestors)
		if err != nil {
			return nil, err
		}
		inputs, err := decodeOutPoints(approval.Inputs)
		if err != nil {
			return nil, err
		}
		review = &wallet.PaymentReview{
			Max:       approval.Max,
			FeeLimit:  btcutil.Amount(approval.FeeLimit),
			Ancestors: ids,
			Inputs:    inputs,
		}
	}
	tx, warning, err := w.SendPayment(outputs, account, minconf, feeRate, review)
	if err != nil {
		return "", paymentError(err)
	}

	txHashStr := tx.TxHash().String()
	log.Infof("Recorded pending transaction %v", txHashStr)
	if review == nil && warning != "" {
		log.Warnf("Recorded pending transaction %v from a legacy send with warning: %s", txHashStr, warning)
	}
	if verbose {
		return &btcjson.ReviewedSendResult{TxID: txHashStr, Warning: warning}, nil
	}
	return txHashStr, nil
}

func isNilOrEmpty(s *string) bool {
	return s == nil || *s == ""
}

// validateAndConvertFeeRate converts legacy PRL rates to grains per 1,000 vB.
func validateAndConvertFeeRate(rate float64) (btcutil.Amount, error) {
	feeRate, err := btcutil.NewAmount(rate)
	if err != nil || feeRate < txrules.DefaultRelayFeePerKb {
		return 0, &btcjson.RPCError{
			Code: btcjson.ErrRPCInvalidParameter,
			Message: fmt.Sprintf(
				"FeeRatePerKb must be at least %.8f PRL per 1,000 virtual bytes",
				txrules.DefaultRelayFeePerKb.ToPRL(),
			),
		}
	}
	return feeRate, nil
}

// sendFrom handles a sendfrom RPC request by creating a new transaction
// spending unspent transaction outputs for a wallet to another payment
// address.  Leftover inputs not sent to the payment address or a fee for
// the miner are sent back to a new address in the wallet.  Upon success,
// the TxID for the created transaction is returned.
func sendFrom(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.SendFromCmd)

	// Transaction comments are not yet supported.  Error instead of
	// pretending to save them.
	if !isNilOrEmpty(cmd.Comment) || !isNilOrEmpty(cmd.CommentTo) {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCUnimplemented,
			Message: "Transaction comments are not yet supported",
		}
	}

	account, err := w.AccountNumber(cmd.FromAccount)
	if err != nil {
		return nil, err
	}

	// Check that signed integer parameters are positive.
	if cmd.Amount < 0 {
		return nil, ErrNeedPositiveAmount
	}
	minConf := confirmations(*cmd.MinConf)
	if minConf < 0 {
		return nil, ErrNeedPositiveMinconf
	}
	amt, err := btcutil.NewAmount(cmd.Amount)
	if err != nil {
		return nil, err
	}

	feeRate, err := validateAndConvertFeeRate(cmd.FeeRatePerKb)
	if err != nil {
		return nil, err
	}

	// Create map of address and amount pairs.
	pairs := map[string]btcutil.Amount{
		cmd.ToAddress: amt,
	}

	return sendPairs(w, pairs, account, minConf, feeRate, nil, *cmd.Verbose)
}

// sendMany handles a sendmany RPC request by creating a new transaction
// spending unspent transaction outputs for a wallet to any number of
// payment addresses.  Leftover inputs not sent to the payment address
// or a fee for the miner are sent back to a new address in the wallet.
// Upon success, the TxID for the created transaction is returned.
func sendMany(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.SendManyCmd)

	// Transaction comments are not yet supported.  Error instead of
	// pretending to save them.
	if !isNilOrEmpty(cmd.Comment) {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCUnimplemented,
			Message: "Transaction comments are not yet supported",
		}
	}

	account, err := w.AccountNumber(cmd.FromAccount)
	if err != nil {
		return nil, err
	}

	// Check that minconf is positive.
	minConf := confirmations(*cmd.MinConf)
	if minConf < 0 {
		return nil, ErrNeedPositiveMinconf
	}

	pairs := make(map[string]btcutil.Amount, len(cmd.Amounts))
	for k, v := range cmd.Amounts {
		amt, err := btcutil.NewAmount(v)
		if err != nil {
			return nil, err
		}
		pairs[k] = amt
	}

	feeRate, err := validateAndConvertFeeRate(cmd.FeeRatePerKb)
	if err != nil {
		return nil, err
	}

	return sendPairs(w, pairs, account, minConf, feeRate, nil, *cmd.Verbose)
}

// sendToAddress handles a sendtoaddress RPC request by creating a new
// transaction spending unspent transaction outputs for a wallet to another
// payment address.  Leftover inputs not sent to the payment address or a fee
// for the miner are sent back to a new address in the wallet.  Upon success,
// the TxID for the created transaction is returned.
func sendToAddress(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.SendToAddressCmd)

	// Transaction comments are not yet supported.  Error instead of
	// pretending to save them.
	if !isNilOrEmpty(cmd.Comment) || !isNilOrEmpty(cmd.CommentTo) {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCUnimplemented,
			Message: "Transaction comments are not yet supported",
		}
	}

	amt, err := btcutil.NewAmount(cmd.Amount)
	if err != nil {
		return nil, err
	}

	// Check that signed integer parameters are positive.
	if amt < 0 {
		return nil, ErrNeedPositiveAmount
	}

	feeRate, err := validateAndConvertFeeRate(cmd.FeeRatePerKb)
	if err != nil {
		return nil, err
	}

	// Mock up map of address and amount pairs.
	pairs := map[string]btcutil.Amount{
		cmd.Address: amt,
	}

	// sendtoaddress always spends from the default account, this matches bitcoind
	return sendPairs(w, pairs, waddrmgr.DefaultAccountNum, 1, feeRate, nil, *cmd.Verbose)
}

// signMessage signs the given message with the private key for the given
// address using the Oyster message format.
func signMessage(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.SignMessageCmd)

	addr, err := decodeAddress(cmd.Address, w.ChainParams())
	if err != nil {
		return nil, err
	}

	// Only support Taproot addresses for Taproot-only wallet
	taprootAddr, ok := addr.(*btcutil.AddressTaproot)
	if !ok {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInvalidAddressOrKey,
			Message: "Only Taproot addresses are supported for message signing",
		}
	}

	privKey, root, err := w.TaprootKey(addr)
	if err != nil {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInvalidAddressOrKey,
			Message: "Private key not available for address: " + err.Error(),
		}
	}

	defer privKey.Zero()
	signature, err := signOysterMessage(privKey, root, taprootAddr, cmd.Message)
	if err != nil {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInternal.Code,
			Message: "Failed to sign message: " + err.Error(),
		}
	}

	return signature, nil
}

// validateAddress handles the validateaddress command.
func validateAddress(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.ValidateAddressCmd)

	result := btcjson.ValidateAddressWalletResult{}
	addr, err := decodeAddress(cmd.Address, w.ChainParams())
	if err != nil {
		// Use result zero value (IsValid=false).
		return result, nil
	}

	result.Address = addr.EncodeAddress()
	result.IsValid = true

	ainfo, err := w.AddressInfo(addr)
	if err != nil {
		if waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound) {
			// No additional information available about the address.
			return result, nil
		}
		return nil, err
	}

	// The address lookup was successful which means there is further
	// information about it available and it is "mine".
	result.IsMine = true
	acctName, err := w.AccountName(ainfo.InternalAccount())
	if err != nil {
		return nil, &ErrAccountNameNotFound
	}
	result.Account = acctName

	if tr, ok := ainfo.(waddrmgr.ManagedTaprootAddress); ok {
		result.IsCompressed = true
		result.PubKey = tr.ExportPubKey()
	}

	return result, nil
}

// verifyMessage handles the verifymessage command by verifying an Oyster message signature.
func verifyMessage(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.VerifyMessageCmd)

	addr, err := decodeAddress(cmd.Address, w.ChainParams())
	if err != nil {
		return nil, err
	}

	// Only support Taproot addresses for Taproot-only wallet
	taprootAddr, ok := addr.(*btcutil.AddressTaproot)
	if !ok {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInvalidAddressOrKey,
			Message: "Only Taproot addresses are supported for message verification",
		}
	}

	valid, err := verifyOysterMessage(taprootAddr, cmd.Signature, cmd.Message)
	if err != nil {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInvalidParameter,
			Message: "Failed to verify message: " + err.Error(),
		}
	}

	return valid, nil
}

// walletIsLocked handles the walletislocked extension request by
// returning the current lock state (false for unlocked, true for locked)
// of an account.
func walletIsLocked(icmd any, w *wallet.Wallet) (any, error) {
	return w.Locked(), nil
}

// chainSynced handles the chainsynced extension request by returning
// whether the wallet has been attached to a chain server and synced up to
// the best block.
func chainSynced(icmd any, w *wallet.Wallet) (any, error) {
	if w.ChainClient() == nil {
		return false, nil
	}
	progress, err := w.SyncProgress()
	if err != nil {
		return nil, err
	}
	return progress.Synced, nil
}

// walletLock handles a walletlock request by locking the wallet.
func walletLock(icmd any, w *wallet.Wallet) (any, error) {
	w.Lock()
	return nil, nil
}

// walletPassphrase responds to the walletpassphrase request by unlocking
// the wallet.  The decryption key is saved in the wallet until timeout
// seconds expires, after which the wallet is locked.
func walletPassphrase(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.WalletPassphraseCmd)

	// A negative timeout is refused, and one too large for a time.Duration would wrap around.
	if cmd.Timeout < 0 || cmd.Timeout > math.MaxInt64/int64(time.Second) {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCInvalidParameter,
			Message: fmt.Sprintf("timeout must be between 0 and %d seconds", math.MaxInt64/int64(time.Second)),
		}
	}
	timeout := time.Second * time.Duration(cmd.Timeout)
	err := w.Unlock([]byte(cmd.Passphrase), timeout)
	return nil, err
}

// walletPassphraseChange responds to the walletpassphrasechange request
// by unlocking all accounts with the provided old passphrase, and
// re-encrypting each private key with an AES key derived from the new
// passphrase.
//
// The wallet's lock state is left as it was.
func walletPassphraseChange(icmd any, w *wallet.Wallet) (any, error) {
	cmd := icmd.(*btcjson.WalletPassphraseChangeCmd)

	err := w.ChangePrivatePassphrase([]byte(cmd.OldPassphrase),
		[]byte(cmd.NewPassphrase))
	if waddrmgr.IsError(err, waddrmgr.ErrWrongPassphrase) {
		return nil, &btcjson.RPCError{
			Code:    btcjson.ErrRPCWalletPassphraseIncorrect,
			Message: "Incorrect passphrase",
		}
	}
	return nil, err
}
