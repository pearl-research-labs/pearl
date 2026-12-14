// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

// Package rpchelp describes the wallet's JSON-RPC methods for the help request.
package rpchelp

import (
	"fmt"
	"strings"

	"github.com/pearl-research-labs/pearl/node/btcjson"
)

// Common return types.
var (
	returnsBool        = []interface{}{(*bool)(nil)}
	returnsNumber      = []interface{}{(*float64)(nil)}
	returnsString      = []interface{}{(*string)(nil)}
	returnsStringArray = []interface{}{(*[]string)(nil)}
	returnsLTRArray    = []interface{}{(*[]btcjson.ListTransactionsResult)(nil)}
)

// Methods contains all methods and result types that help is generated for, in the order their usages are listed.
var Methods = []struct {
	Method      string
	ResultTypes []interface{}
}{
	{"dumpprivkey", returnsString},
	{"getaccount", returnsString},
	{"getaccountaddress", returnsString},
	{"getaddressesbyaccount", returnsStringArray},
	{"getbalance", append(returnsNumber, returnsNumber[0])},
	{"getbestblockhash", returnsString},
	{"getblockcount", returnsNumber},
	{"getinfo", []interface{}{(*btcjson.InfoWalletResult)(nil)}},
	{"getnewaddress", returnsString},
	{"getrawchangeaddress", returnsString},
	{"getreceivedbyaddress", returnsNumber},
	{"gettransaction", []interface{}{(*btcjson.GetTransactionResult)(nil)}},
	{"help", append(returnsString, returnsString[0])},
	{"listaccounts", []interface{}{(*map[string]float64)(nil)}},
	{"listlockunspent", []interface{}{(*[]btcjson.TransactionInput)(nil)}},
	{"listsinceblock", []interface{}{(*btcjson.ListSinceBlockResult)(nil)}},
	{"listtransactions", returnsLTRArray},
	{"listunspent", []interface{}{(*btcjson.ListUnspentResult)(nil)}},
	{"lockunspent", returnsBool},
	{"sendfrom", returnsString},
	{"getpaymentquote", []interface{}{(*btcjson.GetPaymentQuoteResult)(nil)}},
	{"getbalancesnapshot", []interface{}{(*btcjson.GetBalanceSnapshotResult)(nil)}},
	{"sendpayment", []interface{}{(*btcjson.ReviewedSendResult)(nil)}},
	{"sendmany", returnsString},
	{"sendtoaddress", returnsString},
	{"signmessage", returnsString},
	{"validateaddress", []interface{}{(*btcjson.ValidateAddressWalletResult)(nil)}},
	{"verifymessage", returnsBool},
	{"walletlock", nil},
	{"walletpassphrase", nil},
	{"walletpassphrasechange", nil},
	{"createnewaccount", nil},
	{"getbestblock", []interface{}{(*btcjson.GetBestBlockResult)(nil)}},
	{"listaddresstransactions", returnsLTRArray},
	{"listalltransactions", returnsLTRArray},
	{"renameaccount", nil},
	{"walletislocked", returnsBool},
	{"chainsynced", returnsBool},
	{"getsyncprogress", []interface{}{(*btcjson.GetSyncProgressResult)(nil)}},
	{"removetransaction", []interface{}{(*btcjson.RemoveTransactionResult)(nil)}},
	{"rebroadcasttransaction", []interface{}{(*btcjson.RebroadcastTransactionResult)(nil)}},
}

// Generate builds the help text of every method in Methods, keyed by method name, and the one-line usages of all of
// them, one per line in the order of Methods. It fails if a method lacks a description its help needs.
func Generate() (map[string]string, string, error) {
	texts := make(map[string]string, len(Methods))
	usages := make([]string, len(Methods))
	for i, m := range Methods {
		text, err := btcjson.GenerateHelp(m.Method, helpDescs, m.ResultTypes...)
		if err != nil {
			return nil, "", fmt.Errorf("help for method %q: %w", m.Method, err)
		}
		texts[m.Method] = text

		usages[i], err = btcjson.MethodUsageText(m.Method)
		if err != nil {
			return nil, "", fmt.Errorf("usage for method %q: %w", m.Method, err)
		}
	}
	return texts, strings.Join(usages, "\n"), nil
}
