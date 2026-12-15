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
	returnsBool        = []any{(*bool)(nil)}
	returnsNumber      = []any{(*float64)(nil)}
	returnsString      = []any{(*string)(nil)}
	returnsStringArray = []any{(*[]string)(nil)}
	returnsLTRArray    = []any{(*[]btcjson.ListTransactionsResult)(nil)}

	// returnsLegacySend is the txid string a legacy send answers by default, then the object it answers with
	// verbose.
	returnsLegacySend = []any{(*string)(nil), (*btcjson.ReviewedSendResult)(nil)}
)

// Methods contains all methods and result types that help is generated for, in the order their usages are listed.
var Methods = []struct {
	Method      string
	ResultTypes []any
}{
	{"dumpprivkey", returnsString},
	{"getaccount", returnsString},
	{"getaccountaddress", returnsString},
	{"getaddressesbyaccount", returnsStringArray},
	{"getbalance", append(returnsNumber, returnsNumber[0])},
	{"getbestblockhash", returnsString},
	{"getblockcount", returnsNumber},
	{"getinfo", []any{(*btcjson.InfoWalletResult)(nil)}},
	{"getnewaddress", returnsString},
	{"getrawchangeaddress", returnsString},
	{"getreceivedbyaddress", returnsNumber},
	{"gettransaction", []any{(*btcjson.GetTransactionResult)(nil)}},
	{"help", append(returnsString, returnsString[0])},
	{"listaccounts", []any{(*map[string]float64)(nil)}},
	{"listlockunspent", []any{(*[]btcjson.TransactionInput)(nil)}},
	{"listsinceblock", []any{(*btcjson.ListSinceBlockResult)(nil)}},
	{"listtransactions", returnsLTRArray},
	{"listunspent", []any{(*btcjson.ListUnspentResult)(nil)}},
	{"lockunspent", returnsBool},
	{"sendfrom", returnsLegacySend},
	{"getpaymentquote", []any{(*btcjson.GetPaymentQuoteResult)(nil)}},
	{"getbalancesnapshot", []any{(*btcjson.GetBalanceSnapshotResult)(nil)}},
	{"sendpayment", []any{(*btcjson.ReviewedSendResult)(nil)}},
	{"sendmany", returnsLegacySend},
	{"sendtoaddress", returnsLegacySend},
	{"signmessage", returnsString},
	{"validateaddress", []any{(*btcjson.ValidateAddressWalletResult)(nil)}},
	{"verifymessage", returnsBool},
	{"walletlock", nil},
	{"walletpassphrase", nil},
	{"walletpassphrasechange", nil},
	{"createnewaccount", nil},
	{"getbestblock", []any{(*btcjson.GetBestBlockResult)(nil)}},
	{"listaddresstransactions", returnsLTRArray},
	{"listalltransactions", returnsLTRArray},
	{"renameaccount", nil},
	{"walletislocked", returnsBool},
	{"chainsynced", returnsBool},
	{"getsyncprogress", []any{(*btcjson.GetSyncProgressResult)(nil)}},
	{"removetransaction", []any{(*btcjson.RemoveTransactionResult)(nil)}},
	{"rebroadcasttransaction", []any{(*btcjson.RebroadcastTransactionResult)(nil)}},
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
