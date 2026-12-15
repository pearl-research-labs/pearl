// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package rpchelp

// helpDescs holds the English descriptions that the help text of every method is built from.
var helpDescs = map[string]string{
	// DumpPrivKeyCmd help.
	"dumpprivkey--synopsis": "Returns the private key in WIF encoding that controls some wallet address.",
	"dumpprivkey-address":   "The address to return a private key for",
	"dumpprivkey--result0":  "The WIF-encoded private key",

	// GetAccountCmd help.
	"getaccount--synopsis": "DEPRECATED -- Lookup the account name that some wallet address belongs to.",
	"getaccount-address":   "The address to query the account for",
	"getaccount--result0":  "The name of the account that 'address' belongs to",

	// GetAccountAddressCmd help.
	"getaccountaddress--synopsis": "DEPRECATED -- Returns the latest external address for the account.\n" +
		"A new address is generated if the wallet has recorded a payment to that address. " +
		"Incoming payments are normally detected when mined.",
	"getaccountaddress-account":  "The account of the returned address",
	"getaccountaddress--result0": "The unused address for 'account'",

	// GetAddressesByAccountCmd help.
	"getaddressesbyaccount--synopsis": "DEPRECATED -- Returns all addresses strings controlled by a single account.",
	"getaddressesbyaccount-account":   "Account name to fetch addresses for",
	"getaddressesbyaccount--result0":  "All addresses controlled by 'account'",

	// GetBalanceCmd help.
	"getbalance--synopsis":   "Calculates and returns the balance of one or all accounts.",
	"getbalance-minconf":     "Minimum number of block confirmations required before an unspent output's value is included in the balance",
	"getbalance-account":     "DEPRECATED -- The account name to query the balance for, or \"*\" to consider all accounts (default=\"*\")",
	"getbalance--condition0": "account != \"*\"",
	"getbalance--condition1": "account = \"*\"",
	"getbalance--result0":    "The balance of 'account' valued in PRL",
	"getbalance--result1":    "The balance of all accounts valued in PRL",

	// GetBestBlockHashCmd help.
	"getbestblockhash--synopsis": "Returns the hash of the newest block in the best chain that wallet has finished syncing with.",
	"getbestblockhash--result0":  "The hash of the most recent synced-to block",

	// GetBlockCountCmd help.
	"getblockcount--synopsis": "Returns the blockchain height of the newest block in the best chain that wallet has finished syncing with.",
	"getblockcount--result0":  "The blockchain height of the most recent synced-to block",

	// GetInfoCmd help.
	"getinfo--synopsis": "Returns wallet information. Node-only fields are empty or zero. Use " +
		"getsyncprogress for live peer information.",

	// InfoWalletResult help.
	"infowalletresult-version":         "The version of the server",
	"infowalletresult-protocolversion": "The latest supported protocol version",
	"infowalletresult-blocks":          "The number of blocks processed",
	"infowalletresult-timeoffset":      "The time offset",
	"infowalletresult-connections":     "The number of connected peers",
	"infowalletresult-proxy":           "The proxy used by the server",
	"infowalletresult-difficulty":      "The current target difficulty",
	"infowalletresult-testnet":         "Whether or not server is using testnet",
	"infowalletresult-relayfee":        "The minimum relay fee for non-free transactions in PRL/KB",
	"infowalletresult-errors":          "Any current errors",
	"infowalletresult-paytxfee":        "The default minimum relay rate in grains per 1,000 virtual bytes",
	"infowalletresult-balance":         "The balance of all accounts calculated with one block confirmation",
	"infowalletresult-walletversion":   "The version of the address manager database",
	"infowalletresult-unlocked_until":  "Unset",
	"infowalletresult-keypoolsize":     "Unset",
	"infowalletresult-keypoololdest":   "Unset",

	// GetNewAddressCmd help.
	"getnewaddress--synopsis": "Generates and returns a new payment address.",
	"getnewaddress-account":   "DEPRECATED -- Account name the new address will belong to (default=\"default\")",
	"getnewaddress-addresstype": "The wallet always returns an address of its own address type. \"bech32\" " +
		"is the only accepted value",
	"getnewaddress--result0": "The payment address",

	// GetRawChangeAddressCmd help.
	"getrawchangeaddress--synopsis": "Generates and returns a new internal payment address for use as a " +
		"change address in raw transactions.",
	"getrawchangeaddress-account": "Account name the new internal address will belong to (default=\"default\")",
	"getrawchangeaddress-addresstype": "The wallet always returns an address of its own address type. " +
		"\"bech32\" is the only accepted value",
	"getrawchangeaddress--result0": "The internal payment address",

	// GetReceivedByAddressCmd help.
	"getreceivedbyaddress--synopsis": "Returns the total amount received by a single address, including spent outputs.",
	"getreceivedbyaddress-address":   "Payment address which received outputs to include in total",
	"getreceivedbyaddress-minconf":   "Minimum number of block confirmations required before an output's value is included in the total",
	"getreceivedbyaddress--result0":  "The total received amount valued in PRL",

	// GetTransactionCmd help.
	"gettransaction--synopsis": "Returns a JSON object with details regarding a transaction " +
		"relevant to this wallet.",
	"gettransaction-dependencies":      "Include pending ancestor and descendant transaction IDs",
	"gettransactionresult-ancestors":   "Pending parents to approve for rebroadcast, in relay order",
	"gettransactionresult-descendants": "Pending payments also removed by local removal",
	"gettransaction-txid":              "Hash of the transaction to query",
	"gettransaction-includewatchonly":  "Unused",

	// HelpCmd help.
	"help--synopsis":   "Returns a list of all commands or help for a specified command.",
	"help-command":     "The command to retrieve help for",
	"help--condition0": "no command provided",
	"help--condition1": "command specified",
	"help--result0":    "List of commands",
	"help--result1":    "Help for specified command",

	// GetTransactionResult help.
	"gettransactionresult-amount_grains": "Exact signed amount in grains",
	"gettransactionresult-fee_grains":    "Exact signed fee in grains, omitted when zero or unknown",
	"gettransactionresult-amount": "Net amount received in PRL, excluding known fees. Payments " +
		"sent are negative",
	"gettransactionresult-fee":             "The fee as a negative amount in PRL, omitted when zero or unknown",
	"gettransactionresult-confirmations":   "The number of block confirmations of the transaction",
	"gettransactionresult-blockhash":       "The hash of the block this transaction is mined in, or the empty string if unmined",
	"gettransactionresult-blockindex":      "Unset",
	"gettransactionresult-blocktime":       "The Unix time of the block header this transaction is mined in, or 0 if unmined",
	"gettransactionresult-txid":            "The transaction hash",
	"gettransactionresult-walletconflicts": "Unset",
	"gettransactionresult-time":            "The earliest Unix time this transaction was known to exist",
	"gettransactionresult-timereceived":    "The earliest Unix time this transaction was known to exist",
	"gettransactionresult-details":         "Sent and received outputs, excluding change",
	"gettransactionresult-hex":             "The transaction encoded as a hexadecimal string",

	// GetTransactionDetailsResult help.
	"gettransactiondetailsresult-account": "The receiving account, if known",
	"gettransactiondetailsresult-address": "The output address, if known",
	"gettransactiondetailsresult-category": `The kind of detail: "send" for sent transactions, ` +
		`"immature" for immature coinbase outputs, "generate" for mature coinbase outputs, or ` +
		`"receive" for all other received outputs`,
	"gettransactiondetailsresult-amount_grains": "Exact signed amount in grains",
	"gettransactiondetailsresult-fee_grains":    "Exact signed fee in grains, omitted when zero or unknown",
	"gettransactiondetailsresult-amount":        "The output amount in PRL, negative for sends",
	"gettransactiondetailsresult-fee": "The transaction fee in PRL on the first send entry " +
		"only, negative or zero if unknown",
	"gettransactiondetailsresult-vout":              "The transaction output index",
	"gettransactiondetailsresult-involveswatchonly": "Unset",

	// ListAccountsCmd help.
	"listaccounts--synopsis":       "DEPRECATED -- Returns a JSON object of all accounts and their balances.",
	"listaccounts-minconf":         "Minimum number of block confirmations required before an unspent output's value is included in the balance",
	"listaccounts--result0--desc":  "JSON object with account names as keys and PRL amounts as values",
	"listaccounts--result0--key":   "The account name",
	"listaccounts--result0--value": "The account balance valued in PRL",

	// ListLockUnspentCmd help.
	"listlockunspent--synopsis": "Returns a JSON array of outpoints marked as locked (with lockunspent) for this wallet session.",

	// TransactionInput help.
	"transactioninput-txid": "The transaction hash of the referenced output",
	"transactioninput-vout": "The output index of the referenced output",

	// ListSinceBlockCmd help.
	"listsinceblock--synopsis": "Returns a JSON array of objects listing details of all wallet transactions " +
		"after some block.",
	"listsinceblock-blockhash": "Hash of the parent block of the first block to consider " +
		"transactions from, or unset or the all-zero hash to list all transactions. A hash that is " +
		"not in the wallet's best chain, such as one from a reorganized branch, is answered with " +
		"Block not found (-5)",
	"listsinceblock-targetconfirmations": "Minimum number of block confirmations of the last block in the result object.  Must be 1 or greater.  Note: The transactions array in the result object is not affected by this parameter",
	"listsinceblock-includewatchonly":    "Unused",
	"listsinceblock--condition0":         "blockhash specified",
	"listsinceblock--condition1":         "no blockhash specified",
	"listsinceblock--result0":            "Lists all transactions, including unmined transactions, since the specified block",
	"listsinceblock--result1":            "Lists all transactions since the genesis block",

	// ListSinceBlockResult help.
	"listsinceblockresult-transactions": "Wallet entries after the given block, including pending transactions",
	"listsinceblockresult-lastblock": "Hash of the block with targetconfirmations confirmations, to pass " +
		"as blockhash in a later call to listsinceblock, or the all-zero hash when no block has that " +
		"many confirmations",

	// ListTransactionsResult help.
	"listtransactionsresult-account": "The receiving account, if known",
	"listtransactionsresult-address": "Payment address for a transaction output",
	"listtransactionsresult-category": `The kind of transaction: "send" for sent transactions, ` +
		`"immature" for immature coinbase outputs, "generate" for mature coinbase outputs, or ` +
		`"receive" for all other received outputs.  Note: A single output may be included multiple ` +
		`times under different categories`,
	"listtransactionsresult-amount_grains": "Exact signed amount in grains",
	"listtransactionsresult-fee_grains":    "Exact signed fee in grains, omitted when zero or unknown",
	"listtransactionsresult-amount":        "The output amount in PRL, negative for sends",
	"listtransactionsresult-fee": "The transaction fee in PRL on the first send entry only, " +
		"negative or zero if unknown",
	"listtransactionsresult-confirmations": "The number of block confirmations of the transaction",
	"listtransactionsresult-generated":     "Whether the transaction output is a coinbase output",
	"listtransactionsresult-blockhash":     "The hash of the containing block, omitted for pending transactions",
	"listtransactionsresult-blockheight":   "Unset",
	"listtransactionsresult-blockindex":    "Unset",
	"listtransactionsresult-blocktime": "The Unix timestamp of the containing block, omitted for " +
		"pending transactions",
	"listtransactionsresult-label":              "Unset",
	"listtransactionsresult-txid":               "The hash of the transaction",
	"listtransactionsresult-vout":               "The transaction output index",
	"listtransactionsresult-walletconflicts":    "Unset",
	"listtransactionsresult-time":               "The earliest Unix time this transaction was known to exist",
	"listtransactionsresult-timereceived":       "The earliest Unix time this transaction was known to exist",
	"listtransactionsresult-involveswatchonly":  "Unset",
	"listtransactionsresult-comment":            "Unset",
	"listtransactionsresult-otheraccount":       "Unset",
	"listtransactionsresult-trusted":            "Unset",
	"listtransactionsresult-bip125-replaceable": "Unset",
	"listtransactionsresult-abandoned":          "Unset",

	// ListTransactionsCmd help.
	"listtransactions--synopsis": "Returns a JSON array of objects containing verbose details for wallet transactions.",
	"listtransactions-account":   "DEPRECATED -- Unused (must be unset or \"*\")",
	"listtransactions-count": "Maximum transactions to list, newest first. One transaction can " +
		"produce several results",
	"listtransactions-from":             "Number of transactions to skip, counting from the newest",
	"listtransactions-includewatchonly": "Unused",

	// ListUnspentCmd help.
	"listunspent--synopsis": "Returns a JSON array of objects representing unlocked unspent outputs controlled by wallet keys.",
	"listunspent-minconf":   "Minimum number of block confirmations required before a transaction output is considered",
	"listunspent-maxconf":   "Maximum number of block confirmations required before a transaction output is excluded",
	"listunspent-addresses": "If set, limits the returned details to unspent outputs received by any of these payment addresses",

	// ListUnspentResult help.
	"listunspentresult-txid":          "The transaction hash of the referenced output",
	"listunspentresult-vout":          "The output index of the referenced output",
	"listunspentresult-address":       "The payment address that received the output",
	"listunspentresult-account":       "The account associated with the receiving payment address",
	"listunspentresult-scriptPubKey":  "The output script encoded as a hexadecimal string",
	"listunspentresult-redeemScript":  "Unset",
	"listunspentresult-amount":        "The amount of the output valued in PRL",
	"listunspentresult-confirmations": "The number of block confirmations of the transaction",
	"listunspentresult-spendable": "Whether this output is eligible for selection at the requested " +
		"confirmation depth",

	// LockUnspentCmd help.
	"lockunspent--synopsis": "Locks or unlocks an unspent output.\n" +
		"Locked outputs are not chosen for transaction inputs of authored transactions and are not included in 'listunspent' results.\n" +
		"Locked outputs are volatile and are not saved across wallet restarts.\n" +
		"If unlock is true and no transaction outputs are specified, all locked outputs are marked unlocked.",
	"lockunspent-unlock":       "True to unlock outputs, false to lock",
	"lockunspent-transactions": "Transaction outputs to lock or unlock",
	"lockunspent--result0":     "The boolean 'true'",

	// SendFromCmd help.
	"sendfrom--synopsis": "DEPRECATED -- Authors, signs, and sends a transaction that outputs some amount to a payment address.\n" +
		"A change output is automatically included to send extra output value back to the original account.",
	"sendfrom-fromaccount":  "Account to pick unspent outputs from",
	"sendfrom-toaddress":    "Address to pay",
	"sendfrom-amount":       "Amount to send to the payment address valued in PRL",
	"sendfrom-feerateperkb": "Fee rate in PRL per 1,000 virtual bytes (minimum 0.00001)",
	"sendfrom-minconf":      "Minimum number of block confirmations required before a transaction output is eligible to be spent",
	"sendfrom-comment":      "Unused",
	"sendfrom-commentto":    "Unused",
	"sendfrom-verbose": "Answer an object with the transaction ID and any relay warning instead of the " +
		"transaction ID alone",
	"sendfrom--condition0": "verbose=false",
	"sendfrom--condition1": "verbose=true",
	"sendfrom--result0": "The transaction hash of the recorded transaction. It does not tell whether a peer " +
		"took the payment: use verbose to see the relay warning",

	"getpaymentquote--synopsis": "Calculate an unsigned payment without reserving coins or " +
		"unlocking the wallet. All amounts are in grains.",
	"getpaymentquote-account":            "Account to spend from",
	"getpaymentquote-address":            "Recipient address",
	"getpaymentquote-amount":             "Amount in grains, zero for Max",
	"getpaymentquote-feerate":            "Grains per 1,000 virtual bytes (minimum 1,000)",
	"getpaymentquote-minconf":            "Minimum confirmations. Zero allows verified pending change.",
	"getpaymentquote-max":                "Pay the maximum after fees",
	"getpaymentquote--result0":           "",
	"getpaymentquoteresult-amount":       "Recipient amount in grains",
	"getpaymentquoteresult-fee":          "Fee including dust retained as fees",
	"getpaymentquoteresult-total_debit":  "Recipient amount plus fee",
	"getpaymentquoteresult-change":       "Return to the spending account",
	"getpaymentquoteresult-input_count":  "Number of selected inputs",
	"getpaymentquoteresult-vsize":        "Signed virtual size in bytes",
	"getpaymentquoteresult-block_height": "Wallet checkpoint height",
	"getpaymentquoteresult-block_hash":   "Wallet checkpoint hash",
	"getpaymentquoteresult-ancestors":    "Pending parents that may need separate manual rebroadcast",
	"getpaymentquoteresult-inputs":       "Selected inputs in transaction order",
	"getbalancesnapshot--synopsis": "Read balances in grains, input eligibility and " +
		"connectivity at one wallet checkpoint. A disconnected wallet can show stale balances.",
	"getbalancesnapshot-account": "Account name or * for all accounts",
	"getbalancesnapshot-minconf": "Minimum confirmations for available inputs. Zero allows " +
		"verified pending change.",
	"getbalancesnapshot--result0":              "",
	"getbalancesnapshotresult-status":          "Chain progress and send availability",
	"getbalancesnapshotresult-block_hash":      "Wallet checkpoint hash",
	"getbalancesnapshotresult-confirmed":       "Mature confirmed balance after reservations, including locked coins",
	"getbalancesnapshotresult-locked":          "Locked portion of confirmed funds",
	"getbalancesnapshotresult-immature":        "Immature coinbase credits",
	"getbalancesnapshotresult-verified_change": "Unspent verified pending change",
	"getbalancesnapshotresult-pending":         "Other unconfirmed receipts",
	"getbalancesnapshotresult-reserved": "Confirmed funds already reserved by pending payments, " +
		"excluded from confirmed balance",
	"getbalancesnapshotresult-available": "Value of eligible inputs before fees and package limits",
	"sendpayment--synopsis": "Sign, record and submit a reviewed payment once. Pending " +
		"parents may be missing from peers. Only the new payment will be submitted.",
	"sendpayment-account":        "Account name or an empty string for account zero",
	"sendpayment-address":        "Recipient address",
	"sendpayment-amount":         "Quoted recipient amount in grains, including for Max",
	"sendpayment-feerate":        "Fee rate in grains per 1,000 virtual bytes",
	"sendpayment-minconf":        "Minimum confirmations. Zero allows verified pending change.",
	"sendpayment-review":         "Approval from getpaymentquote",
	"sendpayment--result0":       "",
	"paymentreview-fee_limit":    "Maximum approved total fee in grains",
	"paymentreview-max":          "Recalculate Max and reject a changed recipient amount",
	"paymentreview-ancestors":    "Ordered parent IDs approved by the sender",
	"paymentreview-inputs":       "Quoted inputs, unchanged. The review approves one payment from them.",
	"reviewedsendresult-txid":    "Transaction ID of the recorded payment",
	"reviewedsendresult-warning": "Immediate relay or watch warning. Check history before sending again.",

	// SendManyCmd help.
	"sendmany--synopsis": "Authors, signs, and sends a transaction that outputs to many payment addresses.\n" +
		"A change output is automatically included to send extra output value back to the original account.",
	"sendmany-fromaccount":    "DEPRECATED -- Account to pick unspent outputs from",
	"sendmany-amounts":        "Pairs of payment addresses and the output amount to pay each",
	"sendmany-amounts--desc":  "JSON object using payment addresses as keys and output amounts valued in PRL to send to each address",
	"sendmany-amounts--key":   "Address to pay",
	"sendmany-amounts--value": "Amount to send to the payment address valued in PRL",
	"sendmany-feerateperkb":   "Fee rate in PRL per 1,000 virtual bytes (minimum 0.00001)",
	"sendmany-minconf":        "Minimum number of block confirmations required before a transaction output is eligible to be spent",
	"sendmany-comment":        "Unused",
	"sendmany-verbose": "Answer an object with the transaction ID and any relay warning instead of the " +
		"transaction ID alone",
	"sendmany--condition0": "verbose=false",
	"sendmany--condition1": "verbose=true",
	"sendmany--result0": "The transaction hash of the recorded transaction. It does not tell whether a peer " +
		"took the payment: use verbose to see the relay warning",

	// SendToAddressCmd help.
	"sendtoaddress--synopsis": "Authors, signs, and sends a transaction that outputs some amount to a payment address.\n" +
		"Unlike sendfrom, outputs are always chosen from the default account.\n" +
		"A change output is automatically included to send extra output value back to the original account.",
	"sendtoaddress-address":      "Address to pay",
	"sendtoaddress-amount":       "Amount to send to the payment address valued in PRL",
	"sendtoaddress-feerateperkb": "Fee rate in PRL per 1,000 virtual bytes (minimum 0.00001)",
	"sendtoaddress-comment":      "Unused",
	"sendtoaddress-commentto":    "Unused",
	"sendtoaddress-verbose": "Answer an object with the transaction ID and any relay warning instead of the " +
		"transaction ID alone",
	"sendtoaddress--condition0": "verbose=false",
	"sendtoaddress--condition1": "verbose=true",
	"sendtoaddress--result0": "The transaction hash of the recorded transaction. It does not tell whether a peer " +
		"took the payment: use verbose to see the relay warning",

	// SignMessageCmd help.
	"signmessage--synopsis": "Signs a message for a Taproot address using the Oyster message format.",
	"signmessage-address":   "Payment address of private key used to sign the message with",
	"signmessage-message":   "Message to sign",
	"signmessage--result0":  "The signature encoded as a base64 witness stack",

	// ValidateAddressCmd help.
	"validateaddress--synopsis": "Verify that an address is valid.\n" +
		"Extra details are returned if the address is controlled by this wallet.\n" +
		"The following fields are valid only when the address is controlled by this wallet " +
		"(ismine=true): pubkey, iscompressed, and account.",
	"validateaddress-address": "Address to validate",

	// ValidateAddressWalletResult help.
	"validateaddresswalletresult-isvalid":      "Whether or not the address is valid",
	"validateaddresswalletresult-address":      "The payment address (only when isvalid is true)",
	"validateaddresswalletresult-ismine":       "Whether this address is controlled by the wallet (only when isvalid is true)",
	"validateaddresswalletresult-iswatchonly":  "Unset",
	"validateaddresswalletresult-isscript":     "Unset",
	"validateaddresswalletresult-pubkey":       "The associated public key of the payment address, if any (only when isvalid is true)",
	"validateaddresswalletresult-iscompressed": "Whether the address was created by hashing a compressed public key, if any (only when isvalid is true)",
	"validateaddresswalletresult-account":      "The account this payment address belongs to (only when isvalid is true)",
	"validateaddresswalletresult-addresses":    "Unset",
	"validateaddresswalletresult-hex":          "Unset",
	"validateaddresswalletresult-script":       "Unset",

	// VerifyMessageCmd help.
	"verifymessage--synopsis": "Verifies an Oyster message signature for a Taproot address.",
	"verifymessage-address":   "Address used to sign message",
	"verifymessage-signature": "The signature to verify",
	"verifymessage-message":   "The message to verify",
	"verifymessage--result0":  "Whether the message was signed with the private key of 'address'",

	// WalletLockCmd help.
	"walletlock--synopsis": "Lock the wallet.",

	// WalletPassphraseCmd help.
	"walletpassphrase--synopsis":  "Unlock the wallet.",
	"walletpassphrase-passphrase": "The wallet passphrase",
	"walletpassphrase-timeout":    "The number of seconds to wait before the wallet automatically locks",

	// WalletPassphraseChangeCmd help.
	"walletpassphrasechange--synopsis":     "Change the wallet passphrase.",
	"walletpassphrasechange-oldpassphrase": "The old wallet passphrase",
	"walletpassphrasechange-newpassphrase": "The new wallet passphrase",

	// CreateNewAccountCmd help.
	"createnewaccount--synopsis": "Creates a new account.\n" +
		"The wallet must be unlocked for this request to succeed.",
	"createnewaccount-account": "Name of the new account",

	// GetBestBlockCmd help.
	"getbestblock--synopsis": "Returns the hash and height of the newest block in the best chain that wallet has finished syncing with.",

	// GetBestBlockResult help.
	"getbestblockresult-hash":   "The hash of the block",
	"getbestblockresult-height": "The blockchain height of the block",

	// ListAddressTransactionsCmd help.
	"listaddresstransactions--synopsis": "Returns a JSON array of objects containing verbose details for wallet transactions pertaining some addresses.",
	"listaddresstransactions-addresses": "Addresses to filter transaction results by",
	"listaddresstransactions-account":   "Unused (must be unset or \"*\")",

	// ListAllTransactionsCmd help.
	"listalltransactions--synopsis": "Returns a JSON array of objects in the same format as 'listtransactions' without limiting the number of returned objects.",
	"listalltransactions-account":   "Unused (must be unset or \"*\")",

	// RenameAccountCmd help.
	"renameaccount--synopsis":  "Renames an account.",
	"renameaccount-oldaccount": "The old account name to rename",
	"renameaccount-newaccount": "The new name for the account",

	// WalletIsLockedCmd help.
	"walletislocked--synopsis": "Returns whether or not the wallet is locked.",
	"walletislocked--result0":  "Whether the wallet is locked",

	// ChainSyncedCmd help.
	"chainsynced--synopsis": "Returns whether the wallet's chain backend is synced to the best block.",
	"chainsynced--result0":  "Whether the chain is synced",

	// GetSyncProgressCmd help.
	"getsyncprogress--synopsis":                  "Returns the current SPV sync progress across block headers, filter headers, and blocks.",
	"getsyncprogressresult-header_height":        "The height of the best block header synced so far",
	"getsyncprogressresult-filter_header_height": "The height of the best filter header synced so far",
	"getsyncprogressresult-block_height":         "The height of the best full block the wallet has processed",
	"getsyncprogressresult-best_peer_height":     "Estimated target from the sync peer or acknowledged tip",
	"getsyncprogressresult-connections":          "The number of currently connected peers; a broadcast needs at least one",
	"getsyncprogressresult-relay_peers":          "How many connected peers accept transactions",
	"getsyncprogressresult-send_unavailable":     "Why the wallet cannot send a new payment, omitted when ready",
	"getsyncprogressresult-exclusive":            "True when connections are limited to configured peers",
	"getsyncprogressresult-synced":               "Whether the wallet considers the chain fully synced",
	"getsyncprogress--result0":                   "",

	// RemoveTransactionCmd help.
	"removetransaction--synopsis": "Remove a pending payment and its reviewed descendants locally. " +
		"Peers may still confirm it. Reusing the inputs can lead to duplicate payment.",
	"removetransaction-descendants": "Exact descendant IDs shown by gettransaction. Omitting this list " +
		"approves no descendants.",
	"removetransaction-txid":          "Hash of the unconfirmed transaction to remove",
	"removetransactionresult-removed": "Hashes of the removed transactions, the requested one first",
	"removetransaction--result0":      "",

	// RebroadcastTransactionCmd help.
	"rebroadcasttransaction--synopsis": "Announce the original signed payment once, including " +
		"approved pending parents first. No request from peers may mean they already hold it. The " +
		"payment remains pending.",
	"rebroadcasttransaction-ancestors": "Exact pending parent IDs shown by gettransaction. Omitting " +
		"this list approves no parents.",
	"rebroadcasttransactionresult-warning": "Reason peers did not request the payment or relay stopped " +
		"after a partial result",
	"rebroadcasttransaction-txid":            "Hash of the unconfirmed transaction to announce",
	"rebroadcasttransactionresult-announced": "Hashes a peer requested, unconfirmed ancestors first and the requested transaction last",
	"rebroadcasttransaction--result0":        "",
}
