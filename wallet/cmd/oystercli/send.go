// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"errors"
	"fmt"
	"strings"

	"charm.land/huh/v2"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/mempool"
)

// The local default follows the relay floor in grains per 1,000 vB.
const minRelayFeeRate = mempool.DefaultMinRelayTxFee

// allAccounts is the account selector that pays from the whole wallet. No account can be named "*".
const allAccounts = "*"

// sendScreen walks through paying a single recipient: pick the source account, enter and validate the destination and
// amount, review a summary, then sign and broadcast (unlocking on demand).
func sendScreen(c *client) error {
	accounts, err := c.listAccounts(1)
	if err != nil {
		return err
	}

	names := sortedKeys(accounts)
	fromAccount := "default"
	if len(names) > 0 {
		fromAccount = names[0]
	}

	accountOpts := make([]huh.Option[string], 0, len(names)+1)
	// With several accounts, the wallet prefers the coins of one account and joins accounts only when it must.
	if len(names) > 1 {
		var total btcutil.Amount
		for _, name := range names {
			total += accounts[name]
		}
		accountOpts = append(accountOpts, huh.NewOption(fmt.Sprintf("%-16s %s", "All accounts", fmtPRL(total)),
			allAccounts))
		accounts[allAccounts] = total
		fromAccount = allAccounts
	}
	for _, name := range names {
		label := fmt.Sprintf("%-16s %s", name, fmtPRL(accounts[name]))
		accountOpts = append(accountOpts, huh.NewOption(label, name))
	}

	var (
		address    string
		amountStr  string
		feeRateStr string
	)

	form := newForm(
		huh.NewGroup(
			huh.NewSelect[string]().
				Title("Send from").
				Description("Account to spend from.").
				Options(accountOpts...).
				Value(&fromAccount),
			huh.NewInput().
				Title("Recipient address").
				Placeholder(c.cfg.activeNet.Params.Name+" address").
				Validate(func(s string) error {
					return validateRecipient(c, strings.TrimSpace(s))
				}).
				Value(&address),
			huh.NewInput().
				Title("Amount").
				DescriptionFunc(func() string {
					return "Confirmed balance " + fmtPRL(accounts[fromAccount]) +
						". Enter Max to spend available funds after fees."
				}, &fromAccount).
				Placeholder("0.00 PRL").
				Validate(func(s string) error {
					if strings.EqualFold(strings.TrimSpace(s), "max") {
						return nil
					}
					amt, err := parsePRL(s)
					if err != nil {
						return err
					}
					if amt > accounts[fromAccount] {
						return fmt.Errorf("exceeds spendable balance (%s)",
							fmtPRL(accounts[fromAccount]))
					}
					return nil
				}).
				Value(&amountStr),
			huh.NewInput().
				Title("Fee rate (optional)").
				Description("PRL per 1,000 vB. Leave empty for the local default of 0.00001.").
				Placeholder("0.00001").
				Validate(validateFeeRate).
				Value(&feeRateStr),
		),
	)
	submitted, err := runForm(form)
	if err != nil || !submitted {
		return err
	}

	address = strings.TrimSpace(address)
	maximum := strings.EqualFold(strings.TrimSpace(amountStr), "max")
	var amount btcutil.Amount
	if !maximum {
		amount, err = parsePRL(amountStr)
		if err != nil {
			return err
		}
	}
	rate, feeLabel, err := parseFeeRate(feeRateStr)
	if err != nil {
		return err
	}

	quote, err := c.quote(fromAccount, address, amount, rate, maximum)
	if err != nil {
		return err
	}
	amount = btcutil.Amount(quote.Amount)
	fromLabel := fromAccount
	if fromAccount == allAccounts {
		fromLabel = "All accounts"
	}
	printBox(kvLines([][2]string{
		{"From account", fromLabel},
		{"To", address},
		{"Amount", fmtPRL(amount)},
		{"Fee rate", feeLabel},
		{"Fee", fmtPRL(btcutil.Amount(quote.Fee))},
		{"Total debit", fmtPRL(btcutil.Amount(quote.TotalDebit))},
		{"Change", fmtPRL(btcutil.Amount(quote.Change))},
		{"Size", fmt.Sprintf("%d vB", quote.VSize)},
		{"Network", c.cfg.activeNet.Params.Name},
	}))

	confirmed, err := confirm("Broadcast this transaction?", "This cannot be undone once confirmed by the network.",
		"Send", "Cancel", false)
	if err != nil {
		return err
	}
	if !confirmed {
		printWarn(sendCancelledMessage)
		return nil
	}

	locked, err := c.walletLocked()
	if err != nil {
		return err
	}
	if locked {
		unlocked, err := promptUnlock(c)
		if err != nil || !unlocked {
			return err
		}
	}
	var result *btcjson.ReviewedSendResult
	err = withSpinner("Signing and announcing once...", func() error {
		var err error
		result, err = c.send(fromAccount, address, rate, maximum, quote)
		return err
	})
	if err != nil {
		var rpcErr *btcjson.RPCError
		switch {
		case !errors.As(err, &rpcErr):
			printWarn("Check Transactions before submitting another payment. Oyster may already have recorded it.")
		case rpcErr.Code == btcjson.ErrRPCClientNotConnected:
			printWarn("Nothing was signed or broadcast. Your funds are untouched.")
		}
		return err
	}
	if result.Warning != "" {
		printWarn(result.Warning)
	}
	printSuccess("Payment created and pending.")
	printBox(kvLines([][2]string{
		{"Txid", result.TxID},
		{"Amount", fmtPRL(amount)},
		{"To", address},
	}))
	printWarn("If needed, open Transactions, select this payment, and choose Rebroadcast to the network. " +
		"Creating another payment could pay the recipient twice.")
	return nil
}

const sendCancelledMessage = "Send cancelled. Nothing was broadcast."

// validateRecipient checks the address decodes and belongs to the active
// network. Validation is local so it can run on every submit attempt without
// touching the daemon.
func validateRecipient(c *client, s string) error {
	if s == "" {
		return fmt.Errorf("address is required")
	}

	_, err := btcutil.DecodeAddress(s, c.cfg.activeNet.Params)
	if err != nil {
		return fmt.Errorf("not a valid address")
	}
	return nil
}

func validateFeeRate(s string) error {
	_, _, err := parseFeeRate(s)
	return err
}

func parseFeeRate(s string) (btcutil.Amount, string, error) {
	if strings.TrimSpace(s) == "" {
		return minRelayFeeRate, fmtPRL(minRelayFeeRate) + "/1,000 vB (local default)", nil
	}
	rate, err := parsePRL(s)
	if err != nil {
		return 0, "", err
	}
	if rate < minRelayFeeRate {
		return 0, "", fmt.Errorf("below the minimum relay fee (%s/1,000 vB)", fmtPRL(minRelayFeeRate))
	}
	return rate, fmtPRL(rate) + "/1,000 vB", nil
}
