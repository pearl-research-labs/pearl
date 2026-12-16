// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"slices"

	"charm.land/lipgloss/v2"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
)

// overviewScreen shows per-account balances and the most recent activity.
func overviewScreen(c *client) error {
	var (
		accounts map[string]btcutil.Amount
		snapshot *btcjson.GetBalanceSnapshotResult
		recent   []btcjson.ListTransactionsResult
		fetchErr error
	)
	err := withSpinner("Fetching wallet state...", func() error {
		if accounts, fetchErr = c.listAccounts(1); fetchErr != nil {
			return fetchErr
		}
		if snapshot, fetchErr = c.snapshot(); fetchErr != nil {
			return fetchErr
		}
		recent, fetchErr = c.listTransactions(5, 0)
		return fetchErr
	})
	if err != nil {
		return err
	}

	printTitle("Overview")

	rows := make([][2]string, 0, len(accounts)+2)
	for _, name := range sortedKeys(accounts) {
		rows = append(rows, [2]string{name, fmtPRL(accounts[name])})
	}
	rows = append(rows, [2]string{"Available (1 conf)", fmtPRL(btcutil.Amount(snapshot.Available))})
	for _, row := range []struct {
		label string
		value int64
	}{
		{"Locked", snapshot.Locked},
		{"Immature", snapshot.Immature},
		{"Reserved", snapshot.Reserved},
		{"Pending change", snapshot.VerifiedChange},
		{"Pending receipts", snapshot.Pending},
	} {
		if row.value != 0 {
			rows = append(rows, [2]string{row.label, fmtPRL(btcutil.Amount(row.value))})
		}
	}
	if !snapshot.Status.Synced {
		printWarn("Balances reflect the last verified block and may be stale.")
	}
	printBox(kvLines(rows))

	if len(recent) == 0 {
		lipgloss.Println(th.subtle.Render("No transactions yet."))
		return nil
	}

	lipgloss.Println(th.title.Render("Recent activity"))
	layout := newTxLayout(recent, availableRowWidth(len(overviewIndent)))
	for _, entry := range slices.Concat(newestFirst(groupTransactions(recent))...) {
		lipgloss.Println(overviewIndent + txRow(entry, layout))
	}
	return nil
}

const overviewIndent = "  "
