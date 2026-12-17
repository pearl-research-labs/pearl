// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"strings"

	"charm.land/huh/v2"
	"charm.land/lipgloss/v2"
)

// accountsScreen lists accounts and shows their addresses.
func accountsScreen(c *client) error {
	for {
		accounts, err := c.listAccounts(0)
		if err != nil {
			return err
		}

		rows := make([][2]string, 0, len(accounts))
		for _, name := range sortedKeys(accounts) {
			rows = append(rows, [2]string{name, fmtPRL(accounts[name])})
		}
		printTitle("Accounts")
		printBox(kvLines(rows))

		const (
			opAddresses = "addresses"
			opBack      = "back"
		)
		choice := opAddresses
		form := newForm(huh.NewGroup(
			huh.NewSelect[string]().
				Title("Accounts").
				Options(
					huh.NewOption("Show addresses of an account", opAddresses),
					huh.NewOption("Back", opBack),
				).
				Value(&choice),
		))
		submitted, err := runForm(form)
		if err != nil {
			return err
		}
		if !submitted || choice == opBack {
			return nil
		}

		if err := showAccountAddresses(c, sortedKeys(accounts)); err != nil {
			printError(err)
		}
	}
}

func showAccountAddresses(c *client, names []string) error {
	account := ""
	opts := make([]huh.Option[string], 0, len(names))
	for _, n := range names {
		opts = append(opts, huh.NewOption(n, n))
	}
	ok, err := runForm(newForm(huh.NewGroup(
		huh.NewSelect[string]().
			Title("Account").
			Options(opts...).
			Value(&account),
	)))
	if err != nil || !ok {
		return err
	}

	addrs, err := c.addressesByAccount(account)
	if err != nil {
		return err
	}
	printTitle(fmt.Sprintf("Addresses in %q (%d)", account, len(addrs)))
	if len(addrs) == 0 {
		lipgloss.Println(th.subtle.Render("No addresses yet; use Receive to generate one."))
		return nil
	}
	var b strings.Builder
	for i, a := range addrs {
		if i > 0 {
			b.WriteString("\n")
		}
		b.WriteString(th.accent.Render(a.String()))
	}
	printBox(b.String())
	return nil
}
