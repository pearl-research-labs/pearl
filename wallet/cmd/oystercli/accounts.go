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

// accountsScreen lists the wallet's accounts and shows the addresses of
// one. Oyster no longer creates or renames accounts.
func accountsScreen(c *client) error {
	var names []string
	listAccounts := func() (string, error) {
		accounts, err := c.listAccounts(0)
		if err != nil {
			return "", err
		}

		names = sortedKeys(accounts)
		rows := make([][2]string, 0, len(accounts))
		for _, name := range names {
			rows = append(rows, [2]string{name, fmtPRL(accounts[name])})
		}
		printTitle("Accounts")
		printBox(kvLines(rows))
		return "", nil
	}
	return runSubmenu("Accounts", listAccounts,
		submenuItem{"Show addresses of an account", func() error { return showAccountAddresses(c, names) }},
	)
}

// accountOptions lists the accounts as select options, labelled by name.
func accountOptions(names []string) []huh.Option[string] {
	opts := make([]huh.Option[string], 0, len(names))
	for _, name := range names {
		opts = append(opts, huh.NewOption(name, name))
	}
	return opts
}

func showAccountAddresses(c *client, names []string) error {
	account := ""
	ok, err := runForm(newForm(huh.NewGroup(
		huh.NewSelect[string]().
			Title("Account").
			Options(accountOptions(names)...).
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
