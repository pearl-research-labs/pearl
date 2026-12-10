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

// accountsScreen manages wallet accounts: list, create, rename, and address
// inspection.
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
		submenuItem{"Create a new account", func() error { return createAccountFlow(c) }},
		submenuItem{"Rename an account", func() error { return renameAccountFlow(c, names) }},
		submenuItem{"Show addresses of an account", func() error { return showAccountAddresses(c, names) }},
	)
}

func validateAccountName(s string) error {
	s = strings.TrimSpace(s)
	if s == "" {
		return fmt.Errorf("name is required")
	}
	if s == "*" || strings.EqualFold(s, "imported") {
		return fmt.Errorf("%q is a reserved account name", s)
	}
	return nil
}

func createAccountFlow(c *client) error {
	var name string
	ok, err := runForm(newForm(huh.NewGroup(
		huh.NewInput().
			Title("New account name").
			Description("Creating accounts requires an unlocked wallet.").
			Validate(validateAccountName).
			Value(&name),
	)))
	if err != nil || !ok {
		return err
	}
	name = strings.TrimSpace(name)
	if err := withAutoUnlock(c, func() error { return c.createAccount(name) }); err != nil {
		return err
	}
	printSuccess(fmt.Sprintf("Account %q created.", name))
	return nil
}

// accountOptions lists the accounts as select options, labelled by name.
func accountOptions(names []string) []huh.Option[string] {
	opts := make([]huh.Option[string], 0, len(names))
	for _, name := range names {
		opts = append(opts, huh.NewOption(name, name))
	}
	return opts
}

func renameAccountFlow(c *client, names []string) error {
	var oldName, newName string
	ok, err := runForm(newForm(huh.NewGroup(
		huh.NewSelect[string]().
			Title("Rename which account?").
			Options(accountOptions(names)...).
			Value(&oldName),
		huh.NewInput().
			Title("New name").
			Validate(validateAccountName).
			Value(&newName),
	)))
	if err != nil || !ok {
		return err
	}
	newName = strings.TrimSpace(newName)
	if err := withAutoUnlock(c, func() error { return c.renameAccount(oldName, newName) }); err != nil {
		return err
	}
	printSuccess(fmt.Sprintf("Renamed %q to %q.", oldName, newName))
	return nil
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
