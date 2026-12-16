// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"errors"
	"fmt"
	"strings"

	"charm.land/huh/v2"
	"charm.land/lipgloss/v2"
	"github.com/pearl-research-labs/pearl/node/btcutil"
)

// errQuit is returned by a screen to request a clean exit of the whole CLI
// (e.g. after stopping the daemon), as opposed to just returning to the menu.
var errQuit = errors.New("quit")

// menuAction identifies a top level menu destination.
type menuAction int

const (
	actOverview menuAction = iota
	actSend
	actReceive
	actTransactions
	actAccounts
	actCoins
	actSecurity
	actNodeStatus
	actTroubleshoot
	actQuit
)

// runMenu drives the top level navigation loop. Every screen returns to the
// menu; Esc anywhere backs out one level, and Esc (or Quit) on the main menu
// exits. The end of input in accessible mode returns its error from anywhere.
func runMenu(c *client) error {
	for {
		lipgloss.Println("\n" + statusHeader(c))

		action := actOverview
		form := newForm(huh.NewGroup(
			huh.NewSelect[menuAction]().
				Title("What would you like to do?").
				Options(
					huh.NewOption("Overview            balances and recent activity", actOverview),
					huh.NewOption("Send                pay to an address", actSend),
					huh.NewOption("Receive             get a fresh address", actReceive),
					huh.NewOption("Transactions        browse history", actTransactions),
					huh.NewOption("Accounts            accounts and their addresses", actAccounts),
					huh.NewOption("Coins               UTXOs and coin control", actCoins),
					huh.NewOption("Security            lock, keys, and passphrases", actSecurity),
					huh.NewOption("Node & sync         daemon and chain status", actNodeStatus),
					huh.NewOption("Troubleshoot        console, doctor, and logs", actTroubleshoot),
					huh.NewOption("Quit", actQuit),
				).
				Value(&action),
		))

		submitted, err := runForm(form)
		if err != nil {
			return err
		}
		if !submitted || action == actQuit {
			lipgloss.Println(th.subtle.Render("\nGoodbye.\n"))
			return nil
		}

		var screenErr error
		switch action {
		case actOverview:
			screenErr = overviewScreen(c)
		case actSend:
			screenErr = sendScreen(c)
		case actReceive:
			screenErr = receiveScreen(c)
		case actTransactions:
			screenErr = transactionsScreen(c)
		case actAccounts:
			screenErr = accountsScreen(c)
		case actCoins:
			screenErr = coinsScreen(c)
		case actSecurity:
			screenErr = securityScreen(c)
		case actNodeStatus:
			screenErr = nodeStatusScreen(c)
		case actTroubleshoot:
			screenErr = troubleshootScreen(c)
		}
		// A screen may ask for a clean exit (e.g. after stopping the
		// daemon); anything else is shown but non-fatal, so the user stays
		// in the menu and can retry or investigate via Troubleshoot.
		if errors.Is(screenErr, errQuit) {
			lipgloss.Println(th.subtle.Render("\nGoodbye.\n"))
			return nil
		}
		if errors.Is(screenErr, errInputEnded) {
			return screenErr
		}
		if screenErr != nil {
			printError(screenErr)
		}
	}
}

// submenuItem is one entry of a submenu: its label and what choosing it does.
type submenuItem struct {
	label string
	run   func() error
}

// runSubmenu shows a submenu of items followed by Back, with the first item preselected, until the user picks Back or
// backs out. Each pass first calls prepare, when set, which may print a panel above the menu and returns the menu's
// description. An error from prepare or from the prompt itself leaves the submenu with that error, as does the end of
// input in an item; any other error from an item is printed and the menu shows again.
func runSubmenu(title string, prepare func() (string, error), items ...submenuItem) error {
	for {
		description := ""
		if prepare != nil {
			var err error
			if description, err = prepare(); err != nil {
				return err
			}
		}

		back := len(items)
		opts := make([]huh.Option[int], 0, len(items)+1)
		for i, item := range items {
			opts = append(opts, huh.NewOption(item.label, i))
		}
		opts = append(opts, huh.NewOption("Back", back))

		choice := 0
		printAccessibleDescription(description)
		submitted, err := runForm(newForm(huh.NewGroup(
			huh.NewSelect[int]().
				Title(title).
				Description(description).
				Options(opts...).
				Value(&choice),
		)))
		if err != nil {
			return err
		}
		if !submitted || choice == back {
			return nil
		}
		if err := items[choice].run(); errors.Is(err, errInputEnded) {
			return err
		} else if err != nil {
			printError(err)
		}
	}
}

// statusHeader renders the persistent status bar shown above the main menu.
func statusHeader(c *client) string {
	network := th.accent.Render("● " + c.cfg.activeNet.Params.Name)

	syncPart := th.subtle.Render("sync unknown")
	balPart := th.subtle.Render("balance unavailable")
	if snapshot, err := c.snapshot(); err == nil {
		si := &snapshot.Status
		balPart = th.value.Render(fmtPRL(btcutil.Amount(snapshot.Available)))
		switch {
		case si.Synced && si.BlockHeight > 0:
			syncPart = th.good.Render(fmt.Sprintf("synced · height %d", si.BlockHeight))
		case si.Synced:
			syncPart = th.good.Render("synced")
		default:
			syncPart = th.warn.Render("syncing " + syncPercent(si))
		}
	}

	lockPart := th.subtle.Render("lock unknown")
	if locked, err := c.walletLocked(); err == nil {
		if locked {
			lockPart = th.warn.Render("locked")
		} else {
			lockPart = th.good.Render("unlocked")
		}
	}

	sep := th.subtle.Render("  │  ")
	return th.header.Render(strings.Join([]string{network, syncPart, balPart, lockPart}, sep))
}
