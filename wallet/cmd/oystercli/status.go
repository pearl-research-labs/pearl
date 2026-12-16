// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"fmt"

	"charm.land/huh/v2"
)

// nodeStatusScreen shows the daemon, chain, and sync state in one panel.
func nodeStatusScreen(c *client) error {
	snapshot, err := c.snapshot()
	if err != nil {
		return err
	}
	sp := snapshot.Status
	policy := "Automatic"
	if sp.Exclusive {
		policy = "Configured peers only"
	}
	state := "syncing " + syncPercent(&sp)
	if sp.Synced {
		state = "synced"
	}
	rows := [][2]string{
		{"Network", c.cfg.activeNet.Params.Name}, {"Oyster RPC", c.cfg.Connect},
		{"P2P peers", policy}, {"Connections", fmtPeerCount(sp.Connections)},
		{"Relay peers", fmt.Sprint(sp.RelayPeers)}, {"Sync", state},
		{"Headers / filters", fmt.Sprintf("%d / %d", sp.HeaderHeight, sp.FilterHeaderHeight)},
		{"Wallet height", fmt.Sprint(sp.BlockHeight)}, {"Best peer height", fmt.Sprint(sp.BestPeerHeight)},
		{"Best block hash", snapshot.BlockHash},
	}
	if sp.SendUnavailable != "" {
		rows = append(rows, [2]string{"Cannot send", sp.SendUnavailable})
	}
	printTitle("Node & sync")
	printBox(kvLines(rows))
	printWarn("Incoming payments and competing spends normally appear after confirmation.")

	return nodeActions(c)
}

// nodeActions offers the daemon-lifecycle actions that belong with the
// node status: currently just stopping the daemon.
func nodeActions(c *client) error {
	const (
		opBack = "back"
		opStop = "stop"
	)
	choice := opBack
	submitted, err := runForm(newForm(huh.NewGroup(
		huh.NewSelect[string]().
			Title("").
			Options(
				huh.NewOption("Back", opBack),
				huh.NewOption("Stop the daemon and quit", opStop),
			).
			Value(&choice),
	)))
	if err != nil || !submitted || choice == opBack {
		return err
	}

	confirmed, err := confirm("Stop the oyster daemon?",
		"It goes offline for every client (prlctl, the desktop wallet, this CLI),\n"+
			"keys are unloaded from memory, and oystercli will exit. Restart later by\n"+
			"running oystercli again and choosing \"Start oyster now\".",
		"Stop it", "Cancel", false)
	if err != nil {
		return err
	}
	if !confirmed {
		printWarn("Left the daemon running.")
		return nil
	}

	if err := c.stopDaemon(); err != nil {
		return err
	}
	printSuccess("oyster is stopping.")
	return errQuit
}
