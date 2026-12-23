// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

// troubleshootScreen groups the diagnostic tools.
func troubleshootScreen(c *client) error {
	return runSubmenu("Troubleshoot", nil,
		submenuItem{"RPC console         run any wallet or node RPC", func() error { return consoleScreen(c) }},
		submenuItem{"Doctor              full connectivity and state checkup", func() error {
			runDoctor(c.cfg, c)
			return nil
		}},
		submenuItem{"Logs                inspect the oyster log file", func() error { return logsScreen(c.cfg) }},
	)
}
