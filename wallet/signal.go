// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"os"

	"github.com/pearl-research-labs/pearl/wallet/rpc/jsonrpc"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
)

// signals defines the signals that are handled to do a clean shutdown.
// Conditional compilation is used to also include SIGTERM on Unix and Windows.
var signals = []os.Signal{os.Interrupt}

// runUntilShutdown waits until one of the shutdown signals arrives on sigs or an RPC client requests a shutdown, and
// then shuts the process components down.  It runs the shutdown once: further signals are left unread on sigs.
func runUntilShutdown(sigs <-chan os.Signal, rpcServer *jsonrpc.Server, loader *wallet.Loader) {
	select {
	case sig := <-sigs:
		log.Infof("Received signal (%s).  Shutting down...", sig)
	case <-rpcServer.RequestProcessShutdown():
		log.Info("Received shutdown request.  Shutting down...")
	}
	shutdown(rpcServer, loader)
	log.Info("Shutdown complete")
}
