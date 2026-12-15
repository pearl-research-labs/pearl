// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	_ "net/http/pprof" // nolint:gosec
	"os"
	"os/signal"
	"path/filepath"

	neutrino "github.com/pearl-research-labs/pearl/spv"
	"github.com/pearl-research-labs/pearl/spv/headerfs"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/rpc/jsonrpc"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

var (
	cfg *config
)

func main() {
	// Work around defer not working after os.Exit.
	if err := walletMain(); err != nil {
		os.Exit(1)
	}
}

// walletMain is a work-around main function that is required since deferred
// functions (such as log flushing) are not called with calls to os.Exit.
// Instead, main runs this function and checks for a non-nil error, at which
// point any defers have already run, and if the error is non-nil, the program
// can be exited with an error exit status.
func walletMain() error {
	// Load configuration and parse command line.  This function also
	// initializes logging and configures it accordingly.
	tcfg, _, err := loadConfig()
	if err != nil {
		return err
	}
	cfg = tcfg
	defer func() {
		if logRotator != nil {
			logRotator.Close()
		}
	}()

	// Show version at startup.
	log.Infof("Version %s", version())

	if cfg.Profile != "" {
		go func() {
			listenAddr := profileListenAddr(cfg.Profile)
			log.Infof("Profile server listening on %s", listenAddr)
			profileRedirect := http.RedirectHandler("/debug/pprof",
				http.StatusSeeOther)
			http.Handle("/", profileRedirect)
			log.Errorf("%v", http.ListenAndServe(listenAddr, nil))
		}()
	}

	dbDir := networkDir(cfg.AppDataDir.Value, activeNet.Params)
	loader := wallet.NewLoader(activeNet.Params, dbDir, cfg.DBTimeout)

	w, rpcServer, err := openWalletAndRPC(loader)
	if err != nil {
		return err
	}

	stop, err := startChain(w, dbDir)
	if err != nil {
		shutdown(rpcServer, loader)
		return err
	}
	defer stop()

	// Handle the shutdown signals only now that start-up has finished: until here an interrupt, for example during a
	// long wallet open, ends the process through the default signal action.  The handling stays installed until the
	// process exits, so an interrupt during shutdown is ignored.
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, signals...)
	runUntilShutdown(sigs, rpcServer, loader)
	return nil
}

// profileListenAddr returns the address of the profiling server for the given port.  It listens on loopback only, as
// pearld's does.
func profileListenAddr(port string) string {
	return net.JoinHostPort("127.0.0.1", port)
}

// openWalletAndRPC opens the wallet and then serves the JSON-RPC server for it.  The RPC credentials and the TLS key
// pair are checked before the wallet opens, so a configuration error does not wait for the open.  The RPC listeners
// bind after it, and when none binds the wallet is unloaded again, which closes its database.
func openWalletAndRPC(loader *wallet.Loader) (*wallet.Wallet, *jsonrpc.Server, error) {
	listen, err := prepareRPC()
	if err != nil {
		log.Errorf("Unable to create RPC server: %v", err)
		return nil, nil, err
	}

	// Load the wallet database.  It must have been created already or this will return an appropriate error.
	w, err := loader.OpenExistingWallet([]byte(cfg.WalletPass))
	if err != nil {
		log.Error(err)
		return nil, nil, err
	}

	listeners, err := openRPCListeners(listen)
	if err != nil {
		log.Errorf("Unable to create RPC server: %v", err)
		unloadWallet(loader)
		return nil, nil, err
	}
	return w, serveRPC(w, listeners), nil
}

// shutdown stops the RPC server, which stops the wallet and the chain client, and then unloads the wallet, which
// closes its database.
func shutdown(rpcServer *jsonrpc.Server, loader *wallet.Loader) {
	log.Warn("Stopping RPC server...")
	rpcServer.Stop()
	log.Info("RPC server shutdown")
	unloadWallet(loader)
}

// unloadWallet unloads the wallet and closes its database, logging a failure.
func unloadWallet(loader *wallet.Loader) {
	err := loader.UnloadWallet()
	if err != nil && !errors.Is(err, wallet.ErrNotLoaded) {
		log.Errorf("Failed to close wallet: %v", err)
	}
}

// startChain attaches one service for the lifetime of this wallet. Peer
// reconnection belongs to Neutrino and never restarts the wallet.
func startChain(w *wallet.Wallet, netDir string) (func(), error) {
	client, stop, err := newSPVChainClient(netDir)
	if err != nil {
		return nil, err
	}
	client.SetStartTime(w.Manager.Birthday())
	if err := client.Start(context.Background()); err != nil {
		log.Errorf("Cannot start chain service: %v", err)
		stop()
		return nil, err
	}
	w.Synchronize(client)
	return stop, nil
}

// newSPVChainClient opens neutrino.db in netDir and creates the SPV chain service on it.  It returns a chain client
// and a cleanup function. The client stops the service to unblock outstanding requests. Cleanup also stops it
// if startup failed, then closes the database after the wallet workers are done.
func newSPVChainClient(netDir string) (*chain.NeutrinoClient, func(), error) {
	spvdb, err := walletdb.Create("bdb", filepath.Join(netDir, "neutrino.db"), true, cfg.DBTimeout, false)
	if err != nil {
		log.Errorf("Unable to create Neutrino DB: %s", err)
		return nil, nil, err
	}
	chainService, err := neutrino.NewChainService(
		neutrino.Config{
			DataDir:      netDir,
			Database:     spvdb,
			ChainParams:  *activeNet.Params,
			ConnectPeers: cfg.ConnectPeers,
			AddPeers:     cfg.AddPeers,
		})
	if err != nil {
		if errors.Is(err, headerfs.ErrMissingTip) {
			err = fmt.Errorf("%w. Stop Oyster and move neutrino.db, block_headers.bin and "+
				"reg_filter_headers.bin aside together in %s. Leave wallet.db in place", err, netDir)
		}
		log.Errorf("Cannot start P2P service: %v", err)
		closeSPVDB(spvdb)
		return nil, nil, err
	}
	stop := func() { stopChainService(chainService, spvdb) }
	return chain.NewNeutrinoClient(activeNet.Params, chainService), stop, nil
}

// stopChainService stops the SPV chain service and then closes the database it runs on, so that no goroutine of the
// service uses the database once it is closed.  The service must have been started: ChainService.Stop waits for
// goroutines that only Start launches.
func stopChainService(chainService interface{ Stop() error }, spvdb walletdb.DB) {
	if err := chainService.Stop(); err != nil {
		log.Errorf("Failed to stop Neutrino ChainService: %v", err)
	}
	closeSPVDB(spvdb)
}

// closeSPVDB closes neutrino.db, logging a failure.
func closeSPVDB(spvdb walletdb.DB) {
	if err := spvdb.Close(); err != nil {
		log.Errorf("Failed to close Neutrino DB: %v", err)
	}
}
