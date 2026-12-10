// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"context"
	"net"
	"net/http"
	_ "net/http/pprof" // nolint:gosec
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"time"

	neutrino "github.com/pearl-research-labs/pearl/spv"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/rpc/jsonrpc"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

var (
	cfg *config
)

func main() {
	// Use all processor cores.
	runtime.GOMAXPROCS(runtime.NumCPU())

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

	// Initialise key scopes to match the active network's coin type.
	// This ensures the BIP-86 derivation path,
	// m/86'/1'/0'/0/0 on testnet, m/86'/808276'/0'/0/0 on mainnet.
	waddrmgr.InitKeyScopes(activeNet.Params.HDCoinType)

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

	// Create and start the chain RPC client, which keeps the wallet synced.
	go rpcClientConnectLoop(rpcServer, loader, w)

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
	if err != nil && err != wallet.ErrNotLoaded {
		log.Errorf("Failed to close wallet: %v", err)
	}
}

// rpcClientConnectLoop continuously attempts a connection to the consensus RPC
// server.  When a connection is established, the client is used to sync the
// opened wallet w.
//
// The connected chain RPC client is associated with the wallet RPC server for
// passthrough and to enable methods that require chain state.
func rpcClientConnectLoop(rpcServer *jsonrpc.Server, loader *wallet.Loader, w *wallet.Wallet) {
	var certs []byte
	if !cfg.UseSPV {
		certs = readCAFile()
	}

	for {
		var (
			chainClient chain.Interface
			stopSPV     = func() {}
			err         error
		)

		if cfg.UseSPV {
			var neutrinoClient *chain.NeutrinoClient
			neutrinoClient, stopSPV, err = newSPVChainClient(networkDir(cfg.AppDataDir.Value, activeNet.Params))
			if err != nil {
				time.Sleep(retryDelay)
				continue
			}
			chainClient = neutrinoClient
			err = chainClient.Start(context.Background())
			if err != nil {
				log.Errorf("Couldn't start Neutrino client: %s", err)
			}
		} else {
			chainClient, err = startChainRPC(certs)
			if err != nil {
				log.Errorf("Unable to open connection to consensus RPC server: %v", err)
				time.Sleep(retryDelay)
				continue
			}
		}

		w.SynchronizeRPC(chainClient)
		rpcServer.SetChainServer(chainClient)

		chainClient.WaitForShutdown()

		// The SPV chain service is stopped on every path, but only once the wallet no longer uses the chain client.
		loadedWallet, ok := loader.LoadedWallet()
		if ok {
			// Do not attempt a reconnect when the wallet was
			// explicitly stopped.
			if loadedWallet.ShuttingDown() {
				loadedWallet.WaitForShutdown()
				stopSPV()
				return
			}

			loadedWallet.SetChainSynced(false)

			// TODO: Rework the wallet so changing the RPC client
			// does not require stopping and restarting everything.
			loadedWallet.Stop()
			loadedWallet.WaitForShutdown()
			stopSPV()
			loadedWallet.Start()
		} else {
			stopSPV()
		}
	}
}

// retryDelay is how long rpcClientConnectLoop waits before it tries again to create the SPV chain service or to start
// the pearld client.
const retryDelay = 5 * time.Second

// newSPVChainClient opens neutrino.db in netDir and creates the SPV chain service on it.  It returns a chain client
// for the service and the function that stops the service and then closes the database, to be called once the
// started client has shut down and the wallet no longer uses it.  On an error it has logged the error and closed
// the database again.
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
		log.Errorf("Couldn't create Neutrino ChainService: %s", err)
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

func readCAFile() []byte {
	// Read certificate file if TLS is not disabled.
	var certs []byte
	if !cfg.DisableClientTLS {
		var err error
		certs, err = os.ReadFile(cfg.CAFile.Value)
		if err != nil {
			log.Warnf("Cannot open CA file: %v", err)
			// If there's an error reading the CA file, continue
			// with nil certs and without the client connection.
			certs = nil
		}
	} else {
		log.Info("Chain server RPC TLS is disabled")
	}

	return certs
}

// startChainRPC opens a RPC client connection to a pearld server for blockchain
// services.  This function uses the RPC options from the global config and
// there is no recovery in case the server is not available or if there is an
// authentication error.  Instead, all requests to the client will simply error.
func startChainRPC(certs []byte) (*chain.RPCClient, error) {
	log.Infof("Attempting RPC client connection to %v", cfg.RPCConnect)
	rpcc, err := chain.NewRPCClient(activeNet.Params, cfg.RPCConnect,
		cfg.PearldUsername, cfg.PearldPassword, certs, cfg.DisableClientTLS)
	if err != nil {
		return nil, err
	}
	err = rpcc.Start(context.Background())
	return rpcc, err
}
