// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"context"
	"fmt"
	"net"
	"net/http"
	_ "net/http/pprof" // nolint:gosec
	"os"
	"path/filepath"
	"runtime"
	"sync"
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

	// chainClientRetryMin and chainClientRetryMax bound the delay between attempts to start the chain client.
	chainClientRetryMin = time.Second
	chainClientRetryMax = 30 * time.Second

	// connectChainClient, onConnectRetryWait, and beforeReconnectRestart are test seams for rpcClientConnectLoop.
	connectChainClient     = startChainClient
	onConnectRetryWait     func(time.Duration)
	beforeReconnectRestart func()

	// chainLoopStopTimeout bounds how long shutdown waits for the chain client to close its files, so a chain service
	// that is slow to stop can't hold up the exit.
	chainLoopStopTimeout = 5 * time.Second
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
			listenAddr := net.JoinHostPort("", cfg.Profile)
			log.Infof("Profile server listening on %s", listenAddr)
			profileRedirect := http.RedirectHandler("/debug/pprof",
				http.StatusSeeOther)
			http.Handle("/", profileRedirect)
			log.Errorf("%v", http.ListenAndServe(listenAddr, nil))
		}()
	}

	dbDir := networkDir(cfg.AppDataDir.Value, activeNet.Params)
	loader := wallet.NewLoader(
		activeNet.Params, dbDir, true, cfg.DBTimeout, 250,
	)

	rpcServer, err := startRPCServer(loader)
	if err != nil {
		log.Errorf("Unable to create RPC server: %v", err)
		return err
	}

	return runWalletDaemon(defaultInterrupt, rpcServer, loader,
		func() error {
			_, err := loader.OpenExistingWallet([]byte(cfg.WalletPass), true)
			return err
		},
		func(ctx context.Context, usersStopped <-chan struct{}, gate *restartGate) {
			rpcClientConnectLoop(ctx, usersStopped, gate, rpcServer, loader)
		},
	)
}

// restartGate serializes reconnect Wallet.Start against daemon shutdown so a
// late Start cannot swap w.quit between rpcServer.Stop's wallet.Stop and
// wallet.WaitForShutdown.
type restartGate struct {
	mu     sync.Mutex
	closed bool
}

func (g *restartGate) close() {
	g.mu.Lock()
	g.closed = true
	g.mu.Unlock()
}

func (g *restartGate) startWallet(ctx context.Context, w *wallet.Wallet) bool {
	if g != nil {
		g.mu.Lock()
		defer g.mu.Unlock()
		if g.closed {
			return false
		}
	}
	if ctx.Err() != nil {
		return false
	}
	if beforeReconnectRestart != nil {
		beforeReconnectRestart()
	}
	w.Start()
	return true
}

func runWalletDaemon(
	ih *interruptHandler, rpcServer *jsonrpc.Server, loader *wallet.Loader,
	openWallet func() error,
	runChainLoop func(ctx context.Context, usersStopped <-chan struct{}, gate *restartGate),
) error {

	if rpcServer != nil {
		loader.RunAfterLoad(func(w *wallet.Wallet) { rpcServer.RegisterWallet(w) })
	}

	// Open the wallet before starting the chain loop so an early failure never opens SPV files.
	if err := openWallet(); err != nil {
		log.Error(err)
		if rpcServer != nil {
			rpcServer.Stop()
		}
		return err
	}

	chainCtx, cancelChain := context.WithCancel(context.Background())
	defer cancelChain()
	usersStopped := make(chan struct{})
	var closeUsersOnce sync.Once
	markUsersStopped := func() { closeUsersOnce.Do(func() { close(usersStopped) }) }
	defer markUsersStopped()

	gate := &restartGate{}
	chainLoopDone := make(chan struct{})
	go func() {
		defer close(chainLoopDone)
		runChainLoop(chainCtx, usersStopped, gate)
	}()

	var chainStopErr error

	// Register all handlers atomically before forwarding RPC stop requests so startup cannot race shutdown.
	// LIFO order: cancel chain context -> stop RPC server -> unload wallet -> release SPV files -> bounded wait.
	ih.add(
		func() {
			select {
			case <-chainLoopDone:
			case <-time.After(chainLoopStopTimeout):
				msg := "timed out after %s waiting for chain client to stop"
				if cfg == nil || cfg.UseSPV {
					msg += "; SPV database and header files may not have closed cleanly"
				}
				chainStopErr = fmt.Errorf(msg, chainLoopStopTimeout)
				log.Error(chainStopErr)
			}
		},
		func() {
			if err := loader.UnloadWallet(); err != nil && err != wallet.ErrNotLoaded {
				log.Errorf("Failed to close wallet: %v", err)
			}
			markUsersStopped()
		},
		func() {
			if rpcServer != nil {
				log.Warn("Stopping RPC server...")
				rpcServer.Stop()
				log.Info("RPC server shutdown")
			}
		},
		func() {
			cancelChain()
			gate.close()
		},
	)

	if rpcServer != nil {
		go func() {
			select {
			case <-rpcServer.RequestProcessShutdown():
				ih.simulateInterrupt()
			case <-ih.doneChan():
			}
		}()
	}

	<-ih.doneChan()
	if chainStopErr != nil {
		return chainStopErr
	}
	log.Info("Shutdown complete")
	return nil
}

// rpcClientConnectLoop continuously attempts a connection to the consensus RPC
// server and attaches it to the loaded wallet and RPC server. If usersStopped
// is non-nil, context-canceled teardown waits for usersStopped before releasing
// ChainService and neutrino.db.
func rpcClientConnectLoop(
	ctx context.Context, usersStopped <-chan struct{}, gate *restartGate,
	rpcServer *jsonrpc.Server, loader *wallet.Loader,
) {

	var certs []byte
	if !cfg.UseSPV {
		certs = readCAFile()
	}

	netDir := networkDir(cfg.AppDataDir.Value, activeNet.Params)
	retryDelay := chainClientRetryMin
	syncDataReset := false

	for ctx.Err() == nil {
		chainClient, release, err := connectChainClient(ctx, netDir, certs)
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			// Resetting more than once can't help and would only throw away sync progress repeatedly.
			if cfg.UseSPV && !syncDataReset && isSyncDataCorrupt(err) && resetSyncData(netDir) == nil {
				syncDataReset = true
				continue
			}

			if onConnectRetryWait != nil {
				onConnectRetryWait(retryDelay)
			}
			select {
			case <-time.After(retryDelay):
			case <-ctx.Done():
				return
			}
			retryDelay = min(2*retryDelay, chainClientRetryMax)
			continue
		}
		retryDelay = chainClientRetryMin

		if ctx.Err() != nil {
			chainClient.Stop()
			chainClient.WaitForShutdown()
			release()
			return
		}

		associateRPCClient := func(w *wallet.Wallet) {
			w.SynchronizeRPC(chainClient)
			if rpcServer != nil {
				rpcServer.SetChainServer(chainClient)
			}
		}
		mu := new(sync.Mutex)
		loader.RunAfterLoad(func(w *wallet.Wallet) {
			mu.Lock()
			associate := associateRPCClient
			mu.Unlock()
			if associate != nil {
				associate(w)
			}
		})

		stopOnCancel := context.AfterFunc(ctx, chainClient.Stop)
		chainClient.WaitForShutdown()
		stopOnCancel()

		mu.Lock()
		associateRPCClient = nil
		mu.Unlock()

		if !teardownChainClient(ctx, usersStopped, gate, rpcServer, loader, release) {
			return
		}
	}
}

func teardownChainClient(
	ctx context.Context, usersStopped <-chan struct{}, gate *restartGate,
	rpcServer *jsonrpc.Server, loader *wallet.Loader, release func(),
) bool {

	finish := func() {
		if ctx.Err() != nil && usersStopped != nil {
			<-usersStopped
		}
		if rpcServer != nil {
			rpcServer.SetChainServer(nil)
		}
		release()
	}
	if ctx.Err() != nil {
		finish()
		return false
	}
	loadedWallet, ok := loader.LoadedWallet()
	if !ok {
		finish()
		return ctx.Err() == nil
	}
	if loadedWallet.ShuttingDown() {
		finish()
		return false
	}

	loadedWallet.SetChainSynced(false)

	// TODO Or: avoid stopping and restarting the wallet when replacing the chain client.
	loadedWallet.Stop()
	if rpcServer != nil {
		rpcServer.SetChainServer(nil)
	}
	loadedWallet.WaitForShutdown()
	finish()
	if ctx.Err() != nil {
		return false
	}

	return gate.startWallet(ctx, loadedWallet)
}

// startChainClient starts the chain client and returns a release hook; on error
// or cancellation it leaves no SPV files or DB handles open.
func startChainClient(ctx context.Context, netDir string, certs []byte) (chain.Interface, func(), error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if !cfg.UseSPV {
		chainClient, err := startChainRPC(ctx, certs)
		if err != nil {
			log.Errorf("Unable to open connection to consensus RPC server: %v", err)
			return nil, nil, err
		}
		return chainClient, func() {}, nil
	}

	spvdb, err := walletdb.Create("bdb", filepath.Join(netDir, neutrinoDBName), true, cfg.DBTimeout, false)
	if err != nil {
		err = classifyNeutrinoDBErr(err)
		log.Errorf("Unable to create Neutrino DB: %s", err)
		return nil, nil, err
	}
	chainService, err := neutrino.NewChainService(neutrino.Config{
		DataDir:      netDir,
		Database:     spvdb,
		ChainParams:  *activeNet.Params,
		ConnectPeers: cfg.ConnectPeers,
		AddPeers:     cfg.AddPeers,
	})
	if err != nil {
		log.Errorf("Couldn't create Neutrino ChainService: %s", err)
		if closeErr := spvdb.Close(); closeErr != nil {
			log.Warnf("Couldn't close Neutrino DB: %s", closeErr)
		}
		return nil, nil, err
	}

	// Stop ChainService before closing spvdb because header stores use the DB until Stop completes.
	release := func() {
		if err := chainService.Stop(); err != nil {
			log.Errorf("Couldn't stop Neutrino ChainService: %s", err)
		}
		if err := spvdb.Close(); err != nil {
			log.Warnf("Couldn't close Neutrino DB: %s", err)
		}
	}
	if err := ctx.Err(); err != nil {
		release()
		return nil, nil, err
	}

	chainClient := chain.NewNeutrinoClient(activeNet.Params, chainService)
	if err := chainClient.Start(ctx); err != nil {
		log.Errorf("Couldn't start Neutrino client: %s", err)
		release()
		return nil, nil, err
	}
	return chainClient, release, nil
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

// startChainRPC makes a single attempt so rpcClientConnectLoop owns retries,
// honors ctx cancellation, and stops the client on failure to avoid leaking wsReconnectHandler.
func startChainRPC(ctx context.Context, certs []byte) (*chain.RPCClient, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	log.Infof("Attempting RPC client connection to %v", cfg.RPCConnect)
	rpcc, err := chain.NewRPCClient(activeNet.Params, cfg.RPCConnect,
		cfg.PearldUsername, cfg.PearldPassword, certs, cfg.DisableClientTLS, 1)
	if err != nil {
		return nil, err
	}

	started := make(chan error, 1)
	go func() { started <- rpcc.Start(ctx) }()

	select {
	case err = <-started:
		if err == nil {
			err = ctx.Err()
		}
		if err != nil {
			rpcc.Stop()
			return nil, err
		}
		return rpcc, nil
	case <-ctx.Done():
		// Stop once the single Connect attempt unwinds so wsReconnectHandler cannot outlive cancellation.
		go func() {
			<-started
			rpcc.Stop()
		}()
		return nil, ctx.Err()
	}
}
