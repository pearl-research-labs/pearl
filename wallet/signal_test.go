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
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/btcsuite/btclog"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/rpc/jsonrpc"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/stretchr/testify/require"
)

const (
	triggerOSSignal    = "os_signal"
	triggerRPCSimulate = "rpc_simulate"
)

func newTestInterruptHandler() (*interruptHandler, <-chan chan<- os.Signal) {
	registered := make(chan chan<- os.Signal, 1)
	ih := newInterruptHandler()
	ih.notify = func(c chan<- os.Signal, _ ...os.Signal) {
		select {
		case registered <- c:
		default:
		}
	}
	ih.stopNotify = func(chan<- os.Signal) {}

	return ih, registered
}

// TestInterruptHandlerStopAtEveryRegistrationPoint verifies that a shutdown
// request or OS signal arriving before, between, or after handler registrations
// never deadlocks and executes every registered handler.
func TestInterruptHandlerStopAtEveryRegistrationPoint(t *testing.T) {
	const totalHandlers = 4

	for _, triggerKind := range []string{triggerRPCSimulate, triggerOSSignal} {
		for stopAt := 0; stopAt <= totalHandlers; stopAt++ {
			name := fmt.Sprintf("%s_at_%d", triggerKind, stopAt)
			t.Run(name, func(t *testing.T) {
				ih, registered := newTestInterruptHandler()

				var (
					mu  sync.Mutex
					ran []int
				)
				fire := func() {
					if triggerKind == triggerRPCSimulate {
						ih.simulateInterrupt()
						return
					}
					ih.mu.Lock()
					ih.startLocked()
					ih.mu.Unlock()
					sigCh := <-registered
					sigCh <- os.Interrupt
				}

				done := make(chan struct{})
				go func() {
					defer close(done)
					for i := 0; i < totalHandlers; i++ {
						if i == stopAt {
							fire()
							// Wait for shutdown to finish before registering remaining
							// handlers so late-registration execution is exercised.
							if stopAt > 0 || triggerKind == triggerOSSignal {
								<-ih.doneChan()
							}
						}
						idx := i
						ih.add(func() {
							mu.Lock()
							ran = append(ran, idx)
							mu.Unlock()
						})
					}
					if stopAt == totalHandlers {
						fire()
					}
					<-ih.doneChan()
				}()

				select {
				case <-done:
				case <-time.After(5 * time.Second):
					t.Fatalf("shutdown deadlocked (%s)", name)
				}

				mu.Lock()
				defer mu.Unlock()
				require.Len(t, ran, totalHandlers)
				if stopAt == totalHandlers {
					require.Equal(t, []int{3, 2, 1, 0}, ran)
				}
			})
		}
	}
}

func startDaemonTestRPCServer(t *testing.T, loader *wallet.Loader) (*jsonrpc.Server, string) {
	t.Helper()

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)

	srv := jsonrpc.NewServer(&jsonrpc.Options{
		Username:            "user",
		Password:            "pass",
		MaxPOSTClients:      10,
		MaxWebsocketClients: 10,
	}, loader, []net.Listener{lis})
	srv.Start()
	t.Cleanup(srv.Stop)

	return srv, lis.Addr().String()
}

func sendStopRPC(t *testing.T, addr string) {
	t.Helper()

	body := strings.NewReader(`{"jsonrpc":"1.0","id":1,"method":"stop"}`)
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://"+addr+"/", body)
	require.NoError(t, err)
	req.SetBasicAuth("user", "pass")

	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)
}

// TestRunWalletDaemonStopAtEveryStartupPoint fires a stop RPC or OS signal at
// each stage of daemon startup and verifies shutdown completes without
// deadlocking.
func TestRunWalletDaemonStopAtEveryStartupPoint(t *testing.T) {
	points := []string{
		"before_start",
		"during_open_wallet",
		"on_chain_loop_start",
		"after_startup",
	}

	for _, triggerKind := range []string{"stop_rpc", triggerOSSignal} {
		for _, point := range points {
			t.Run(triggerKind+"_"+point, func(t *testing.T) {
				ih, registered := newTestInterruptHandler()
				loader := wallet.NewLoader(&chaincfg.SimNetParams, t.TempDir(), true, time.Second, 250)
				srv, addr := startDaemonTestRPCServer(t, loader)

				var (
					fireOnce sync.Once
					sigCh    chan<- os.Signal
				)
				if triggerKind == triggerOSSignal {
					// Pre-arm signal listening so signals can arrive before
					// handler registration completes.
					ih.mu.Lock()
					ih.startLocked()
					ih.mu.Unlock()
					sigCh = <-registered
				}
				fire := func() {
					fireOnce.Do(func() {
						if triggerKind == "stop_rpc" {
							sendStopRPC(t, addr)
						} else {
							sigCh <- os.Interrupt
						}
					})
				}

				if point == "before_start" {
					fire()
				}

				openDone := make(chan struct{})
				chainStarted := make(chan struct{})
				chainCanceled := make(chan struct{})

				runChainLoop := func(ctx context.Context, _ <-chan struct{}, _ *restartGate) {
					close(chainStarted)
					if point == "on_chain_loop_start" {
						fire()
					}
					<-ctx.Done()
					close(chainCanceled)
				}

				errCh := make(chan error, 1)
				go func() {
					errCh <- runWalletDaemon(ih, srv, loader, func() error {
						if point == "during_open_wallet" {
							fire()
						}
						close(openDone)
						return nil
					}, runChainLoop)
				}()

				if point == "after_startup" {
					<-openDone
					<-chainStarted
					fire()
				}

				select {
				case err := <-errCh:
					require.NoError(t, err)
				case <-time.After(5 * time.Second):
					t.Fatalf("runWalletDaemon deadlocked on %s at %s", triggerKind, point)
				}

				select {
				case <-chainCanceled:
				case <-time.After(time.Second):
					t.Fatal("chain loop was not canceled during shutdown")
				}
			})
		}
	}
}

// TestSecondSignalRestoresDefaultDuringStuckShutdown verifies that signal.Stop
// is invoked immediately on the first interrupt (before running callbacks) so a
// second signal during a stuck shutdown falls through to default OS termination.
func TestSecondSignalRestoresDefaultDuringStuckShutdown(t *testing.T) {
	require.NotNil(t, newInterruptHandler().stopNotify)

	for _, triggerKind := range []string{triggerOSSignal, triggerRPCSimulate} {
		t.Run(triggerKind, func(t *testing.T) {
			ih, registered := newTestInterruptHandler()
			stoppedCh := make(chan chan<- os.Signal, 1)
			ih.stopNotify = func(c chan<- os.Signal) {
				stoppedCh <- c
			}

			callbackEntered := make(chan struct{})
			unblockCallback := make(chan struct{})
			t.Cleanup(func() {
				select {
				case <-unblockCallback:
				default:
					close(unblockCallback)
				}
			})

			ih.add(func() {
				close(callbackEntered)
				<-unblockCallback
			})

			sigCh := <-registered
			if triggerKind == triggerOSSignal {
				sigCh <- os.Interrupt
			} else {
				ih.simulateInterrupt()
			}

			select {
			case <-callbackEntered:
			case <-time.After(5 * time.Second):
				t.Fatal("shutdown callback did not start")
			}

			// Default signal handling must already be restored while the
			// shutdown callback is still blocked.
			select {
			case got := <-stoppedCh:
				require.Equal(t, sigCh, got)
			case <-time.After(time.Second):
				t.Fatal("signal.Stop was not called before stuck shutdown callback ran")
			}

			close(unblockCallback)
			select {
			case <-ih.doneChan():
			case <-time.After(5 * time.Second):
				t.Fatal("shutdown did not finish after callback unblocked")
			}
		})
	}
}

type writeHook func([]byte)

func (fn writeHook) Write(p []byte) (int, error) {
	fn(p)
	return len(p), nil
}

// TestSignalStopRunsBeforeLogging verifies that default OS signal handling is
// restored before shutdown log I/O executes so a blocked log writer cannot
// prevent a second signal from terminating the process.
func TestSignalStopRunsBeforeLogging(t *testing.T) {
	for _, triggerKind := range []string{triggerOSSignal, triggerRPCSimulate} {
		t.Run(triggerKind, func(t *testing.T) {
			var (
				stopped        atomic.Bool
				stoppedAtWrite atomic.Bool
				logged         = make(chan struct{}, 1)
			)

			prevLog := log
			testLogger := btclog.NewBackend(writeHook(func([]byte) {
				stoppedAtWrite.Store(stopped.Load())
				select {
				case logged <- struct{}{}:
				default:
				}
			})).Logger("TEST")
			testLogger.SetLevel(btclog.LevelInfo)
			log = testLogger
			t.Cleanup(func() { log = prevLog })

			ih, registered := newTestInterruptHandler()
			ih.stopNotify = func(chan<- os.Signal) {
				stopped.Store(true)
			}
			ih.add(func() {})

			sigCh := <-registered
			if triggerKind == triggerOSSignal {
				sigCh <- os.Interrupt
			} else {
				ih.simulateInterrupt()
			}

			select {
			case <-ih.doneChan():
			case <-time.After(5 * time.Second):
				t.Fatal("shutdown did not finish")
			}
			select {
			case <-logged:
			default:
				t.Fatal("expected shutdown log entry")
			}
			require.True(t, stoppedAtWrite.Load(), "signal.Stop did not run before shutdown logging")
		})
	}
}

// TestWalletDaemonEarlyExitStopsStartedServices verifies that when opening the
// wallet fails, runWalletDaemon stops the already-started RPC server and never
// starts the chain connect loop.
func TestWalletDaemonEarlyExitStopsStartedServices(t *testing.T) {
	loader := wallet.NewLoader(&chaincfg.SimNetParams, t.TempDir(), true, time.Second, 250)
	srv, addr := startDaemonTestRPCServer(t, loader)
	ih, _ := newTestInterruptHandler()

	var chainLoopStarted atomic.Bool
	openErr := errors.New("wrong wallet passphrase")

	err := runWalletDaemon(
		ih,
		srv,
		loader,
		func() error { return openErr },
		func(ctx context.Context, _ <-chan struct{}, _ *restartGate) {
			chainLoopStarted.Store(true)
			<-ctx.Done()
		},
	)
	require.ErrorIs(t, err, openErr)
	require.False(t, chainLoopStarted.Load(), "chain loop must not start when openWallet fails")

	// The RPC server listener must already be closed before runWalletDaemon returns.
	conn, dialErr := net.DialTimeout("tcp", addr, 500*time.Millisecond)
	if conn != nil {
		_ = conn.Close()
	}
	require.Error(t, dialErr, "RPC server remained listening after early startup failure")
}

// TestRunWalletDaemonNilRPCServer verifies that runWalletDaemon handles a nil
// RPC server cleanly on both early wallet-open failure and normal shutdown.
func TestRunWalletDaemonNilRPCServer(t *testing.T) {
	t.Run("early open failure", func(t *testing.T) {
		loader := wallet.NewLoader(&chaincfg.SimNetParams, t.TempDir(), true, time.Second, 250)
		ih, _ := newTestInterruptHandler()
		openErr := errors.New("missing wallet.db")

		err := runWalletDaemon(
			ih,
			nil,
			loader,
			func() error { return openErr },
			func(ctx context.Context, _ <-chan struct{}, _ *restartGate) { <-ctx.Done() },
		)
		require.ErrorIs(t, err, openErr)
	})

	t.Run("clean shutdown", func(t *testing.T) {
		loader := wallet.NewLoader(&chaincfg.SimNetParams, t.TempDir(), true, time.Second, 250)
		ih, _ := newTestInterruptHandler()
		loopStarted := make(chan struct{})
		loopCanceled := make(chan struct{})

		errCh := make(chan error, 1)
		go func() {
			errCh <- runWalletDaemon(
				ih,
				nil,
				loader,
				func() error { return nil },
				func(ctx context.Context, _ <-chan struct{}, _ *restartGate) {
					close(loopStarted)
					<-ctx.Done()
					close(loopCanceled)
				},
			)
		}()

		<-loopStarted
		ih.simulateInterrupt()

		select {
		case err := <-errCh:
			require.NoError(t, err)
		case <-time.After(5 * time.Second):
			t.Fatal("runWalletDaemon with nil rpcServer did not shut down")
		}
		select {
		case <-loopCanceled:
		case <-time.After(time.Second):
			t.Fatal("chain loop was not canceled")
		}
	})
}
