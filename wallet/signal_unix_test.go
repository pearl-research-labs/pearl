// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

//go:build unix

package main

import (
	"bufio"
	"bytes"
	"errors"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/btcsuite/btclog"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	// childModeEnv selects what the test binary does when a test runs it as a child process.
	childModeEnv = "OYSTER_TEST_CHILD_MODE"
	// childArgsEnv holds the command line, one argument per line, that the child passes to main.
	childArgsEnv = "OYSTER_TEST_CHILD_ARGS"
)

// startChild runs the test named test in a child process of the test binary with childModeEnv set to mode, and
// returns the command and a reader of its standard output.
func startChild(t *testing.T, test, mode string, args []string) (*exec.Cmd, *bufio.Scanner) {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^"+test+"$", "-test.count=1")
	cmd.Env = append(os.Environ(), childModeEnv+"="+mode, childArgsEnv+"="+strings.Join(args, "\n"))
	stdout, err := cmd.StdoutPipe()
	require.NoError(t, err)
	cmd.Stderr = os.Stderr
	require.NoError(t, cmd.Start())
	t.Cleanup(func() {
		if cmd.ProcessState == nil {
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
		}
	})
	return cmd, bufio.NewScanner(stdout)
}

// shutdownLines are the main package log lines that report a shutdown, as shutdownLog extracts them.
var shutdownLines = []string{
	"Received signal",
	"Received shutdown request",
	"Stopping RPC server...",
	"RPC server shutdown",
	"Shutdown complete",
}

// shutdownLog returns the main package log lines among lines that report a shutdown, without their time and level.
func shutdownLog(lines []string) []string {
	var out []string
	for _, line := range lines {
		_, msg, ok := strings.Cut(line, " PRLW: ")
		if !ok {
			continue
		}
		for _, prefix := range shutdownLines {
			if strings.HasPrefix(msg, prefix) {
				out = append(out, msg)
				break
			}
		}
	}
	return out
}

// TestStopRequestEndsProcess runs main in a child process and pins that a stop RPC request shuts the process down
// once, logging the same lines in the same order, and that the process then exits with status 0.
func TestStopRequestEndsProcess(t *testing.T) {
	if os.Getenv(childModeEnv) == "main" {
		os.Args = append([]string{os.Args[0]}, strings.Split(os.Getenv(childArgsEnv), "\n")...)
		main()
		return
	}

	useTestConfig(t)
	dir := t.TempDir()
	appData := filepath.Join(dir, "appdata")
	require.NoError(t, os.Mkdir(appData, 0o700))
	require.NoError(t, os.Rename(createTestWallet(t), filepath.Join(appData, "simnet")))
	confPath := filepath.Join(dir, "oyster.conf")
	require.NoError(t, os.WriteFile(confPath, nil, 0o600))
	addr := freeLoopbackAddr(t)

	cmd, stdout := startChild(t, "TestStopRequestEndsProcess", "main", []string{
		"--configfile=" + confPath,
		"--appdata=" + appData,
		"--logdir=" + filepath.Join(dir, "logs"),
		"--simnet",
		"--noservertls",
		"--noclienttls",
		"--rpclisten=" + addr,
		"--rpcconnect=" + freeLoopbackAddr(t),
		"--username=" + cfg.Username,
		"--password=" + cfg.Password,
	})

	var lines []string
	for stdout.Scan() {
		lines = append(lines, stdout.Text())
		if strings.Contains(stdout.Text(), "RPCS: Listening on "+addr) {
			break
		}
	}
	require.NotEmpty(t, lines)
	require.Contains(t, lines[len(lines)-1], "Listening on", "the child exited before serving")

	result, rpcErr := callRPC(t, addr, "stop")
	assert.Equal(t, "null", rpcErr)
	assert.Equal(t, `"oyster stopping"`, result)

	for stdout.Scan() {
		lines = append(lines, stdout.Text())
	}
	require.NoError(t, cmd.Wait(), "exit status")
	assert.Equal(t, []string{
		"Received shutdown request.  Shutting down...",
		"Stopping RPC server...",
		"RPC server shutdown",
		"Shutdown complete",
	}, shutdownLog(lines))
}

// TestInterruptDuringStartUpEndsProcess pins that start-up installs no signal handling: an interrupt received once the
// wallet is open and the RPC server serves, but before start-up has finished, ends the process through the default
// signal action, as an interrupt during a long wallet open does.
func TestInterruptDuringStartUpEndsProcess(t *testing.T) {
	if os.Getenv(childModeEnv) == "startup" {
		useTestConfig(t)
		cfg.DisableServerTLS = true
		cfg.RPCListeners = []string{freeLoopbackAddr(t)}
		loader := testLoader(createTestWallet(t))
		_, _, err := openWalletAndRPC(loader)
		require.NoError(t, err)

		require.NoError(t, syscall.Kill(os.Getpid(), syscall.SIGINT))
		// The interrupt ends the process; reaching the end of the wait means it was caught.
		<-time.After(10 * time.Second)
		require.FailNow(t, "the interrupt did not end the process")
	}

	cmd, stdout := startChild(t, "TestInterruptDuringStartUpEndsProcess", "startup", nil)
	for stdout.Scan() {
	}
	err := cmd.Wait()
	var exitErr *exec.ExitError
	require.True(t, errors.As(err, &exitErr), "the child must not exit normally: %v", err)
	status, ok := exitErr.Sys().(syscall.WaitStatus)
	require.True(t, ok)
	require.True(t, status.Signaled(), "the child must end by a signal, not with status %d", status.ExitStatus())
	assert.Equal(t, syscall.SIGINT, status.Signal())
}

// lockedBuffer is a bytes.Buffer that is safe for concurrent use.
type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) lines() []string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return strings.Split(b.buf.String(), "\n")
}

// captureLog sends the main package log to a buffer for the duration of the test and returns the buffer.
func captureLog(t *testing.T) *lockedBuffer {
	t.Helper()
	buf := &lockedBuffer{}
	saved := log
	log = btclog.NewBackend(buf).Logger("PRLW")
	t.Cleanup(func() { log = saved })
	return buf
}

// TestRunUntilShutdown pins that a shutdown signal or an RPC stop request shuts the process components down once,
// with the same log lines in the same order, and leaves the RPC port unbound and the wallet database closed.  The
// signals are real ones sent to the test process once it handles them.
func TestRunUntilShutdown(t *testing.T) {
	kill := func(sig syscall.Signal) func(t *testing.T, addr string) {
		return func(t *testing.T, _ string) {
			require.NoError(t, syscall.Kill(os.Getpid(), sig))
		}
	}
	stop := func(t *testing.T, addr string) {
		result, rpcErr := callRPC(t, addr, "stop")
		assert.Equal(t, "null", rpcErr)
		assert.Equal(t, `"oyster stopping"`, result)
	}
	const (
		interrupted = "Received signal (interrupt).  Shutting down..."
		terminated  = "Received signal (terminated).  Shutting down..."
		stopped     = "Received shutdown request.  Shutting down..."
	)
	tests := []struct {
		name    string
		trigger func(t *testing.T, addr string)
		// signalled reports whether trigger sends a signal.
		signalled bool
		// first lists the accepted first log lines; with both a signal and a stop request either may win.
		first []string
	}{
		{name: "interrupt", trigger: kill(syscall.SIGINT), signalled: true, first: []string{interrupted}},
		{name: "terminate", trigger: kill(syscall.SIGTERM), signalled: true, first: []string{terminated}},
		{name: "stop request", trigger: stop, first: []string{stopped}},
		{
			name:      "interrupt and stop request",
			signalled: true,
			trigger: func(t *testing.T, addr string) {
				stop(t, addr)
				kill(syscall.SIGINT)(t, addr)
			},
			first: []string{interrupted, stopped},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			useTestConfig(t)
			cfg.DisableServerTLS = true
			dir := createTestWallet(t)
			loader := testLoader(dir)
			w, err := loader.OpenExistingWallet([]byte(cfg.WalletPass))
			require.NoError(t, err)
			buf := captureLog(t)
			lis, err := net.Listen("tcp4", "127.0.0.1:0")
			require.NoError(t, err)
			addr := lis.Addr().String()
			rpcServer := serveRPC(w, []net.Listener{lis})

			sigs := make(chan os.Signal, 1)
			signal.Notify(sigs, signals...)
			t.Cleanup(func() { signal.Stop(sigs) })

			tt.trigger(t, addr)
			runUntilShutdown(sigs, rpcServer, loader)

			got := shutdownLog(buf.lines())
			require.NotEmpty(t, got)
			assert.Contains(t, tt.first, got[0])
			assert.Equal(t, []string{"Stopping RPC server...", "RPC server shutdown", "Shutdown complete"}, got[1:])
			requireDBClosed(t, loader, dir)
			requireNotBound(t, addr)

			// A signal that was sent but not used is waited for, so that it is not delivered after the handling
			// is stopped.
			if tt.signalled && got[0] == stopped {
				<-sigs
			}
		})
	}
}
