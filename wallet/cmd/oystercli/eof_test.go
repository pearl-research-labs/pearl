// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"charm.land/lipgloss/v2"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// endOfInput puts the process in accessible mode with input on stdin followed by the end of input, as a script piped
// into oystercli gives it. Output goes to a file, so a screen that keeps printing never blocks. printed restores the
// terminal and returns what was printed, without styling.
//
// It swaps os.Stdin, os.Stdout and lipgloss's writer for the whole process. That is safe because t.Setenv already
// forbids running such a test in parallel.
func endOfInput(t *testing.T, input string) (printed func() string) {
	t.Helper()
	t.Setenv("ACCESSIBLE", "1")

	in, inW, err := os.Pipe()
	require.NoError(t, err)
	_, err = inW.WriteString(input)
	require.NoError(t, err)
	require.NoError(t, inW.Close())
	out, err := os.Create(filepath.Join(t.TempDir(), "out"))
	require.NoError(t, err)

	oldIn, oldOut, oldWriter := os.Stdin, os.Stdout, lipgloss.Writer.Forward
	os.Stdin, os.Stdout = in, out
	lipgloss.Writer.Forward = out
	var once sync.Once
	restore := func() {
		once.Do(func() {
			os.Stdin, os.Stdout = oldIn, oldOut
			lipgloss.Writer.Forward = oldWriter
		})
	}
	t.Cleanup(func() {
		restore()
		_ = in.Close()
		_ = out.Close()
	})

	return func() string {
		t.Helper()
		restore()
		b, err := os.ReadFile(out.Name())
		require.NoError(t, err)
		return stripANSI(string(b))
	}
}

// Run the EOF cases in a process we can stop and join if a screen keeps prompting.
// A stuck screen must not outlive the test and keep using its redirected terminal.
func TestEndOfInput(t *testing.T) {
	const child = "OYSTERCLI_TEST_EOF"
	if os.Getenv(child) != "1" {
		ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestEndOfInput$", "-test.timeout=10s", "-test.v")
		cmd.Env = append(os.Environ(), child+"=1", "TMPDIR="+t.TempDir())
		output, err := cmd.CombinedOutput()
		require.NoError(t, err, "%s", output)
		return
	}

	t.Run("Submenu", testSubmenuEOF)
	t.Run("SubmenuItem", testSubmenuItemEOF)
	t.Run("Confirm", testConfirmEOF)
	t.Run("MainMenu", testMainMenuEOF)
	t.Run("Send", testSendEOF)
	t.Run("Coins", testCoinsEOF)
	t.Run("Screens", testScreensEOF)
	t.Run("AccountsScript", testAccountsScript)
}

func callsOf(calls []string, method string) int {
	n := 0
	for _, call := range calls {
		if call == method || strings.HasPrefix(call, method+"[") {
			n++
		}
	}
	return n
}

// Every menu returns at the end of input with an error that wraps io.EOF, after running each answer actually given
// once, and never takes the end of input as a choice.
func testSubmenuEOF(t *testing.T) {
	tests := []struct {
		name      string
		input     string
		wantFirst int
		wantEOF   bool
	}{
		{"no input", "", 0, true},
		{"one answer, then the end", "1\n", 1, true},
		{"Enter takes the first item, then the end", "\n", 1, true},
		{"an unterminated last answer still counts", "1", 1, true},
		{"the same item twice", "1\n1\n", 2, true},
		{"Back ends the menu before the end of input", "1\n3\n", 1, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			printed := endOfInput(t, tt.input)
			var first, second int
			err := runSubmenu("Test menu", nil,
				submenuItem{"First", func() error { first++; return nil }},
				submenuItem{"Second", func() error { second++; return nil }},
			)
			out := printed()

			if tt.wantEOF {
				require.ErrorIs(t, err, io.EOF)
			} else {
				require.NoError(t, err)
			}
			assert.Equal(t, tt.wantFirst, first, "first item runs")
			assert.Zero(t, second, "second item runs")
			assert.NotContains(t, out, "input ended", "the end of input is reported once, by main")
		})
	}
}

// An item that fails at the end of input ends the submenu with that error instead of printing it and showing the
// menu again.
func testSubmenuItemEOF(t *testing.T) {
	printed := endOfInput(t, "1\n")
	var prepared int
	err := runSubmenu("Test menu", func() (string, error) { prepared++; return "", nil },
		submenuItem{"Ask", func() error {
			_, err := confirm("Sure?", "", "Yes", "No", true)
			return err
		}},
	)
	out := printed()

	require.ErrorIs(t, err, io.EOF)
	assert.Equal(t, 1, prepared, "the menu is not drawn again after the end of input")
	assert.NotContains(t, out, "input ended")
}

// A confirm at the end of input is never an answer, whatever is preselected. Once input has ended every later prompt
// fails at once, so a screen that ignores one error still cannot loop.
func testConfirmEOF(t *testing.T) {
	for _, preselected := range []bool{true, false} {
		t.Run(fmt.Sprintf("preselected=%v", preselected), func(t *testing.T) {
			printed := endOfInput(t, "")

			got, err := confirm("First?", "", "Yes", "No", preselected)
			require.ErrorIs(t, err, io.EOF)
			assert.False(t, got)

			got, err = confirm("Second?", "", "Yes", "No", preselected)
			require.ErrorIs(t, err, io.EOF)
			assert.False(t, got)

			assert.NotContains(t, printed(), "Second?", "a prompt after the end of input is not shown")
		})
	}
}

func testMainMenuEOF(t *testing.T) {
	tests := []struct {
		name        string
		input       string
		wantEOF     bool
		wantAddress int
		wantOut     string
	}{
		{"no input opens no screen", "", true, 0, ""},
		{"Receive answered in full runs once", "3\n1\n", true, 1, mainAddr},
		{"Receive cut short runs nothing", "3\n", true, 0, ""},
		{"Quit still says goodbye", "10\n", false, 0, "Goodbye."},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wallet := newFakeWallet(map[string]float64{"default": 1})
			out, err := runScreen(t, wallet, tt.input, runMenu)
			if tt.wantEOF {
				require.ErrorIs(t, err, io.EOF)
				assert.NotContains(t, out, "Goodbye.", "the end of input is not a Quit")
			} else {
				require.NoError(t, err)
			}
			calls := wallet.called()
			assert.Equal(t, tt.wantAddress, callsOf(calls, "getnewaddress"))
			assert.Zero(t, callsOf(calls, "getaccountaddress"))
			assert.Contains(t, out, tt.wantOut)
			assert.NotContains(t, out, "input ended", "the end of input is reported once, by main")
		})
	}
}

// Only explicit confirmation may send a payment. Enter and EOF both leave the wallet untouched.
func testSendEOF(t *testing.T) {
	const txid = "aa11bc0de2331fd6bb381f5bdc37a20c1c92cd6b71dc7f7f7ea9c1f0b4a1c2d3"
	form := mainAddr + "\n1\n\n"
	tests := []struct {
		name     string
		input    string
		wantEOF  bool
		wantSent int
	}{
		{"the end of input at the confirm sends nothing", form, true, 0},
		{"the end of input inside the form sends nothing", mainAddr + "\n", true, 0},
		{"a confirmed send then the end of input sends once", form + "y\n", false, 1},
		{"Enter accepts Cancel and sends nothing", form + "\n", false, 0},
		{"a cancelled send then the end of input sends nothing", form + "n\n", false, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wallet := newFakeWallet(map[string]float64{"default": 5})
			c, _ := fakeRPCClient(t, func(req rpcRequest) any {
				if req.Method == "getbalancesnapshot" {
					return map[string]any{"available": 500000000}
				}
				if req.Method == "getpaymentquote" {
					return map[string]any{"amount": 100000000, "fee": 154}
				}
				if req.Method == "walletislocked" {
					return false
				}
				if req.Method == "sendpayment" {
					wallet.respond(req)
					return map[string]any{"txid": txid}
				}
				return wallet.respond(req)
			})
			printed := endOfInput(t, tt.input)

			err := sendScreen(c)
			printed()

			if tt.wantEOF {
				require.ErrorIs(t, err, io.EOF)
			} else {
				require.NoError(t, err)
			}
			assert.Equal(t, tt.wantSent, callsOf(wallet.called(), "sendpayment"))
		})
	}
}

func testCoinsEOF(t *testing.T) {
	resetCoinMetaCache(t)
	wallet, _, _ := newFakeCoinWallet("eof", 3, 1)
	c, _ := fakeRPCClient(t, wallet.respond)
	printed := endOfInput(t, "")

	err := coinsScreen(c)
	out := printed()

	require.ErrorIs(t, err, io.EOF)
	assert.Empty(t, wallet.changes, "no lock changes")
	assert.NotContains(t, out, "No changes.", "the preselected ticks are not applied")
}

// The other screens with a prompt loop of their own end at the end of input too.
func testScreensEOF(t *testing.T) {
	tests := []struct {
		name  string
		input string
		run   func(t *testing.T, c *client) error
	}{
		{"accounts", "", func(_ *testing.T, c *client) error { return accountsScreen(c) }},
		{"security", "", func(_ *testing.T, c *client) error { return securityScreen(c) }},
		{"troubleshoot", "", func(_ *testing.T, c *client) error { return troubleshootScreen(c) }},
		{"console", "", func(_ *testing.T, c *client) error { return consoleScreen(c) }},
		{"logs", "", func(t *testing.T, _ *client) error { return logsScreen(configWithWalletDB(t)) }},
		{"logs after showing the tail", "1\n", func(t *testing.T, _ *client) error {
			return logsScreen(configWithWalletDB(t))
		}},
		{"transactions", "", func(_ *testing.T, c *client) error { return transactionsScreen(c) }},
		{"seed backup", "", func(_ *testing.T, _ *client) error { return seedBackupCeremony("abandon ability") }},
		{"node actions", "", func(_ *testing.T, c *client) error { return nodeActions(c) }},
		{"triage", "", func(t *testing.T, _ *client) error {
			_, err := runTriage(configWithWalletDB(t), errors.New("x509: certificate signed by unknown authority"))
			return err
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wallet := newFakeWallet(map[string]float64{"default": 1})
			history, _ := syntheticHistory(3)
			txs := fakeDaemonHistory(history)
			c, _ := fakeRPCClient(t, func(req rpcRequest) any {
				if req.Method == "listtransactions" {
					return txs(req)
				}
				return wallet.respond(req)
			})
			printed := endOfInput(t, tt.input)

			err := tt.run(t, c)
			printed()

			require.ErrorIs(t, err, io.EOF)
			for _, call := range wallet.called() {
				method, _, _ := strings.Cut(call, "[")
				assert.NotContains(t, []string{"walletlock", "stop"}, method,
					"no action runs at the end of input")
			}
		})
	}
}

// The accounts submenu with a script that shows an account's addresses and then ends: the addresses are fetched once.
func testAccountsScript(t *testing.T) {
	wallet := newFakeWallet(map[string]float64{"default": 1})
	_, err := runScreen(t, wallet, "1\n1\n", accountsScreen)
	require.ErrorIs(t, err, io.EOF)
	assert.Equal(t, []string{"listaccounts[0]", "getaddressesbyaccount[default]", "listaccounts[0]"}, wallet.called())
}

// lineInput hands out one line per Read whatever the buffer size, ends an unterminated last line, and keeps reporting
// the end of input once reached.
func TestLineInput(t *testing.T) {
	for _, size := range []int{2, 4096} {
		t.Run(fmt.Sprintf("buffer %d", size), func(t *testing.T) {
			r, w, err := os.Pipe()
			require.NoError(t, err)
			t.Cleanup(func() { _ = r.Close() })
			_, err = w.WriteString("12\n\nabc")
			require.NoError(t, err)
			require.NoError(t, w.Close())

			l := newLineInput(r)
			var reads []string
			buf := make([]byte, size)
			for {
				n, err := l.Read(buf)
				if err != nil {
					require.ErrorIs(t, err, io.EOF)
					require.Zero(t, n)
					break
				}
				reads = append(reads, string(buf[:n]))
			}
			assert.Equal(t, "12\n\nabc\n", strings.Join(reads, ""))
			for _, read := range reads {
				assert.LessOrEqual(t, strings.Count(read, "\n"), 1, "one line per read")
			}
			require.ErrorIs(t, l.err, io.EOF)
			_, err = l.Read(buf)
			require.ErrorIs(t, err, io.EOF, "the end of input stays")
			assert.Equal(t, r.Fd(), l.Fd())
		})
	}
}
