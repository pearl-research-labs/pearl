// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"bytes"
	"fmt"
	"os"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"charm.land/lipgloss/v2"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// promptStep answers the next prompt: once after has been printed, send is typed as one line.
type promptStep struct {
	after, send string
}

// pickPrompt is what an accessible select prints when it waits for a choice.
const pickPrompt = "Enter a number between"

// scriptedSession runs the next accessible prompts against steps. It returns printed, which restores the terminal
// once the prompts are done and reports what they printed, and sofar, which reports what has been printed up to now.
// Every accessible prompt reads stdin through a buffer of its own, so each answer is written only once its prompt is
// on screen. Stdin stays open while a prompt still waits: at EOF the menus loop forever instead of going back.
func scriptedSession(t *testing.T, steps ...promptStep) (printed, sofar func() string) {
	t.Helper()
	t.Setenv("ACCESSIBLE", "1")

	in, inW, err := os.Pipe()
	require.NoError(t, err)
	out, outW, err := os.Pipe()
	require.NoError(t, err)

	var (
		mu       sync.Mutex
		buf      bytes.Buffer
		answered int
		writeErr error
	)
	done := make(chan struct{})
	go func() {
		defer close(done)
		chunk := make([]byte, 4096)
		offset := 0
		for {
			n, err := out.Read(chunk)
			mu.Lock()
			buf.Write(chunk[:n])
			for answered < len(steps) {
				step := steps[answered]
				i := strings.Index(buf.String()[offset:], step.after)
				if i < 0 {
					break
				}
				offset += i + len(step.after)
				answered++
				if _, werr := inW.WriteString(step.send + "\n"); werr != nil && writeErr == nil {
					writeErr = werr
				}
			}
			mu.Unlock()
			if err != nil {
				return
			}
		}
	}()

	oldIn, oldOut, oldWriter := os.Stdin, os.Stdout, lipgloss.Writer.Forward
	os.Stdin, os.Stdout = in, outW
	lipgloss.Writer.Forward = outW
	restore := func() {
		os.Stdin, os.Stdout = oldIn, oldOut
		lipgloss.Writer.Forward = oldWriter
	}
	t.Cleanup(restore)

	printed = func() string {
		t.Helper()
		restore()
		require.NoError(t, outW.Close())
		<-done
		require.NoError(t, inW.Close())
		require.NoError(t, in.Close())
		mu.Lock()
		defer mu.Unlock()
		require.NoError(t, writeErr)
		assert.Equal(t, len(steps), answered, "every scripted answer was used")
		return stripANSI(buf.String())
	}
	sofar = func() string {
		mu.Lock()
		defer mu.Unlock()
		return stripANSI(buf.String())
	}
	return printed, sofar
}

var ansiEscape = regexp.MustCompile("\x1b\\[[0-9;:?]*[A-Za-z]")

// stripANSI drops the styling so the golden texts below stay readable. The styles come from the same calls before
// and after any refactor of the screens, so the text is what can change.
func stripANSI(s string) string {
	return ansiEscape.ReplaceAllString(s, "")
}

// fakeWallet answers the account and security calls the submenus make, and records every call with its parameters.
type fakeWallet struct {
	mu       sync.Mutex
	calls    []string
	accounts map[string]float64
	// fail makes the nth call (counting from 1) of a method answer with errFakeRPC.
	fail   map[string]int
	count  map[string]int
	locked bool
	addrs  []string
}

// Mainnet addresses, the network fakeRPCClient dials.
const (
	mainAddr  = "prl1ptt05u0gzvrhtzxjygk0tnzy29pmgylr6nccsl349verhcs5hzqqs26rg9s"
	mainAddr2 = "prl1paardr2nczq0rx5rqpfwnvpzm497zvux64y0f7wjgcs7xuuuh2nnqksluzv"
)

var errFakeRPC = &btcjson.RPCError{Code: btcjson.ErrRPCInternal.Code, Message: "fake failure"}

func (w *fakeWallet) respond(req rpcRequest) interface{} {
	w.mu.Lock()
	defer w.mu.Unlock()
	call := req.Method
	if len(req.Params) > 0 {
		call += fmt.Sprint(req.Params)
	}
	w.calls = append(w.calls, call)
	w.count[req.Method]++
	if w.fail[req.Method] == w.count[req.Method] {
		return errFakeRPC
	}
	switch req.Method {
	case "listaccounts":
		return w.accounts
	case "createnewaccount":
		w.accounts[req.Params[0].(string)] = 0
	case "renameaccount":
		old, name := req.Params[0].(string), req.Params[1].(string)
		w.accounts[name] = w.accounts[old]
		delete(w.accounts, old)
	case "getaddressesbyaccount":
		return w.addrs
	case "walletislocked":
		return w.locked
	case "walletlock":
		w.locked = true
	case "getaccountaddress", "getnewaddress":
		return mainAddr
	}
	return nil
}

func (w *fakeWallet) called() []string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return append([]string(nil), w.calls...)
}

func newFakeWallet(accounts map[string]float64) *fakeWallet {
	return &fakeWallet{accounts: accounts, count: map[string]int{}}
}

func pick(n string) promptStep { return promptStep{pickPrompt, n} }

// screen joins printed lines, each ended by a newline. Prompts end in a space, which a raw string would hide.
func screen(lines ...string) string {
	return strings.Join(lines, "\n") + "\n"
}

// The menus as accessible mode prints them, prompt included.
var (
	accountsMenu = screen(
		"Accounts ",
		"1. Create a new account",
		"2. Rename an account",
		"3. Show addresses of an account",
		"4. Back",
		"Enter a number between 1 and 4: ",
	)
	securityMenu = screen(
		"Security ",
		"1. Unlock wallet",
		"2. Lock wallet",
		"3. Change passphrase",
		"4. Reveal private key (dangerous)",
		"5. Sign a message",
		"6. Verify a message",
		"7. Back",
		"Enter a number between 1 and 7: ",
	)
	troubleshootMenu = screen(
		"Troubleshoot ",
		"1. RPC console         run any wallet or node RPC",
		"2. Doctor              full connectivity and state checkup",
		"3. Logs                inspect the oyster log file",
		"4. Back",
		"Enter a number between 1 and 4: ",
	)
	logsMenu = screen(
		"Logs ",
		"1. Show the last 40 lines",
		"2. Show the last 200 lines",
		"3. Follow live (enter stops)",
		"4. Use a different log file",
		"5. Back",
		"Enter a number between 1 and 5: ",
	)
)

// screenTimeout bounds a scripted visit, so a screen waiting on a prompt the script does not answer fails the test
// instead of hanging it.
const screenTimeout = 10 * time.Second

// screenCase is one scripted visit of a screen against a fake wallet.
type screenCase struct {
	name      string
	accounts  map[string]float64
	fail      map[string]int
	locked    bool
	addrs     []string
	steps     []promptStep
	wantErr   string
	want      string
	wantCalls []string
}

func runScreenCases(t *testing.T, run func(*client) error, tests []screenCase) {
	t.Helper()
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wallet := newFakeWallet(tt.accounts)
			wallet.locked = tt.locked
			wallet.addrs = tt.addrs
			wallet.fail = tt.fail
			c, _ := fakeRPCClient(t, wallet.respond)
			printed, sofar := scriptedSession(t, tt.steps...)

			result := make(chan error, 1)
			go func() { result <- run(c) }()
			var err error
			select {
			case err = <-result:
			case <-time.After(screenTimeout):
				// The screen is left blocked on a prompt nobody answers, rather than looping at EOF.
				t.Fatalf("the screen still waits for input after the script; printed so far:\n%s", sofar())
			}

			out := printed()
			if tt.wantErr != "" {
				require.EqualError(t, err, tt.wantErr)
			} else {
				require.NoError(t, err)
			}
			assert.Equal(t, tt.want, out)
			assert.Equal(t, tt.wantCalls, wallet.called())
		})
	}
}

func TestAccountsScreen(t *testing.T) {
	several := func() map[string]float64 { return map[string]float64{"default": 1.5, "savings": 20, "imported": 0} }
	runScreenCases(t, accountsScreen, []screenCase{
		{
			name: "only the default account, Back",
			want: screen(
				"",
				"Accounts",
				"╭─────────────────────╮",
				"│  default  1.50 PRL  │",
				"╰─────────────────────╯",
			) +
				accountsMenu,
			wantCalls: []string{"listaccounts[0]"},
			accounts:  map[string]float64{"default": 1.5},
			steps:     []promptStep{pick("4")},
		},
		{
			name: "Enter takes the first item",
			want: screen(
				"",
				"Accounts",
				"╭─────────────────────╮",
				"│  default  1.50 PRL  │",
				"╰─────────────────────╯",
			) +
				accountsMenu +
				screen(
					"New account name ",
					"✓ Account \"spare\" created.",
					"",
					"Accounts",
					"╭─────────────────────╮",
					"│  default  1.50 PRL  │",
					"│  spare    0.00 PRL  │",
					"╰─────────────────────╯",
				) +
				accountsMenu,
			wantCalls: []string{"listaccounts[0]", "createnewaccount[spare]", "listaccounts[0]"},
			accounts:  map[string]float64{"default": 1.5},
			steps:     []promptStep{pick(""), {"New account name", "spare"}, pick("4")},
		},
		{
			name: "only the default account, rename offers the one account",
			want: screen(
				"",
				"Accounts",
				"╭─────────────────────╮",
				"│  default  1.50 PRL  │",
				"╰─────────────────────╯",
			) +
				accountsMenu +
				screen(
					"Rename which account? ",
					"1. default",
					"There is only one option available; enter the number 1:",
					"New name ",
					"✓ Renamed \"default\" to \"main\".",
					"",
					"Accounts",
					"╭──────────────────╮",
					"│  main  1.50 PRL  │",
					"╰──────────────────╯",
				) +
				accountsMenu,
			wantCalls: []string{"listaccounts[0]", "renameaccount[default main]", "listaccounts[0]"},
			accounts:  map[string]float64{"default": 1.5},
			steps: []promptStep{pick("2"), {"enter the number 1:", "1"}, {"New name", "main"},
				pick("4")},
		},
		{
			name: "several accounts: create, show addresses, rename, Back",
			want: screen(
				"",
				"Accounts",
				"╭───────────────────────╮",
				"│  default   1.50 PRL   │",
				"│  imported  0.00 PRL   │",
				"│  savings   20.00 PRL  │",
				"╰───────────────────────╯",
			) +
				accountsMenu +
				screen(
					"New account name ",
					"✓ Account \"spare\" created.",
					"",
					"Accounts",
					"╭───────────────────────╮",
					"│  default   1.50 PRL   │",
					"│  imported  0.00 PRL   │",
					"│  savings   20.00 PRL  │",
					"│  spare     0.00 PRL   │",
					"╰───────────────────────╯",
				) +
				accountsMenu +
				screen(
					"Account ",
					"1. default",
					"2. imported",
					"3. savings",
					"4. spare",
					"Enter a number between 1 and 4: ",
					"",
					"Addresses in \"savings\" (2)",
					"╭───────────────────────────────────────────────────────────────────╮",
					"│  prl1ptt05u0gzvrhtzxjygk0tnzy29pmgylr6nccsl349verhcs5hzqqs26rg9s  │",
					"│  prl1paardr2nczq0rx5rqpfwnvpzm497zvux64y0f7wjgcs7xuuuh2nnqksluzv  │",
					"╰───────────────────────────────────────────────────────────────────╯",
					"",
					"Accounts",
					"╭───────────────────────╮",
					"│  default   1.50 PRL   │",
					"│  imported  0.00 PRL   │",
					"│  savings   20.00 PRL  │",
					"│  spare     0.00 PRL   │",
					"╰───────────────────────╯",
				) +
				accountsMenu +
				screen(
					"Rename which account? ",
					"1. default",
					"2. imported",
					"3. savings",
					"4. spare",
					"Enter a number between 1 and 4: ",
					"New name ",
					"✓ Renamed \"spare\" to \"vault\".",
					"",
					"Accounts",
					"╭───────────────────────╮",
					"│  default   1.50 PRL   │",
					"│  imported  0.00 PRL   │",
					"│  savings   20.00 PRL  │",
					"│  vault     0.00 PRL   │",
					"╰───────────────────────╯",
				) +
				accountsMenu,
			wantCalls: []string{
				"listaccounts[0]",
				"createnewaccount[spare]",
				"listaccounts[0]",
				"getaddressesbyaccount[savings]",
				"listaccounts[0]",
				"renameaccount[spare vault]",
				"listaccounts[0]",
			},
			accounts: several(),
			addrs:    []string{mainAddr, mainAddr2},
			steps: []promptStep{
				pick("1"), {"New account name", "  spare  "},
				pick("3"), pick("3"),
				pick("2"), pick("4"), {"New name", "vault"},
				pick("4"),
			},
		},
		{
			name: "a failed action is printed and the menu comes back",
			want: screen(
				"",
				"Accounts",
				"╭───────────────────────╮",
				"│  default   1.50 PRL   │",
				"│  imported  0.00 PRL   │",
				"│  savings   20.00 PRL  │",
				"╰───────────────────────╯",
			) +
				accountsMenu +
				screen(
					"New account name ",
					"✗ fake failure",
					"  RPC error -32603: fake failure",
					"",
					"Accounts",
					"╭───────────────────────╮",
					"│  default   1.50 PRL   │",
					"│  imported  0.00 PRL   │",
					"│  savings   20.00 PRL  │",
					"╰───────────────────────╯",
				) +
				accountsMenu +
				screen(
					"Account ",
					"1. default",
					"2. imported",
					"3. savings",
					"Enter a number between 1 and 3: ",
					"✗ fake failure",
					"  RPC error -32603: fake failure",
					"",
					"Accounts",
					"╭───────────────────────╮",
					"│  default   1.50 PRL   │",
					"│  imported  0.00 PRL   │",
					"│  savings   20.00 PRL  │",
					"╰───────────────────────╯",
				) +
				accountsMenu,
			wantCalls: []string{
				"listaccounts[0]",
				"createnewaccount[spare]",
				"listaccounts[0]",
				"getaddressesbyaccount[default]",
				"listaccounts[0]",
			},
			accounts: several(),
			fail:     map[string]int{"createnewaccount": 1, "getaddressesbyaccount": 1},
			steps:    []promptStep{pick("1"), {"New account name", "spare"}, pick("3"), pick("1"), pick("4")},
		},
		{
			name: "an account without addresses",
			want: screen(
				"",
				"Accounts",
				"╭─────────────────────╮",
				"│  default  0.00 PRL  │",
				"╰─────────────────────╯",
			) +
				accountsMenu +
				screen(
					"Account ",
					"1. default",
					"There is only one option available; enter the number 1:",
					"",
					"Addresses in \"default\" (0)",
					"No addresses yet; use Receive to generate one.",
					"",
					"Accounts",
					"╭─────────────────────╮",
					"│  default  0.00 PRL  │",
					"╰─────────────────────╯",
				) +
				accountsMenu,
			wantCalls: []string{"listaccounts[0]", "getaddressesbyaccount[default]", "listaccounts[0]"},
			accounts:  map[string]float64{"default": 0},
			steps:     []promptStep{pick("3"), {"enter the number 1:", "1"}, pick("4")},
		},
		{
			name:      "listing the accounts fails",
			want:      "",
			wantErr:   "-32603: fake failure",
			wantCalls: []string{"listaccounts[0]"},
			accounts:  several(),
			fail:      map[string]int{"listaccounts": 1},
		},
		{
			name: "listing the accounts fails after an action",
			want: screen(
				"",
				"Accounts",
				"╭───────────────────────╮",
				"│  default   1.50 PRL   │",
				"│  imported  0.00 PRL   │",
				"│  savings   20.00 PRL  │",
				"╰───────────────────────╯",
			) +
				accountsMenu +
				screen(
					"New account name ",
					"✓ Account \"spare\" created.",
				),
			wantErr:   "-32603: fake failure",
			wantCalls: []string{"listaccounts[0]", "createnewaccount[spare]", "listaccounts[0]"},
			accounts:  several(),
			fail:      map[string]int{"listaccounts": 2},
			steps:     []promptStep{pick("1"), {"New account name", "spare"}},
		},
	})
}

func TestSecurityScreen(t *testing.T) {
	runScreenCases(t, securityScreen, []screenCase{
		{
			name:      "Back",
			want:      securityMenu,
			wantCalls: []string{"walletislocked"},
			steps:     []promptStep{pick("7")},
		},
		{
			name: "the lock state is unknown, lock, a failed lock, then Back",
			want: securityMenu +
				screen(
					"✓ Wallet locked.",
				) +
				securityMenu +
				screen(
					"✗ fake failure",
					"  RPC error -32603: fake failure",
				) +
				securityMenu,
			wantCalls: []string{"walletislocked", "walletlock", "walletislocked", "walletlock", "walletislocked"},
			fail:      map[string]int{"walletlock": 2, "walletislocked": 1},
			steps:     []promptStep{pick("2"), pick("2"), pick("7")},
		},
	})
}

func TestTroubleshootScreen(t *testing.T) {
	runScreenCases(t, troubleshootScreen, []screenCase{
		{
			name:      "Back",
			want:      troubleshootMenu,
			wantCalls: nil,
			steps:     []promptStep{pick("4")},
		},
		{
			name: "logs, a missing log file, Back twice",
			want: troubleshootMenu +
				logsMenu +
				screen(
					"✗ open logs/mainnet/oyster.log: no such file or directory",
				) +
				logsMenu +
				troubleshootMenu,
			wantCalls: nil,
			steps:     []promptStep{pick("3"), pick("1"), pick("5"), pick("4")},
		},
	})
}

func TestReceiveScreen(t *testing.T) {
	several := func() map[string]float64 { return map[string]float64{"default": 1.5, "savings": 20, "imported": 0} }
	runScreenCases(t, receiveScreen, []screenCase{
		{
			name: "several accounts, reuse the current address of savings, which fails",
			want: screen(
				"Receive into account ",
				"1. default",
				"2. imported",
				"3. savings",
				"Enter a number between 1 and 3: ",
				"Address ",
				"1. Generate a fresh address (recommended)",
				"2. Reuse the current unused address",
				"Enter a number between 1 and 2: ",
			),
			wantErr:   "-32603: fake failure",
			wantCalls: []string{"listaccounts[0]", "getaccountaddress[savings]"},
			accounts:  several(),
			fail:      map[string]int{"getaccountaddress": 1},
			steps:     []promptStep{pick("3"), pick("2")},
		},
		{
			name: "only the default account, fresh address fails",
			want: screen(
				"Receive into account ",
				"1. default",
				"There is only one option available; enter the number 1:",
				"Address ",
				"1. Generate a fresh address (recommended)",
				"2. Reuse the current unused address",
				"Enter a number between 1 and 2: ",
			),
			wantErr:   "-32603: fake failure",
			wantCalls: []string{"listaccounts[0]", "getnewaddress[default]"},
			accounts:  map[string]float64{"default": 1.5},
			fail:      map[string]int{"getnewaddress": 1},
			steps:     []promptStep{{"enter the number 1:", "1"}, pick("1")},
		},
		{
			name:      "listing the accounts fails",
			want:      "",
			wantErr:   "-32603: fake failure",
			wantCalls: []string{"listaccounts[0]"},
			accounts:  several(),
			fail:      map[string]int{"listaccounts": 1},
		},
	})
}
