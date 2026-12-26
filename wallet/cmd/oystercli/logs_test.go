// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"charm.land/lipgloss/v2"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Log lines carry remote-controlled strings (peer user agents), so the viewer
// must neutralize terminal control characters instead of printing them raw.
func TestStripControlRunes(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"plain line untouched",
			"2026-07-15 [INF] BTMN: New valid peer 1.2.3.4 (/pearlwire:0.5.0/)",
			"2026-07-15 [INF] BTMN: New valid peer 1.2.3.4 (/pearlwire:0.5.0/)"},
		{"tab preserved", "a\tb", "a\tb"},
		{"csi escape", "peer (\x1b[2Jevil)", "peer (\uFFFD[2Jevil)"},
		{"osc clipboard write", "ua \x1b]52;c;bWFsAA==\x07 end", "ua \uFFFD]52;c;bWFsAA==\uFFFD end"},
		{"eight-bit csi", "x\x9b31mY", "x\uFFFD31mY"},
		{"carriage return", "real\rfake", "real\uFFFDfake"},
		{"unicode text kept", "héllo — ok", "héllo — ok"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, stripControlRunes(tt.in))
		})
	}
}

func TestColorizeLogLineSanitizes(t *testing.T) {
	out := colorizeLogLine("[INF] peer (\x1b]0;spoofed\x07)")
	assert.NotContains(t, out, "\x1b]0;", "OSC sequence must not survive")
	assert.Contains(t, out, "spoofed", "text content is kept visible")
}

// In accessible mode the Enter that stops "Follow live" comes through the same reader as the menu answers. With the
// answers piped in together, that reader has already taken the Enter from standard input, so reading it again from
// standard input would wait for a line that never comes. The input stays open, as a script's does while it runs.
func TestFollowLogStopsOnPipedEnter(t *testing.T) {
	t.Setenv("ACCESSIBLE", "1")
	cfg := configWithWalletDB(t)
	require.NoError(t, os.MkdirAll(filepath.Dir(cfg.logFilePath()), 0o700))
	require.NoError(t, os.WriteFile(cfg.logFilePath(), []byte("line\n"), 0o600))

	in, inW, err := os.Pipe()
	require.NoError(t, err)
	t.Cleanup(func() { _ = in.Close(); _ = inW.Close() })
	_, err = inW.WriteString("3\n\n5\n") // Follow live, Enter to stop, Back
	require.NoError(t, err)
	out, err := os.Create(filepath.Join(t.TempDir(), "out"))
	require.NoError(t, err)
	t.Cleanup(func() { _ = out.Close() })

	oldIn, oldOut, oldWriter := os.Stdin, os.Stdout, lipgloss.Writer.Forward
	os.Stdin, os.Stdout, lipgloss.Writer.Forward = in, out, out
	t.Cleanup(func() { os.Stdin, os.Stdout, lipgloss.Writer.Forward = oldIn, oldOut, oldWriter })

	done := make(chan error, 1)
	go func() { done <- logsScreen(cfg) }()
	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(3 * time.Second):
		require.FailNow(t, "still following the log after the piped Enter")
	}
}

// An empty answer to the log path prompt keeps the current file and returns to the Logs menu. In accessible mode it is
// the only way back from the prompt short of naming an existing file.
func TestLogPathEmptyAnswerKeepsFile(t *testing.T) {
	cfg := configWithWalletDB(t)
	require.NoError(t, os.MkdirAll(filepath.Dir(cfg.logFilePath()), 0o700))
	require.NoError(t, os.WriteFile(cfg.logFilePath(), []byte("current-log-line\n"), 0o600))
	printed := endOfInput(t, "4\n\n1\n5\n") // Use a different log file, Enter, Show the last 40 lines, Back

	require.NoError(t, logsScreen(cfg))
	out := printed()

	assert.NotContains(t, out, "file does not exist")
	assert.Contains(t, out, "current-log-line")
}
