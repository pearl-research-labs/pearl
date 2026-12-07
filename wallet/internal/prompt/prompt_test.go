// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

//go:build !js
// +build !js

package prompt

import (
	"bufio"
	"bytes"
	"encoding/hex"
	"io"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	bip39 "github.com/tyler-smith/go-bip39"
)

const (
	// testPhrase and testSeedHex are the BIP39 reference vector for an all-zero 128-bit entropy and an empty
	// passphrase (trezor/python-mnemonic vectors.json, passphrase "" variant).
	testPhrase  = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"
	testSeedHex = "5eb00bbddcf069084889a8ab9155568165f5c453ccb85e70811aaed6f6da5fc1" +
		"9a5ac40b389cd370d086206dec8aa6c43daea6690f20ad3d8d48b2d2ce9e38e4"
)

func TestNormalizeMnemonic(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name, in string
	}{
		{"clean", testPhrase},
		{"doubled spaces", strings.ReplaceAll(testPhrase, " ", "  ")},
		{"tabs", strings.ReplaceAll(testPhrase, " ", "\t")},
		{"newlines", strings.ReplaceAll(testPhrase, " ", "\n")},
		{"crlf and leading/trailing whitespace", " \t" + strings.ReplaceAll(testPhrase, " ", "\r\n") + "\n "},
		{"upper case", strings.ToUpper(testPhrase)},
		{"mixed case and spacing", "Abandon  ABANDON\tabandon abandon abandon abandon abandon abandon abandon " +
			"abandon abandon\nAbout"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			phrase := NormalizeMnemonic(tc.in)
			require.Equal(t, testPhrase, phrase)
			require.Equal(t, testSeedHex, hex.EncodeToString(bip39.NewSeed(phrase, "")))
		})
	}

	require.Empty(t, NormalizeMnemonic(" \t\n"))
}

// TestBIP39KnownAnswer pins the derivation itself, so a change to the library or to how it is called shows up here
// rather than as wallets that restore to different keys.
func TestBIP39KnownAnswer(t *testing.T) {
	t.Parallel()
	require.True(t, bip39.IsMnemonicValid(testPhrase))
	require.Equal(t, testSeedHex, hex.EncodeToString(bip39.NewSeed(testPhrase, "")))
}

func TestParseSeed(t *testing.T) {
	t.Parallel()

	testSeed, err := hex.DecodeString(testSeedHex)
	require.NoError(t, err)
	phrase24 := strings.Repeat("abandon ", 23) + "art"
	const wantErr = "invalid seed: must be a BIP39 mnemonic or hex string (128-512 bits)"

	tests := []struct {
		name  string
		input string
		want  []byte // nil means the input must be rejected
	}{
		{"phrase", testPhrase, testSeed},
		{"doubled spaces", strings.ReplaceAll(testPhrase, " ", "  "), testSeed},
		{"tabs", strings.ReplaceAll(testPhrase, " ", "\t"), testSeed},
		{"newlines", strings.ReplaceAll(testPhrase, " ", "\n"), testSeed},
		{"leading and trailing whitespace", "\n\t " + testPhrase + " \r\n", testSeed},
		{"upper case", strings.ToUpper(testPhrase), testSeed},
		{"mixed case", strings.Replace(testPhrase, "abandon abandon", "Abandon aBaNdOn", 1), testSeed},
		{"24 words", phrase24, bip39.NewSeed(phrase24, "")},
		{"bad checksum", strings.Replace(testPhrase, "about", "abandon", 1), nil},
		{"unknown word", strings.Replace(testPhrase, "about", "aboutt", 1), nil},
		{"words run together", strings.Replace(testPhrase, "abandon abandon", "abandonabandon", 1), nil},
		{"eleven words", strings.TrimSuffix(testPhrase, " about"), nil},
		{"thirteen words", "abandon " + testPhrase, nil},
		{"hex", testSeedHex, testSeed},
		{"upper-case hex", strings.ToUpper(testSeedHex), testSeed},
		{"hex with surrounding whitespace", " \t" + testSeedHex + "\n", testSeed},
		{"hex of minimum length", strings.Repeat("01", 16), bytes.Repeat([]byte{1}, 16)},
		{"hex of maximum length", strings.Repeat("ff", 64), bytes.Repeat([]byte{0xff}, 64)},
		{"hex one byte too short", strings.Repeat("01", 15), nil},
		{"hex one byte too long", strings.Repeat("ff", 65), nil},
		{"hex of odd length", testSeedHex[:63], nil},
		{"hex with inner space", testSeedHex[:32] + " " + testSeedHex[32:], nil},
		{"non-hex", strings.Repeat("zz", 32), nil},
		{"empty", "", nil},
		{"only whitespace", " \t\n", nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			seed, err := ParseSeed(tc.input)
			if tc.want == nil {
				require.EqualError(t, err, wantErr)
				require.Nil(t, seed)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, seed)
		})
	}
}

// runSeed drives Seed with the given stdin text and returns its result and everything it printed.  It swaps the
// process-wide os.Stdout, so callers must not run in parallel.
func runSeed(t *testing.T, input string) ([]byte, string, error) {
	t.Helper()

	r, w, err := os.Pipe()
	require.NoError(t, err)
	saved := os.Stdout
	os.Stdout = w
	printed := make(chan string)
	go func() {
		b, _ := io.ReadAll(r)
		printed <- string(b)
	}()

	seed, seedErr := Seed(bufio.NewReader(strings.NewReader(input)))

	os.Stdout = saved
	require.NoError(t, w.Close())
	out := <-printed
	require.NoError(t, r.Close())
	return seed, out, seedErr
}

func TestSeedExisting(t *testing.T) {
	const invalidMsg = "Invalid seed. Enter a 12-24 word BIP39 mnemonic or a hexadecimal value."
	testSeed, err := hex.DecodeString(testSeedHex)
	require.NoError(t, err)

	tests := []struct {
		name     string
		input    string
		want     []byte
		rejected int // invalid entries before the accepted one
	}{
		{
			name:  "clean phrase",
			input: testPhrase + "\n",
			want:  testSeed,
		},
		{
			name: "doubled spaces, tabs, upper case and surrounding whitespace",
			input: "  ABANDON  abandon\tabandon abandon abandon abandon abandon abandon abandon abandon abandon" +
				"   About \t\n",
			want: testSeed,
		},
		{
			name:     "invalid phrase is asked again",
			input:    strings.Replace(testPhrase, "about", "abandon", 1) + "\n" + testPhrase + "\n",
			want:     testSeed,
			rejected: 1,
		},
		{
			name:  "upper-case hex",
			input: " " + strings.ToUpper(testSeedHex) + " \n",
			want:  testSeed,
		},
		{
			name:     "hex of the wrong length is asked again",
			input:    strings.Repeat("ab", 15) + "\n" + strings.Repeat("ab", 16) + "\n",
			want:     []byte(strings.Repeat("\xab", 16)),
			rejected: 1,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			seed, out, err := runSeed(t, "yes\n"+tc.input)
			require.NoError(t, err)
			require.Equal(t, tc.want, seed)
			require.Equal(t, tc.rejected, strings.Count(out, invalidMsg), "output:\n%s", out)
		})
	}
}

// TestSeedGenerated checks that the generated phrase the user is shown is normalised and is the one the returned
// seed was derived from.
func TestSeedGenerated(t *testing.T) {
	seed, out, err := runSeed(t, "no\nOK\n")
	require.NoError(t, err)

	const header = "Your wallet mnemonic seed phrase is:\n"
	i := strings.Index(out, header)
	require.GreaterOrEqual(t, i, 0, "output:\n%s", out)
	phrase, _, _ := strings.Cut(out[i+len(header):], "\n")

	require.Len(t, strings.Split(phrase, " "), 12)
	require.Equal(t, NormalizeMnemonic(phrase), phrase)
	require.True(t, bip39.IsMnemonicValid(phrase))
	require.Equal(t, bip39.NewSeed(phrase, ""), seed)
}
