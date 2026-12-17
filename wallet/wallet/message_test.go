// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"strings"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/stretchr/testify/require"
)

// TestOysterMessageSignVerify checks that a signature verifies for the message and address it was made for, and not for
// another message or another address.
func TestOysterMessageSignVerify(t *testing.T) {
	privKey, err := btcec.NewPrivateKey()
	require.NoError(t, err)
	addr, err := createTaprootAddress(privKey.PubKey(), &chaincfg.SimNetParams)
	require.NoError(t, err)

	otherKey, err := btcec.NewPrivateKey()
	require.NoError(t, err)
	otherAddr, err := createTaprootAddress(otherKey.PubKey(), &chaincfg.SimNetParams)
	require.NoError(t, err)

	testCases := []struct {
		name    string
		message string
	}{
		{"simple", "Hello BIP-322"},
		{"empty", ""},
		{"unicode", "Hello 世界 🌍"},
		{"special chars", "Special: !@#$%^&*()_+-=[]{}|;':\",./<>?"},
		{"multiline", "Line 1\nLine 2\nLine 3"},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			signature, err := signOysterMessage(privKey, nil, addr, tc.message)
			require.NoError(t, err)
			require.NotEmpty(t, signature)

			valid, err := VerifyMessage(addr, signature, tc.message)
			require.NoError(t, err)
			require.True(t, valid, "same message and address")

			wrongMessage := tc.message + "_modified"
			if tc.message == "" {
				wrongMessage = "not_empty"
			}
			valid, err = VerifyMessage(addr, signature, wrongMessage)
			require.NoError(t, err)
			require.False(t, valid, "other message")

			valid, err = VerifyMessage(otherAddr, signature, tc.message)
			require.NoError(t, err)
			require.False(t, valid, "other address")
		})
	}
}

// A malformed witness stack is a decoding error even before signature verification.
func TestOysterMessageMalformedSignature(t *testing.T) {
	privKey, err := btcec.NewPrivateKey()
	require.NoError(t, err)
	addr, err := createTaprootAddress(privKey.PubKey(), &chaincfg.SimNetParams)
	require.NoError(t, err)

	tests := []struct {
		name      string
		signature string
	}{
		{"invalid base64", "invalid-base64!@#"},
		{"empty", ""},
		{"malformed witness", "YWJjZGVm"}, // "abcdef" in base64
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := VerifyMessage(addr, tt.signature, "Test message")
			require.Error(t, err)
		})
	}
}

// Reject truncated witness stacks and item counts above the input limit.
func TestOysterMessageWitnessStackParsing(t *testing.T) {
	tests := []struct {
		name    string
		data    []byte
		wantErr bool
		want    int
	}{
		{name: "trailing bytes", data: []byte{0, 1}, wantErr: true},
		{name: "empty data", data: []byte{}, wantErr: true},
		{name: "single item", data: []byte{0x01, 0x04, 0x01, 0x02, 0x03, 0x04}, want: 1},
		{name: "zero items", data: []byte{0x00}, want: 0},
		{name: "schnorr signature", data: append([]byte{0x01, 0x40}, make([]byte, 64)...), want: 1},
		// 1004 (wire.MaxWitnessItemsPerInput + 1) empty items.
		{name: "too many items", data: append([]byte{0xfd, 0xec, 0x03}, make([]byte, 1004)...), wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			witness, err := parseWitnessStack(tt.data)
			if tt.wantErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			require.Len(t, witness, tt.want)
		})
	}
}

// BenchmarkOysterMessageRealSignVerify measures signing a message and verifying the signature.
func BenchmarkOysterMessageRealSignVerify(b *testing.B) {
	privKey, err := btcec.NewPrivateKey()
	require.NoError(b, err)
	addr, err := createTaprootAddress(privKey.PubKey(), &chaincfg.SimNetParams)
	require.NoError(b, err)

	const message = "Benchmark message"

	for b.Loop() {
		signature, err := signOysterMessage(privKey, nil, addr, message)
		if err != nil {
			b.Fatal(err)
		}
		valid, err := VerifyMessage(addr, signature, message)
		if err != nil || !valid {
			b.Fatalf("signature verification failed: valid=%v err=%v", valid, err)
		}
	}
}

// BenchmarkOysterMessageVerifyOnly measures verifying a signature.
func BenchmarkOysterMessageVerifyOnly(b *testing.B) {
	privKey, err := btcec.NewPrivateKey()
	require.NoError(b, err)
	addr, err := createTaprootAddress(privKey.PubKey(), &chaincfg.SimNetParams)
	require.NoError(b, err)

	const message = "Benchmark message"
	signature, err := signOysterMessage(privKey, nil, addr, message)
	require.NoError(b, err)

	for b.Loop() {
		valid, err := VerifyMessage(addr, signature, message)
		if err != nil || !valid {
			b.Fatalf("signature verification failed: valid=%v err=%v", valid, err)
		}
	}
}

// createTaprootAddress returns the key-path-only taproot address of pubKey on params, the kind of address the wallet
// derives.
func createTaprootAddress(pubKey *btcec.PublicKey, params *chaincfg.Params) (*btcutil.AddressTaproot, error) {
	tapKey := txscript.ComputeTaprootKeyNoScript(pubKey)
	return btcutil.NewAddressTaproot(schnorr.SerializePubKey(tapKey), params)
}

// TestMessageSignatureLength checks that messages longer than the 80 bytes of a standard null-data output can be
// signed and verified, and that the signature of a message of at most 80 bytes is the one earlier releases made.
func TestMessageSignatureLength(t *testing.T) {
	t.Parallel()

	privKey, _ := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{1}, 32))
	addr, err := createTaprootAddress(privKey.PubKey(), &chaincfg.SimNetParams)
	require.NoError(t, err)

	tests := []struct {
		name    string
		message string
		want    string
	}{
		{name: "hello", message: "hello",
			want: "AUDUzhRnfAXWnxj5xCGPYx0EMBj6pckLMCcyhtGivo83Sab9Wyr2pvsIJlLLjoQyc0OnVOiAkGmgyOarQaPGb0Oh"},
		{name: "80 bytes", message: strings.Repeat("m", 80),
			want: "AUABU7+QV4jNK2TqJclcg2bIDHn9P8HGYevo7md1LXnXr1Jy8NNhu/j9/QdsJE6PLss+RNMTz5Rze4gUs7ZBtUIS"},
		{name: "81 bytes", message: strings.Repeat("m", 81)},
		{name: "521 bytes", message: strings.Repeat("m", 521)},
		{name: "5000 bytes", message: strings.Repeat("m", 5000)},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			signature, err := signOysterMessage(privKey, nil, addr, test.message)
			require.NoError(t, err)
			if test.want != "" {
				require.Equal(t, test.want, signature)
			}
			valid, err := VerifyMessage(addr, signature, test.message)
			require.NoError(t, err)
			require.True(t, valid)
			valid, err = VerifyMessage(addr, signature, test.message+"m")
			require.NoError(t, err)
			require.False(t, valid)
		})
	}
}

func TestWalletSignMessage(t *testing.T) {
	w := testWallet(t)
	addr, err := w.NewAddress(0)
	require.NoError(t, err)
	tr := addr.(*btcutil.AddressTaproot)
	signature, err := w.SignMessage(tr, "hello")
	require.NoError(t, err)
	w.Lock()
	require.True(t, w.Locked())
	_, err = w.SignMessage(tr, "hello")
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrLocked), "%v", err)
	valid, err := VerifyMessage(tr, signature, "hello")
	require.NoError(t, err)
	require.True(t, valid)

	other, err := btcutil.NewAddressTaproot(tr.ScriptAddress(), &chaincfg.SimNetParams)
	require.NoError(t, err)
	_, err = w.SignMessage(other, "hello")
	require.True(t, waddrmgr.IsError(err, waddrmgr.ErrAddressNotFound), "%v", err)
}
