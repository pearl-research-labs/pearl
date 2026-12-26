// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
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

// Check the exact signature produced by earlier Oyster releases.
func TestMessageSignatureCompatibility(t *testing.T) {
	key, _ := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{1}, 32))
	addr, err := createTaprootAddress(key.PubKey(), &chaincfg.SimNetParams)
	require.NoError(t, err)
	sig, err := signOysterMessage(key, nil, addr, "hello")
	require.NoError(t, err)
	require.Equal(t, "AUDUzhRnfAXWnxj5xCGPYx0EMBj6pckLMCcyhtGivo83Sab9Wyr2pvsIJlLLjoQyc0OnVOiAkGmgyOarQaPGb0Oh", sig)
}

func TestWalletSignMessage(t *testing.T) {
	w, cleanup := testWallet(t)
	defer cleanup()
	defer w.Stop()
	addr, err := w.NewAddress(0, waddrmgr.KeyScopeBIP0086)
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
