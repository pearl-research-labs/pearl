// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package jsonrpc

import (
	"bytes"
	"strings"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/stretchr/testify/require"
)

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

			signature, err := BIP322SignMessageSimple(privKey, addr, test.message)
			require.NoError(t, err)
			if test.want != "" {
				require.Equal(t, test.want, signature)
			}
			valid, err := BIP322VerifyMessageSimple(addr, signature, test.message)
			require.NoError(t, err)
			require.True(t, valid)
			valid, err = BIP322VerifyMessageSimple(addr, signature, test.message+"m")
			require.NoError(t, err)
			require.False(t, valid)
		})
	}
}
