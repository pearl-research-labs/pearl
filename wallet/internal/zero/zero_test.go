// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package zero_test

import (
	"bytes"
	"fmt"
	"math/big"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	. "github.com/pearl-research-labs/pearl/wallet/internal/zero"
)

func TestBytes(t *testing.T) {
	for _, n := range []int{0, 31, 32, 33, 127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 513} {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			b := bytes.Repeat([]byte{1}, n)
			Bytes(b)
			assert.Equal(t, make([]byte, n), b)
		})
	}
}

func TestBigInt(t *testing.T) {
	tests := []struct {
		name string
		hex  string
	}{
		{"16 full 32-bit words", strings.Repeat("FFFFFFFF", 16)},
		{"17 32-bit words", "01" + strings.Repeat("00000000", 16)},
		{"32 full 32-bit words", strings.Repeat("FFFFFFFF", 32)},
		{"33 32-bit words", "01" + strings.Repeat("00000000", 32)},
		{"16 full 64-bit words", strings.Repeat("FFFFFFFFFFFFFFFF", 16)},
		{"17 64-bit words", "01" + strings.Repeat("0000000000000000", 16)},
		{"32 full 64-bit words", strings.Repeat("FFFFFFFFFFFFFFFF", 32)},
		{"33 64-bit words", "01" + strings.Repeat("0000000000000000", 32)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			v, ok := new(big.Int).SetString(tc.hex, 16)
			require.True(t, ok)
			words := v.Bits()

			BigInt(v)

			assert.Equal(t, make([]big.Word, len(words)), words, "backing words are cleared")
			assert.Zero(t, v.Sign())
		})
	}
}

func TestBytea32(t *testing.T) {
	var b [32]byte
	copy(b[:], bytes.Repeat([]byte{1}, 32))
	Bytea32(&b)
	assert.Equal(t, [32]byte{}, b)
}

func TestBytea64(t *testing.T) {
	var b [64]byte
	copy(b[:], bytes.Repeat([]byte{1}, 64))
	Bytea64(&b)
	assert.Equal(t, [64]byte{}, b)
}
