// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package snacl

import (
	"testing"

	"github.com/stretchr/testify/require"
)

var (
	password = []byte("sikrit")
	message  = []byte("this is a secret message of sorts")
)

// newTestKey returns a key derived from password with the default scrypt parameters.
func newTestKey(t *testing.T) *SecretKey {
	t.Helper()
	key, err := NewSecretKey(&password, DefaultN, DefaultR, DefaultP)
	require.NoError(t, err)
	return key
}

// TestSecretKeyUnmarshal checks that the marshalled parameters derive the same key from the right password and
// reject a wrong one.
func TestSecretKeyUnmarshal(t *testing.T) {
	key := newTestKey(t)
	params := key.Marshal()

	var sk SecretKey
	require.NoError(t, sk.Unmarshal(params))
	require.NoError(t, sk.DeriveKey(&password))
	require.Equal(t, key.Key[:], sk.Key[:])

	var wrong SecretKey
	require.NoError(t, wrong.Unmarshal(params))
	p := []byte("wrong password")
	require.ErrorIs(t, wrong.DeriveKey(&p), ErrInvalidPassword)
}

func TestSecretKeyUnmarshalMalformed(t *testing.T) {
	params := newTestKey(t).Marshal()
	var sk SecretKey
	require.ErrorIs(t, sk.Unmarshal(params[:len(params)-1]), ErrMalformed)
	require.ErrorIs(t, sk.Unmarshal(append(params, 0)), ErrMalformed)
}

func TestSecretKeyEncryptDecrypt(t *testing.T) {
	key := newTestKey(t)

	blob, err := key.Encrypt(message)
	require.NoError(t, err)

	decrypted, err := key.Decrypt(blob)
	require.NoError(t, err)
	require.Equal(t, message, decrypted)

	blob[len(blob)-15]++
	_, err = key.Decrypt(blob)
	require.ErrorIs(t, err, ErrDecryptFailed)

	_, err = key.Decrypt(blob[:NonceSize-1])
	require.ErrorIs(t, err, ErrMalformed)
}

// TestSecretKeyZeroAndDerive checks that Zero clears the key and that DeriveKey restores it only from the right
// password.
func TestSecretKeyZeroAndDerive(t *testing.T) {
	key := newTestKey(t)
	want := *key.Key

	key.Zero()
	require.Equal(t, [KeySize]byte{}, [KeySize]byte(*key.Key))

	bogus := []byte("bogus")
	require.ErrorIs(t, key.DeriveKey(&bogus), ErrInvalidPassword)

	require.NoError(t, key.DeriveKey(&password))
	require.Equal(t, want, *key.Key)
}

func TestStoredCost(t *testing.T) {
	for _, c := range []struct {
		n, r, p int
		ok      bool
	}{
		{1 << 14, 8, 1, true}, {1 << 18, 8, 1, true}, {16, 8, 1, true},
		{-1, 1, 1, false},
		{3, 8, 1, false},
		{2, 0, 1, false},
		{2, 1, 0, false},
		{1 << 24, 8, 1, false},
		{1 << 18, 8, 1 << 20, false},
	} {
		sk := SecretKey{Parameters: Parameters{N: c.n, R: c.r, P: c.p}}
		var decoded SecretKey
		require.Equal(t, c.ok, decoded.Unmarshal(sk.Marshal()) == nil, c)
	}
}
