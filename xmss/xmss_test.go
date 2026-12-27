//go:build xmss

package xmss_test

import (
	"encoding/binary"
	"testing"

	"github.com/pearl-research-labs/pearl/xmss"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func deterministicSeeds() (privateSeed [xmss.PrivateSeedLen]byte, publicSeed [xmss.PublicSeedLen]byte) {
	for i := range privateSeed {
		privateSeed[i] = byte(i + 1)
	}
	for i := range publicSeed {
		publicSeed[i] = byte(0x80 + i)
	}
	return privateSeed, publicSeed
}

func TestSignLeafBoundaries(t *testing.T) {
	privateSeed, publicSeed := deterministicSeeds()
	pk, sk, err := xmss.Keygen(privateSeed, publicSeed)
	require.NoError(t, err)

	for _, index := range []uint32{0, 30, 31} {
		msg := [xmss.MsgLen]byte{byte(index)}
		sig, err := xmss.Sign(index, sk, msg)
		require.NoError(t, err, "Sign(%d)", index)
		assert.Equal(t, index, binary.BigEndian.Uint32(sig[:4]), "Sign(%d) index", index)
		assert.True(t, xmss.Verify(pk, msg, sig), "Verify rejected Sign(%d)", index)

		if index == 31 {
			badMsg := msg
			badMsg[0] ^= 0x01
			assert.False(t, xmss.Verify(pk, badMsg, sig), "Verify accepted mutated message at index 31")

			badSig := sig
			badSig[len(badSig)-1] ^= 0x01
			assert.False(t, xmss.Verify(pk, msg, badSig), "Verify accepted mutated signature at index 31")
		}
	}

	_, err = xmss.Sign(32, sk, [xmss.MsgLen]byte{32})
	require.Error(t, err)
}
