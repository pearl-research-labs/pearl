//go:build xmss

package xmss

import (
	"bytes"
	"encoding/binary"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func deterministicCoreKeygen(t *testing.T, params *coreParams) (pk, sk []byte) {
	t.Helper()

	privateSeed := make([]byte, 2*params.n)
	for i := range privateSeed {
		privateSeed[i] = byte(i + 1)
	}
	publicSeed := make([]byte, params.n)
	for i := range publicSeed {
		publicSeed[i] = byte(0x80 + i)
	}

	pk, sk, ret := params.seedKeypair(privateSeed, publicSeed)
	require.Equal(t, 0, ret)
	return pk, sk
}

func assertExhaustedSK(t *testing.T, sk []byte, indexBytes int) {
	t.Helper()

	assert.Equal(t, bytes.Repeat([]byte{0xFF}, indexBytes), sk[:indexBytes])
	assert.Equal(t, make([]byte, len(sk)-indexBytes), sk[indexBytes:])
}

func TestCoreSignExhaustionHeight5(t *testing.T) {
	params, ret := initCoreParams(5, 1)
	require.Equal(t, 0, ret)
	require.Equal(t, 4, params.indexBytes)
	require.Equal(t, SignatureLen, params.sigBytes)
	require.Equal(t, 4+SKLen, params.skBytes)

	pk, sk := deterministicCoreKeygen(t, &params)
	origMaterial := append([]byte(nil), sk[4:]...)
	require.NotEqual(t, make([]byte, len(origMaterial)), origMaterial)

	params.setIndex(sk, 30)

	msg30 := make([]byte, MsgLen)
	msg30[0] = 30
	sm30, ret := params.sign(sk, msg30)
	require.Equal(t, 0, ret)
	assert.Equal(t, uint32(30), binary.BigEndian.Uint32(sm30[:4]))
	assert.Equal(t, uint32(31), binary.BigEndian.Uint32(sk[:4]))
	assert.Equal(t, origMaterial, sk[4:])

	opened, openRet := params.signOpen(pk, sm30)
	require.Equal(t, 0, openRet)
	assert.Equal(t, msg30, opened)

	msg31 := make([]byte, MsgLen)
	msg31[0] = 31
	sm31, ret := params.sign(sk, msg31)
	require.Equal(t, 0, ret)
	assert.Equal(t, uint32(31), binary.BigEndian.Uint32(sm31[:4]))
	assertExhaustedSK(t, sk, params.indexBytes)

	opened, openRet = params.signOpen(pk, sm31)
	require.Equal(t, 0, openRet)
	assert.Equal(t, msg31, opened)

	badMsgSM := append([]byte(nil), sm31...)
	badMsgSM[params.sigBytes] ^= 0x01
	_, openRet = params.signOpen(pk, badMsgSM)
	assert.NotEqual(t, 0, openRet)

	badSigSM := append([]byte(nil), sm31...)
	badSigSM[params.sigBytes-1] ^= 0x01
	_, openRet = params.signOpen(pk, badSigSM)
	assert.NotEqual(t, 0, openRet)

	msg32 := make([]byte, MsgLen)
	msg32[0] = 32
	_, ret = params.sign(sk, msg32)
	assert.Equal(t, -2, ret)
	assertExhaustedSK(t, sk, params.indexBytes)

	_, skOutOfRange := deterministicCoreKeygen(t, &params)
	params.setIndex(skOutOfRange, 32)
	_, ret = params.sign(skOutOfRange, msg32)
	assert.Equal(t, -2, ret)
	assertExhaustedSK(t, skOutOfRange, params.indexBytes)
}

func TestCoreSignSentinelCollisionHeight40(t *testing.T) {
	params, ret := initCoreParams(40, 8)
	require.Equal(t, 0, ret)
	require.Equal(t, uint32(5), params.treeHeight)
	require.Equal(t, 5, params.indexBytes)

	pk, sk := deterministicCoreKeygen(t, &params)

	const lastIdx uint64 = (1 << 40) - 2
	params.setIndex(sk, lastIdx)

	msg := make([]byte, MsgLen)
	msg[0] = 0x40
	sm, ret := params.sign(sk, msg)
	require.Equal(t, 0, ret)
	assert.Equal(t, []byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFE}, sm[:5])
	assertExhaustedSK(t, sk, params.indexBytes)

	opened, openRet := params.signOpen(pk, sm)
	require.Equal(t, 0, openRet)
	assert.Equal(t, msg, opened)

	_, ret = params.sign(sk, msg)
	assert.Equal(t, -2, ret)
	assertExhaustedSK(t, sk, params.indexBytes)
}
