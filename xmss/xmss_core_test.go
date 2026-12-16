//go:build xmss

package xmss_test

import (
	"bytes"
	"encoding/binary"
	"testing"

	"github.com/pearl-research-labs/pearl/xmss"
	"github.com/pearl-research-labs/pearl/xmss/internal/coretest"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func deterministicCoreKeygen(t *testing.T, params *coretest.Params) (pk, sk []byte) {
	t.Helper()

	privateSeed := make([]byte, 2*params.N)
	for i := range privateSeed {
		privateSeed[i] = byte(i + 1)
	}
	publicSeed := make([]byte, params.N)
	for i := range publicSeed {
		publicSeed[i] = byte(0x80 + i)
	}

	pk, sk, ret := params.SeedKeypair(privateSeed, publicSeed)
	require.Equal(t, 0, ret)
	return pk, sk
}

func assertExhaustedSK(t *testing.T, sk []byte, indexBytes int) {
	t.Helper()

	assert.Equal(t, bytes.Repeat([]byte{0xFF}, indexBytes), sk[:indexBytes])
	assert.Equal(t, make([]byte, len(sk)-indexBytes), sk[indexBytes:])
}

func TestCoreSignExhaustionHeight5(t *testing.T) {
	params, ret := coretest.InitParams(5, 1)
	require.Equal(t, 0, ret)
	require.Equal(t, 4, params.IndexBytes)
	require.Equal(t, xmss.SignatureLen, params.SigBytes)
	require.Equal(t, 4+xmss.SKLen, params.SKBytes)

	pk, sk := deterministicCoreKeygen(t, &params)
	origMaterial := append([]byte(nil), sk[4:]...)
	require.NotEqual(t, make([]byte, len(origMaterial)), origMaterial)

	params.SetIndex(sk, 30)

	msg30 := make([]byte, xmss.MsgLen)
	msg30[0] = 30
	sm30, ret := params.Sign(sk, msg30)
	require.Equal(t, 0, ret)
	assert.Equal(t, uint32(30), binary.BigEndian.Uint32(sm30[:4]))
	assert.Equal(t, uint32(31), binary.BigEndian.Uint32(sk[:4]))
	assert.Equal(t, origMaterial, sk[4:])

	opened, openRet := params.SignOpen(pk, sm30)
	require.Equal(t, 0, openRet)
	assert.Equal(t, msg30, opened)

	msg31 := make([]byte, xmss.MsgLen)
	msg31[0] = 31
	sm31, ret := params.Sign(sk, msg31)
	require.Equal(t, 0, ret)
	assert.Equal(t, uint32(31), binary.BigEndian.Uint32(sm31[:4]))
	assertExhaustedSK(t, sk, params.IndexBytes)

	opened, openRet = params.SignOpen(pk, sm31)
	require.Equal(t, 0, openRet)
	assert.Equal(t, msg31, opened)

	badMsgSM := append([]byte(nil), sm31...)
	badMsgSM[params.SigBytes] ^= 0x01
	_, openRet = params.SignOpen(pk, badMsgSM)
	assert.NotEqual(t, 0, openRet)

	badSigSM := append([]byte(nil), sm31...)
	badSigSM[params.SigBytes-1] ^= 0x01
	_, openRet = params.SignOpen(pk, badSigSM)
	assert.NotEqual(t, 0, openRet)

	msg32 := make([]byte, xmss.MsgLen)
	msg32[0] = 32
	_, ret = params.Sign(sk, msg32)
	assert.Equal(t, -2, ret)
	assertExhaustedSK(t, sk, params.IndexBytes)

	_, skOutOfRange := deterministicCoreKeygen(t, &params)
	params.SetIndex(skOutOfRange, 32)
	_, ret = params.Sign(skOutOfRange, msg32)
	assert.Equal(t, -2, ret)
	assertExhaustedSK(t, skOutOfRange, params.IndexBytes)
}

func TestCoreSignSentinelCollisionHeight40(t *testing.T) {
	params, ret := coretest.InitParams(40, 8)
	require.Equal(t, 0, ret)
	require.Equal(t, uint32(5), params.TreeHeight)
	require.Equal(t, 5, params.IndexBytes)

	pk, sk := deterministicCoreKeygen(t, &params)

	const lastIdx uint64 = (1 << 40) - 2
	params.SetIndex(sk, lastIdx)

	msg := make([]byte, xmss.MsgLen)
	msg[0] = 0x40
	sm, ret := params.Sign(sk, msg)
	require.Equal(t, 0, ret)
	assert.Equal(t, []byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFE}, sm[:5])
	assertExhaustedSK(t, sk, params.IndexBytes)

	opened, openRet := params.SignOpen(pk, sm)
	require.Equal(t, 0, openRet)
	assert.Equal(t, msg, opened)

	_, ret = params.Sign(sk, msg)
	assert.Equal(t, -2, ret)
	assertExhaustedSK(t, sk, params.IndexBytes)
}
