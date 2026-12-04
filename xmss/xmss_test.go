//go:build xmss

package xmss_test

import (
	"crypto/rand"
	"encoding/binary"
	"testing"

	"github.com/pearl-research-labs/pearl/xmss"
)

func TestSignLeafBoundaries(t *testing.T) {
	var privateSeed [xmss.PrivateSeedLen]byte
	var publicSeed [xmss.PublicSeedLen]byte
	if _, err := rand.Read(privateSeed[:]); err != nil {
		t.Fatalf("generate private seed: %v", err)
	}
	if _, err := rand.Read(publicSeed[:]); err != nil {
		t.Fatalf("generate public seed: %v", err)
	}
	pk, sk, err := xmss.Keygen(privateSeed, publicSeed)
	if err != nil {
		t.Fatalf("Keygen: %v", err)
	}

	for _, index := range []uint32{0, 30, 31} {
		msg := [xmss.MsgLen]byte{byte(index)}
		sig, err := xmss.Sign(index, sk, msg)
		if err != nil {
			t.Fatalf("Sign(%d): %v", index, err)
		}
		if got := binary.BigEndian.Uint32(sig[:4]); got != index {
			t.Errorf("Sign(%d) encoded index %d", index, got)
		}
		if !xmss.Verify(pk, msg, sig) {
			t.Errorf("Verify rejected the signature from Sign(%d)", index)
		}
	}

	if _, err := xmss.Sign(32, sk, [xmss.MsgLen]byte{32}); err == nil {
		t.Error("Sign(32) succeeded, want an error")
	}
}
