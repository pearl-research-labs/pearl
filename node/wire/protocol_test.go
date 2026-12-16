// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wire

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// TestServiceFlagStringer tests the stringized output for service flag types.
func TestServiceFlagStringer(t *testing.T) {
	tests := []struct {
		in   ServiceFlag
		want string
	}{
		{0, "0x0"},
		{SFNodeNetwork, "SFNodeNetwork"},
		{SFNodeGetUTXO, "SFNodeGetUTXO"},
		{SFNodeWitness, "SFNodeWitness"},
		{SFNodeXthin, "SFNodeXthin"},
		{SFNodeBit5, "SFNodeBit5"},
		{SFNodeCF, "SFNodeCF"},
		{SFNode2X, "SFNode2X"},
		{SFNodeNetworkLimited, "SFNodeNetworkLimited"},
		{0xffffffff, "SFNodeNetwork|SFNodeGetUTXO|SFNodeWitness|SFNodeXthin|SFNodeBit5|SFNodeCF|SFNode2X|SFNodeNetworkLimited|SFNodeP2PV2|0xfffff304"},
	}

	t.Logf("Running %d tests", len(tests))
	for i, test := range tests {
		result := test.in.String()
		if result != test.want {
			t.Errorf("String #%d\n got: %s want: %s", i, result,
				test.want)
			continue
		}
	}
}

// TestPearlNetStringer tests the stringized output for net types.
func TestPearlNetStringer(t *testing.T) {
	tests := []struct {
		in   PearlNet
		want string
	}{
		{MainNet, "MainNet"},
		{RegTest, "RegTest"},
		{TestNet, "TestNet"},
		{SigNet, "SigNet"},
		{SimNet, "SimNet"},
		{0xffffffff, "Unknown PearlNet (4294967295)"},
	}

	t.Logf("Running %d tests", len(tests))
	for i, test := range tests {
		result := test.in.String()
		if result != test.want {
			t.Errorf("String #%d\n got: %s want: %s", i, result,
				test.want)
			continue
		}
	}
}

func TestHasFlag(t *testing.T) {
	tests := []struct {
		in    ServiceFlag
		check ServiceFlag
		want  bool
	}{
		{0, SFNodeNetwork, false},
		{SFNodeNetwork | SFNodeNetworkLimited | SFNodeWitness, SFNodeCF, false},
		{SFNodeNetwork | SFNodeNetworkLimited | SFNodeWitness, SFNodeNetworkLimited, true},
	}

	for _, test := range tests {
		require.Equal(t, test.want, test.in.HasFlag(test.check))
	}
}
