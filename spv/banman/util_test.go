package banman

import (
	"net"
	"testing"

	"github.com/stretchr/testify/require"
)

// TestParseIPNet ensures that we can parse different combinations of IPs/addresses and masks.
func TestParseIPNet(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name   string
		addr   string
		mask   net.IPMask
		result *net.IPNet
		err    error
	}{
		{
			name: "ipv4 with default mask",
			addr: "192.168.1.1",
			mask: nil,
			result: &net.IPNet{
				IP:   net.ParseIP("192.168.1.1"),
				Mask: defaultIPv4Mask,
			},
		},
		{
			name: "ipv4 with port and non-default mask",
			addr: "192.168.1.1:80",
			mask: net.CIDRMask(16, 32),
			result: &net.IPNet{
				IP:   net.ParseIP("192.168.0.0"),
				Mask: net.CIDRMask(16, 32),
			},
		},
		{
			name: "ipv6 with port and default mask",
			addr: "[2001:db8:a0b:12f0::1]:80",
			mask: nil,
			result: &net.IPNet{
				IP:   net.ParseIP("2001:db8:a0b:12f0::1"),
				Mask: defaultIPv6Mask,
			},
		},
		{
			name: "ipv6 with non-default mask",
			addr: "2001:db8:a0b:12f0::1",
			mask: net.CIDRMask(32, 128),
			result: &net.IPNet{
				IP:   net.ParseIP("2001:db8::"),
				Mask: net.CIDRMask(32, 128),
			},
		},
		{
			name: "hostname",
			addr: "example.com:80",
			err:  ErrUnsupportedIP,
		},
		{
			name: "empty address",
			addr: "",
			err:  ErrUnsupportedIP,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			ipNet, err := ParseIPNet(tc.addr, tc.mask)
			if tc.err != nil {
				require.ErrorIs(t, err, tc.err)
				require.Nil(t, ipNet)

				return
			}
			require.NoError(t, err)

			require.True(t, ipNet.IP.Equal(tc.result.IP), "expected IP %v, got %v", tc.result.IP, ipNet.IP)
			require.Equal(t, tc.result.Mask, ipNet.Mask)
		})
	}
}
