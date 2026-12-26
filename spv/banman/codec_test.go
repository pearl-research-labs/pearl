package banman

import (
	"bytes"
	"net"
	"testing"

	"github.com/stretchr/testify/require"
)

// TestIPNetSerialization ensures that we can serialize different supported IP networks and deserialize them into
// their expected result.
func TestIPNetSerialization(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name  string
		ipNet *net.IPNet
	}{
		{
			name: "ipv4 without mask",
			ipNet: &net.IPNet{
				IP:   net.ParseIP("172.217.6.46"),
				Mask: net.IPv4Mask(0x00, 0x00, 0x00, 0x00),
			},
		},
		{
			name: "ipv4 with default mask",
			ipNet: &net.IPNet{
				IP:   net.ParseIP("172.217.6.46"),
				Mask: defaultIPv4Mask,
			},
		},
		{
			name: "ipv4 with non-default mask",
			ipNet: &net.IPNet{
				IP:   net.ParseIP("172.217.6.46"),
				Mask: net.IPv4Mask(0xff, 0xff, 0x00, 0x00),
			},
		},
		{
			name: "ipv6 without mask",
			ipNet: &net.IPNet{
				IP:   net.ParseIP("2001:db8:a0b:12f0::1"),
				Mask: net.IPMask(make([]byte, net.IPv6len)),
			},
		},
		{
			name: "ipv6 with default mask",
			ipNet: &net.IPNet{
				IP:   net.ParseIP("2001:db8:a0b:12f0::1"),
				Mask: defaultIPv6Mask,
			},
		},
		{
			name: "ipv6 with non-default mask",
			ipNet: &net.IPNet{
				IP: net.ParseIP("2001:db8:a0b:12f0::1"),
				Mask: net.IPMask([]byte{
					0xff, 0xff, 0x00, 0x00, 0x00, 0xff,
					0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
					0x00, 0x00, 0x00, 0x00,
				}),
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// Serialize the IP network and deserialize it back.
			var b bytes.Buffer
			require.NoError(t, encodeIPNet(&b, tc.ipNet))
			ipNet, err := decodeIPNet(&b)
			require.NoError(t, err)

			require.True(t, ipNet.IP.Equal(tc.ipNet.IP), "expected IP %v, got %v", tc.ipNet.IP, ipNet.IP)
			require.Equal(t, tc.ipNet.Mask, ipNet.Mask)
			require.Zero(t, b.Len(), "decoding left unread bytes")
		})
	}
}

// TestIPNetSerializationUnsupportedIP ensures that an IP network that is neither IPv4 nor IPv6 is rejected when
// encoding, and that an unknown IP type is rejected when decoding.
func TestIPNetSerializationUnsupportedIP(t *testing.T) {
	t.Parallel()

	var b bytes.Buffer
	err := encodeIPNet(&b, &net.IPNet{IP: net.IP{0x01, 0x02}, Mask: net.IPMask{0xff, 0xff}})
	require.ErrorIs(t, err, ErrUnsupportedIP)
	require.Zero(t, b.Len(), "encoding an unsupported IP wrote bytes")

	_, err = decodeIPNet(bytes.NewReader([]byte{0x02}))
	require.ErrorIs(t, err, ErrUnsupportedIP)
}
