package banman_test

import (
	"net"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/spv/banman"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/stretchr/testify/require"
)

// start is a whole Unix second. The store keeps ban expirations in whole Unix seconds, rounded down.
var start = time.Unix(1_700_000_000, 0)

// testClock is a clock the tests move by hand, so that no test sleeps or depends on the wall clock.
type testClock struct {
	t time.Time
}

func (c *testClock) now() time.Time {
	return c.t
}

// createTestBanStore creates a test Store backed by a boltdb instance and reading the time from clock.
func createTestBanStore(t *testing.T, clock *testClock) banman.Store {
	t.Helper()

	db, err := walletdb.Create("bdb", filepath.Join(t.TempDir(), "test.db"), true, time.Second*10, false)
	require.NoError(t, err)
	t.Cleanup(func() { db.Close() })

	banStore, err := banman.NewStoreWithClock(db, clock.now)
	require.NoError(t, err)

	return banStore
}

func parseIPNet(t *testing.T, addr string) *net.IPNet {
	t.Helper()

	ipNet, err := banman.ParseIPNet(addr, nil)
	require.NoError(t, err)

	return ipNet
}

// requireBanned checks that the store reports ipNet as banned for reason until expiration.
func requireBanned(t *testing.T, banStore banman.Store, ipNet *net.IPNet, reason banman.Reason,
	expiration time.Time) {

	t.Helper()

	banStatus, err := banStore.Status(ipNet)
	require.NoError(t, err)
	require.True(t, banStatus.Banned, "expected %v to be banned", ipNet)
	require.Equal(t, reason, banStatus.Reason)
	require.True(t, expiration.Equal(banStatus.Expiration), "expected expiration %v, got %v", expiration,
		banStatus.Expiration)
}

// requireNotBanned checks that the store reports ipNet as not banned, and knows nothing else about it.
func requireNotBanned(t *testing.T, banStore banman.Store, ipNet *net.IPNet) {
	t.Helper()

	banStatus, err := banStore.Status(ipNet)
	require.NoError(t, err)
	require.Equal(t, banman.Status{}, banStatus, "expected %v to not be banned", ipNet)
}

// TestBanStore ensures that the BanStore's state correctly reflects the BanStatus of IP networks.
func TestBanStore(t *testing.T) {
	t.Parallel()

	clock := &testClock{t: start}
	banStore := createTestBanStore(t, clock)

	// We'll create two IP networks, the first banned for an hour and the second for a second.
	ipNet1 := parseIPNet(t, "127.0.0.1:8333")
	require.NoError(t, banStore.BanIPNet(ipNet1, banman.NoCompactFilters, time.Hour))
	ipNet2 := parseIPNet(t, "192.168.1.1:8333")
	require.NoError(t, banStore.BanIPNet(ipNet2, banman.ExceededBanThreshold, time.Second))

	// Both IP networks should be found within the BanStore with their expected reason since their ban has yet to
	// expire.
	requireBanned(t, banStore, ipNet1, banman.NoCompactFilters, start.Add(time.Hour))
	requireBanned(t, banStore, ipNet2, banman.ExceededBanThreshold, start.Add(time.Second))

	// Move the clock to the second IP network's expiration. We should only find the first IP network within the
	// BanStore.
	clock.t = start.Add(time.Second)
	requireBanned(t, banStore, ipNet1, banman.NoCompactFilters, start.Add(time.Hour))
	requireNotBanned(t, banStore, ipNet2)

	// We'll query for second IP network again as it should now be unknown to the BanStore.
	requireNotBanned(t, banStore, ipNet2)

	// UnbanIPNet lifts the first IP network's ban before it expires.
	require.NoError(t, banStore.UnbanIPNet(ipNet1))
	requireNotBanned(t, banStore, ipNet1)
}

// TestBanStoreExpiry checks that a ban holds until just before its stored expiration, ends at it, and that the
// record is removed once a Status call finds it expired.
func TestBanStoreExpiry(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name     string
		banAt    time.Time
		duration time.Duration

		// expiration is the stored end of the ban: the ban time plus the duration, rounded down to a whole
		// second.
		expiration time.Time
	}{
		{
			name:       "an hour from a whole second",
			banAt:      start,
			duration:   time.Hour,
			expiration: start.Add(time.Hour),
		},
		{
			// The case that made the old, wall-clock version of TestBanStore flaky: the ban lasts 1ms.
			name:       "a second from late in a second",
			banAt:      start.Add(999 * time.Millisecond),
			duration:   time.Second,
			expiration: start.Add(time.Second),
		},
		{
			name:       "sub-second ban that crosses a second",
			banAt:      start.Add(700 * time.Millisecond),
			duration:   500 * time.Millisecond,
			expiration: start.Add(time.Second),
		},
		{
			// Rounding down leaves nothing of this ban.
			name:       "sub-second ban that stays within a second",
			banAt:      start.Add(400 * time.Millisecond),
			duration:   500 * time.Millisecond,
			expiration: start,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			clock := &testClock{t: tc.banAt}
			banStore := createTestBanStore(t, clock)

			// ipNet1 is checked exactly at the expiration and ipNet2 just after it, each while its record is
			// still stored.
			ipNet1 := parseIPNet(t, "127.0.0.1:8333")
			ipNet2 := parseIPNet(t, "192.168.1.1:8333")
			for _, ipNet := range []*net.IPNet{ipNet1, ipNet2} {
				require.NoError(t, banStore.BanIPNet(ipNet, banman.InvalidBlock, tc.duration))
			}

			if tc.expiration.After(tc.banAt) {
				requireBanned(t, banStore, ipNet1, banman.InvalidBlock, tc.expiration)
				clock.t = tc.expiration.Add(-time.Nanosecond)
				requireBanned(t, banStore, ipNet1, banman.InvalidBlock, tc.expiration)
				requireBanned(t, banStore, ipNet2, banman.InvalidBlock, tc.expiration)
			}

			clock.t = tc.expiration
			requireNotBanned(t, banStore, ipNet1)
			clock.t = tc.expiration.Add(time.Nanosecond)
			requireNotBanned(t, banStore, ipNet2)

			// The expired records were removed: going back to the ban time does not find them.
			clock.t = tc.banAt
			requireNotBanned(t, banStore, ipNet1)
			requireNotBanned(t, banStore, ipNet2)
		})
	}
}

// TestBanStoreReban checks that banning an IP network again replaces its ban, whether the earlier ban has expired
// or not.
func TestBanStoreReban(t *testing.T) {
	t.Parallel()

	clock := &testClock{t: start}
	banStore := createTestBanStore(t, clock)
	ipNet := parseIPNet(t, "127.0.0.1:8333")

	require.NoError(t, banStore.BanIPNet(ipNet, banman.ExceededBanThreshold, time.Second))
	clock.t = start.Add(time.Second)
	requireNotBanned(t, banStore, ipNet)

	// Re-ban the expired IP network.
	require.NoError(t, banStore.BanIPNet(ipNet, banman.NoCompactFilters, time.Hour))
	requireBanned(t, banStore, ipNet, banman.NoCompactFilters, start.Add(time.Second+time.Hour))

	// Re-ban it while banned: the new reason and the new, here shorter, duration replace the old ones.
	require.NoError(t, banStore.BanIPNet(ipNet, banman.InvalidBlock, time.Minute))
	requireBanned(t, banStore, ipNet, banman.InvalidBlock, start.Add(time.Second+time.Minute))
}

// TestBanStoreUnban checks that UnbanIPNet lifts only the given IP network's ban, and is a no-op for an IP network
// that is not banned.
func TestBanStoreUnban(t *testing.T) {
	t.Parallel()

	clock := &testClock{t: start}
	banStore := createTestBanStore(t, clock)
	ipNet1 := parseIPNet(t, "127.0.0.1:8333")
	ipNet2 := parseIPNet(t, "192.168.1.1:8333")

	require.NoError(t, banStore.UnbanIPNet(ipNet1))
	requireNotBanned(t, banStore, ipNet1)

	require.NoError(t, banStore.BanIPNet(ipNet1, banman.InvalidFilterHeader, time.Hour))
	require.NoError(t, banStore.BanIPNet(ipNet2, banman.InvalidBlock, time.Hour))
	require.NoError(t, banStore.UnbanIPNet(ipNet1))
	requireNotBanned(t, banStore, ipNet1)
	requireBanned(t, banStore, ipNet2, banman.InvalidBlock, start.Add(time.Hour))
}

func TestVerifierUpgrade(t *testing.T) {
	store := createTestBanStore(t, &testClock{t: start})
	addr := parseIPNet(t, "127.0.0.1:44108")
	// The pre-upgrade release persisted invalid block verdicts as 5.
	require.NoError(t, store.BanIPNet(addr, banman.Reason(5), time.Hour))
	requireNotBanned(t, store, addr)
	for _, reason := range []banman.Reason{banman.InvalidBlock, banman.InvalidFilterHeader, banman.NoCompactFilters} {
		require.NoError(t, store.BanIPNet(addr, reason, time.Hour))
		requireBanned(t, store, addr, reason, start.Add(time.Hour))
	}
}
