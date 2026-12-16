package neutrino

import (
	"context"
	"errors"
	"net"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/pearl-research-labs/pearl/node/addrmgr"
	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/peer"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/spv/banman"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/stretchr/testify/require"
)

func TestPeerServiceMismatch(t *testing.T) {
	for _, tc := range []struct {
		name              string
		services          wire.ServiceFlag
		exclusive, banned bool
	}{
		{"pruned", wire.SFNodeWitness | wire.SFNodeCF | wire.SFNodeNetworkLimited, false, false},
		{"missing filters and history", wire.SFNodeWitness, false, true},
		{"missing witness and history", wire.SFNodeCF, false, true},
		{"full node without filters", wire.SFNodeNetwork | wire.SFNodeWitness, false, true},
		{"configured node", 0, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			db, err := walletdb.Create("bdb", filepath.Join(dir, "peers.db"), true, time.Second, false)
			require.NoError(t, err)
			defer db.Close()
			bans, err := banman.NewStore(db)
			require.NoError(t, err)
			s := &ChainService{
				addrManager: addrmgr.New(dir, nil), banStore: bans,
				timeSource: blockchain.NewMedianTime(), exclusive: tc.exclusive,
				quit: make(chan struct{}),
			}
			close(s.quit) // No peer dispatcher in this test.
			sp := NewServerPeer(s, tc.exclusive)
			sp.Peer, err = peer.NewOutboundPeer(&peer.Config{}, "1.2.3.4:44108")
			require.NoError(t, err)
			addr := sp.NA()
			addr.Services = RequiredServices
			s.addrManager.AddAddress(addr, addr)

			sp.OnVersion(sp.Peer, &wire.MsgVersion{Services: tc.services, Timestamp: time.Now()})
			require.Equal(t, tc.banned, s.IsBanned(sp.Addr()))
			require.Equal(t, tc.exclusive, s.incompatible.Load())
			want := tc.services
			if tc.exclusive {
				want = RequiredServices // The public cache remains untouched.
			}
			require.Equal(t, want, s.addrManager.GetAddress().Services())
		})
	}
}

func TestExclusivePeerSelection(t *testing.T) {
	const target = "127.0.0.1:44108"
	d := t.TempDir()
	cache := filepath.Join(d, "peers.json")
	const contents = "invalid cached peers"
	require.NoError(t, os.WriteFile(cache, []byte(contents), 0o600))
	t.Cleanup(func() {
		data, err := os.ReadFile(cache)
		require.NoError(t, err)
		require.Equal(t, contents, string(data), "exclusive service used the shared peer cache")
	})
	db, err := walletdb.Create("bdb", filepath.Join(d, "neutrino.db"), true, 10*time.Second, false)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })

	var mu sync.Mutex
	lookups, dials := map[string]int{}, map[string]int{}
	cfg := Config{
		DataDir: d, Database: db, ChainParams: chaincfg.MainNetParams,
		ConnectPeers: []string{target},
		NameResolver: func(host string) ([]net.IP, error) {
			mu.Lock()
			defer mu.Unlock()
			lookups[host]++
			if ip := net.ParseIP(host); ip != nil {
				return []net.IP{ip}, nil
			}
			return []net.IP{net.IPv4(198, 51, 100, 33)}, nil
		},
		Dialer: func(address net.Addr) (net.Conn, error) {
			mu.Lock()
			defer mu.Unlock()
			dials[address.String()]++
			return nil, errors.New("simulated offline")
		},
	}
	s, err := NewChainService(cfg)
	require.NoError(t, err)
	require.NoError(t, s.Start(t.Context()))
	t.Cleanup(func() { require.NoError(t, s.Stop()) })
	require.Error(t, s.ConnectNode("other.example:1234", true))
	require.Eventually(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return dials[target] > 0
	}, 3*time.Second, 10*time.Millisecond, "no dial to the configured peer")

	mu.Lock()
	defer mu.Unlock()
	require.Empty(t, lookups, "numeric targets must bypass DNS")
	require.Len(t, dials, 1)
	require.Positive(t, dials[target])
}

func TestPeerEndpoint(t *testing.T) {
	for _, bad := range []string{
		"", ":44108", "node:", "node:0", "node:65536", "::gg", "node:abc", "host/path",
		"192.0.2.555", "0.0.0.0", "[::]", "foo bar",
	} {
		t.Run("reject "+bad, func(t *testing.T) {
			_, err := NormalizePeer(bad, "44108")
			require.Error(t, err)
		})
	}
	for _, tc := range []struct{ input, want string }{
		{"::1", "[::1]:44108"},
		{"[::1]:44112", "[::1]:44112"},
		{"localhost", "127.0.0.1:44108"},
		{"node.example", "node.example:44108"},
	} {
		t.Run(tc.input, func(t *testing.T) {
			got, err := NormalizePeer(tc.input, "44108")
			require.NoError(t, err)
			require.Equal(t, tc.want, got)
		})
	}
}

func TestPeerEndpointResolvesOnRetry(t *testing.T) {
	offline := errors.New("offline")
	var calls byte
	resolve := func(name string) ([]net.IP, error) {
		require.Equal(t, "node.example", name)
		calls++
		if calls == 1 {
			return nil, offline
		}
		return []net.IP{net.IPv4(192, 0, 2, calls)}, nil
	}
	var dials []string
	dial := func(addr net.Addr) (net.Conn, error) {
		dials = append(dials, addr.String())
		return nil, offline
	}
	for range 3 {
		_, err := peerEndpoint("node.example:44112").dial(t.Context(), resolve, dial)
		require.ErrorIs(t, err, offline)
	}
	require.Equal(t, []string{"192.0.2.2:44112", "192.0.2.3:44112"}, dials)
}

func TestPeerDialCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	resolve := func(string) ([]net.IP, error) {
		return []net.IP{net.IPv4(192, 0, 2, 1), net.IPv4(192, 0, 2, 2)}, nil
	}
	attempts := 0
	_, err := peerEndpoint("node.example:44108").dial(ctx, resolve, func(net.Addr) (net.Conn, error) {
		attempts++
		cancel()
		return nil, errors.New("unreachable")
	})
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, 1, attempts)
}

func TestOfflineSeedRetry(t *testing.T) {
	for _, exclusive := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			params := chaincfg.MainNetParams
			params.DNSSeeds = []chaincfg.DNSSeed{{Host: "seed.example"}}
			var calls atomic.Int32
			s := &ChainService{
				chainParams: params, exclusive: exclusive,
				quit: make(chan struct{}), addrManager: addrmgr.New(t.TempDir(), nil),
				nameResolver: func(host string) ([]net.IP, error) {
					if calls.Add(1) == 1 {
						return nil, errors.New("offline")
					}
					return []net.IP{net.IPv4(1, 2, 3, 4)}, nil
				},
			}
			// A cached peer with no compact filters is unusable.
			stale := wire.NetAddressV2FromBytes(time.Now(), wire.SFNodeNetwork, net.IPv4(1, 2, 3, 5), 44108)
			s.addrManager.AddAddress(stale, stale)
			s.wg.Add(1)
			go s.peerHandler()
			defer func() { close(s.quit); s.wg.Wait() }()
			synctest.Wait()
			require.Equal(t, 1, s.addrManager.NumAddresses())
			time.Sleep(2 * time.Minute)
			synctest.Wait()
			if exclusive {
				require.Zero(t, calls.Load())
				require.Equal(t, 1, s.addrManager.NumAddresses())
			} else {
				require.Equal(t, int32(2), calls.Load())
				require.Equal(t, 2, s.addrManager.NumAddresses())
				time.Sleep(3 * time.Minute)
				synctest.Wait()
				require.Equal(t, int32(3), calls.Load(), "retries should back off")
			}
		})
	}
}

func TestConfiguredPeerRetriesServiceMismatch(t *testing.T) {
	const addr = "127.0.0.1:44108"
	path := filepath.Join(t.TempDir(), "neutrino.db")
	db, err := walletdb.Create("bdb", path, true, time.Second, false)
	require.NoError(t, err)
	store, err := banman.NewStore(db)
	require.NoError(t, err)
	network, err := banman.ParseIPNet(addr, nil)
	require.NoError(t, err)
	require.NoError(t, store.BanIPNet(network, banman.NoCompactFilters, time.Hour))
	require.NoError(t, db.Close())
	db, err = walletdb.Open("bdb", path, true, time.Second, false)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })
	s, err := NewChainService(Config{DataDir: filepath.Dir(path), Database: db, ChainParams: chaincfg.MainNetParams,
		ConnectPeers: []string{addr}, Dialer: func(net.Addr) (net.Conn, error) { return nil, errors.New("offline") }})
	require.NoError(t, err)
	require.False(t, s.banned(addr, true))
	require.True(t, s.IsBanned(addr))
	require.NoError(t, s.banStore.BanIPNet(network, banman.InvalidFilterHeader, time.Hour))
	require.False(t, s.banned(addr, true))
	require.NoError(t, s.Start(t.Context()))
	t.Cleanup(func() { require.NoError(t, s.Stop()) })
	tip, err := s.BlockHeaderTip()
	require.NoError(t, err)
	// Only the public IsBanned check above records a skipped peer.
	require.NotContains(t, s.PeerStatus(tip).BanReason, banman.InvalidFilterHeader.String())
}

// startBanTestService starts a chain service that dials through dialer and
// resolves every name to 127.0.0.1.
func startBanTestService(t *testing.T, connect, add []string,
	dialer func(net.Addr) (net.Conn, error)) *ChainService {

	t.Helper()
	d := t.TempDir()
	db, err := walletdb.Create("bdb", filepath.Join(d, "neutrino.db"), true, 10*time.Second, false)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })
	params := chaincfg.MainNetParams
	params.DNSSeeds = nil
	if dialer == nil {
		dialer = func(net.Addr) (net.Conn, error) { return nil, errors.New("offline") }
	}
	s, err := NewChainService(Config{
		DataDir: d, Database: db, ChainParams: params, ConnectPeers: connect, AddPeers: add,
		NameResolver: func(string) ([]net.IP, error) { return []net.IP{net.IPv4(127, 0, 0, 1)}, nil },
		Dialer:       dialer,
	})
	require.NoError(t, err)
	require.NoError(t, s.Start(t.Context()))
	t.Cleanup(func() { require.NoError(t, s.Stop()) })
	return s
}

func TestConfiguredPeerNotBanned(t *testing.T) {
	const target = "127.0.0.1:44108"
	reasons := []banman.Reason{banman.ExceededBanThreshold, banman.NoCompactFilters, banman.InvalidFilterHeader,
		banman.InvalidFilterHeaderCheckpoint, banman.InvalidBlock}
	for _, tc := range []struct {
		name         string
		connect, add []string
	}{
		{"exclusive", []string{target}, nil},
		{"addpeer", nil, []string{target}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := startBanTestService(t, tc.connect, tc.add, nil)
			for _, reason := range reasons {
				require.NoError(t, s.BanPeer(target, reason), reason)
				require.False(t, s.IsBanned(target), "ban stored for %s", reason)
				require.False(t, s.banned(target, true), "configured peer refused for %s", reason)
			}
			tip, err := s.BlockHeaderTip()
			require.NoError(t, err)
			require.Empty(t, s.PeerStatus(tip).BanReason)
		})
	}
}

func TestConfiguredHostnamePeerNotBanned(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, listener.Close()) })
	versionSent := make(chan struct{})
	go func() {
		conn, err := listener.Accept()
		if err != nil {
			return
		}
		defer conn.Close()
		// The service sends its version once it has taken the connection.
		if _, err := conn.Read(make([]byte, 1)); err == nil {
			close(versionSent)
		}
		<-t.Context().Done()
	}()
	s := startBanTestService(t, nil, []string{"peer.example"}, func(net.Addr) (net.Conn, error) {
		return net.Dial("tcp", listener.Addr().String())
	})
	select {
	case <-versionSent:
	case <-time.After(5 * time.Second):
		t.Fatal("no connection to the configured peer")
	}

	// Ban sites name the peer by its connected address, not the configured name.
	addr := listener.Addr().String()
	require.NoError(t, s.BanPeer(addr, banman.InvalidBlock))
	require.False(t, s.IsBanned(addr))
}

func TestStoredBanDoesNotRefuseConfiguredPeer(t *testing.T) {
	const target = "127.0.0.1:44108"
	s := startBanTestService(t, []string{target}, nil, nil)
	network, err := banman.ParseIPNet(target, nil)
	require.NoError(t, err)
	require.NoError(t, s.banStore.BanIPNet(network, banman.InvalidBlock, time.Hour))
	require.True(t, s.IsBanned(target))
	require.False(t, s.banned(target, true))
}

func TestPublicPeerStillBanned(t *testing.T) {
	const public = "1.2.3.4:44108"
	s := startBanTestService(t, nil, []string{"127.0.0.1:44108"}, nil)
	require.NoError(t, s.BanPeer(public, banman.InvalidBlock))
	require.True(t, s.IsBanned(public))
	require.True(t, s.banned(public, false))
	tip, err := s.BlockHeaderTip()
	require.NoError(t, err)
	require.Contains(t, s.PeerStatus(tip).BanReason, banman.InvalidBlock.String())
}

func TestUnbanPeer(t *testing.T) {
	const target, other = "127.0.0.1:44108", "1.2.3.4:44108"
	for _, tc := range []struct {
		name         string
		connect, add []string
		addr         string
		wantErr      bool
	}{
		// The connection manager already redials the configured peer.
		{"exclusive configured", []string{target}, nil, target, false},
		{"addpeer configured", nil, []string{target}, target, false},
		// Exclusive mode cannot connect any other address.
		{"exclusive other", []string{target}, nil, other, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := startBanTestService(t, tc.connect, tc.add, nil)
			network, err := banman.ParseIPNet(tc.addr, nil)
			require.NoError(t, err)
			require.NoError(t, s.banStore.BanIPNet(network, banman.InvalidBlock, time.Hour))
			err = s.UnbanPeer(tc.addr, true)
			if tc.wantErr {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}
			require.False(t, s.IsBanned(tc.addr), "ban not lifted")
		})
	}
}
