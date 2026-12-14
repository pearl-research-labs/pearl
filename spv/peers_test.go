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
	if err := os.WriteFile(cache, []byte("invalid cached peers"), 0600); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		data, err := os.ReadFile(cache)
		if err != nil || string(data) != "invalid cached peers" {
			t.Fatal("exclusive service used the shared peer cache")
		}
	})
	db, err := walletdb.Create("bdb", filepath.Join(d, "neutrino.db"), true, 10*time.Second, false)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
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
	if err != nil {
		t.Fatal(err)
	}
	if err = s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer s.Stop()
	if err := s.ConnectNode("other.example:1234", true); err == nil {
		t.Fatal("accepted an extra peer")
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		ok := dials[target] > 0
		mu.Unlock()
		if ok {
			break
		}
		time.Sleep(time.Millisecond)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(lookups) != 0 || len(dials) != 1 || dials[target] == 0 {
		t.Fatalf("lookups %v, dials %v", lookups, dials)
	}
}

func TestPeerEndpoint(t *testing.T) {
	for _, bad := range []string{"", ":44108", "node:", "node:0", "node:65536", "::gg", "node:abc", "host/path", "192.0.2.555", "0.0.0.0", "[::]", "foo bar"} {
		if _, err := NormalizePeer(bad, "44108"); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
	for addr, want := range map[string]string{"::1": "[::1]:44108", "[::1]:44112": "[::1]:44112", "localhost": "127.0.0.1:44108", "node.example": "node.example:44108"} {
		got, err := NormalizePeer(addr, "44108")
		if err != nil || got != want {
			t.Errorf("%s: %q %v", addr, got, err)
		}
	}
	var calls byte
	resolve := func(name string) ([]net.IP, error) {
		if name != "node.example" {
			t.Fatalf("unexpected resolution: %s", name)
		}
		calls++
		if calls == 1 {
			return nil, errors.New("offline")
		}
		return []net.IP{net.IPv4(192, 0, 2, calls)}, nil
	}
	var dials []string
	for range 3 {
		_, _ = peerEndpoint("node.example:44112").dial(context.Background(), resolve, func(addr net.Addr) (net.Conn, error) {
			dials = append(dials, addr.String())
			return nil, errors.New("offline")
		})
	}
	if len(dials) != 2 || dials[0] != "192.0.2.2:44112" || dials[1] != "192.0.2.3:44112" {
		t.Fatal(dials)
	}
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
