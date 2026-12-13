package neutrino

import (
	"context"
	"errors"
	"net"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
)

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
		_, _ = peerEndpoint("node.example:44112").dial(resolve, func(addr net.Addr) (net.Conn, error) {
			dials = append(dials, addr.String())
			return nil, errors.New("offline")
		})
	}
	if len(dials) != 2 || dials[0] != "192.0.2.2:44112" || dials[1] != "192.0.2.3:44112" {
		t.Fatal(dials)
	}
}
