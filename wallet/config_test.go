// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"net"
	"os"
	"path/filepath"
	"testing"

	flags "github.com/jessevdk/go-flags"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// runLoadConfig runs loadConfig with confText as the config file and extraArgs appended to a command line that points
// every path at a temporary directory, so the real application data directory is never read or written.  The process
// globals loadConfig changes are restored when the test ends.
func runLoadConfig(t *testing.T, confText string, extraArgs ...string) (*config, error) {
	t.Helper()
	confPath, appDataDir, logDir := tempWalletDirs(t, confText, "simnet")
	return loadConfigArgs(t, append([]string{
		"--configfile=" + confPath,
		"--appdata=" + appDataDir,
		"--logdir=" + logDir,
		"--simnet",
		"--noclienttls",
		"--rpclisten=127.0.0.1:0",
	}, extraArgs...)...)
}

// tempWalletDirs writes confText to a config file in a temporary directory and creates an application data directory
// beside it with a wallet database for the named network, because loadConfig refuses to continue without one; an
// empty file is enough for it.  It returns the config file, the application data directory and a log directory.
func tempWalletDirs(t *testing.T, confText, netName string) (string, string, string) {
	t.Helper()
	dir := t.TempDir()

	confPath := filepath.Join(dir, "oyster.conf")
	require.NoError(t, os.WriteFile(confPath, []byte(confText), 0o600))

	appDataDir := filepath.Join(dir, "appdata")
	netDir := filepath.Join(appDataDir, netName)
	require.NoError(t, os.MkdirAll(netDir, 0o700))
	require.NoError(t, os.WriteFile(filepath.Join(netDir, wallet.WalletDBName), nil, 0o600))

	return confPath, appDataDir, filepath.Join(dir, "logs")
}

// loadConfigArgs runs loadConfig with args as the command line and restores the process globals it changes when the
// test ends.
func loadConfigArgs(t *testing.T, args ...string) (*config, error) {
	t.Helper()
	savedArgs := os.Args
	savedNet := activeNet
	savedScope := waddrmgr.KeyScopeBIP0086
	savedRotator, savedPipe := logRotator, logRotatorPipe
	t.Cleanup(func() {
		if logRotatorPipe != savedPipe {
			_ = logRotatorPipe.Close()
			_ = logRotator.Close()
		}
		logRotator, logRotatorPipe = savedRotator, savedPipe
		waddrmgr.KeyScopeBIP0086 = savedScope
		activeNet = savedNet
		os.Args = savedArgs
	})

	os.Args = append([]string{savedArgs[0]}, args...)
	cfg, _, err := loadConfig()
	return cfg, err
}

func TestLoadConfigFile(t *testing.T) {
	const conf = "[Application Options]\nusername=rpcuser\npassword=rpcpass\nrpcmaxclients=7\n"

	cfg, err := runLoadConfig(t, conf)
	require.NoError(t, err)
	assert.Equal(t, int64(7), cfg.RPCMaxClients)
	assert.Equal(t, "rpcuser", cfg.Username)
}

func TestLoadConfigRejectsRPCMaxWebsockets(t *testing.T) {
	t.Run("config file", func(t *testing.T) {
		const conf = "[Application Options]\nusername=rpcuser\npassword=rpcpass\nrpcmaxwebsockets=25\n"

		cfg, err := runLoadConfig(t, conf)
		require.Error(t, err)
		assert.Nil(t, cfg)

		var iniErr *flags.IniError
		require.ErrorAs(t, err, &iniErr)
		assert.Equal(t, "unknown option: rpcmaxwebsockets", iniErr.Message)
		assert.Equal(t, uint(4), iniErr.LineNumber)
	})

	t.Run("command line", func(t *testing.T) {
		const conf = "[Application Options]\nusername=rpcuser\npassword=rpcpass\n"

		cfg, err := runLoadConfig(t, conf, "--rpcmaxwebsockets=5")
		require.Error(t, err)
		assert.Nil(t, cfg)

		var flagsErr *flags.Error
		require.ErrorAs(t, err, &flagsErr)
		assert.Equal(t, flags.ErrUnknownFlag, flagsErr.Type)
		assert.Equal(t, "unknown flag `rpcmaxwebsockets'", flagsErr.Message)
	})
}

func TestLoadConfigRejectsCreateWithCreateFromFile(t *testing.T) {
	const conf = "[Application Options]\nusername=rpcuser\npassword=rpcpass\n"

	cfg, err := runLoadConfig(t, conf, "--create", "--createfromfile=wallet.json")
	require.EqualError(t, err, "loadConfig: The create and createfromfile params can't be used together -- choose one")
	assert.Nil(t, cfg)
}

func TestLoadConfigRejectsCreateTemp(t *testing.T) {
	const conf = "[Application Options]\nusername=rpcuser\npassword=rpcpass\n"

	cfg, err := runLoadConfig(t, conf, "--createtemp")
	require.Error(t, err)
	assert.Nil(t, cfg)

	var flagsErr *flags.Error
	require.ErrorAs(t, err, &flagsErr)
	assert.Equal(t, flags.ErrUnknownFlag, flagsErr.Type)
	assert.Equal(t, "unknown flag `createtemp'", flagsErr.Message)
}

func TestLoadConfigProfilePort(t *testing.T) {
	const conf = "[Application Options]\nusername=rpcuser\npassword=rpcpass\n"

	for _, port := range []string{"1024", "6062", "65535"} {
		t.Run("accepts "+port, func(t *testing.T) {
			cfg, err := runLoadConfig(t, conf, "--profile="+port)
			require.NoError(t, err)
			assert.Equal(t, port, cfg.Profile)
		})
	}

	for _, port := range []string{"0", "80", "1023", "65536", "-1", "abc", "127.0.0.1:6062", ":6062"} {
		t.Run("rejects "+port, func(t *testing.T) {
			cfg, err := runLoadConfig(t, conf, "--profile="+port)
			require.EqualError(t, err, "loadConfig: the profile port must be between 1024 and 65535")
			assert.Nil(t, cfg)
		})
	}

	t.Run("unset", func(t *testing.T) {
		cfg, err := runLoadConfig(t, conf)
		require.NoError(t, err)
		assert.Empty(t, cfg.Profile)
	})
}

// TestLoadConfigNoServerTLS checks that --noservertls is accepted only when every RPC listener is a loopback address.
// runLoadConfig always listens on 127.0.0.1:0, so each listener below is added beside that one.
func TestLoadConfigNoServerTLS(t *testing.T) {
	const conf = "[Application Options]\nusername=rpcuser\npassword=rpcpass\n"

	accepted := []struct {
		name   string
		listen string
		want   string
	}{
		{"ipv4 loopback", "127.0.0.1:18332", "127.0.0.1:18332"},
		{"ipv6 loopback", "[::1]:18332", "[::1]:18332"},
		{"localhost", "localhost:18332", "localhost:18332"},
		{"other 127 address", "127.4.5.6:18332", "127.4.5.6:18332"},
		{"default port", "127.0.0.1", "127.0.0.1:18554"},
	}
	for _, tc := range accepted {
		t.Run("accepts "+tc.name, func(t *testing.T) {
			cfg, err := runLoadConfig(t, conf, "--noservertls", "--rpclisten="+tc.listen)
			require.NoError(t, err)
			assert.True(t, cfg.DisableServerTLS)
			assert.Equal(t, []string{"127.0.0.1:0", tc.want}, cfg.RPCListeners)
		})
	}

	rejected := []struct {
		name   string
		listen string
		want   string
	}{
		{"ipv4 wildcard", "0.0.0.0:18332", "0.0.0.0:18332"},
		{"ipv6 wildcard", "[::]:18332", "[::]:18332"},
		{"empty host", ":18332", ":18332"},
		{"public address", "203.0.113.5:18332", "203.0.113.5:18332"},
		{"ipv6 address", "[2001:db8::1]:18332", "[2001:db8::1]:18332"},
		{"host name", "wallet.example.com:18332", "wallet.example.com:18332"},
		{"host name without port", "wallet.example.com", "wallet.example.com:18554"},
	}
	for _, tc := range rejected {
		t.Run("rejects "+tc.name, func(t *testing.T) {
			cfg, err := runLoadConfig(t, conf, "--noservertls", "--rpclisten="+tc.listen)
			require.EqualError(t, err, "loadConfig: --noservertls: RPC listener "+tc.want+" is not a loopback "+
				"address; remove noservertls (oyster generates its own TLS certificate) or listen on 127.0.0.1 or "+
				"::1 only")
			assert.Nil(t, cfg)
		})

		t.Run("accepts "+tc.name+" with TLS", func(t *testing.T) {
			cfg, err := runLoadConfig(t, conf, "--rpclisten="+tc.listen)
			require.NoError(t, err)
			assert.False(t, cfg.DisableServerTLS)
		})
	}

	t.Run("accepts default listeners", func(t *testing.T) {
		confPath, appDataDir, logDir := tempWalletDirs(t, conf, "simnet")
		cfg, err := loadConfigArgs(t, "--configfile="+confPath, "--appdata="+appDataDir, "--logdir="+logDir,
			"--simnet", "--noclienttls", "--noservertls")
		require.NoError(t, err)
		require.NotEmpty(t, cfg.RPCListeners)
		for _, addr := range cfg.RPCListeners {
			host, port, err := net.SplitHostPort(addr)
			require.NoError(t, err)
			assert.True(t, net.ParseIP(host).IsLoopback(), "default listener %s", addr)
			assert.Equal(t, "18554", port)
		}
	})
}

// TestLoadConfigDesktopWalletArgs runs loadConfig with the arguments the desktop wallet starts oyster with
// (apps/apps/pearl-desktop-wallet/src/main/services/wallet-process.ts getWalletArgs), plus --logdir to keep the log
// out of the real application data directory.  They disable server TLS on a loopback listener and must keep working.
func TestLoadConfigDesktopWalletArgs(t *testing.T) {
	const conf = "[Application Options]\nusername=rpcuser\npassword=rpcpass\n"

	for _, tc := range []struct {
		netName string
		netFlag []string
	}{
		{"mainnet", nil},
		{"testnet2", []string{"--testnet2"}},
	} {
		t.Run(tc.netName, func(t *testing.T) {
			confPath, appDataDir, logDir := tempWalletDirs(t, conf, tc.netName)
			args := append([]string{"--usespv"}, tc.netFlag...)
			args = append(args,
				"--appdata="+appDataDir,
				"--configfile="+confPath,
				"--rpclisten=127.0.0.1:8335",
				"--noservertls",
				"--logdir="+logDir,
			)
			cfg, err := loadConfigArgs(t, args...)
			require.NoError(t, err)
			assert.Equal(t, tc.netName, activeNet.Params.Name)
			assert.True(t, cfg.DisableServerTLS)
			assert.Equal(t, []string{"127.0.0.1:8335"}, cfg.RPCListeners)
		})
	}
}

// TestLoadConfigNoClientTLS checks that --noclienttls is accepted only when the pearld address is a loopback address,
// and that SPV mode, which does not connect to pearld, does not check it.
func TestLoadConfigNoClientTLS(t *testing.T) {
	const conf = "[Application Options]\nusername=rpcuser\npassword=rpcpass\n"

	accepted := []struct {
		name    string
		connect string
		want    string
	}{
		{"ipv4 loopback", "127.0.0.1:18556", "127.0.0.1:18556"},
		{"ipv6 loopback", "[::1]:18556", "[::1]:18556"},
		{"localhost", "localhost", "localhost:18556"},
		{"other 127 address", "127.4.5.6:18556", "127.4.5.6:18556"},
	}
	for _, tc := range accepted {
		t.Run("accepts "+tc.name, func(t *testing.T) {
			cfg, err := runLoadConfig(t, conf, "--rpcconnect="+tc.connect)
			require.NoError(t, err)
			assert.True(t, cfg.DisableClientTLS)
			assert.Equal(t, tc.want, cfg.RPCConnect)
		})
	}

	t.Run("accepts default address", func(t *testing.T) {
		cfg, err := runLoadConfig(t, conf)
		require.NoError(t, err)
		assert.Equal(t, "localhost:18556", cfg.RPCConnect)
	})

	rejected := []struct {
		name    string
		connect string
		want    string
	}{
		{"ipv4 wildcard", "0.0.0.0:18556", "0.0.0.0:18556"},
		{"public address", "203.0.113.5:44107", "203.0.113.5:44107"},
		{"ipv6 address", "[2001:db8::1]:18556", "[2001:db8::1]:18556"},
		{"host name", "node.example.com", "node.example.com:18556"},
	}
	for _, tc := range rejected {
		t.Run("rejects "+tc.name, func(t *testing.T) {
			cfg, err := runLoadConfig(t, conf, "--rpcconnect="+tc.connect)
			require.EqualError(t, err, "loadConfig: --noclienttls: pearld address "+tc.want+" (--rpcconnect) is "+
				"not a loopback address; remove noclienttls and point --cafile at pearld's rpc.cert, or reach "+
				"pearld through 127.0.0.1 or ::1 (for example an SSH tunnel)")
			assert.Nil(t, cfg)
		})

		t.Run("accepts "+tc.name+" in SPV mode", func(t *testing.T) {
			cfg, err := runLoadConfig(t, conf, "--usespv", "--rpcconnect="+tc.connect)
			require.NoError(t, err)
			assert.True(t, cfg.UseSPV)
			assert.True(t, cfg.DisableClientTLS)
		})
	}
}
