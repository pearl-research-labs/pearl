// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestScrapeOysterConf(t *testing.T) {
	tests := []struct {
		name    string
		content string
		want    oysterConfValues
	}{
		{
			name:    "oyster style options",
			content: "[Application Options]\nusername=alice\npassword=hunter2\n",
			want:    oysterConfValues{username: "alice", password: "hunter2"},
		},
		{
			name:    "pearld style aliases",
			content: "rpcuser=bob\nrpcpass=secret\n",
			want:    oysterConfValues{username: "bob", password: "secret"},
		},
		{
			name:    "commented options ignored",
			content: "; username=nope\n;password=nope\nusername=real\npassword=pw\n",
			want:    oysterConfValues{username: "real", password: "pw"},
		},
		{
			name:    "noservertls enabled",
			content: "username=u\npassword=p\nnoservertls=1\n",
			want:    oysterConfValues{username: "u", password: "p", noServerTLS: true},
		},
		{
			name:    "noservertls disabled",
			content: "noservertls=0\n",
			want:    oysterConfValues{},
		},
		{
			name:    "leading whitespace",
			content: "  username=indented\n\tpassword=tabbed\n",
			want:    oysterConfValues{username: "indented", password: "tabbed"},
		},
		{
			name:    "empty file",
			content: "",
			want:    oysterConfValues{},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "oyster.conf")
			require.NoError(t, os.WriteFile(path, []byte(tt.content), 0o600))
			assert.Equal(t, tt.want, scrapeOysterConf(path))
		})
	}
}

func TestScrapeOysterConfMissingFile(t *testing.T) {
	got := scrapeOysterConf(filepath.Join(t.TempDir(), "does-not-exist.conf"))
	assert.Equal(t, oysterConfValues{}, got)
}

func TestRescrapeConf(t *testing.T) {
	cfg := &config{AppData: t.TempDir()}
	cfg.activeNet = mainNetForTest()
	require.NoError(t, os.WriteFile(cfg.oysterConfPath(),
		[]byte("username=fresh\npassword=secret\nnoservertls=1\n"), 0o600))

	cfg.rescrapeConf()

	assert.Equal(t, "fresh", cfg.RPCUser)
	assert.Equal(t, "secret", cfg.RPCPass)
	assert.True(t, cfg.NoTLS)
	assert.Equal(t, "found", cfg.src.conf)
	assert.Equal(t, "oyster.conf (auto-provisioned)", cfg.src.creds)
}

// loadConfigFor runs loadConfig on simnet with args, an appdata directory holding confText as its oyster.conf (none
// when confText is empty), and restores os.Args when the test ends.
func loadConfigFor(t *testing.T, confText string, args ...string) (*config, error) {
	t.Helper()
	dir := t.TempDir()
	if confText != "" {
		require.NoError(t, os.WriteFile(filepath.Join(dir, "oyster.conf"), []byte(confText), 0o600))
	}
	saved := os.Args
	t.Cleanup(func() { os.Args = saved })
	os.Args = append([]string{saved[0], "--appdata=" + dir, "--simnet"}, args...)
	return loadConfig()
}

// TestLoadConfigLocalTargetUsesConf checks that a daemon on this machine is reached with the credentials and the TLS
// setting of the local oyster.conf, unless flags override them.
func TestLoadConfigLocalTargetUsesConf(t *testing.T) {
	const conf = "username=localuser\npassword=localsecret\nnoservertls=1\n"

	for _, tc := range []struct {
		name string
		args []string
		want string
	}{
		{"default", nil, "localhost:18554"},
		{"localhost", []string{"--connect=localhost:18554"}, "localhost:18554"},
		{"ipv4 loopback", []string{"--connect=127.0.0.1:9000"}, "127.0.0.1:9000"},
		{"other 127 address", []string{"--connect=127.4.5.6"}, "127.4.5.6:18554"},
		{"ipv6 loopback", []string{"--connect=[::1]:9000"}, "[::1]:9000"},
		{"empty host", []string{"--connect=:9000"}, ":9000"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := loadConfigFor(t, conf, tc.args...)
			require.NoError(t, err)
			assert.False(t, cfg.remoteTarget())
			assert.Equal(t, tc.want, cfg.Connect)
			assert.Equal(t, "localuser", cfg.RPCUser)
			assert.Equal(t, "localsecret", cfg.RPCPass)
			assert.Equal(t, "oyster.conf", cfg.src.creds)
			assert.True(t, cfg.NoTLS)
			assert.Equal(t, "oyster.conf (noservertls=1)", cfg.src.tls)
		})
	}

	t.Run("flags win", func(t *testing.T) {
		cfg, err := loadConfigFor(t, conf, "-u", "flaguser", "-P", "flagpass")
		require.NoError(t, err)
		assert.Equal(t, "flaguser", cfg.RPCUser)
		assert.Equal(t, "flagpass", cfg.RPCPass)
		assert.Equal(t, "flags", cfg.src.creds)
	})

	t.Run("password from conf completes a flag user", func(t *testing.T) {
		cfg, err := loadConfigFor(t, conf, "-u", "flaguser")
		require.NoError(t, err)
		assert.Equal(t, "flaguser", cfg.RPCUser)
		assert.Equal(t, "localsecret", cfg.RPCPass)
	})

	t.Run("no conf", func(t *testing.T) {
		cfg, err := loadConfigFor(t, "")
		require.NoError(t, err)
		assert.Empty(t, cfg.RPCUser)
		assert.Empty(t, cfg.RPCPass)
		assert.Equal(t, "none found", cfg.src.creds)
		assert.False(t, cfg.NoTLS)
	})
}

// TestLoadConfigRemoteTargetIgnoresConf checks that the credentials and the TLS setting of the local oyster.conf are
// never applied to a daemon on another machine named with --connect: its credentials must be passed as flags, and TLS
// stays on unless --notls is passed.
func TestLoadConfigRemoteTargetIgnoresConf(t *testing.T) {
	const conf = "username=localuser\npassword=localsecret\nnoservertls=1\n"
	remotes := []struct {
		name    string
		connect string
		want    string
	}{
		{"public address", "203.0.113.5", "203.0.113.5:18554"},
		{"private address", "192.168.1.5:44207", "192.168.1.5:44207"},
		{"ipv6 address", "[2001:db8::1]:44207", "[2001:db8::1]:44207"},
		{"host name", "wallet.example.com:44207", "wallet.example.com:44207"},
		{"wildcard", "0.0.0.0:44207", "0.0.0.0:44207"},
	}

	for _, rc := range remotes {
		t.Run(rc.name, func(t *testing.T) {
			for _, tc := range []struct {
				name string
				args []string
			}{
				{"no credential flags", nil},
				{"user flag only", []string{"-u", "flaguser"}},
				{"password flag only", []string{"-P", "flagpass"}},
				{"notls only", []string{"--notls"}},
			} {
				t.Run("refuses "+tc.name, func(t *testing.T) {
					cfg, err := loadConfigFor(t, conf, append([]string{"--connect=" + rc.connect}, tc.args...)...)
					require.EqualError(t, err, rc.want+" is not a loopback address (localhost, 127.x.x.x, ::1), so "+
						"the credentials in the local oyster.conf are not sent to it: pass that daemon's RPC "+
						"credentials with -u/--rpcuser and -P/--rpcpass, or keep them in the oyster.conf of a "+
						"separate --appdata directory whose rpclisten names this address")
					assert.Nil(t, cfg)
				})
			}

			t.Run("credential flags keep TLS on", func(t *testing.T) {
				cfg, err := loadConfigFor(t, conf, "--connect="+rc.connect, "-u", "flaguser", "-P", "flagpass")
				require.NoError(t, err)
				assert.True(t, cfg.remoteTarget())
				assert.Equal(t, rc.want, cfg.Connect)
				assert.Equal(t, "flaguser", cfg.RPCUser)
				assert.Equal(t, "flagpass", cfg.RPCPass)
				assert.Equal(t, "flags", cfg.src.creds)
				assert.False(t, cfg.NoTLS)
				const wantSource = "default (on; noservertls=1 in oyster.conf applies to loopback addresses only)"
				assert.Equal(t, wantSource, cfg.src.tls)
			})

			t.Run("notls flag", func(t *testing.T) {
				cfg, err := loadConfigFor(t, conf, "--connect="+rc.connect, "-u", "flaguser", "-P", "flagpass",
					"--notls")
				require.NoError(t, err)
				assert.True(t, cfg.NoTLS)
				assert.Equal(t, "--notls", cfg.src.tls)
			})
		})
	}

	t.Run("no conf", func(t *testing.T) {
		cfg, err := loadConfigFor(t, "", "--connect=203.0.113.5", "-u", "flaguser", "-P", "flagpass")
		require.NoError(t, err)
		assert.Equal(t, "flaguser", cfg.RPCUser)
		assert.False(t, cfg.NoTLS)
		assert.Equal(t, "default (on)", cfg.src.tls)
	})
}

// TestLoadConfigConfListenerTarget checks that when the address comes from the rpclisten option of oyster.conf, that
// file's credentials are used even for a non-loopback address: it names the daemon the file belongs to, either this
// machine's own daemon on another interface or a remote daemon in a dedicated client appdata directory, as the README
// describes.  Its noservertls setting is not: TLS is only turned off towards a non-loopback address with --notls.
func TestLoadConfigConfListenerTarget(t *testing.T) {
	const conf = "username=remoteuser\npassword=remotesecret\nnoservertls=1\nrpclisten=wallet-host:44207\n"

	cfg, err := loadConfigFor(t, conf)
	require.NoError(t, err)
	assert.Equal(t, "wallet-host:44207", cfg.Connect)
	assert.Equal(t, "oyster.conf (rpclisten)", cfg.src.connect)
	assert.True(t, cfg.remoteTarget())
	assert.Equal(t, "remoteuser", cfg.RPCUser)
	assert.Equal(t, "remotesecret", cfg.RPCPass)
	assert.False(t, cfg.NoTLS)
}
