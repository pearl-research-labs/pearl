// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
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
	dir := t.TempDir()

	confPath := filepath.Join(dir, "oyster.conf")
	require.NoError(t, os.WriteFile(confPath, []byte(confText), 0o600))

	// loadConfig refuses to continue without a wallet database; an empty file is enough for it.
	appDataDir := filepath.Join(dir, "appdata")
	netDir := filepath.Join(appDataDir, "simnet")
	require.NoError(t, os.MkdirAll(netDir, 0o700))
	require.NoError(t, os.WriteFile(filepath.Join(netDir, wallet.WalletDBName), nil, 0o600))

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

	os.Args = append([]string{savedArgs[0],
		"--configfile=" + confPath,
		"--appdata=" + appDataDir,
		"--logdir=" + filepath.Join(dir, "logs"),
		"--simnet",
		"--noclienttls",
		"--rpclisten=127.0.0.1:0",
	}, extraArgs...)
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
	require.Error(t, err)
	assert.Nil(t, cfg)
	assert.Contains(t, err.Error(), "loadConfig: The create")
	assert.Contains(t, err.Error(), "params can't be used together -- choose one")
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
