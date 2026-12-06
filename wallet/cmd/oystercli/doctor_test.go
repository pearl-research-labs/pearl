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

func TestCheckCertificate(t *testing.T) {
	t.Run("notls warns", func(t *testing.T) {
		got := checkCertificate(&config{NoTLS: true})
		assert.Equal(t, checkWarn, got.status)
	})

	t.Run("missing file fails", func(t *testing.T) {
		got := checkCertificate(&config{CAFile: filepath.Join(t.TempDir(), "rpc.cert")})
		assert.Equal(t, checkFail, got.status)
	})

	t.Run("garbage pem fails", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "rpc.cert")
		require.NoError(t, os.WriteFile(path, []byte("not a cert"), 0o600))
		got := checkCertificate(&config{CAFile: path})
		assert.Equal(t, checkFail, got.status)
	})
}

func TestExportDoctorReportRedactsSecrets(t *testing.T) {
	t.Chdir(t.TempDir())

	cfg := &config{
		AppData: "/home/user/.oyster",
		Connect: "localhost:44207",
		RPCUser: "topsecretuser",
		RPCPass: "topsecretpass",
	}
	cfg.activeNet = mainNetForTest()

	results := []checkResult{
		{"RPC auth", checkPass, "authenticated to oyster"},
		{"Chain sync", checkWarn, "still syncing"},
	}
	path, err := exportDoctorReport(cfg, results)
	require.NoError(t, err)

	data, err := os.ReadFile(path)
	require.NoError(t, err)
	report := string(data)

	assert.Contains(t, report, "[PASS] RPC auth")
	assert.Contains(t, report, "[WARN] Chain sync")
	assert.Contains(t, report, "mainnet")
	assert.NotContains(t, report, "topsecretuser")
	assert.NotContains(t, report, "topsecretpass")
}

// TestCheckRPCPearldRow pins the doctor's pearld row: the node's version when oyster reports node fields, and no
// row for an SPV wallet, whose getinfo carries no node fields because it has no pearld.
func TestCheckRPCPearldRow(t *testing.T) {
	respond := func(protocolVersion int32) func(rpcRequest) interface{} {
		return func(req rpcRequest) interface{} {
			switch req.Method {
			case "walletislocked":
				return true
			case "getsyncprogress":
				return map[string]interface{}{"synced": true, "blockheight": 7, "connections": 3}
			case "getinfo":
				return map[string]interface{}{"version": 1060100, "protocolversion": protocolVersion, "connections": 2}
			}
			return nil
		}
	}
	pearldRow := func(results []checkResult) *checkResult {
		for i := range results {
			if results[i].name == "pearld" {
				return &results[i]
			}
		}
		return nil
	}

	c, _ := fakeRPCClient(t, respond(0))
	assert.Nil(t, pearldRow(checkRPC(c.cfg, c)), "an SPV wallet got a pearld row")

	c, _ = fakeRPCClient(t, respond(2))
	row := pearldRow(checkRPC(c.cfg, c))
	require.NotNil(t, row)
	assert.Equal(t, checkResult{"pearld", checkPass, "version 1060100, 2 peer(s)"}, *row)
}
