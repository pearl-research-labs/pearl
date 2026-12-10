// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"net"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestProfileListenAddrBindsLoopback checks that the profiling server listens on a loopback address.
func TestProfileListenAddrBindsLoopback(t *testing.T) {
	assert.Equal(t, "127.0.0.1:6062", profileListenAddr("6062"))

	ln, err := net.Listen("tcp", profileListenAddr("0"))
	require.NoError(t, err)
	t.Cleanup(func() { _ = ln.Close() })

	tcpAddr, ok := ln.Addr().(*net.TCPAddr)
	require.True(t, ok, "listener address type %T", ln.Addr())
	assert.True(t, tcpAddr.IP.IsLoopback(), "bound %v, want loopback", tcpAddr.IP)
}
