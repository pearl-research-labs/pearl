// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestFmtPRLFloat(t *testing.T) {
	tests := []struct {
		name string
		v    float64
		want string
	}{
		{"integral", 5, "5.00 PRL"},
		{"one decimal", 1.5, "1.50 PRL"},
		{"full precision", 0.12345678, "0.12345678 PRL"},
		{"trailing zeros trimmed", 2.50000000, "2.50 PRL"},
		{"zero", 0, "0.00 PRL"},
		{"negative", -1.5, "-1.50 PRL"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, fmtPRLFloat(tt.v))
		})
	}
}

func TestExactGrainReview(t *testing.T) {
	amount, err := parsePRL("100000000.00000001")
	require.NoError(t, err)
	require.EqualValues(t, 10_000_000_000_000_001, amount)
	require.Equal(t, "100000000.00000001 PRL", fmtPRL(amount))
	require.Equal(t, "100000000.00000002 PRL", fmtPRL(amount+1))
	require.Equal(t, "-0.00000001 PRL", fmtPRL(-1))
	for _, s := range []string{"1.000000001", "1.2.3", "1e3", "NaN", "21000000000.00000001"} {
		_, err := parsePRL(s)
		require.Error(t, err, s)
	}
}

func TestParsePRL(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		want    float64
		wantErr bool
	}{
		{"simple", "1.5", 1.5, false},
		{"whitespace", "  2 ", 2, false},
		{"zero rejected", "0", 0, true},
		{"negative rejected", "-1", 0, true},
		{"garbage rejected", "abc", 0, true},
		{"empty rejected", "", 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parsePRL(tt.input)
			if tt.wantErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			assert.InDelta(t, tt.want, got.ToPRL(), 1e-8)
		})
	}
}

func TestShortID(t *testing.T) {
	tests := []struct {
		name string
		s    string
		max  int
		want string
	}{
		{"short unchanged", "abcdef", 10, "abcdef"},
		{"long truncated", "0123456789abcdef0123456789abcdef", 17, "01234567…89abcdef"},
		{"tiny max unchanged", "0123456789", 4, "0123456789"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, shortID(tt.s, tt.max))
		})
	}
}

func TestSortedKeys(t *testing.T) {
	m := map[string]btcutil.Amount{
		"zebra":    1,
		"alpha":    2,
		"default":  3,
		"imported": 4,
	}
	assert.Equal(t, []string{"default", "alpha", "imported", "zebra"}, sortedKeys(m))
}

func TestFmtPeerCount(t *testing.T) {
	assert.Equal(t, "0 (cannot send: no peers)", fmtPeerCount(0))
	assert.Equal(t, "8", fmtPeerCount(8))
}

func TestSyncPercent(t *testing.T) {
	assert.Equal(t, "50.0% (50/100)", syncPercent(&btcjson.GetSyncProgressResult{BlockHeight: 50, BestPeerHeight: 100}))
	// Nearly-but-not-fully synced must not round up to 100.0%.
	assert.Equal(t, "99.9% (86840/86864)", syncPercent(&btcjson.GetSyncProgressResult{BlockHeight: 86840, BestPeerHeight: 86864}))
	// Genuinely at the tip shows 100.0%; ahead of the peer is capped.
	assert.Equal(t, "100.0% (100/100)", syncPercent(&btcjson.GetSyncProgressResult{BlockHeight: 100, BestPeerHeight: 100}))
	assert.Equal(t, "100.0% (120/100)", syncPercent(&btcjson.GetSyncProgressResult{BlockHeight: 120, BestPeerHeight: 100}))
	assert.Equal(t, "height 42", syncPercent(&btcjson.GetSyncProgressResult{BlockHeight: 42}))
}

func TestFmtUnixTime(t *testing.T) {
	// Rendered in local time, so expected values are built the same way.
	when := time.Date(2026, time.September, 29, 23, 24, 0, 0, time.Local)

	assert.Equal(t, "2026-09-29 23:24", fmtUnixTime(when.Unix()))
	assert.Equal(t, "09-29 23:24", fmtUnixTimeShort(when.Unix()))
	assert.Equal(t, "-", fmtUnixTime(0))
	assert.Equal(t, "-", fmtUnixTimeShort(0))
}
