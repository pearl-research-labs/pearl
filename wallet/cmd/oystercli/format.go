// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
)

// fmtPRL renders an amount as "1.234 PRL", trimming insignificant zeros but
// always keeping at least two decimal places for scanability.
func fmtPRL(a btcutil.Amount) string {
	digits := strconv.FormatInt(int64(a), 10)
	sign := ""
	if a < 0 {
		sign, digits = "-", digits[1:]
	}
	if len(digits) < 9 {
		digits = strings.Repeat("0", 9-len(digits)) + digits
	}
	i := len(digits) - 8
	return trimPRL(sign + digits[:i] + "." + digits[i:])
}

// fmtHistoryAmount uses the legacy PRL field only for older wallet replies.
func fmtHistoryAmount(grains int64, legacy float64) string {
	if grains == 0 && legacy != 0 {
		return fmtPRLFloat(legacy)
	}
	return fmtPRL(btcutil.Amount(grains))
}

// fmtPRLFloat renders a PRL value received as a float from the RPC layer.
func fmtPRLFloat(v float64) string {
	return trimPRL(strconv.FormatFloat(v, 'f', 8, 64))
}

func trimPRL(s string) string {
	s = strings.TrimRight(s, "0")
	// Keep a minimum of two decimals so columns of amounts line up sanely.
	if i := strings.IndexByte(s, '.'); i == len(s)-1 {
		s += "00"
	} else if i == len(s)-2 {
		s += "0"
	}
	return s + " PRL"
}

// parsePRL converts user input to an amount, rejecting non-positive values.
func parsePRL(s string) (btcutil.Amount, error) {
	whole, fraction, _ := strings.Cut(strings.TrimSpace(s), ".")
	if len(fraction) > 8 || whole == "" && fraction == "" {
		return 0, fmt.Errorf("enter a PRL amount with up to eight decimal places")
	}
	grains, err := strconv.ParseUint(whole+fraction+strings.Repeat("0", 8-len(fraction)), 10, 64)
	if err != nil || grains == 0 || grains > btcutil.MaxGrain {
		return 0, fmt.Errorf("enter a positive amount within the PRL supply")
	}
	return btcutil.Amount(grains), nil
}

// shortIDMinWidth is the narrowest width shortID shortens to; asked for less it returns the id whole, so a column
// narrower than this overflows.
const shortIDMinWidth = 8

// shortID renders long identifiers (txids, addresses) with a middle ellipsis
// so rows stay compact while remaining recognizable.
func shortID(s string, max int) string {
	if len(s) <= max || max < shortIDMinWidth {
		return s
	}
	half := (max - 1) / 2
	return s[:half] + "…" + s[len(s)-half:]
}

// Both layouts are fixed width, so rows size their date column from them.
const (
	unixTimeLayout      = "2006-01-02 15:04"
	unixTimeLayoutShort = "01-02 15:04"
)

// fmtUnixTime renders a unix timestamp compactly, in local time.
func fmtUnixTime(unix int64) string {
	return fmtUnix(unix, unixTimeLayout)
}

// fmtUnixTimeShort is fmtUnixTime without the year, for rows too narrow to fit it.
func fmtUnixTimeShort(unix int64) string {
	return fmtUnix(unix, unixTimeLayoutShort)
}

func fmtUnix(unix int64, layout string) string {
	if unix == 0 {
		return "-"
	}
	return time.Unix(unix, 0).Format(layout)
}

// fmtConfs renders a confirmation count, flagging unconfirmed transactions.
func fmtConfs(confs int64) string {
	if confs <= 0 {
		return "unconfirmed"
	}
	return fmt.Sprintf("%d conf", confs)
}

// fmtPeerCount renders the SPV peer count, flagging zero because nothing can be sent without a peer.
func fmtPeerCount(peers int32) string {
	if peers == 0 {
		return "0 (cannot send: no peers)"
	}
	return fmt.Sprintf("%d", peers)
}

// syncPercent formats sync progress as a percentage of the best known peer
// height, falling back to raw heights when peers haven't reported yet. The
// value is truncated (not rounded) to one decimal so it never displays
// "100.0%" while still behind — e.g. 86840/86864 shows 99.9%, not 100.0%.
func syncPercent(si *btcjson.GetSyncProgressResult) string {
	if si.BestPeerHeight > 0 {
		pct := float64(si.BlockHeight) / float64(si.BestPeerHeight) * 100
		pct = math.Floor(pct*10) / 10
		if pct > 100 {
			pct = 100
		}
		return fmt.Sprintf("%.1f%% (%d/%d)", pct, si.BlockHeight, si.BestPeerHeight)
	}
	return fmt.Sprintf("height %d", si.BlockHeight)
}

// sortedKeys returns the map keys in sorted order with the default account
// listed first, since it is almost always the one the user wants.
func sortedKeys(m map[string]btcutil.Amount) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i] == "default" {
			return true
		}
		if keys[j] == "default" {
			return false
		}
		return keys[i] < keys[j]
	})
	return keys
}
