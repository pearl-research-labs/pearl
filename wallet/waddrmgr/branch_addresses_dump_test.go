// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"encoding/hex"
	"fmt"
	"math/rand"
	"os"
	"sort"
	"strings"
	"testing"

	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// branchDumpEnv names the file TestBranchAddressesDump writes its dump to. Running the test on two versions of the
// address manager and comparing the two files shows whether they store the same bytes for the same operations.
const branchDumpEnv = "WADDRMGR_BRANCH_DUMP"

// snapshotNamespace returns every key and value in the manager's namespace, nested buckets included, keyed by the
// bucket path and key in hex. The creation time stored in address rows is zeroed, since it is the clock at writing.
func snapshotNamespace(t *testing.T, db walletdb.DB) map[string][]byte {
	t.Helper()

	snap := make(map[string][]byte)
	var walk func(b walletdb.ReadBucket, path string) error
	walk = func(b walletdb.ReadBucket, path string) error {
		return b.ForEach(func(k, v []byte) error {
			if nested := b.NestedReadBucket(k); nested != nil {
				return walk(nested, path+"/"+hex.EncodeToString(k))
			}
			val := bytes.Clone(v)
			if strings.HasSuffix(path, "/"+hex.EncodeToString(addrBucketName)) && len(val) >= 18 {
				copy(val[5:13], make([]byte, 8))
			}
			snap[path+" "+hex.EncodeToString(k)] = val
			return nil
		})
	}
	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		return walk(tx.ReadBucket(waddrmgrNamespaceKey), "")
	})
	require.NoError(t, err)

	return snap
}

// diffSnapshots describes how after differs from before, one sorted line per key. A changed value of the same length
// is given as the bytes that changed, since the rest of it, such as the encrypted keys of an account row, is random
// per database.
func diffSnapshots(before, after map[string][]byte) []string {
	var lines []string
	for k, v := range after {
		old, ok := before[k]
		switch {
		case !ok:
			lines = append(lines, fmt.Sprintf("+ %s %x", k, v))
		case bytes.Equal(old, v):
		case len(old) != len(v):
			lines = append(lines, fmt.Sprintf("~ %s %x -> %x", k, old, v))
		default:
			var changes []string
			for i := range v {
				if old[i] != v[i] {
					changes = append(changes, fmt.Sprintf("%d:%02x->%02x", i, old[i], v[i]))
				}
			}
			lines = append(lines, fmt.Sprintf("~ %s len %d %s", k, len(v), strings.Join(changes, ",")))
		}
	}
	for k := range before {
		if _, ok := after[k]; !ok {
			lines = append(lines, fmt.Sprintf("- %s", k))
		}
	}
	sort.Strings(lines)

	return lines
}

// TestBranchAddressesDump runs fixed sequences of NextExternalAddresses, NextInternalAddresses,
// ExtendExternalAddresses and ExtendInternalAddresses calls, none rolled back, and records the database changes of
// every transaction. If WADDRMGR_BRANCH_DUMP is set, the record is written to that file.
//
// In a transaction with several calls, no call follows a Next call on the same branch: earlier versions of the
// manager started such a call from the index the branch had before the transaction, so the sequences avoid it to
// stay comparable with them.
func TestBranchAddressesDump(t *testing.T) {
	t.Parallel()

	var dump []string
	for _, seed := range []int64{1, 2, 3, 4} {
		unlocked := seed%2 == 0
		rng := rand.New(rand.NewSource(seed))
		e := newBranchTestEnv(t, unlocked)
		dump = append(dump, fmt.Sprintf("sequence seed=%d unlocked=%v", seed, unlocked))

		prev := snapshotNamespace(t, e.db)
		for txNum := 0; txNum < 25; txNum++ {
			var ops []string
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				var nextDone [2]bool
				numOps := 1 + rng.Intn(3)
				for i := 0; i < numOps; i++ {
					branch := uint32(rng.Intn(2))
					if nextDone[branch] {
						branch = 1 - branch
					}
					if nextDone[branch] {
						break
					}
					internal := branch == InternalBranch

					if rng.Intn(2) == 0 {
						n := uint32(1 + rng.Intn(4))
						ops = append(ops, fmt.Sprintf("next(internal=%v, %d)", internal, n))
						nextDone[branch] = true
						var err error
						if internal {
							_, err = e.sm.NextInternalAddresses(ns, DefaultAccountNum, n)
						} else {
							_, err = e.sm.NextExternalAddresses(ns, DefaultAccountNum, n)
						}
						if err != nil {
							return err
						}
						continue
					}

					to := uint32(rng.Intn(8 + 2*txNum))
					ops = append(ops, fmt.Sprintf("extend(internal=%v, %d)", internal, to))
					var err error
					if internal {
						err = e.sm.ExtendInternalAddresses(ns, DefaultAccountNum, to)
					} else {
						err = e.sm.ExtendExternalAddresses(ns, DefaultAccountNum, to)
					}
					if err != nil {
						return err
					}
				}
				return nil
			})
			require.NoError(t, err)

			if rng.Intn(10) == 0 {
				e.reopen()
				ops = append(ops, "reopen")
			}

			cur := snapshotNamespace(t, e.db)
			dump = append(dump, fmt.Sprintf("tx %d: %s", txNum, strings.Join(ops, " ")))
			dump = append(dump, diffSnapshots(prev, cur)...)
			prev = cur

			ext, in := e.dbNextIndexes()
			e.requireConsistent(ext, in)
		}
	}

	if path := os.Getenv(branchDumpEnv); path != "" {
		require.NoError(t, os.WriteFile(path, []byte(strings.Join(dump, "\n")+"\n"), 0o600))
		t.Logf("wrote %d lines to %s", len(dump), path)
	}
}
