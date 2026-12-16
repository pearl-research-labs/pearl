// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"testing"

	"github.com/btcsuite/btclog"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// legacyScope returns the purpose-222 key scope that releases v1.1.5 through v1.5.3 created next to the BIP0086 scope.
func legacyScope() KeyScope {
	return KeyScope{Purpose: 222, Coin: mainNetScope.Coin}
}

// The wallet fixture covers real v1.1.5 data. Even an unreadable extra
// scope must not affect BIP86. Warn only when it holds address rows.
func TestLeftoverScope(t *testing.T) {
	for _, test := range []struct {
		name        string
		withAddress bool
	}{
		{"accounts only", false},
		{"unrecognized address", true},
	} {
		t.Run(test.name, func(t *testing.T) {
			db := createManagerDB(t)
			scope := legacyScope()
			updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
				if err := createScopedManagerNS(ns.NestedReadWriteBucket(scopeBucketName), &scope); err != nil {
					return err
				}
				bucket, err := fetchWriteScopeBucket(ns, &scope)
				if err != nil {
					return err
				}
				accounts := bucket.NestedReadWriteBucket(acctBucketName)
				if err := accounts.Put([]byte("account"), []byte{0xff}); err != nil {
					return err
				}
				if test.withAddress {
					return bucket.NestedReadWriteBucket(addrBucketName).Put([]byte("address"), []byte{0xff})
				}
				return nil
			})
			before := dumpNamespace(t, db)

			var warnings bytes.Buffer
			saved := log
			log = btclog.NewBackend(&warnings).Logger("AMGR")
			log.SetLevel(btclog.LevelWarn)
			t.Cleanup(func() { log = saved })

			mgr, err := openManager(t, db)
			require.NoError(t, err)
			defer mgr.Close()
			require.Equal(t, mainNetScope, mgr.ScopedKeyManager().Scope())
			updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
				return mgr.Unlock(ns, privPassphrase)
			})
			if test.withAddress {
				require.Contains(t, warnings.String(), "Ignoring key scope "+scope.String()+": it holds 1 address row")
			} else {
				require.Empty(t, warnings.String())
			}
			require.Equal(t, before, dumpNamespace(t, db))
		})
	}
}

// TestOpenWithoutBIP0086Scope checks that a database without the BIP0086 scope does not open, with the error that
// fetching the scope gives.
func TestOpenWithoutBIP0086Scope(t *testing.T) {
	t.Parallel()

	db := createManagerDB(t)
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
		scopeKey := scopeToBytes(&mainNetScope)
		return ns.NestedReadWriteBucket(scopeBucketName).DeleteNestedBucket(scopeKey[:])
	})

	_, err := openManager(t, db)
	require.True(t, IsError(err, ErrScopeNotFound), "Open: %v", err)
	require.EqualError(t, err, "scope m/86'/808276' not found")
}

// TestScopedKeyManager checks that the manager returns the same scoped manager, for the BIP0086 scope, every time.
func TestScopedKeyManager(t *testing.T) {
	t.Parallel()

	_, mgr := setupManager(t)

	sm := mgr.ScopedKeyManager()
	require.Equal(t, mainNetScope, sm.Scope())
	require.Same(t, sm, mgr.ScopedKeyManager())
	require.Same(t, mgr.ChainParams(), sm.ChainParams())
}
