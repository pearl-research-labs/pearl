// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// createManagerDB creates a manager database, with the manager closed and locked, and returns the database.
func createManagerDB(t *testing.T) walletdb.DB {
	t.Helper()

	db, err := walletdb.Create("bdb", filepath.Join(t.TempDir(), "mgrtest.db"), true, defaultDBTimeout, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })

	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns, err := tx.CreateTopLevelBucket(waddrmgrNamespaceKey)
		if err != nil {
			return err
		}
		return Create(ns, rootKey, pubPassphrase, privPassphrase, &chaincfg.MainNetParams, fastScrypt, time.Time{})
	})
	require.NoError(t, err)

	return db
}

// scopeSchemaRows returns every key and value of the scope-schema bucket, or nil if there is no such bucket.
func scopeSchemaRows(t *testing.T, db walletdb.DB) map[string][]byte {
	t.Helper()

	var rows map[string][]byte
	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		b := tx.ReadBucket(waddrmgrNamespaceKey).NestedReadBucket(scopeSchemaBucketName)
		if b == nil {
			return nil
		}
		rows = make(map[string][]byte)
		return b.ForEach(func(k, v []byte) error {
			rows[string(k)] = bytes.Clone(v)
			return nil
		})
	})
	require.NoError(t, err)

	return rows
}

// putScopeSchema stores value as the scope-schema row of the passed scope, deleting the row if value is nil.
func putScopeSchema(scope KeyScope, value []byte) func(ns walletdb.ReadWriteBucket) error {
	return func(ns walletdb.ReadWriteBucket) error {
		scopeKey := scopeToBytes(&scope)
		b := ns.NestedReadWriteBucket(scopeSchemaBucketName)
		if value == nil {
			return b.Delete(scopeKey[:])
		}
		return b.Put(scopeKey[:], value)
	}
}

// TestCreateScopeSchema checks that creating a manager stores the BIP0086 scope's address schema row as the two zero
// bytes every release has written, and no other row: earlier releases refuse to open a database without that row.
func TestCreateScopeSchema(t *testing.T) {
	t.Parallel()

	db := createManagerDB(t)
	scopeKey := scopeToBytes(&KeyScopeBIP0086)
	require.Equal(t, map[string][]byte{string(scopeKey[:]): {0, 0}}, scopeSchemaRows(t, db))
}

// TestOpenScopeSchema pins what opening a manager does for each address schema row of the BIP0086 scope. Only the two
// zero bytes every release has written are accepted. A missing bucket or row is reported as a missing scope, and any
// other row, of any length, is refused without a panic. Rows of other scopes, such as the purpose-222 scope that
// releases v1.1.5 through v1.5.3 created, are not checked. Opening leaves every row as it was.
func TestOpenScopeSchema(t *testing.T) {
	t.Parallel()

	unsupported := func(desc string) error {
		return ManagerError{ErrorCode: ErrUnsupportedAddressType, Description: desc}
	}
	unknownSchema := func(hex string) error {
		return unsupported("the wallet database records an address schema this version does not understand for " +
			"scope m/86'/808276', stored as hex \"" + hex + "\"; it was probably written by different, newer software")
	}

	tests := []struct {
		name    string
		mutate  func(ns walletdb.ReadWriteBucket) error
		wantErr error
	}{
		{
			name:   "as created",
			mutate: func(walletdb.ReadWriteBucket) error { return nil },
		},
		{
			name:   "zero bytes rewritten",
			mutate: putScopeSchema(KeyScopeBIP0086, []byte{0, 0}),
		},
		{
			name:    "both branches type 2",
			mutate:  putScopeSchema(KeyScopeBIP0086, []byte{2, 2}),
			wantErr: unknownSchema("0202"),
		},
		{
			name:    "external branch type 1",
			mutate:  putScopeSchema(KeyScopeBIP0086, []byte{0, 1}),
			wantErr: unknownSchema("0001"),
		},
		{
			name:    "internal branch type 1",
			mutate:  putScopeSchema(KeyScopeBIP0086, []byte{1, 0}),
			wantErr: unknownSchema("0100"),
		},
		{
			name:    "one byte",
			mutate:  putScopeSchema(KeyScopeBIP0086, []byte{0}),
			wantErr: unknownSchema("00"),
		},
		{
			name:    "empty value",
			mutate:  putScopeSchema(KeyScopeBIP0086, []byte{}),
			wantErr: unknownSchema(""),
		},
		{
			name:    "three bytes",
			mutate:  putScopeSchema(KeyScopeBIP0086, []byte{0, 0, 0}),
			wantErr: unknownSchema("000000"),
		},
		{
			name:    "row missing",
			mutate:  putScopeSchema(KeyScopeBIP0086, nil),
			wantErr: ManagerError{ErrorCode: ErrScopeNotFound, Description: "unable to find scope m/86'/808276'"},
		},
		{
			name: "bucket missing",
			mutate: func(ns walletdb.ReadWriteBucket) error {
				return ns.DeleteNestedBucket(scopeSchemaBucketName)
			},
			wantErr: ManagerError{ErrorCode: ErrScopeNotFound, Description: "unable to find scope schema bucket"},
		},
		{
			name:   "purpose-222 row with zero bytes",
			mutate: putScopeSchema(legacyScope(), []byte{0, 0}),
		},
		{
			name:   "purpose-222 row with type 2",
			mutate: putScopeSchema(legacyScope(), []byte{2, 2}),
		},
		{
			name:   "purpose-222 row with one byte",
			mutate: putScopeSchema(legacyScope(), []byte{7}),
		},
		{
			name: "purpose-222 row with zero bytes and BIP0086 row with type 2",
			mutate: func(ns walletdb.ReadWriteBucket) error {
				if err := putScopeSchema(legacyScope(), []byte{0, 0})(ns); err != nil {
					return err
				}
				return putScopeSchema(KeyScopeBIP0086, []byte{2, 2})(ns)
			},
			wantErr: unknownSchema("0202"),
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			db := createManagerDB(t)
			updateNS(t, db, test.mutate)
			before := scopeSchemaRows(t, db)

			var (
				mgr *Manager
				err error
			)
			require.NotPanics(t, func() { mgr, err = openManager(t, db) })
			if test.wantErr == nil {
				require.NoError(t, err)
				mgr.Close()
			} else {
				require.Equal(t, test.wantErr, err)
				require.Nil(t, mgr)
			}

			require.Equal(t, before, scopeSchemaRows(t, db))
		})
	}
}

// TestDerivedAddressesUnchanged checks the addresses the manager derives from the test seed on both branches of the
// default account, unlocked so that each new address is also validated, and again when they are loaded back from the
// database after a reopen. The expected addresses were derived by the release that still carried an address type
// per branch, so they pin that dropping it changed no address.
func TestDerivedAddressesUnchanged(t *testing.T) {
	t.Parallel()

	wantExternal := []string{
		"prl1psayn40fkp3f3szxztahxwszhyjfxe3u9tqxycujd6q2zcw4uc99sm7r4na",
		"prl1pvdtcl546a64kk9p06nc75vrwlqfrl3m9myhl07wd69zvfma6fq3q9aduze",
		"prl1penz3j6q2rvnh02axv4ysxp6z789qtteezuq0jnm2nr5w562uaywqp6a2pw",
		"prl1pdl6palz9pxn5zdufcx9wguuz95wruwwu2awmdkpjf5p2lvdk2snsq5kd62",
		"prl1p0qmn60e5r5y55ztcna3p7vnwdq5c2pp4xa69a0e7gxt5vvr5mspq9rv6jt",
	}
	wantInternal := []string{
		"prl1pya7e4s6kl2tpf5awz34687j6cngw0lgrqd3qq927w2qzusxmgcgs4yad5m",
		"prl1pen8y8ph9jtqzn885qv4tlczmf5kg6k9cc53kkevu3wxenaq6zy0qs6rdc5",
		"prl1pqz2jravv8q56wx2rpu8u84sdug5rah7rkt8dzqdvdndpclza0ysserpyel",
		"prl1pdcl4mszx3c44ywv75ff4nhk6mnvnt9gu298reyqk70p6murvvagsyt898x",
		"prl1plv3kmy9z60d7etcmwapjjfk0g0ahy8m9llt35pucs3zjdpkvffmqcgrxkq",
	}

	db := createManagerDB(t)
	err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		mgr, err := Open(ns, pubPassphrase, &chaincfg.MainNetParams)
		if err != nil {
			return err
		}
		defer mgr.Close()
		if err := mgr.Unlock(ns, privPassphrase); err != nil {
			return err
		}

		sm := mgr.ScopedKeyManager()
		for _, internal := range []bool{false, true} {
			next, want := sm.NextExternalAddresses, wantExternal
			if internal {
				next, want = sm.NextInternalAddresses, wantInternal
			}
			addrs, err := next(ns, DefaultAccountNum, uint32(len(want)))
			if err != nil {
				return err
			}
			got := make([]string, len(addrs))
			for i, a := range addrs {
				got[i] = a.Address().String()
				require.Equal(t, internal, a.Internal())
			}
			require.Equal(t, want, got, "internal %v", internal)
		}
		return nil
	})
	require.NoError(t, err)

	mgr, err := openManager(t, db)
	require.NoError(t, err)
	defer mgr.Close()
	err = walletdb.View(db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		for branch, want := range map[uint32][]string{ExternalBranch: wantExternal, InternalBranch: wantInternal} {
			for i, s := range want {
				decoded, err := btcutil.DecodeAddress(s, &chaincfg.MainNetParams)
				if err != nil {
					return err
				}
				addr, err := mgr.ScopedKeyManager().Address(ns, decoded)
				if err != nil {
					return err
				}
				require.Equal(t, s, addr.Address().String())
				require.Equal(t, branch == InternalBranch, addr.Internal())
				_, path := addr.(ManagedPubKeyAddress).DerivationInfo()
				require.Equal(t, branch, path.Branch)
				require.Equal(t, uint32(i), path.Index)
			}
		}
		return nil
	})
	require.NoError(t, err)
}
