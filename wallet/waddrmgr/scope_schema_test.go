// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"encoding/hex"
	"slices"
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

	db := emptyDB(t)
	err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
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
	scopeKey := scopeToBytes(&mainNetScope)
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
			mutate: putScopeSchema(mainNetScope, []byte{0, 0}),
		},
		{
			name:    "both branches type 2",
			mutate:  putScopeSchema(mainNetScope, []byte{2, 2}),
			wantErr: unknownSchema("0202"),
		},
		{
			name:    "external branch type 1",
			mutate:  putScopeSchema(mainNetScope, []byte{0, 1}),
			wantErr: unknownSchema("0001"),
		},
		{
			name:    "internal branch type 1",
			mutate:  putScopeSchema(mainNetScope, []byte{1, 0}),
			wantErr: unknownSchema("0100"),
		},
		{
			name:    "one byte",
			mutate:  putScopeSchema(mainNetScope, []byte{0}),
			wantErr: unknownSchema("00"),
		},
		{
			name:    "empty value",
			mutate:  putScopeSchema(mainNetScope, []byte{}),
			wantErr: unknownSchema(""),
		},
		{
			name:    "three bytes",
			mutate:  putScopeSchema(mainNetScope, []byte{0, 0, 0}),
			wantErr: unknownSchema("000000"),
		},
		{
			name:    "row missing",
			mutate:  putScopeSchema(mainNetScope, nil),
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
				return putScopeSchema(mainNetScope, []byte{2, 2})(ns)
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

// requireExpectedAddr checks every part of ma against the fixed values of want. The private key and its WIF are
// checked when unlocked is set.
func requireExpectedAddr(t *testing.T, address ManagedAddress, want expectedAddr, unlocked bool) {
	t.Helper()
	ma := address.(ManagedTaprootAddress)

	require.Equal(t, want.address, ma.Address().String())
	require.Equal(t, want.addressHash, ma.Address().ScriptAddress(), want.address)
	require.Equal(t, want.internal, ma.Internal(), want.address)
	require.Equal(t, want.derivationInfo.InternalAccount, ma.InternalAccount(), want.address)
	require.Equal(t, want.pubKey, ma.PubKey().SerializeCompressed(), want.address)
	require.Equal(t, hex.EncodeToString(want.pubKey), ma.ExportPubKey(), want.address)
	_, path := ma.DerivationInfo()
	require.Equal(t, want.derivationInfo, path, want.address)
	if !unlocked {
		return
	}
	privKey, err := ma.PrivKey()
	require.NoError(t, err)
	require.Equal(t, want.privKey, privKey.Serialize(), want.address)
	wif, err := ma.ExportPrivKey()
	require.NoError(t, err)
	require.Equal(t, want.privKeyWIF, wif.String(), want.address)
}

// TestDerivedAddressesUnchanged checks the addresses the manager derives from the test seed on both branches of the
// default account, with their keys, against fixed values: unlocked as they are created, so that each new address is
// also validated, and locked when they are loaded back from the database after a reopen.
func TestDerivedAddressesUnchanged(t *testing.T) {
	t.Parallel()

	db, mgr := setupManager(t)
	sm := mgr.ScopedKeyManager()
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
		require.NoError(t, mgr.Unlock(ns, privPassphrase))
		ext, err := sm.NextExternalAddresses(ns, DefaultAccountNum, uint32(len(expectedExternalAddrs)))
		require.NoError(t, err)
		in, err := sm.NextInternalAddresses(ns, DefaultAccountNum, uint32(len(expectedInternalAddrs)))
		require.NoError(t, err)
		created := slices.Concat(ext, in)
		require.Len(t, created, len(expectedAddrs))
		for i, ma := range created {
			requireExpectedAddr(t, ma, expectedAddrs[i], true)
		}
		return nil
	})
	mgr.Close()

	mgr, err := openManager(t, db)
	require.NoError(t, err)
	defer mgr.Close()
	err = walletdb.View(db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		for _, want := range expectedAddrs {
			decoded, err := btcutil.DecodeAddress(want.address, &chaincfg.MainNetParams)
			require.NoError(t, err)
			ma, err := mgr.ScopedKeyManager().Address(ns, decoded)
			require.NoError(t, err)
			requireExpectedAddr(t, ma, want, false)
		}
		return nil
	})
	require.NoError(t, err)
}
