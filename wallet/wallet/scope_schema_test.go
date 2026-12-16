// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// scopeSchemaBucket is the bucket of the address manager namespace that holds the address schema row of each key
// scope, keyed by the scope's purpose and coin type, each little-endian.
var scopeSchemaBucket = []byte("scope-schema")

// scopeSchemaKey returns the key of the passed scope's row in the scope-schema bucket.
func scopeSchemaKey(scope waddrmgr.KeyScope) string {
	var key [8]byte
	binary.LittleEndian.PutUint32(key[:4], scope.Purpose)
	binary.LittleEndian.PutUint32(key[4:], scope.Coin)
	return string(key[:])
}

// storedScopeSchemas returns every row of the scope-schema bucket of the wallet database at dbPath, by key.
func storedScopeSchemas(t *testing.T, dbPath string) map[string][]byte {
	t.Helper()

	db, err := walletdb.Open("bdb", dbPath, true, defaultDBTimeout, false)
	require.NoError(t, err)
	defer func() { require.NoError(t, db.Close()) }()

	rows := make(map[string][]byte)
	err = walletdb.View(db, func(tx walletdb.ReadTx) error {
		return tx.ReadBucket(waddrmgrNamespaceKey).NestedReadBucket(scopeSchemaBucket).ForEach(func(k, v []byte) error {
			rows[string(k)] = bytes.Clone(v)
			return nil
		})
	})
	require.NoError(t, err)

	return rows
}

// setStoredScopeSchema stores value as the scope-schema row of the passed scope in the wallet database at dbPath.
func setStoredScopeSchema(t *testing.T, dbPath string, scope waddrmgr.KeyScope, value []byte) {
	t.Helper()

	db, err := walletdb.Open("bdb", dbPath, true, defaultDBTimeout, false)
	require.NoError(t, err)
	defer func() { require.NoError(t, db.Close()) }()

	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		return tx.ReadWriteBucket(waddrmgrNamespaceKey).NestedReadWriteBucket(scopeSchemaBucket).
			Put([]byte(scopeSchemaKey(scope)), value)
	})
	require.NoError(t, err)
}

func requireUnsupportedSchema(t *testing.T, err error, schema []byte) {
	t.Helper()
	var got waddrmgr.ManagerError
	require.ErrorAs(t, err, &got)
	require.Equal(t, waddrmgr.ErrUnsupportedAddressType, got.ErrorCode)
	require.ErrorContains(t, err, `"`+hex.EncodeToString(schema)+`"`)
}

// TestOpenStoredScopeSchema pins what opening a wallet does for each address schema row of the BIP0086 scope. A new
// wallet stores the two zero bytes every release has written, and only those are opened. Any other row is refused
// with an error that names the stored bytes, and the database file is left as it was.
func TestOpenStoredScopeSchema(t *testing.T) {

	// Create the wallet once and give every case its own copy of the database file.
	dir := t.TempDir()
	loader := NewLoader(&chaincfg.TestNetParams, dir, defaultDBTimeout)
	seed := bytes.Repeat([]byte{0x5a}, 32)
	_, err := loader.CreateNewWallet([]byte(InsecurePubPassphrase), []byte("priv"), seed, time.Unix(1700000000, 0))
	require.NoError(t, err)
	require.NoError(t, loader.UnloadWallet())
	created, err := os.ReadFile(filepath.Join(dir, WalletDBName))
	require.NoError(t, err)

	bip0086Key := scopeSchemaKey(waddrmgr.TaprootScope(&chaincfg.TestNetParams))
	require.Equal(t, map[string][]byte{bip0086Key: {0, 0}}, storedScopeSchemas(t, filepath.Join(dir, WalletDBName)),
		"scope-schema rows written on create")

	tests := []struct {
		name        string
		schema      []byte
		unsupported bool
	}{
		{name: "zero bytes", schema: []byte{0, 0}},
		{name: "both branches type 2", schema: []byte{2, 2}, unsupported: true},
		{name: "external branch type 1", schema: []byte{0, 1}, unsupported: true},
		{name: "one byte", schema: []byte{0}, unsupported: true},
		{name: "empty value", schema: []byte{}, unsupported: true},
		{name: "three bytes", schema: []byte{0, 0, 0}, unsupported: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			caseDir := t.TempDir()
			dbPath := filepath.Join(caseDir, WalletDBName)
			require.NoError(t, os.WriteFile(dbPath, created, 0o600))
			setStoredScopeSchema(t, dbPath, waddrmgr.TaprootScope(&chaincfg.TestNetParams), tc.schema)
			before, err := os.ReadFile(dbPath)
			require.NoError(t, err)

			loader := NewLoader(&chaincfg.TestNetParams, caseDir, defaultDBTimeout)
			require.NotPanics(t, func() { _, err = loader.OpenExistingWallet([]byte(InsecurePubPassphrase)) })
			if !tc.unsupported {
				require.NoError(t, err)
				require.NoError(t, loader.UnloadWallet())
			} else {
				requireUnsupportedSchema(t, err, tc.schema)
			}

			require.Equal(t, map[string][]byte{bip0086Key: tc.schema}, storedScopeSchemas(t, dbPath))

			// Opening only reads the database, whether it succeeds or not, so the file is left as it was.
			after, err := os.ReadFile(dbPath)
			require.NoError(t, err)
			require.True(t, bytes.Equal(before, after), "database file changed by the open")
		})
	}
}

// TestV115ScopeSchemas pins the address schema rows of the database written by v1.1.5: the two zero bytes for both
// the BIP0086 scope and the purpose-222 scope. Opening it keeps both rows as they are. The purpose-222 row is not
// checked, so the database opens whatever that row holds, while any change to the BIP0086 row is refused.
func TestV115ScopeSchemas(t *testing.T) {
	bip0086Key := scopeSchemaKey(waddrmgr.TaprootScope(&chaincfg.SimNetParams))
	legacyKey := scopeSchemaKey(v115LegacyScope)

	tests := []struct {
		name        string
		scope       waddrmgr.KeyScope
		schema      []byte
		unsupported bool
	}{
		{name: "as written by v1.1.5"},
		{name: "purpose-222 row with type 2", scope: v115LegacyScope, schema: []byte{2, 2}},
		{name: "purpose-222 row with one byte", scope: v115LegacyScope, schema: []byte{0}},
		{
			name:        "BIP0086 row with type 2",
			scope:       waddrmgr.TaprootScope(&chaincfg.SimNetParams),
			schema:      []byte{2, 2},
			unsupported: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := copyV115Wallet(t)
			dbPath := filepath.Join(dir, WalletDBName)
			want := map[string][]byte{bip0086Key: {0, 0}, legacyKey: {0, 0}}
			require.Equal(t, want, storedScopeSchemas(t, dbPath), "scope-schema rows written by v1.1.5")
			if tc.schema != nil {
				setStoredScopeSchema(t, dbPath, tc.scope, tc.schema)
				want[scopeSchemaKey(tc.scope)] = tc.schema
			}
			before, err := os.ReadFile(dbPath)
			require.NoError(t, err)

			loader := NewLoader(&chaincfg.SimNetParams, dir, defaultDBTimeout)
			_, err = loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
			if !tc.unsupported {
				require.NoError(t, err)
				require.NoError(t, loader.UnloadWallet())
			} else {
				requireUnsupportedSchema(t, err, tc.schema)
				after, err := os.ReadFile(dbPath)
				require.NoError(t, err)
				require.True(t, bytes.Equal(before, after), "database file changed by the refused open")
			}

			require.Equal(t, want, storedScopeSchemas(t, dbPath))
		})
	}
}
