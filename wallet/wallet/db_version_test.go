// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
	"github.com/stretchr/testify/require"
)

// The stored version of each store, as written by every release so far. The address manager keeps its version
// little-endian under waddrmgr/main/mgrver, the transaction store big-endian under wtxmgr/vers.
var (
	addrMgrVersion1 = []byte{1, 0, 0, 0}
	txStoreVersion1 = []byte{0, 0, 0, 1}
)

// txStoreError is an expected transaction store error: errors.Is matches kind, and the text is text.
type txStoreError struct {
	kind error
	text string
}

func (e txStoreError) Error() string { return e.text }

// storedVersions returns the raw version values of the address manager and the transaction store in the wallet
// database at dbPath, nil for a value that is not stored.
func storedVersions(t *testing.T, dbPath string) ([]byte, []byte) {
	t.Helper()

	db, err := walletdb.Open("bdb", dbPath, true, defaultDBTimeout, false)
	require.NoError(t, err)
	defer func() { require.NoError(t, db.Close()) }()

	var addrVer, txVer []byte
	err = walletdb.View(db, func(tx walletdb.ReadTx) error {
		main := tx.ReadBucket(waddrmgrNamespaceKey).NestedReadBucket([]byte("main"))
		addrVer = bytes.Clone(main.Get([]byte("mgrver")))
		txVer = bytes.Clone(tx.ReadBucket(wtxmgrNamespaceKey).Get([]byte("vers")))
		return nil
	})
	require.NoError(t, err)

	return addrVer, txVer
}

// setStoredVersions stores the passed raw version values of the address manager and the transaction store in the
// wallet database at dbPath, deleting a value that is nil.
func setStoredVersions(t *testing.T, dbPath string, addrVer, txVer []byte) {
	t.Helper()

	db, err := walletdb.Open("bdb", dbPath, true, defaultDBTimeout, false)
	require.NoError(t, err)
	defer func() { require.NoError(t, db.Close()) }()

	put := func(b walletdb.ReadWriteBucket, key, value []byte) error {
		if value == nil {
			return b.Delete(key)
		}
		return b.Put(key, value)
	}
	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		main := tx.ReadWriteBucket(waddrmgrNamespaceKey).NestedReadWriteBucket([]byte("main"))
		if err := put(main, []byte("mgrver"), addrVer); err != nil {
			return err
		}
		return put(tx.ReadWriteBucket(wtxmgrNamespaceKey), []byte("vers"), txVer)
	})
	require.NoError(t, err)
}

// TestOpenStoredVersions pins what opening a wallet does for each stored version of the address manager and the
// transaction store. Both stores are only opened at version 1, the one every release has written. Any other version,
// older or newer, is refused by the store that holds it, the address manager being checked first. Opening, refused
// or not, leaves the database file as it was.
func TestOpenStoredVersions(t *testing.T) {
	t.Cleanup(useFastScrypt())

	// Create the wallet once and give every case its own copy of the database file.
	dir := t.TempDir()
	loader := NewLoader(&chaincfg.TestNetParams, dir, true, defaultDBTimeout, 250)
	seed := bytes.Repeat([]byte{0x5a}, 32)
	_, err := loader.CreateNewWallet([]byte(InsecurePubPassphrase), []byte("priv"), seed, time.Unix(1700000000, 0))
	require.NoError(t, err)
	require.NoError(t, loader.UnloadWallet())
	created, err := os.ReadFile(filepath.Join(dir, WalletDBName))
	require.NoError(t, err)

	addrVer, txVer := storedVersions(t, filepath.Join(dir, WalletDBName))
	require.Equal(t, addrMgrVersion1, addrVer, "address manager version written on create")
	require.Equal(t, txStoreVersion1, txVer, "transaction store version written on create")

	tests := []struct {
		name    string
		addrVer []byte
		txVer   []byte
		wantErr error
	}{
		{
			name:    "both version 1",
			addrVer: addrMgrVersion1,
			txVer:   txStoreVersion1,
		},
		{
			name:  "address manager version missing",
			txVer: txStoreVersion1,
			wantErr: waddrmgr.ManagerError{
				ErrorCode:   waddrmgr.ErrDatabase,
				Description: "failed to fetch version for update",
				Err: waddrmgr.ManagerError{
					ErrorCode:   waddrmgr.ErrDatabase,
					Description: "required version number not stored in database",
				},
			},
		},
		{
			name:    "address manager version 0",
			addrVer: []byte{0, 0, 0, 0},
			txVer:   txStoreVersion1,
			wantErr: waddrmgr.ManagerError{
				ErrorCode:   waddrmgr.ErrUpgrade,
				Description: "database upgrade required",
			},
		},
		{
			name:    "address manager version 2",
			addrVer: []byte{2, 0, 0, 0},
			txVer:   txStoreVersion1,
			wantErr: waddrmgr.ManagerError{
				ErrorCode:   waddrmgr.ErrUpgrade,
				Description: "database version is greater than latest understood version",
			},
		},
		{
			name:    "transaction store version missing",
			addrVer: addrMgrVersion1,
			wantErr: txStoreError{wtxmgr.ErrNoExists, "no transaction store exists in namespace"},
		},
		{
			name:    "transaction store version 0",
			addrVer: addrMgrVersion1,
			txVer:   []byte{0, 0, 0, 0},
			wantErr: txStoreError{wtxmgr.ErrNeedsUpgrade, "a database upgrade is required to upgrade wtxmgr from " +
				"recorded version 0 to the latest version 1"},
		},
		{
			name:    "transaction store version 2",
			addrVer: addrMgrVersion1,
			txVer:   []byte{0, 0, 0, 2},
			wantErr: txStoreError{wtxmgr.ErrUnknownVersion, "version recorded version 2 is newer that latest " +
				"understood version 1"},
		},
		{
			name:    "both version 2",
			addrVer: []byte{2, 0, 0, 0},
			txVer:   []byte{0, 0, 0, 2},
			wantErr: waddrmgr.ManagerError{
				ErrorCode:   waddrmgr.ErrUpgrade,
				Description: "database version is greater than latest understood version",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			caseDir := t.TempDir()
			dbPath := filepath.Join(caseDir, WalletDBName)
			require.NoError(t, os.WriteFile(dbPath, created, 0o600))
			setStoredVersions(t, dbPath, tc.addrVer, tc.txVer)
			before, err := os.ReadFile(dbPath)
			require.NoError(t, err)

			loader := NewLoader(&chaincfg.TestNetParams, caseDir, true, defaultDBTimeout, 250)
			_, err = loader.OpenExistingWallet([]byte(InsecurePubPassphrase))

			switch want := tc.wantErr.(type) {
			case nil:
				require.NoError(t, err)
				require.NoError(t, loader.UnloadWallet())

			case waddrmgr.ManagerError:
				var got waddrmgr.ManagerError
				require.True(t, errors.As(err, &got), "%T: %v", err, err)
				require.True(t, waddrmgr.IsError(err, want.ErrorCode), "%v", err)
				require.Equal(t, want, got)
				require.Equal(t, want.Error(), err.Error())

			case txStoreError:
				require.ErrorIs(t, err, want.kind)
				require.EqualError(t, err, want.text)
			}

			addrVer, txVer := storedVersions(t, dbPath)
			require.Equal(t, tc.addrVer, addrVer, "stored address manager version")
			require.Equal(t, tc.txVer, txVer, "stored transaction store version")

			// Opening only reads the database, whether it succeeds or not, so the file is left as it was.
			after, err := os.ReadFile(dbPath)
			require.NoError(t, err)
			require.True(t, bytes.Equal(before, after), "database file changed by the open")
		})
	}
}

// TestV115StoredVersions pins that the database written by v1.1.5 stores version 1 for both stores, and that opening
// it with this release keeps both as they are.
func TestV115StoredVersions(t *testing.T) {
	useSimnetKeyScopes(t)
	dir := copyV115Wallet(t)
	dbPath := filepath.Join(dir, WalletDBName)

	addrVer, txVer := storedVersions(t, dbPath)
	require.Equal(t, addrMgrVersion1, addrVer)
	require.Equal(t, txStoreVersion1, txVer)

	loader := NewLoader(&chaincfg.SimNetParams, dir, true, defaultDBTimeout, 250)
	_, err := loader.OpenExistingWallet([]byte(InsecurePubPassphrase))
	require.NoError(t, err)
	require.NoError(t, loader.UnloadWallet())

	addrVer, txVer = storedVersions(t, dbPath)
	require.Equal(t, addrMgrVersion1, addrVer)
	require.Equal(t, txStoreVersion1, txVer)
}
