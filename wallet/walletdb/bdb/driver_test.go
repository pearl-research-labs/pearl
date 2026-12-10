// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package bdb_test

import (
	"fmt"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/stretchr/testify/require"
)

const (
	// dbType is the database type name for this driver.
	dbType = "bdb"

	// defaultDBTimeout is the value of db timeout for testing.
	defaultDBTimeout = 10 * time.Second
)

// TestCreateOpenFail ensures that errors related to creating and opening a
// database are handled properly.
func TestCreateOpenFail(t *testing.T) {
	// Ensure that attempting to open a database that doesn't exist returns
	// the expected error.
	_, err := walletdb.Open(dbType, "noexist.db", true, defaultDBTimeout, false)
	require.ErrorIs(t, err, walletdb.ErrDbDoesNotExist)

	// The driver's argument errors have no error value of their own, so their texts are checked.
	argTests := []struct {
		name string
		args []any
		want string
	}{
		{
			name: "wrong number of arguments",
			args: []any{1, 2, 3, 4, 5},
			want: "invalid arguments to bdb.%s -- expected database path, no-freelist-sync, timeout option " +
				"and read-only flag",
		},
		{
			name: "path not a string",
			args: []any{1, true, defaultDBTimeout, false},
			want: "first argument to bdb.%s is invalid -- expected database path string",
		},
		{
			name: "no-freelist-sync not a bool",
			args: []any{"noexist.db", 1, defaultDBTimeout, false},
			want: "second argument to bdb.%s is invalid -- expected no-freelist-sync bool",
		},
		{
			name: "timeout not a duration",
			args: []any{"noexist.db", true, 1, false},
			want: "third argument to bdb.%s is invalid -- expected timeout time.Duration",
		},
		{
			name: "read-only not a bool",
			args: []any{"noexist.db", true, defaultDBTimeout, 1},
			want: "fourth argument to bdb.%s is invalid -- expected read-only bool",
		},
	}
	for _, tc := range argTests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := walletdb.Open(dbType, tc.args...)
			require.EqualError(t, err, fmt.Sprintf(tc.want, "Open"))

			_, err = walletdb.Create(dbType, tc.args...)
			require.EqualError(t, err, fmt.Sprintf(tc.want, "Create"))
		})
	}

	// Ensure operations against a closed database return the expected
	// error.
	dbPath := filepath.Join(t.TempDir(), "db")
	db, err := walletdb.Create(dbType, dbPath, true, defaultDBTimeout, false)
	require.NoError(t, err)
	require.NoError(t, db.Close())

	_, err = db.BeginReadTx()
	require.ErrorIs(t, err, walletdb.ErrDbNotOpen)
}

// TestPersistence ensures that values stored are still valid after closing and
// reopening the database.
func TestPersistence(t *testing.T) {
	// Create a new database to run tests against.
	dbPath := filepath.Join(t.TempDir(), "db")
	db, err := walletdb.Create(dbType, dbPath, true, defaultDBTimeout, false)
	require.NoError(t, err)

	// Create a namespace and put some values into it so they can be tested
	// for existence on re-open.
	storeValues := map[string]string{
		"ns1key1": "foo1",
		"ns1key2": "foo2",
		"ns1key3": "foo3",
	}
	ns1Key := []byte("ns1")
	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns1, err := tx.CreateTopLevelBucket(ns1Key)
		require.NoError(t, err)

		for k, v := range storeValues {
			require.NoError(t, ns1.Put([]byte(k), []byte(v)), "Put(%q)", k)
		}

		return nil
	})
	require.NoError(t, err)

	// Close and reopen the database to ensure the values persist.
	require.NoError(t, db.Close())
	db, err = walletdb.Open(dbType, dbPath, true, defaultDBTimeout, false)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })

	// Ensure the values previously stored in the namespace still exist
	// and are correct.
	err = walletdb.View(db, func(tx walletdb.ReadTx) error {
		ns1 := tx.ReadBucket(ns1Key)
		require.NotNil(t, ns1, "root bucket")

		for k, v := range storeValues {
			require.Equal(t, []byte(v), ns1.Get([]byte(k)), "Get(%q)", k)
		}

		return nil
	})
	require.NoError(t, err)
}
