// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package walletdb_test

import (
	"errors"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
	"github.com/stretchr/testify/require"
)

// defaultDBTimeout specifies the timeout value when opening the wallet database.
const defaultDBTimeout = 10 * time.Second

// The tests in this file register drivers in the package's driver table, which every test of the package shares and
// which keeps them across -count runs. Each registers a type of its own or one that is already registered, and names
// the type it uses, so the order they run in does not matter.

// TestAddDuplicateDriver ensures that adding a duplicate driver does not
// overwrite an existing one.
func TestAddDuplicateDriver(t *testing.T) {
	// The type is named rather than taken from SupportedDrivers, which also lists the failing driver
	// TestCreateOpenFail registers, in no fixed order.
	dbType := "bdb"
	require.Contains(t, walletdb.SupportedDrivers(), dbType)

	// bogusCreateDB is a function which acts as a bogus create and open
	// driver function and intentionally returns a failure that can be
	// detected if the interface allows a duplicate driver to overwrite an
	// existing one.
	bogusCreateDB := func(args ...interface{}) (walletdb.DB, error) {
		return nil, fmt.Errorf("duplicate driver allowed for database type [%v]", dbType)
	}

	// Create a driver that tries to replace an existing one.  Set its
	// create and open functions to a function that causes a test failure if
	// they are invoked.
	driver := walletdb.Driver{
		DbType: dbType,
		Create: bogusCreateDB,
		Open:   bogusCreateDB,
	}
	require.ErrorIs(t, walletdb.RegisterDriver(driver), walletdb.ErrDbTypeRegistered)

	dbPath := filepath.Join(t.TempDir(), "db")
	db, err := walletdb.Create(dbType, dbPath, true, defaultDBTimeout, false)
	require.NoError(t, err)
	require.NoError(t, db.Close())
}

// errCreateOpenFail is what the driver TestCreateOpenFail registers returns. It is a package variable so that with
// -count above one, when the driver of the first run stays registered, the error is still the same.
var errCreateOpenFail = errors.New("failed to create or open database for database type [createopenfail]")

// TestCreateOpenFail ensures that errors which occur while opening or closing
// a database are handled properly.
func TestCreateOpenFail(t *testing.T) {
	// bogusCreateDB is a function which acts as a bogus create and open
	// driver function that intentionally returns a failure which can be
	// detected.
	dbType := "createopenfail"
	openError := errCreateOpenFail
	bogusCreateDB := func(args ...interface{}) (walletdb.DB, error) {
		return nil, openError
	}

	// Create and add driver that intentionally fails when created or opened
	// to ensure errors on database open and create are handled properly. With
	// -count above one the type is already registered by an earlier run.
	driver := walletdb.Driver{
		DbType: dbType,
		Create: bogusCreateDB,
		Open:   bogusCreateDB,
	}
	_ = walletdb.RegisterDriver(driver)

	// Ensure creating a database with the new type fails with the expected
	// error.
	_, err := walletdb.Create(dbType)
	require.ErrorIs(t, err, openError)

	// Ensure opening a database with the new type fails with the expected
	// error.
	_, err = walletdb.Open(dbType)
	require.ErrorIs(t, err, openError)
}

// TestCreateOpenUnsupported ensures that attempting to create or open an
// unsupported database type is handled properly.
func TestCreateOpenUnsupported(t *testing.T) {
	// Ensure creating a database with an unsupported type fails with the
	// expected error.
	dbType := "unsupported"
	_, err := walletdb.Create(dbType)
	require.ErrorIs(t, err, walletdb.ErrDbUnknownType)

	// Ensure opening a database with the an unsupported type fails with the
	// expected error.
	_, err = walletdb.Open(dbType)
	require.ErrorIs(t, err, walletdb.ErrDbUnknownType)
}
