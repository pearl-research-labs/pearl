// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/chain"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	bberrors "go.etcd.io/bbolt/errors"
)

const (
	loaderTestPubPass  = "loader public"
	loaderTestPrivPass = "loader private"
)

// newTestLoader returns a loader as the daemon and oystercli build it, for the wallet in dir.
func newTestLoader(dir string, timeout time.Duration) *Loader {
	return NewLoader(&chaincfg.SimNetParams, dir, timeout)
}

// boltNoFreelistSync reports the NoFreelistSync setting of the bbolt database behind db.
func boltNoFreelistSync(t *testing.T, db walletdb.DB) bool {
	t.Helper()
	v := reflect.ValueOf(db)
	require.Equal(t, reflect.Ptr, v.Kind())
	field := v.Elem().FieldByName("NoFreelistSync")
	require.True(t, field.IsValid(), "the database is not a bbolt database")
	return field.Bool()
}

// requireOpenedAsDaemon checks the settings a loader opens every wallet with.
func requireOpenedAsDaemon(t *testing.T, l *Loader, w *Wallet) {
	t.Helper()
	assert.True(t, boltNoFreelistSync(t, l.db), "the database is opened without NoFreelistSync")
	assert.Equal(t, uint32(250), w.recoveryWindow)
	assert.Equal(t, defaultSyncRetryInterval, w.syncRetryInterval)
}

// TestLoaderCreateThenOpen creates a wallet in a directory that does not exist yet, reopens it, and checks the
// database file, the settings the wallet is opened with, and the errors for a second load and a second create.
func TestLoaderCreateThenOpen(t *testing.T) {
	t.Cleanup(useFastScrypt())
	dir := filepath.Join(t.TempDir(), "simnet")
	loader := newTestLoader(dir, time.Second)

	exists, err := loader.WalletExists()
	require.NoError(t, err)
	require.False(t, exists)

	w, err := loader.CreateNewWallet([]byte(loaderTestPubPass), []byte(loaderTestPrivPass), nil, time.Now())
	require.NoError(t, err)
	requireOpenedAsDaemon(t, loader, w)

	dirInfo, err := os.Stat(dir)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o700), dirInfo.Mode().Perm())
	dbInfo, err := os.Stat(filepath.Join(dir, WalletDBName))
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o600), dbInfo.Mode().Perm())

	_, err = loader.CreateNewWallet([]byte(loaderTestPubPass), []byte(loaderTestPrivPass), nil, time.Now())
	require.ErrorIs(t, err, ErrLoaded)
	_, err = loader.OpenExistingWallet([]byte(loaderTestPubPass))
	require.ErrorIs(t, err, ErrLoaded)
	require.NoError(t, loader.UnloadWallet())
	require.ErrorIs(t, loader.UnloadWallet(), ErrNotLoaded)

	// A create over the existing wallet fails and leaves the file alone.
	_, err = loader.CreateNewWallet([]byte(loaderTestPubPass), []byte(loaderTestPrivPass), nil, time.Now())
	require.ErrorIs(t, err, ErrExists)
	again, err := os.Stat(filepath.Join(dir, WalletDBName))
	require.NoError(t, err)
	assert.Equal(t, dbInfo.Size(), again.Size())
	assert.Equal(t, dbInfo.ModTime(), again.ModTime())

	w, err = loader.OpenExistingWallet([]byte(loaderTestPubPass))
	require.NoError(t, err)
	t.Cleanup(func() { assert.NoError(t, loader.UnloadWallet()) })
	requireOpenedAsDaemon(t, loader, w)
	require.NoError(t, w.Unlock([]byte(loaderTestPrivPass), time.Minute))
	t.Cleanup(w.Lock)

	// The reopened database takes writes.
	_, err = w.NextAccount("second")
	require.NoError(t, err)
}

// TestLoaderOpenMissingWallet opens a wallet that was never created: the open fails with ErrDbDoesNotExist and
// leaves no database file, only the network directory.
func TestLoaderOpenMissingWallet(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "simnet")
	loader := newTestLoader(dir, time.Second)

	_, err := loader.OpenExistingWallet([]byte(loaderTestPubPass))
	require.ErrorIs(t, err, walletdb.ErrDbDoesNotExist)
	_, ok := loader.LoadedWallet()
	require.False(t, ok)

	dirInfo, err := os.Stat(dir)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o700), dirInfo.Mode().Perm())
	_, err = os.Stat(filepath.Join(dir, WalletDBName))
	require.ErrorIs(t, err, os.ErrNotExist)
}

// TestLoaderOpenLockedDatabase opens a wallet whose database another loader holds: the open gives up after about the
// loader's timeout with bbolt's timeout error.
func TestLoaderOpenLockedDatabase(t *testing.T) {
	t.Cleanup(useFastScrypt())
	dir := t.TempDir()
	holder := newTestLoader(dir, time.Second)
	_, err := holder.CreateNewWallet([]byte(loaderTestPubPass), []byte(loaderTestPrivPass), nil, time.Now())
	require.NoError(t, err)
	t.Cleanup(func() { assert.NoError(t, holder.UnloadWallet()) })

	loader := newTestLoader(dir, 100*time.Millisecond)
	start := time.Now()
	_, err = loader.OpenExistingWallet([]byte(loaderTestPubPass))
	require.ErrorIs(t, err, bberrors.ErrTimeout)
	assert.Less(t, time.Since(start), 5*time.Second, "the open does not use the loader's timeout")
	_, ok := loader.LoadedWallet()
	require.False(t, ok)
}

// TestLoaderRecoveryWindow runs a recovery batch on a wallet the loader opened and checks that the addresses
// handed to the chain client reach 250 past the last stored one on both branches.
func TestLoaderRecoveryWindow(t *testing.T) {
	t.Cleanup(useFastScrypt())
	loader := newTestLoader(t.TempDir(), time.Second)
	w, err := loader.CreateNewWallet([]byte(loaderTestPubPass), []byte(loaderTestPrivPass), nil, time.Now())
	require.NoError(t, err)
	t.Cleanup(func() { assert.NoError(t, loader.UnloadWallet()) })
	w.chainClient = &mockChainClient{}
	require.NoError(t, w.Unlock([]byte(loaderTestPrivPass), time.Minute))
	t.Cleanup(w.Lock)

	var props *waddrmgr.AccountProperties
	err = walletdb.View(w.db, func(tx walletdb.ReadTx) error {
		var err error
		props, err = w.Manager.ScopedKeyManager().AccountProperties(tx.ReadBucket(waddrmgrNamespaceKey), 0)
		return err
	})
	require.NoError(t, err)

	start := w.Manager.SyncedTo().Height
	client := &filterScriptChainClient{prev: w.SyncedTo().Hash, tip: start + 1}
	var requests int
	client.filter = func(_ int, req *chain.FilterBlocksRequest) (*chain.FilterBlocksResponse, error) {
		requests++
		assert.Len(t, req.ExternalAddrs, int(props.ExternalKeyCount)+250)
		assert.Len(t, req.InternalAddrs, int(props.InternalKeyCount)+250)
		return nil, nil
	}
	birthday := &waddrmgr.BlockStamp{Height: start + 1, Hash: client.hash(start + 1)}
	require.NoError(t, w.recovery(client, birthday))
	require.Equal(t, 1, requests)
}
