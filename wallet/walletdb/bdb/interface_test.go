// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package bdb_test

import (
	"errors"
	"path/filepath"
	"sync"
	"testing"

	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

func newTestDB(t *testing.T) walletdb.DB {
	t.Helper()
	db, err := walletdb.Create(dbType, filepath.Join(t.TempDir(), "db"), true, defaultDBTimeout, false)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })
	return db
}

// Values, sequence changes and commit callbacks must agree on whether an
// update succeeded. The address manager relies on this for its caches.
func TestUpdate(t *testing.T) {
	db := newTestDB(t)
	ns, child, key := []byte("wallet"), []byte("addresses"), []byte("key")
	var commits int
	require.NoError(t, walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		parent, err := tx.CreateTopLevelBucket(ns)
		require.NoError(t, err)
		b, err := parent.CreateBucket(child)
		require.NoError(t, err)
		require.NoError(t, b.SetSequence(10))
		seq, err := b.NextSequence()
		require.NoError(t, err)
		require.Equal(t, uint64(11), seq)
		tx.OnCommit(func() { commits++ })
		return b.Put(key, []byte("original"))
	}))
	require.Equal(t, 1, commits)

	abort := errors.New("abort")
	err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		tx.OnCommit(func() { commits++ })
		parent := tx.ReadWriteBucket(ns)
		b := parent.NestedReadWriteBucket(child)
		require.NotNil(t, b)
		require.NoError(t, b.Delete(key))
		require.Nil(t, b.Get(key))
		_, err := b.NextSequence()
		require.NoError(t, err)
		require.NoError(t, parent.DeleteNestedBucket(child))
		require.Nil(t, parent.NestedReadWriteBucket(child))
		return abort
	})
	require.ErrorIs(t, err, abort)
	require.Equal(t, 1, commits)

	require.NoError(t, walletdb.View(db, func(tx walletdb.ReadTx) error {
		var buckets []string
		require.NoError(t, tx.ForEachBucket(func(k []byte) error {
			buckets = append(buckets, string(k))
			return nil
		}))
		require.Equal(t, []string{"wallet"}, buckets)
		b := tx.ReadBucket(ns).NestedReadBucket(child)
		require.NotNil(t, b)
		require.Equal(t, uint64(11), b.Sequence())
		values := make(map[string]string)
		require.NoError(t, b.ForEach(func(k, v []byte) error {
			values[string(k)] = string(v)
			return nil
		}))
		require.Equal(t, map[string]string{"key": "original"}, values)
		return nil
	}))
}

func TestManualTransactions(t *testing.T) {
	db := newTestDB(t)
	ns := []byte("wallet")
	tx, err := db.BeginReadWriteTx()
	require.NoError(t, err)
	defer func() { _ = tx.Rollback() }() // Release the writer if an assertion stops the test early.
	_, err = tx.CreateTopLevelBucket(ns)
	require.NoError(t, err)
	require.NoError(t, tx.Commit())
	require.ErrorIs(t, tx.Rollback(), walletdb.ErrTxClosed)

	remove, err := db.BeginReadWriteTx()
	require.NoError(t, err)
	defer func() { _ = remove.Rollback() }() // Release the writer if an assertion stops the test early.
	require.NoError(t, remove.DeleteTopLevelBucket(ns))
	require.Nil(t, remove.ReadWriteBucket(ns))
	require.NoError(t, remove.Rollback())
	require.ErrorIs(t, remove.Commit(), walletdb.ErrTxClosed)

	read, err := db.BeginReadTx()
	require.NoError(t, err)
	defer func() { require.NoError(t, read.Rollback()) }()
	require.NotNil(t, read.ReadBucket(ns))
}

func TestBucketErrors(t *testing.T) {
	db := newTestDB(t)
	require.NoError(t, walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		b, err := tx.CreateTopLevelBucket([]byte("wallet"))
		require.NoError(t, err)
		_, err = b.CreateBucket(nil)
		require.ErrorIs(t, err, walletdb.ErrBucketNameRequired)
		require.ErrorIs(t, b.Put(nil, nil), walletdb.ErrKeyRequired)

		key := []byte("key")
		require.ErrorIs(t, b.DeleteNestedBucket(key), walletdb.ErrBucketNotFound)
		_, err = b.CreateBucketIfNotExists(key)
		require.NoError(t, err)
		_, err = b.CreateBucket(key)
		require.ErrorIs(t, err, walletdb.ErrBucketExists)
		require.ErrorIs(t, b.Put(key, []byte("value")), walletdb.ErrIncompatibleValue)
		return nil
	}))
}

func TestConcurrentBatch(t *testing.T) {
	db := newTestDB(t)
	batchDB, ok := db.(walletdb.BatchDB)
	require.True(t, ok, "bdb implements walletdb.BatchDB")

	const numGoroutines = 5
	errs := make([]error, numGoroutines)

	var wg sync.WaitGroup
	for i := range numGoroutines {
		wg.Go(func() {
			errs[i] = walletdb.Batch(batchDB, func(tx walletdb.ReadWriteTx) error {
				b, err := tx.CreateTopLevelBucket([]byte("test"))
				if err != nil {
					return err
				}

				byteI := []byte{byte(i)}
				return b.Put(byteI, byteI)
			})
		})
	}
	wg.Wait()

	for i, err := range errs {
		require.NoError(t, err, "Batch in goroutine %d", i)
	}

	err := walletdb.View(batchDB, func(tx walletdb.ReadTx) error {
		b := tx.ReadBucket([]byte("test"))
		require.NotNil(t, b, "bucket written by Batch")
		for i := range numGoroutines {
			byteI := []byte{byte(i)}
			require.Equal(t, byteI, b.Get(byteI), "key %v", byteI)
		}
		return nil
	})
	require.NoError(t, err)
}
