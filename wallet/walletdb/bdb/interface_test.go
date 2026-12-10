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
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestInterface exercises the walletdb interfaces as the bdb driver implements them: transactions, top level and
// nested buckets, values, cursors through ForEach, sequences, Batch and the errors they return. The steps share one
// database and run in order.
func TestInterface(t *testing.T) {
	db, err := walletdb.Create(dbType, filepath.Join(t.TempDir(), "db"), true, defaultDBTimeout, false)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })

	// Each namespace is created, tested and deleted in turn, so the second one is also the only top level bucket.
	testNamespaceAndTxInterfaces(t, db, "ns1")
	testNamespaceAndTxInterfaces(t, db, "ns2")

	// Check a few more error conditions not covered elsewhere.
	testAdditionalErrors(t, db)

	testBatchInterface(t, db)
}

// rollbackValues returns a copy of the provided map with all values set to an
// empty string.  This is used to test that values are properly rolled back.
func rollbackValues(values map[string]string) map[string]string {
	retMap := make(map[string]string, len(values))
	for k := range values {
		retMap[k] = ""
	}
	return retMap
}

// requireValues requires that each key of values is stored in bucket with its value, or is absent if the value is
// empty.
func requireValues(t *testing.T, bucket walletdb.ReadBucket, values map[string]string) {
	t.Helper()

	for k, v := range values {
		var want []byte
		if v != "" {
			want = []byte(v)
		}
		require.Equal(t, want, bucket.Get([]byte(k)), "Get(%q)", k)
	}
}

// putValues stores all of the provided key/value pairs in the provided bucket.
func putValues(t *testing.T, bucket walletdb.ReadWriteBucket, values map[string]string) {
	t.Helper()

	for k, v := range values {
		var vBytes []byte
		if v != "" {
			vBytes = []byte(v)
		}
		require.NoError(t, bucket.Put([]byte(k), vBytes), "Put(%q)", k)
	}
}

// deleteValues removes all of the provided key/value pairs from the provided bucket.
func deleteValues(t *testing.T, bucket walletdb.ReadWriteBucket, values map[string]string) {
	t.Helper()

	for k := range values {
		require.NoError(t, bucket.Delete([]byte(k)), "Delete(%q)", k)
	}
}

// testNestedReadWriteBucket reruns testReadWriteBucketInterface against a nested bucket, down to two levels below
// the bucket the test started with.
func testNestedReadWriteBucket(t *testing.T, testBucket walletdb.ReadWriteBucket, depth int) {
	t.Helper()

	if depth > 1 {
		return
	}
	testReadWriteBucketInterface(t, testBucket, depth+1)
}

// testSequence tests that the sequence related methods work as expected.
func testSequence(t *testing.T, testBucket walletdb.ReadWriteBucket) {
	t.Helper()

	// Obtaining the current sequence twice should give us the same value.
	seqNo1 := testBucket.Sequence()
	seqNo2 := testBucket.Sequence()
	require.Equal(t, seqNo1, seqNo2, "Sequence: seq has incremented")

	// Incrementing to the next sequence should give us a value one larger
	// than the prior number.
	seqNo3, err := testBucket.NextSequence()
	require.NoError(t, err)
	require.Equal(t, seqNo2+1, seqNo3, "NextSequence")

	// We should be able to modify the sequence base number.
	newBase := uint64(100)
	require.NoError(t, testBucket.SetSequence(newBase))

	// Any offset from this new sequence should now be properly reflected.
	seqNo4, err := testBucket.NextSequence()
	require.NoError(t, err)
	require.Equal(t, newBase+1, seqNo4, "NextSequence after SetSequence")
}

// testReadWriteBucketInterface ensures the bucket interface is working properly by exercising all of its functions.
// depth is how far below the bucket the test started with this one is.
func testReadWriteBucketInterface(t *testing.T, bucket walletdb.ReadWriteBucket, depth int) {
	t.Helper()

	// keyValues holds the keys and values to use when putting
	// values into the bucket.
	keyValues := map[string]string{
		"bucketkey1": "foo1",
		"bucketkey2": "foo2",
		"bucketkey3": "foo3",
	}
	putValues(t, bucket, keyValues)
	requireValues(t, bucket, keyValues)

	// Iterate all of the keys using ForEach and require exactly the stored key/value pairs.
	found := make(map[string]string, len(keyValues))
	err := bucket.ForEach(func(k, v []byte) error {
		found[string(k)] = string(v)
		return nil
	})
	require.NoError(t, err)
	require.Equal(t, keyValues, found, "ForEach")

	// Delete the keys and ensure they were deleted.
	deleteValues(t, bucket, keyValues)
	requireValues(t, bucket, rollbackValues(keyValues))

	// Test that the sequence methods work as expected.
	testSequence(t, bucket)

	// Ensure creating a new bucket works as expected.
	testBucketName := []byte("testbucket")
	testBucket, err := bucket.CreateBucket(testBucketName)
	require.NoError(t, err)
	testNestedReadWriteBucket(t, testBucket, depth)

	// Ensure creating a bucket that already exists fails with the
	// expected error.
	_, err = bucket.CreateBucket(testBucketName)
	require.ErrorIs(t, err, walletdb.ErrBucketExists)

	// Ensure CreateBucketIfNotExists returns an existing bucket.
	testBucket, err = bucket.CreateBucketIfNotExists(testBucketName)
	require.NoError(t, err)
	testNestedReadWriteBucket(t, testBucket, depth)

	// Ensure retrieving and existing bucket works as expected.
	testBucket = bucket.NestedReadWriteBucket(testBucketName)
	testNestedReadWriteBucket(t, testBucket, depth)

	// Ensure deleting a bucket works as intended.
	require.NoError(t, bucket.DeleteNestedBucket(testBucketName))
	require.Nil(t, bucket.NestedReadWriteBucket(testBucketName), "deleted bucket %s", testBucketName)

	// Ensure deleting a bucket that doesn't exist returns the
	// expected error.
	require.ErrorIs(t, bucket.DeleteNestedBucket(testBucketName), walletdb.ErrBucketNotFound)

	// Ensure CreateBucketIfNotExists creates a new bucket when
	// it doesn't already exist.
	testBucket, err = bucket.CreateBucketIfNotExists(testBucketName)
	require.NoError(t, err)
	testNestedReadWriteBucket(t, testBucket, depth)

	// Delete the test bucket to avoid leaving it around for future
	// calls.
	require.NoError(t, bucket.DeleteNestedBucket(testBucketName))
	require.Nil(t, bucket.NestedReadWriteBucket(testBucketName), "deleted bucket %s", testBucketName)
}

// testManualTxInterface ensures that manual transactions work as expected.
func testManualTxInterface(t *testing.T, db walletdb.DB, bucketKey []byte) {
	t.Helper()

	// populateValues tests that populating values works as expected.
	//
	// When the writable flag is false, a read-only transaction is created
	// and rolled back.
	//
	// Otherwise, a read-write transaction is created, standard bucket tests
	// for read-write transactions are performed, the values are written, and
	// then the transaction is either committed or rolled back depending on
	// the flag.
	populateValues := func(writable, rollback bool, putVals map[string]string) {
		t.Helper()

		var dbtx walletdb.ReadTx
		var rootBucket walletdb.ReadBucket
		var err error
		if writable {
			dbtx, err = db.BeginReadWriteTx()
			require.NoError(t, err)
			rootBucket = dbtx.(walletdb.ReadWriteTx).ReadWriteBucket(bucketKey)
		} else {
			dbtx, err = db.BeginReadTx()
			require.NoError(t, err)
			rootBucket = dbtx.ReadBucket(bucketKey)
		}
		// A transaction left open would block closing the database. Once it is closed this returns ErrTxClosed.
		defer func() { _ = dbtx.Rollback() }()
		require.NotNil(t, rootBucket, "root bucket")

		if !writable {
			require.NoError(t, dbtx.Rollback())
			return
		}

		rwBucket := rootBucket.(walletdb.ReadWriteBucket)
		testReadWriteBucketInterface(t, rwBucket, 0)
		putValues(t, rwBucket, putVals)
		if rollback {
			require.NoError(t, dbtx.Rollback())
		} else {
			require.NoError(t, dbtx.(walletdb.ReadWriteTx).Commit())
		}
	}

	// checkValues starts a read-only transaction and checks that all of
	// the key/value pairs specified in the expectedValues parameter match
	// what's in the database.
	checkValues := func(expectedValues map[string]string) {
		t.Helper()

		dbtx, err := db.BeginReadTx()
		require.NoError(t, err)
		defer func() { _ = dbtx.Rollback() }()

		rootBucket := dbtx.ReadBucket(bucketKey)
		require.NotNil(t, rootBucket, "root bucket")
		requireValues(t, rootBucket, expectedValues)
		require.NoError(t, dbtx.Rollback())
	}

	// deleteVals starts a read-write transaction and deletes the keys
	// in the passed key/value pairs.
	deleteVals := func(values map[string]string) {
		t.Helper()

		dbtx, err := db.BeginReadWriteTx()
		require.NoError(t, err)
		defer func() { _ = dbtx.Rollback() }()

		rootBucket := dbtx.ReadWriteBucket(bucketKey)
		require.NotNil(t, rootBucket, "root bucket")

		// Delete the keys and ensure they were deleted.
		deleteValues(t, rootBucket, values)
		requireValues(t, rootBucket, rollbackValues(values))

		// Commit the changes and ensure it was successful.
		require.NoError(t, dbtx.Commit())
	}

	// keyValues holds the keys and values to use when putting values
	// into a bucket.
	keyValues := map[string]string{
		"umtxkey1": "foo1",
		"umtxkey2": "foo2",
		"umtxkey3": "foo3",
	}

	// A read-only transaction stores nothing.
	populateValues(false, true, keyValues)
	checkValues(rollbackValues(keyValues))

	// Ensure that attempting populating the values using a read-write
	// transaction and then rolling it back yields the expected values.
	populateValues(true, true, keyValues)
	checkValues(rollbackValues(keyValues))

	// Ensure that attempting populating the values using a read-write
	// transaction and then committing it stores the expected values.
	populateValues(true, false, keyValues)
	checkValues(keyValues)

	// Clean up the keys.
	deleteVals(keyValues)
}

// testNamespaceAndTxInterfaces creates a namespace using the provided key and
// tests all facets of it interface as well as  transaction and bucket
// interfaces under it.
func testNamespaceAndTxInterfaces(t *testing.T, db walletdb.DB, namespaceKey string) {
	t.Helper()

	namespaceKeyBytes := []byte(namespaceKey)
	err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		_, err := tx.CreateTopLevelBucket(namespaceKeyBytes)
		return err
	})
	require.NoError(t, err, "CreateTopLevelBucket")
	defer func() {
		// Remove the namespace now that the tests are done for it.
		err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return tx.DeleteTopLevelBucket(namespaceKeyBytes)
		})
		assert.NoError(t, err, "DeleteTopLevelBucket")
	}()

	testManualTxInterface(t, db, namespaceKeyBytes)

	// keyValues holds the keys and values to use when putting values
	// into a bucket.
	keyValues := map[string]string{
		"mtxkey1": "foo1",
		"mtxkey2": "foo2",
		"mtxkey3": "foo3",
	}

	// The namespace can be read through a managed read-only transaction.
	err = walletdb.View(db, func(tx walletdb.ReadTx) error {
		require.NotNil(t, tx.ReadBucket(namespaceKeyBytes), "root bucket")
		return nil
	})
	require.NoError(t, err)

	// Test that we can read the top level buckets.
	var topLevelBuckets []string
	err = walletdb.View(db, func(tx walletdb.ReadTx) error {
		return tx.ForEachBucket(func(key []byte) error {
			topLevelBuckets = append(topLevelBuckets, string(key))
			return nil
		})
	})
	require.NoError(t, err)
	require.Equal(t, []string{namespaceKey}, topLevelBuckets, "ForEachBucket")

	// Test the bucket interface via a managed read-write transaction.
	// Also, put a series of values and force a rollback so the following
	// code can ensure the values were not stored.
	forceRollbackError := errors.New("force rollback")
	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		rootBucket := tx.ReadWriteBucket(namespaceKeyBytes)
		require.NotNil(t, rootBucket, "root bucket")

		testReadWriteBucketInterface(t, rootBucket, 0)
		putValues(t, rootBucket, keyValues)

		// Return an error to force a rollback.
		return forceRollbackError
	})
	require.ErrorIs(t, err, forceRollbackError, "Update: inner function error not returned")

	// Ensure the values that should have not been stored due to the forced
	// rollback above were not actually stored.
	err = walletdb.View(db, func(tx walletdb.ReadTx) error {
		rootBucket := tx.ReadBucket(namespaceKeyBytes)
		require.NotNil(t, rootBucket, "root bucket")
		requireValues(t, rootBucket, rollbackValues(keyValues))
		return nil
	})
	require.NoError(t, err)

	// Store a series of values via a managed read-write transaction.
	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		rootBucket := tx.ReadWriteBucket(namespaceKeyBytes)
		require.NotNil(t, rootBucket, "root bucket")
		putValues(t, rootBucket, keyValues)
		return nil
	})
	require.NoError(t, err)

	// Ensure the values stored above were committed as expected.
	err = walletdb.View(db, func(tx walletdb.ReadTx) error {
		rootBucket := tx.ReadBucket(namespaceKeyBytes)
		require.NotNil(t, rootBucket, "root bucket")
		requireValues(t, rootBucket, keyValues)
		return nil
	})
	require.NoError(t, err)

	// Clean up the values stored above in a managed read-write transaction.
	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		rootBucket := tx.ReadWriteBucket(namespaceKeyBytes)
		require.NotNil(t, rootBucket, "root bucket")
		deleteValues(t, rootBucket, keyValues)
		return nil
	})
	require.NoError(t, err)
}

// testAdditionalErrors performs some tests for error cases not covered
// elsewhere in the tests and therefore improves negative test coverage.
func testAdditionalErrors(t *testing.T, db walletdb.DB) {
	t.Helper()

	err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		// Create a new namespace
		rootBucket, err := tx.CreateTopLevelBucket([]byte("ns3"))
		require.NoError(t, err, "CreateTopLevelBucket")

		// Ensure CreateBucket returns the expected error when no bucket
		// key is specified.
		_, err = rootBucket.CreateBucket(nil)
		require.ErrorIs(t, err, walletdb.ErrBucketNameRequired, "CreateBucket")

		// Ensure DeleteNestedBucket returns the expected error when no bucket
		// key is specified.
		require.ErrorIs(t, rootBucket.DeleteNestedBucket(nil), walletdb.ErrIncompatibleValue, "DeleteNestedBucket")

		// Ensure Put returns the expected error when no key is
		// specified.
		require.ErrorIs(t, rootBucket.Put(nil, nil), walletdb.ErrKeyRequired, "Put")

		return nil
	})
	require.NoError(t, err)

	// Ensure that attempting to rollback or commit a transaction that is
	// already closed returns the expected error.
	tx, err := db.BeginReadWriteTx()
	require.NoError(t, err)
	require.NoError(t, tx.Rollback())
	require.ErrorIs(t, tx.Rollback(), walletdb.ErrTxClosed, "Rollback")
	require.ErrorIs(t, tx.Commit(), walletdb.ErrTxClosed, "Commit")
}

// testBatchInterface tests that the Batch method of the database, which bdb implements, functions as expected when
// called from several goroutines at once.
func testBatchInterface(t *testing.T, db walletdb.DB) {
	t.Helper()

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
