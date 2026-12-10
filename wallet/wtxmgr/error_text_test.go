// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"fmt"
	"io"
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// rw runs f in a read-write transaction of s, commits what f wrote, and returns the error f returned.
func (s *scanTestStore) rw(t *testing.T, f func(ns walletdb.ReadWriteBucket) error) error {
	t.Helper()

	var err error
	s.update(t, func(ns walletdb.ReadWriteBucket) { err = f(ns) })
	return err
}

// nestedBucketAt makes key k of the bucket named name a nested bucket, so that putting or deleting a value at k
// fails with walletdb.ErrIncompatibleValue.
func nestedBucketAt(t *testing.T, ns walletdb.ReadWriteBucket, name, k []byte) walletdb.ReadWriteBucket {
	t.Helper()

	b := ns
	if name != nil {
		b = ns.NestedReadWriteBucket(name)
	}
	_ = b.Delete(k)
	_, err := b.CreateBucket(k)
	require.NoError(t, err)
	return ns
}

// TestErrorTexts pins the exact text of the errors the store returns, since that text reaches daemon logs and
// JSON-RPC error messages. Errors from the database are also checked to keep the database error reachable.
func TestErrorTexts(t *testing.T) {
	t.Parallel()

	msgTx := spendOutputs([]wire.OutPoint{{Hash: chainhash.Hash{14}}}, 1e8, 2e8)
	block := makeBlockMeta(600)
	missing := chainhash.Hash{99}
	incompatible := ": " + walletdb.ErrIncompatibleValue.Error()

	// minedCredit inserts msgTx mined in block with a credit at output 0 and returns its hash.
	minedCredit := func(t *testing.T, s *scanTestStore) *chainhash.Hash {
		t.Helper()
		return &s.insert(t, "M", msgTx, &block, []uint32{0}, nil).Hash
	}
	// unminedCredit inserts msgTx unmined with a credit at output 0 and returns its hash.
	unminedCredit := func(t *testing.T, s *scanTestStore) *chainhash.Hash {
		t.Helper()
		return &s.insert(t, "U", msgTx, nil, []uint32{0}, nil).Hash
	}
	unspentOutputs := func(ns walletdb.ReadWriteBucket, s *scanTestStore) error {
		_, err := s.store.UnspentOutputs(ns)
		return err
	}
	outputsToWatch := func(ns walletdb.ReadWriteBucket, s *scanTestStore) error {
		_, err := s.store.OutputsToWatch(ns)
		return err
	}
	rollback := func(ns walletdb.ReadWriteBucket, s *scanTestStore) error {
		return s.store.Rollback(ns, 0)
	}

	tests := []struct {
		name  string
		run   func(t *testing.T, s *scanTestStore) error
		want  func(s *scanTestStore) string
		cause error // underlying error that must stay reachable through errors.Is, if any
	}{
		// Corrupt or inconsistent records.
		{
			name: "short mined balance",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, ns.Delete(rootMinedBalance))
					return rollback(ns, s)
				})
			},
			want: func(*scanTestStore) string { return "balance: short read (expected 8 bytes, read 0)" },
		},
		{
			name: "short unspent key, unspent outputs",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putRawUnspent(ns, []byte{1, 2, 3}, valueUnspent(&block.Block)))
					return unspentOutputs(ns, s)
				})
			},
			want: func(*scanTestStore) string { return "short canonical outpoint" },
		},
		{
			name: "short unspent value, outputs to watch",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putRawUnspent(ns, canonicalOutPoint(&missing, 0), make([]byte, 35)))
					return outputsToWatch(ns, s)
				})
			},
			want: func(*scanTestStore) string { return "short unspent value" },
		},
		{
			name: "unspent output without a transaction record",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putUnspent(ns, &wire.OutPoint{Hash: missing}, &block.Block))
					return unspentOutputs(ns, s)
				})
			},
			want: func(*scanTestStore) string {
				return fmt.Sprintf("failed iterating unspent bucket: unable to retrieve tx %v for mined credit: t: "+
					"short read (expected 8 bytes, read 0)", missing)
			},
		},
		{
			name: "unspent output without a block record",
			run: func(t *testing.T, s *scanTestStore) error {
				minedCredit(t, s)
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, ns.NestedReadWriteBucket(bucketBlocks).Delete(keyBlockRecord(600)))
					return unspentOutputs(ns, s)
				})
			},
			want: func(*scanTestStore) string {
				return "failed iterating unspent bucket: unable to fetch block time for height 600: b: short read " +
					"(expected 44 bytes, read 0)"
			},
		},
		{
			name: "unmined credit with a short transaction record",
			run: func(t *testing.T, s *scanTestStore) error {
				h := unminedCredit(t, s)
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putRawUnmined(ns, h[:], []byte{1, 2, 3}))
					return outputsToWatch(ns, s)
				})
			},
			want: func(s *scanTestStore) string {
				return fmt.Sprintf("failed iterating unmined credits bucket: unable to retrieve raw tx %v for "+
					"unmined credit: t: short read (expected 8 bytes, read 3)", s.hash("U"))
			},
		},
		{
			name: "unmined transaction record that does not deserialize",
			run: func(t *testing.T, s *scanTestStore) error {
				h := unminedCredit(t, s)
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putRawUnmined(ns, h[:], make([]byte, 10)))
					_, err := s.store.TxDetails(ns, h)
					return err
				})
			},
			want: func(s *scanTestStore) string {
				return fmt.Sprintf("t: failed to deserialize transaction %v: unexpected EOF", s.hash("U"))
			},
			cause: io.ErrUnexpectedEOF,
		},
		{
			name: "unspent output past the outputs of its transaction",
			run: func(t *testing.T, s *scanTestStore) error {
				h := minedCredit(t, s)
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putUnspent(ns, &wire.OutPoint{Hash: *h, Index: 2}, &block.Block))
					return unspentOutputs(ns, s)
				})
			},
			want: func(*scanTestStore) string { return "saved credit index exceeds number of outputs" },
		},
		{
			name: "unmined credit past the outputs of its transaction",
			run: func(t *testing.T, s *scanTestStore) error {
				h := unminedCredit(t, s)
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putRawUnminedCredit(ns, canonicalOutPoint(h, 7), valueUnminedCredit(1e8, false)))
					return outputsToWatch(ns, s)
				})
			},
			want: func(*scanTestStore) string { return "saved credit index exceeds number of outputs" },
		},
		{
			name: "short unmined credit key, outputs to watch",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := append(missing[:], 0, 1)
					require.NoError(t, putRawUnminedCredit(ns, k, valueUnminedCredit(1e8, false)))
					return outputsToWatch(ns, s)
				})
			},
			want: func(*scanTestStore) string { return "short canonical outpoint" },
		},
		{
			name: "short unmined credit value, details",
			run: func(t *testing.T, s *scanTestStore) error {
				h := unminedCredit(t, s)
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putRawUnminedCredit(ns, canonicalOutPoint(h, 0), make([]byte, 8)))
					_, err := s.store.TxDetails(ns, h)
					return err
				})
			},
			want: func(*scanTestStore) string { return "short unmined credit value" },
		},
		{
			name: "short block record key",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putRawBlockRecord(ns, []byte{0xff, 0xff, 0xff}, make([]byte, 44)))
					return rollback(ns, s)
				})
			},
			want: func(*scanTestStore) string { return "b: short key (expected 4 bytes, read 3)" },
		},
		{
			name: "short block record value",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putRawBlockRecord(ns, keyBlockRecord(700), make([]byte, 10)))
					return rollback(ns, s)
				})
			},
			want: func(*scanTestStore) string { return "b: short read (expected 44 bytes, read 10)" },
		},
		{
			name: "block record shorter than its transaction count",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					v := make([]byte, 44)
					byteOrder.PutUint32(v[40:44], 2)
					require.NoError(t, putRawBlockRecord(ns, keyBlockRecord(700), v))
					return rollback(ns, s)
				})
			},
			want: func(*scanTestStore) string { return "b: short read (expected 108 bytes, read 44)" },
		},
		{
			name: "block record of a missing transaction",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					b := makeBlockMeta(700)
					require.NoError(t, putBlockRecord(ns, &b, &missing))
					return s.store.RangeTransactions(ns, 700, 700, func([]TxDetails) (bool, error) {
						return false, nil
					})
				})
			},
			want: func(*scanTestStore) string { return fmt.Sprintf("missing transaction %v for block 700", missing) },
		},
		{
			name: "short block record when mining into its block",
			run: func(t *testing.T, s *scanTestStore) error {
				rec, err := NewTxRecordFromMsgTx(msgTx, timeNow())
				require.NoError(t, err)
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putRawBlockRecord(ns, keyBlockRecord(600), make([]byte, 10)))
					return s.store.InsertTx(ns, rec, &block)
				})
			},
			want: func(*scanTestStore) string { return "b: short read (expected 44 bytes, read 10)" },
		},
		{
			name: "short unmined key",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putRawUnmined(ns, []byte{1, 2, 3}, make([]byte, 8)))
					_, err := s.store.UnminedTxHashes(ns)
					return err
				})
			},
			want: func(*scanTestStore) string { return "short unmined key" },
		},
		{
			name: "short unmined key, range",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					require.NoError(t, putRawUnmined(ns, []byte{1, 2, 3}, make([]byte, 8)))
					return s.store.RangeTransactions(ns, -1, -1, func([]TxDetails) (bool, error) {
						return false, nil
					})
				})
			},
			want: func(*scanTestStore) string { return "m: short key (expected 32 bytes, read 3)" },
		},
		{
			name: "short transaction record key",
			run: func(t *testing.T, s *scanTestStore) error {
				return readRawTxRecordBlock(make([]byte, 67), new(Block))
			},
			want: func(*scanTestStore) string { return "t: short key (expected 68 bytes, read 67)" },
		},
		{
			name: "short debit value",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := keyDebit(&missing, 0, &block.Block)
					require.NoError(t, ns.NestedReadWriteBucket(bucketDebits).Put(k, make([]byte, 79)))
					_, _, err := existsDebit(ns, &missing, 0, &block.Block)
					return err
				})
			},
			want: func(*scanTestStore) string { return "d: short read (expected 80 bytes, read 79)" },
		},
		{
			name: "short credit key for its unspent value",
			run: func(t *testing.T, s *scanTestStore) error {
				_, err := fetchRawCreditUnspentValue(make([]byte, 71))
				return err
			},
			want: func(*scanTestStore) string { return "c: short key (expected 72 bytes, read 71)" },
		},

		// Invalid input.
		{
			name: "credit for an output that does not exist",
			run: func(t *testing.T, s *scanTestStore) error {
				rec, err := NewTxRecordFromMsgTx(msgTx, timeNow())
				require.NoError(t, err)
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					return s.store.AddCredit(ns, rec, nil, 2, false)
				})
			},
			want: func(*scanTestStore) string { return "transaction output does not exist" },
		},
		{
			name: "create in a namespace that is not empty",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error { return Create(ns) })
			},
			want: func(*scanTestStore) string { return "namespace is not empty" },
		},

		// Database failures, made by putting or deleting a value where a nested bucket is.
		{
			name: "put mined balance",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					return putMinedBalance(nestedBucketAt(t, ns, nil, rootMinedBalance), 0)
				})
			},
			want:  func(*scanTestStore) string { return "failed to put balance" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "put block record",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := keyBlockRecord(700)
					return putRawBlockRecord(nestedBucketAt(t, ns, bucketBlocks, k), k, make([]byte, 44))
				})
			},
			want:  func(*scanTestStore) string { return "failed to store block" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "put transaction record",
			run: func(t *testing.T, s *scanTestStore) error {
				rec, err := NewTxRecordFromMsgTx(msgTx, timeNow())
				require.NoError(t, err)
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := keyTxRecord(&rec.Hash, &block.Block)
					return putTxRecord(nestedBucketAt(t, ns, bucketTxRecords, k), rec, &block.Block)
				})
			},
			want: func(*scanTestStore) string {
				rec, _ := NewTxRecordFromMsgTx(msgTx, timeNow())
				return fmt.Sprintf("t: put failed for %v", rec.Hash) + incompatible
			},
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "put credit",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := keyCredit(&missing, 0, &block.Block)
					return putRawCredit(nestedBucketAt(t, ns, bucketCredits, k), k, make([]byte, 9))
				})
			},
			want:  func(*scanTestStore) string { return "failed to put credit" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "delete credit",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := keyCredit(&missing, 0, &block.Block)
					return deleteRawCredit(nestedBucketAt(t, ns, bucketCredits, k), k)
				})
			},
			want:  func(*scanTestStore) string { return "failed to delete credit" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "put unspent",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					op := wire.OutPoint{Hash: missing}
					k := canonicalOutPoint(&op.Hash, op.Index)
					return putUnspent(nestedBucketAt(t, ns, bucketUnspent, k), &op, &block.Block)
				})
			},
			want:  func(*scanTestStore) string { return "cannot put unspent" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "put raw unspent",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := canonicalOutPoint(&missing, 0)
					return putRawUnspent(nestedBucketAt(t, ns, bucketUnspent, k), k, valueUnspent(&block.Block))
				})
			},
			want:  func(*scanTestStore) string { return "cannot put unspent" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "delete unspent",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := canonicalOutPoint(&missing, 0)
					return deleteRawUnspent(nestedBucketAt(t, ns, bucketUnspent, k), k)
				})
			},
			want:  func(*scanTestStore) string { return "failed to delete unspent" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "put debit",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := keyDebit(&missing, 1, &block.Block)
					ns = nestedBucketAt(t, ns, bucketDebits, k)
					return putDebit(ns, &missing, 1, 1e8, &block.Block, make([]byte, 72))
				})
			},
			want: func(*scanTestStore) string {
				return fmt.Sprintf("failed to update debit %s input 1", missing) + incompatible
			},
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "delete debit",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := keyDebit(&missing, 1, &block.Block)
					return deleteRawDebit(nestedBucketAt(t, ns, bucketDebits, k), k)
				})
			},
			want:  func(*scanTestStore) string { return "failed to delete debit" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "put unmined",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					return putRawUnmined(nestedBucketAt(t, ns, bucketUnmined, missing[:]), missing[:], make([]byte, 8))
				})
			},
			want:  func(*scanTestStore) string { return "failed to put unmined record" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "delete unmined",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					return deleteRawUnmined(nestedBucketAt(t, ns, bucketUnmined, missing[:]), missing[:])
				})
			},
			want:  func(*scanTestStore) string { return "failed to delete unmined record" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "put unmined credit",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := canonicalOutPoint(&missing, 0)
					ns = nestedBucketAt(t, ns, bucketUnminedCredits, k)
					return putRawUnminedCredit(ns, k, valueUnminedCredit(1e8, false))
				})
			},
			want:  func(*scanTestStore) string { return "cannot put unmined credit" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "delete unmined credit",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := canonicalOutPoint(&missing, 0)
					return deleteRawUnminedCredit(nestedBucketAt(t, ns, bucketUnminedCredits, k), k)
				})
			},
			want:  func(*scanTestStore) string { return "failed to delete unmined credit" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "put unmined input",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					k := canonicalOutPoint(&missing, 0)
					return putRawUnminedInput(nestedBucketAt(t, ns, bucketUnminedInputs, k), k, missing[:])
				})
			},
			want:  func(*scanTestStore) string { return "failed to put unmined input" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
		{
			name: "put version",
			run: func(t *testing.T, s *scanTestStore) error {
				return s.rw(t, func(ns walletdb.ReadWriteBucket) error {
					return putVersion(nestedBucketAt(t, ns, nil, rootVersion), latestVersion)
				})
			},
			want:  func(*scanTestStore) string { return "failed to store database version" + incompatible },
			cause: walletdb.ErrIncompatibleValue,
		},
	}

	// Creating the buckets of a store fails on the first bucket that already exists.
	for _, b := range []struct {
		name   string
		bucket []byte
	}{
		{"blocks", bucketBlocks},
		{"tx records", bucketTxRecords},
		{"credits", bucketCredits},
		{"debits", bucketDebits},
		{"unspent", bucketUnspent},
		{"unmined", bucketUnmined},
		{"unmined credits", bucketUnminedCredits},
		{"unmined inputs", bucketUnminedInputs},
		{"locked outputs", bucketLockedOutputs},
	} {
		tests = append(tests, struct {
			name  string
			run   func(t *testing.T, s *scanTestStore) error
			want  func(s *scanTestStore) string
			cause error
		}{
			name: "create " + b.name + " bucket",
			run: func(t *testing.T, s *scanTestStore) error {
				var err error
				walletErr := walletdb.Update(s.db, func(dbtx walletdb.ReadWriteTx) error {
					ns, err := dbtx.CreateTopLevelBucket([]byte("fresh"))
					require.NoError(t, err)
					_, err = ns.CreateBucket(b.bucket)
					require.NoError(t, err)
					return nil
				})
				require.NoError(t, walletErr)
				walletErr = walletdb.Update(s.db, func(dbtx walletdb.ReadWriteTx) error {
					err = createBuckets(dbtx.ReadWriteBucket([]byte("fresh")))
					return nil
				})
				require.NoError(t, walletErr)
				return err
			},
			want: func(*scanTestStore) string {
				return "failed to create " + b.name + " bucket: " + walletdb.ErrBucketExists.Error()
			},
			cause: walletdb.ErrBucketExists,
		})
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			s := newScanTestStore(t)
			err := tc.run(t, s)
			require.Error(t, err)
			require.Equal(t, tc.want(s), err.Error())
			if tc.cause != nil {
				require.ErrorIs(t, err, tc.cause)
			}
		})
	}
}
