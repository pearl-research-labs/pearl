// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"encoding/binary"
	"testing"

	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// TestStoredLengthPastEnd stores rows whose length fields point past the end of the row, and checks that reading
// them fails with ErrDatabase instead of a panic.
func TestStoredLengthPastEnd(t *testing.T) {
	t.Parallel()

	// defaultAccountRaw returns the raw data of a default account row with the given length fields and no data.
	defaultAccountRaw := func(pubLen, privLen, nameLen uint32) []byte {
		raw := binary.LittleEndian.AppendUint32(nil, pubLen)
		raw = binary.LittleEndian.AppendUint32(raw, privLen)
		raw = binary.LittleEndian.AppendUint64(raw, 0)
		return binary.LittleEndian.AppendUint32(raw, nameLen)
	}
	accountRow := func(raw []byte) []byte {
		return append(binary.LittleEndian.AppendUint32([]byte{byte(accountDefault)}, uint32(len(raw))), raw...)
	}

	tests := []struct {
		name string

		// store writes the corrupt row.
		store func(ns walletdb.ReadWriteBucket) error

		// read reads it back through the manager.
		read func(e *branchTestEnv, ns walletdb.ReadBucket) error
	}{
		{
			name: "account row data length",
			store: func(ns walletdb.ReadWriteBucket) error {
				return putRawAccountRow(ns, DefaultAccountNum, binary.LittleEndian.AppendUint32([]byte{0}, 100))
			},
			read: func(e *branchTestEnv, _ walletdb.ReadBucket) error {
				_, err := openManager(e.t, e.db)
				return err
			},
		},
	}
	for _, lens := range [][3]uint32{{1000, 0, 0}, {0, 1000, 0}, {0, 0, 1000}, {0xffffffff, 0xffffffff, 2}} {
		lens := lens
		tests = append(tests, struct {
			name  string
			store func(ns walletdb.ReadWriteBucket) error
			read  func(e *branchTestEnv, ns walletdb.ReadBucket) error
		}{
			name: "default account lengths",
			store: func(ns walletdb.ReadWriteBucket) error {
				return putRawAccountRow(ns, DefaultAccountNum, accountRow(defaultAccountRaw(lens[0], lens[1], lens[2])))
			},
			read: func(e *branchTestEnv, ns walletdb.ReadBucket) error {
				_, err := e.sm.AccountProperties(ns, DefaultAccountNum)
				return err
			},
		})
	}
	tests = append(tests, []struct {
		name  string
		store func(ns walletdb.ReadWriteBucket) error
		read  func(e *branchTestEnv, ns walletdb.ReadBucket) error
	}{
		{
			name: "address row data length",
			store: func(ns walletdb.ReadWriteBucket) error {
				row := binary.LittleEndian.AppendUint32(make([]byte, 14), 100)
				return putRawAddressRow(ns, make([]byte, 32), DefaultAccountNum, row)
			},
			read: func(e *branchTestEnv, ns walletdb.ReadBucket) error {
				_, err := fetchAddressByHash(ns, &KeyScopeBIP0086, make([]byte, 32))
				return err
			},
		},
		{
			name: "account name length",
			store: func(ns walletdb.ReadWriteBucket) error {
				scopedBucket, err := fetchWriteScopeBucket(ns, &KeyScopeBIP0086)
				if err != nil {
					return err
				}
				idx := scopedBucket.NestedReadWriteBucket(acctIDIdxBucketName)
				return idx.Put(uint32ToBytes(DefaultAccountNum), []byte{100, 0, 0, 0, 'x'})
			},
			read: func(e *branchTestEnv, ns walletdb.ReadBucket) error {
				_, err := e.sm.AccountName(ns, DefaultAccountNum)
				return err
			},
		},
		{
			name: "account name shorter than its length field",
			store: func(ns walletdb.ReadWriteBucket) error {
				scopedBucket, err := fetchWriteScopeBucket(ns, &KeyScopeBIP0086)
				if err != nil {
					return err
				}
				idx := scopedBucket.NestedReadWriteBucket(acctIDIdxBucketName)
				return idx.Put(uint32ToBytes(DefaultAccountNum), []byte{1, 0})
			},
			read: func(e *branchTestEnv, ns walletdb.ReadBucket) error {
				_, err := e.sm.AccountName(ns, DefaultAccountNum)
				return err
			},
		},
	}...)

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			e := newBranchTestEnv(t, false)
			require.NoError(t, e.update(test.store))
			err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
				return test.read(e, tx.ReadBucket(waddrmgrNamespaceKey))
			})
			require.True(t, IsError(err, ErrDatabase), "got %v", err)
		})
	}
}
