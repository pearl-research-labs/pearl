// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import (
	"testing"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// TestStoreVersion pins that Create stores version 1, big-endian, and that Open accepts only that version.
func TestStoreVersion(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		version []byte
		wantErr error
	}{
		{
			name:    "version 1",
			version: []byte{0, 0, 0, 1},
		},
		{
			name: "version missing",
			wantErr: Error{
				Code: ErrNoExists,
				Desc: "no transaction store exists in namespace",
			},
		},
		{
			name:    "version 0",
			version: []byte{0, 0, 0, 0},
			wantErr: Error{
				Code: ErrNeedsUpgrade,
				Desc: "a database upgrade is required to upgrade wtxmgr from recorded version 0 to the latest " +
					"version 1",
			},
		},
		{
			name:    "version 2",
			version: []byte{0, 0, 0, 2},
			wantErr: Error{
				Code: ErrUnknownVersion,
				Desc: "version recorded version 2 is newer that latest understood version 1",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			_, db, err := testStore(t)
			require.NoError(t, err)
			t.Cleanup(func() { require.NoError(t, db.Close()) })

			err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
				ns := tx.ReadWriteBucket(namespaceKey)
				require.Equal(t, []byte{0, 0, 0, 1}, ns.Get(rootVersion), "version written by Create")
				if tc.version == nil {
					return ns.Delete(rootVersion)
				}
				return ns.Put(rootVersion, tc.version)
			})
			require.NoError(t, err)

			err = walletdb.View(db, func(tx walletdb.ReadTx) error {
				ns := tx.ReadBucket(namespaceKey)
				_, err := Open(ns, &chaincfg.TestNetParams)
				return err
			})
			if tc.wantErr == nil {
				require.NoError(t, err)
				return
			}
			require.Equal(t, tc.wantErr, err)
			require.Equal(t, tc.wantErr.Error(), err.Error())
		})
	}
}
