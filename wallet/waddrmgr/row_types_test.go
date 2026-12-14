// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// rawAddressRow returns an address row as the database stores it, <addrType><account><addTime><syncStatus><rdlen>
// <rawdata>, built without the package's serialization code.
func rawAddressRow(addrType byte, account uint32, addTime uint64, status byte, rawData []byte) []byte {
	row := []byte{addrType}
	row = binary.LittleEndian.AppendUint32(row, account)
	row = binary.LittleEndian.AppendUint64(row, addTime)
	row = append(row, status)
	row = binary.LittleEndian.AppendUint32(row, uint32(len(rawData)))
	return append(row, rawData...)
}

// rawChainedData returns the raw data of a chained address row, <branch><index>, built without the package's
// serialization code.
func rawChainedData(branch, index uint32) []byte {
	return binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(nil, branch), index)
}

// putRawAddressRow stores the given serialized address row under addrHash and indexes it under the given account.
func putRawAddressRow(ns walletdb.ReadWriteBucket, addrHash []byte, account uint32, row []byte) error {
	scopedBucket, err := fetchWriteScopeBucket(ns, &mainNetScope)
	if err != nil {
		return err
	}
	if err := scopedBucket.NestedReadWriteBucket(addrBucketName).Put(addrHash, row); err != nil {
		return err
	}
	return putAddrAccountIndex(ns, &mainNetScope, account, addrHash)
}

// putRawAccountRow stores the given serialized account row for the account, or deletes the row if it is nil.
func putRawAccountRow(ns walletdb.ReadWriteBucket, account uint32, row []byte) error {
	scopedBucket, err := fetchWriteScopeBucket(ns, &mainNetScope)
	if err != nil {
		return err
	}
	acctBucket := scopedBucket.NestedReadWriteBucket(acctBucketName)
	if row == nil {
		return acctBucket.Delete(uint32ToBytes(account))
	}
	return acctBucket.Put(uint32ToBytes(account), row)
}

// storedValue returns the value the database holds under key in the given bucket of the BIP0086 scope.
func (e *branchTestEnv) storedValue(bucket, key []byte) []byte {
	e.t.Helper()

	var value []byte
	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		scopedBucket, err := fetchReadScopeBucket(tx.ReadBucket(waddrmgrNamespaceKey), &mainNetScope)
		if err != nil {
			return err
		}
		value = bytes.Clone(scopedBucket.NestedReadBucket(bucket).Get(key))
		return nil
	})
	require.NoError(e.t, err)

	return value
}

// TestStoredRowBytes pins the bytes of the account row and of the chained address rows the manager writes, and checks
// that the database fetchers read back what was written.
func TestStoredRowBytes(t *testing.T) {
	t.Parallel()

	e := newBranchTestEnv(t, false)
	before := uint64(time.Now().Unix())
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		if _, err := e.sm.NextExternalAddresses(ns, DefaultAccountNum, 2); err != nil {
			return err
		}
		_, err := e.sm.NextInternalAddresses(ns, DefaultAccountNum, 1)
		return err
	}))
	after := uint64(time.Now().Unix())

	t.Run("chained address rows", func(t *testing.T) {
		for _, addr := range []struct{ branch, index uint32 }{
			{ExternalBranch, 0}, {ExternalBranch, 1}, {InternalBranch, 0},
		} {
			addrHash := sha256.Sum256(e.wantAddr(addr.branch, addr.index).ScriptAddress())
			stored := e.storedValue(addrBucketName, addrHash[:])

			// <addrType 0><account><addTime><syncStatus 2><rdlen 8><branch><index>
			require.Len(t, stored, 26)
			addTime := binary.LittleEndian.Uint64(stored[5:13])
			require.GreaterOrEqual(t, addTime, before)
			require.LessOrEqual(t, addTime, after)
			want := rawAddressRow(0, DefaultAccountNum, addTime, 2, rawChainedData(addr.branch, addr.index))
			require.Equal(t, want, stored, "branch %d index %d", addr.branch, addr.index)

			var got *dbChainAddressRow
			err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
				var err error
				got, err = fetchAddressByHash(tx.ReadBucket(waddrmgrNamespaceKey), &mainNetScope, addrHash[:])
				return err
			})
			require.NoError(t, err)
			require.Equal(t, &dbChainAddressRow{
				dbAddressRow: dbAddressRow{
					addrType:   adtChain,
					account:    DefaultAccountNum,
					addTime:    addTime,
					syncStatus: ssFull,
					rawData:    rawChainedData(addr.branch, addr.index),
				},
				branch: addr.branch,
				index:  addr.index,
			}, got)
		}
	})

	t.Run("default account row", func(t *testing.T) {
		stored := e.storedValue(acctBucketName, uint32ToBytes(DefaultAccountNum))

		// <acctType 0><rdlen><encpubkeylen><encpubkey><encprivkeylen><encprivkey><nextextidx><nextintidx><namelen>
		// <name>
		require.Greater(t, len(stored), 5)
		require.Equal(t, byte(0), stored[0])
		rawData := stored[5:]
		require.Equal(t, uint32(len(rawData)), binary.LittleEndian.Uint32(stored[1:5]))
		pubLen := binary.LittleEndian.Uint32(rawData[0:4])
		pubKeyEnc := rawData[4 : 4+pubLen]
		rest := rawData[4+pubLen:]
		privLen := binary.LittleEndian.Uint32(rest[0:4])
		privKeyEnc := rest[4 : 4+privLen]
		require.NotEmpty(t, privKeyEnc)
		want := binary.LittleEndian.AppendUint32(nil, pubLen)
		want = append(want, pubKeyEnc...)
		want = binary.LittleEndian.AppendUint32(want, privLen)
		want = append(want, privKeyEnc...)
		want = binary.LittleEndian.AppendUint32(want, 2)
		want = binary.LittleEndian.AppendUint32(want, 1)
		want = binary.LittleEndian.AppendUint32(want, uint32(len(defaultAccountName)))
		want = append(want, defaultAccountName...)
		require.Equal(t, want, rawData)

		// The encrypted public key is the account's extended public key.
		pubKey, err := e.mgr.cryptoKeyPub.Decrypt(pubKeyEnc)
		require.NoError(t, err)
		require.Equal(t, e.acctKeyPub.String(), string(pubKey))

		var got *dbDefaultAccountRow
		err = walletdb.View(e.db, func(tx walletdb.ReadTx) error {
			var err error
			got, err = fetchAccountInfo(tx.ReadBucket(waddrmgrNamespaceKey), &mainNetScope, DefaultAccountNum)
			return err
		})
		require.NoError(t, err)
		require.Equal(t, &dbDefaultAccountRow{
			dbAccountRow:      dbAccountRow{acctType: accountDefault, rawData: rawData},
			pubKeyEncrypted:   pubKeyEnc,
			privKeyEncrypted:  privKeyEnc,
			nextExternalIndex: 2,
			nextInternalIndex: 1,
			name:              defaultAccountName,
		}, got)
	})
}

// An unreadable commitment must never become an unrelated BIP86 address.
func TestCorruptStoredTapscriptRoot(t *testing.T) {
	t.Parallel()

	e := newBranchTestEnv(t, false)
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		_, err := e.sm.NextExternalAddresses(ns, DefaultAccountNum, 2)
		return err
	}))

	// Rewrite the row of the second address with 72 trailing bytes, and reopen so that nothing is cached.
	addr := e.wantAddr(ExternalBranch, 1)
	addrHash := sha256.Sum256(addr.ScriptAddress())
	rawData := append(rawChainedData(ExternalBranch, 1), bytes.Repeat([]byte{0xab}, 72)...)
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		return putRawAddressRow(ns, addrHash[:], DefaultAccountNum, rawAddressRow(0, DefaultAccountNum, 1, 2, rawData))
	}))
	e.reopen()

	err := walletdb.View(e.db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)

		_, err := e.mgr.Address(ns, addr)
		require.True(t, IsError(err, ErrCrypto), "%v", err)
		return nil
	})
	require.NoError(t, err)
}

func TestUnreadableAddressRows(t *testing.T) {
	t.Parallel()
	for name, row := range map[string][]byte{
		"unsupported script": rawAddressRow(2, DefaultAccountNum, 0, 0, nil),
		"unknown type":       rawAddressRow(0xff, DefaultAccountNum, 0, 0, nil),
		"short header":       {0},
		"short derivation":   rawAddressRow(0, DefaultAccountNum, 0, 0, make([]byte, 7)),
	} {
		t.Run(name, func(t *testing.T) {
			e := newBranchTestEnv(t, false)
			addr := e.wantAddr(ExternalBranch, 9)
			hash := sha256.Sum256(addr.ScriptAddress())
			require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
				return putRawAddressRow(ns, hash[:], DefaultAccountNum, row)
			}))
			e.view(func(ns walletdb.ReadBucket) {
				_, err := e.mgr.Address(ns, addr)
				require.Equal(t, ErrDatabase, errCode(t, err))
				// Recovery must not silently skip a broken row.
				err = e.sm.ForEachActiveAddress(ns, func(btcutil.Address) error { return nil })
				require.Equal(t, ErrDatabase, errCode(t, err))
			})
		})
	}
}

func TestUnreadableAccountRows(t *testing.T) {
	t.Parallel()
	// Open validates the header. The account contents are read on first use.
	const validHeader ErrorCode = -1
	for _, tc := range []struct {
		name    string
		row     []byte
		lookup  ErrorCode
		openErr ErrorCode
	}{
		{
			"watch-only account",
			hexToBytes("011900000000000000000000000000000000000000040000007465737400"),
			ErrDatabase, ErrUnsupportedAccountType,
		},
		{"unknown account type", hexToBytes("ff00000000"), ErrDatabase, ErrUnsupportedAccountType},
		{"short header", []byte{0}, ErrDatabase, ErrDatabase},
		{"short default account", hexToBytes("00080000000000000000000000"), ErrDatabase, validHeader},
		{"missing account", nil, ErrAccountNotFound, validHeader},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := newBranchTestEnv(t, false)
			// A cached account key must not hide damage to its stored counters.
			e.view(func(ns walletdb.ReadBucket) {
				_, err := e.sm.AccountProperties(ns, DefaultAccountNum)
				require.NoError(t, err)
			})
			require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
				return putRawAccountRow(ns, DefaultAccountNum, tc.row)
			}))
			e.view(func(ns walletdb.ReadBucket) {
				_, err := e.sm.AccountProperties(ns, DefaultAccountNum)
				require.Equal(t, tc.lookup, errCode(t, err))

				if tc.openErr != validHeader {
					_, err := Open(ns, pubPassphrase, &chaincfg.MainNetParams)
					require.Equal(t, tc.openErr, errCode(t, err))
				}
			})
			err := e.update(func(ns walletdb.ReadWriteBucket) error {
				_, err := e.sm.NextExternalAddresses(ns, DefaultAccountNum, 1)
				return err
			})
			require.Equal(t, tc.lookup, errCode(t, err))
		})
	}
}
