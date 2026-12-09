// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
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
	scopedBucket, err := fetchWriteScopeBucket(ns, &KeyScopeBIP0086)
	if err != nil {
		return err
	}
	if err := scopedBucket.NestedReadWriteBucket(addrBucketName).Put(addrHash, row); err != nil {
		return err
	}
	return putAddrAccountIndex(ns, &KeyScopeBIP0086, account, addrHash)
}

// putRawAccountRow stores the given serialized account row for the account, or deletes the row if it is nil.
func putRawAccountRow(ns walletdb.ReadWriteBucket, account uint32, row []byte) error {
	scopedBucket, err := fetchWriteScopeBucket(ns, &KeyScopeBIP0086)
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
		scopedBucket, err := fetchReadScopeBucket(tx.ReadBucket(waddrmgrNamespaceKey), &KeyScopeBIP0086)
		if err != nil {
			return err
		}
		value = bytes.Clone(scopedBucket.NestedReadBucket(bucket).Get(key))
		return nil
	})
	require.NoError(e.t, err)

	return value
}

// requireManagerError checks that err is exactly want: a ManagerError with the same code, description and
// underlying error, as the public entry points return it.
func requireManagerError(t *testing.T, want *ManagerError, err error, msgAndArgs ...interface{}) {
	t.Helper()

	if want == nil {
		require.NoError(t, err, msgAndArgs...)
		return
	}
	require.Equal(t, *want, err, msgAndArgs...)
	require.True(t, IsError(err, want.ErrorCode), msgAndArgs...)
	if want.Err != nil {
		require.ErrorIs(t, err, want.Err, msgAndArgs...)
	}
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
				got, err = fetchAddressByHash(tx.ReadBucket(waddrmgrNamespaceKey), &KeyScopeBIP0086, addrHash[:])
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
			got, err = fetchAccountInfo(tx.ReadBucket(waddrmgrNamespaceKey), &KeyScopeBIP0086, DefaultAccountNum)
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

// TestChainedAddressRowWithTrailingData checks that a chained address row whose raw data carries bytes after the
// index, as earlier releases wrote an encrypted tapscript root there, still loads through every entry point that
// reads address rows.
func TestChainedAddressRowWithTrailingData(t *testing.T) {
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

		ma, err := e.sm.Address(ns, addr)
		require.NoError(t, err)
		require.Equal(t, addr.String(), ma.Address().String())
		_, path := ma.(ManagedPubKeyAddress).DerivationInfo()
		require.Equal(t, DerivationPath{
			InternalAccount: DefaultAccountNum,
			Account:         hdkeychain.HardenedKeyStart,
			Branch:          ExternalBranch,
			Index:           1,
		}, path)

		want := []string{e.wantAddr(ExternalBranch, 0).String(), addr.String()}
		var gotAccount, gotActive []string
		require.NoError(t, e.sm.ForEachAccountAddress(ns, DefaultAccountNum, func(ma ManagedAddress) error {
			gotAccount = append(gotAccount, ma.Address().String())
			return nil
		}))
		require.ElementsMatch(t, want, gotAccount)
		require.NoError(t, e.sm.ForEachActiveAddress(ns, func(a btcutil.Address) error {
			gotActive = append(gotActive, a.String())
			return nil
		}))
		require.ElementsMatch(t, want, gotActive)
		return nil
	})
	require.NoError(t, err)

	// The next address continues after the rewritten one.
	require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
		addrs, err := e.sm.NextExternalAddresses(ns, DefaultAccountNum, 1)
		require.NoError(t, err)
		require.Equal(t, e.wantAddr(ExternalBranch, 2).String(), addrs[0].Address().String())
		return nil
	}))
}

// entryPoint is a public entry point of the manager run against the database of a test environment. It runs in a
// transaction that is rolled back, so each entry point sees the same database.
type entryPoint struct {
	name string
	fn   func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error
}

// runEntryPoint runs the entry point in a transaction that is rolled back and returns its error.
func runEntryPoint(t *testing.T, e *branchTestEnv, ep entryPoint) error {
	t.Helper()

	var epErr error
	err := e.update(func(ns walletdb.ReadWriteBucket) error {
		epErr = ep.fn(e, ns)
		return errTestRollback
	})
	require.ErrorIs(t, err, errTestRollback)

	return epErr
}

// openEntryPoint opens a second manager from the database.
var openEntryPoint = entryPoint{"Open", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
	mgr, err := Open(ns, pubPassphrase, &chaincfg.MainNetParams)
	if err == nil {
		mgr.Close()
	}
	return err
}}

// addressEntryPoints returns the entry points that read the row of the given address, or the rows of the given
// account, from the database.
func addressEntryPoints(addr btcutil.Address, account uint32) []entryPoint {
	return []entryPoint{
		{"Address", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			_, err := e.sm.Address(ns, addr)
			return err
		}},
		{"AddrAccount", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			_, err := e.sm.AddrAccount(ns, addr)
			return err
		}},
		{"MarkUsed", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			return e.sm.MarkUsed(ns, addr)
		}},
		{"ForEachAccountAddress", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			return e.sm.ForEachAccountAddress(ns, account, func(ManagedAddress) error { return nil })
		}},
		{"ForEachActiveAddress", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			return e.sm.ForEachActiveAddress(ns, func(btcutil.Address) error { return nil })
		}},
		openEntryPoint,
	}
}

// TestFetchAddressRowErrors stores address rows of every kind the database can hold directly in the database, and
// checks the exact error each public entry point that reads address rows returns for them.
func TestFetchAddressRowErrors(t *testing.T) {
	t.Parallel()

	addrNotFound := &ManagerError{ErrorCode: ErrAddressNotFound, Description: "address not found"}
	imported := &ManagerError{
		ErrorCode: ErrAddressNotFound, Description: "imported addresses are not supported", Err: errImportedAddress,
	}
	unsupported := func(addrType int) *ManagerError {
		return &ManagerError{ErrorCode: ErrDatabase, Description: fmt.Sprintf("unsupported address type '%d'", addrType)}
	}
	malformed := &ManagerError{ErrorCode: ErrDatabase, Description: "malformed serialized address"}
	malformedChained := &ManagerError{ErrorCode: ErrDatabase, Description: "malformed serialized chained address"}

	tests := []struct {
		name string

		// row is the serialized address row stored for the address, or nil to store none.
		row []byte

		// account is the account under which the row is indexed and whose addresses are iterated.
		account uint32

		// want maps an entry point to the error it returns, or nil if it succeeds.
		want map[string]*ManagerError
	}{
		{
			name:    "no row",
			account: DefaultAccountNum,
			want: map[string]*ManagerError{
				"Address": addrNotFound, "AddrAccount": addrNotFound,
			},
		},
		{
			// Address type 1 with the raw data layout <encpubkeylen><encpubkey><encprivkeylen><encprivkey>.
			name:    "imported key",
			row:     rawAddressRow(1, ImportedAddrAccount, 0, 0, hexToBytes("02000000"+"aabb"+"00000000")),
			account: ImportedAddrAccount,
			want: map[string]*ManagerError{
				"Address": imported, "AddrAccount": imported,
			},
		},
		{
			// Address type 2 with the raw data layout
			// <witnessversion><issecretscript><encscripthashlen><encscripthash><encscriptlen><encscript>.
			name: "taproot script",
			row: rawAddressRow(
				2, DefaultAccountNum, 0, 0, hexToBytes("01"+"01"+"02000000"+"aabb"+"02000000"+"ccdd"),
			),
			account: DefaultAccountNum,
			want: map[string]*ManagerError{
				"Address": unsupported(2), "ForEachAccountAddress": unsupported(2),
				"ForEachActiveAddress": unsupported(2),
			},
		},
		{
			name:    "unknown address type",
			row:     rawAddressRow(0xff, DefaultAccountNum, 0, 2, rawChainedData(ExternalBranch, 9)),
			account: DefaultAccountNum,
			want: map[string]*ManagerError{
				"Address": unsupported(255), "ForEachAccountAddress": unsupported(255),
				"ForEachActiveAddress": unsupported(255),
			},
		},
		{
			name:    "malformed row",
			row:     rawAddressRow(0, DefaultAccountNum, 0, 2, nil)[:17],
			account: DefaultAccountNum,
			want: map[string]*ManagerError{
				"Address": malformed, "ForEachAccountAddress": malformed, "ForEachActiveAddress": malformed,
			},
		},
		{
			name:    "truncated chained address",
			row:     rawAddressRow(0, DefaultAccountNum, 0, 2, rawChainedData(ExternalBranch, 9)[:7]),
			account: DefaultAccountNum,
			want: map[string]*ManagerError{
				"Address": malformedChained, "ForEachAccountAddress": malformedChained,
				"ForEachActiveAddress": malformedChained,
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			e := newBranchTestEnv(t, false)
			require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
				_, err := e.sm.NextExternalAddresses(ns, DefaultAccountNum, 2)
				return err
			}))

			// A taproot address the manager never derived, so that nothing about it is cached.
			addr, err := btcutil.NewAddressTaproot(bytes.Repeat([]byte{0x22}, 32), &chaincfg.MainNetParams)
			require.NoError(t, err)
			if test.row != nil {
				addrHash := sha256.Sum256(addr.ScriptAddress())
				require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
					return putRawAddressRow(ns, addrHash[:], test.account, test.row)
				}))
			}

			for _, ep := range addressEntryPoints(addr, test.account) {
				err := runEntryPoint(t, e, ep)
				requireManagerError(t, test.want[ep.name], err, "%s: unexpected error: %v", ep.name, err)
			}
		})
	}
}

// accountEntryPoints returns the entry points that read the row of the default account from the database when it is
// not cached, given addr, a chained address of the account.
func accountEntryPoints(addr btcutil.Address) []entryPoint {
	return append([]entryPoint{
		{"AccountProperties", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			_, err := e.sm.AccountProperties(ns, DefaultAccountNum)
			return err
		}},
		{"NextExternalAddresses", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			_, err := e.sm.NextExternalAddresses(ns, DefaultAccountNum, 1)
			return err
		}},
		{"NextInternalAddresses", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			_, err := e.sm.NextInternalAddresses(ns, DefaultAccountNum, 1)
			return err
		}},
		{"ExtendExternalAddresses", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			return e.sm.ExtendExternalAddresses(ns, DefaultAccountNum, 5)
		}},
		{"LastExternalAddress", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			_, err := e.sm.LastExternalAddress(ns, DefaultAccountNum)
			return err
		}},
		{"RenameAccount", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			return e.sm.RenameAccount(ns, DefaultAccountNum, "renamed")
		}},
		{"DeriveFromKeyPath", func(e *branchTestEnv, ns walletdb.ReadWriteBucket) error {
			_, err := e.sm.DeriveFromKeyPath(ns, DerivationPath{InternalAccount: DefaultAccountNum})
			return err
		}},
	}, addressEntryPoints(addr, DefaultAccountNum)...)
}

// TestFetchAccountRowErrors replaces the row of the default account directly in the database after the manager is
// open, and checks the exact error each public entry point returns, with the account not cached and with the account
// cached before the row was replaced.
func TestFetchAccountRowErrors(t *testing.T) {
	t.Parallel()

	// The entry points that read the account row even when the account is cached.
	readsCachedAccount := map[string]bool{
		"NextExternalAddresses": true, "NextInternalAddresses": true, "ExtendExternalAddresses": true,
		"RenameAccount": true,
	}
	// The entry points that do not read the account row.
	readsNoAccount := map[string]bool{"AddrAccount": true, "MarkUsed": true, "Open": true}

	tests := []struct {
		name string

		// row is the serialized account row stored for the default account, or nil to delete its row.
		row []byte

		// want is the error the entry points that read the row return.
		want *ManagerError

		// wantOpen is the error opening a manager returns.
		wantOpen *ManagerError
	}{
		{
			// Account type 1 with the raw data layout
			// <encpubkeylen><encpubkey><masterkeyfingerprint><nextextidx><nextintidx><namelen><name>
			// <addrschemaexists>, holding an empty public key and the name "test".
			name: "watch-only account",
			row: hexToBytes("01" + "19000000" + "00000000" + "00000000" + "00000000" + "00000000" +
				"04000000" + "74657374" + "00"),
			want: &ManagerError{ErrorCode: ErrDatabase, Description: "unsupported account type '1'"},
			wantOpen: &ManagerError{
				ErrorCode:   ErrUnsupportedAccountType,
				Description: fmt.Sprintf("account 0 of scope %v has unsupported account type 1", KeyScopeBIP0086),
			},
		},
		{
			name: "unknown account type",
			row:  hexToBytes("ff" + "00000000"),
			want: &ManagerError{ErrorCode: ErrDatabase, Description: "unsupported account type '255'"},
			wantOpen: &ManagerError{
				ErrorCode:   ErrUnsupportedAccountType,
				Description: fmt.Sprintf("account 0 of scope %v has unsupported account type 255", KeyScopeBIP0086),
			},
		},
		{
			name: "malformed row",
			row:  hexToBytes("00" + "000000"),
			want: &ManagerError{ErrorCode: ErrDatabase, Description: "malformed serialized account for key 00000000"},
			wantOpen: &ManagerError{
				ErrorCode: ErrDatabase, Description: "malformed serialized account for key 00000000",
			},
		},
		{
			name: "malformed default account",
			row:  hexToBytes("00" + "08000000" + "00000000" + "00000000"),
			want: &ManagerError{
				ErrorCode: ErrDatabase, Description: "malformed serialized bip0044 account for key 00000000",
			},
		},
		{
			name: "no row",
			want: &ManagerError{ErrorCode: ErrAccountNotFound, Description: "account 0 not found"},
		},
	}

	for _, test := range tests {
		for _, cached := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/cached=%v", test.name, cached), func(t *testing.T) {
				t.Parallel()

				// Store two addresses, then reopen so that neither the account nor the addresses are cached.
				e := newBranchTestEnv(t, false)
				require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
					_, err := e.sm.NextExternalAddresses(ns, DefaultAccountNum, 2)
					return err
				}))
				e.reopen()
				if cached {
					require.NoError(t, walletdb.View(e.db, func(tx walletdb.ReadTx) error {
						_, err := e.sm.AccountProperties(tx.ReadBucket(waddrmgrNamespaceKey), DefaultAccountNum)
						return err
					}))
				}

				require.NoError(t, e.update(func(ns walletdb.ReadWriteBucket) error {
					return putRawAccountRow(ns, DefaultAccountNum, test.row)
				}))

				for _, ep := range accountEntryPoints(e.wantAddr(ExternalBranch, 0)) {
					var want *ManagerError
					switch {
					case ep.name == "Open":
						want = test.wantOpen
					case readsNoAccount[ep.name]:
					case !cached || readsCachedAccount[ep.name]:
						want = test.want
					}
					err := runEntryPoint(t, e, ep)
					requireManagerError(t, want, err, "%s: unexpected error: %v", ep.name, err)
				}
			})
		}
	}
}
