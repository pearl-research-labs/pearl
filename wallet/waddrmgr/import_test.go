// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"encoding/binary"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// serializeImportedAddress returns the serialization of the raw data field for
// an imported address.
func serializeImportedAddress(encryptedPubKey, encryptedPrivKey []byte) []byte {
	// The serialized imported address raw data format is:
	//   <encpubkeylen><encpubkey><encprivkeylen><encprivkey>
	//
	// 4 bytes encrypted pubkey len + encrypted pubkey + 4 bytes encrypted
	// privkey len + encrypted privkey
	pubLen := uint32(len(encryptedPubKey))
	privLen := uint32(len(encryptedPrivKey))
	rawData := make([]byte, 8+pubLen+privLen)
	binary.LittleEndian.PutUint32(rawData[0:4], pubLen)
	copy(rawData[4:4+pubLen], encryptedPubKey)
	offset := 4 + pubLen
	binary.LittleEndian.PutUint32(rawData[offset:offset+4], privLen)
	offset += 4
	copy(rawData[offset:offset+privLen], encryptedPrivKey)
	return rawData
}

// putTestImportedKey stores the passed private key in the imported account of the passed scope. It writes the address
// row the way releases that could import private keys did: the serialized public key encrypted with the public crypto
// key and the private key encrypted with the private crypto key. The manager must be unlocked.
func putTestImportedKey(t *testing.T, db walletdb.DB, mgr *Manager, scope *KeyScope, wif *btcutil.WIF) {
	t.Helper()

	require.False(t, mgr.IsLocked(), "the manager must be unlocked to encrypt the private key")

	encryptedPubKey, err := mgr.CryptoKeyPub().Encrypt(wif.SerializePubKey())
	require.NoError(t, err)

	encryptedPrivKey, err := mgr.CryptoKeyPriv().Encrypt(wif.PrivKey.Serialize())
	require.NoError(t, err)

	// The address is identified by its taproot output key.
	tapKey := txscript.ComputeTaprootKeyNoScript(wif.PrivKey.PubKey())
	addressID := schnorr.SerializePubKey(tapKey)

	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		return putAddress(ns, scope, addressID, &dbAddressRow{
			addrType:   adtImport,
			account:    ImportedAddrAccount,
			addTime:    uint64(time.Now().Unix()),
			syncStatus: ssNone,
			rawData:    serializeImportedAddress(encryptedPubKey, encryptedPrivKey),
		})
	})
	require.NoError(t, err)
}

// dumpNamespace returns every key/value pair under the waddrmgr namespace of db, keyed by bucket path and key.
func dumpNamespace(t *testing.T, db walletdb.DB) map[string][]byte {
	t.Helper()

	rows := make(map[string][]byte)
	var walk func(path string, b walletdb.ReadBucket) error
	walk = func(path string, b walletdb.ReadBucket) error {
		return b.ForEach(func(k, v []byte) error {
			if v == nil {
				return walk(path+"/"+string(k), b.NestedReadBucket(k))
			}
			rows[path+"/"+string(k)] = append([]byte(nil), v...)
			return nil
		})
	}
	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		return walk("", tx.ReadBucket(waddrmgrNamespaceKey))
	})
	require.NoError(t, err)
	return rows
}

// TestImportedKeysIgnored checks that a manager whose database holds an imported key, stored the way releases that
// could import keys stored it, opens and treats the imported address and the imported account as unknown, keeps the
// name and number of the imported account reserved, and leaves every stored row as it was.
func TestImportedKeysIgnored(t *testing.T) {
	t.Parallel()

	teardown, db, mgr := setupManager(t)
	defer teardown()

	scope := KeyScopeBIP0086
	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		return mgr.Unlock(tx.ReadBucket(waddrmgrNamespaceKey), privPassphrase)
	})
	require.NoError(t, err)

	wif, err := btcutil.DecodeWIF("KwdMAjGmerYanjeui5SHS7JkmpZvVipYvB2LJGU1ZxJwYvP98617")
	require.NoError(t, err)
	putTestImportedKey(t, db, mgr, &scope, wif)
	tapKey := txscript.ComputeTaprootKeyNoScript(wif.PrivKey.PubKey())
	addr, err := btcutil.NewAddressTaproot(schnorr.SerializePubKey(tapKey), mgr.ChainParams())
	require.NoError(t, err)

	scopedMgr, err := mgr.FetchScopedKeyManager(scope)
	require.NoError(t, err)

	before := dumpNamespace(t, db)

	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

		// The address is unknown.
		_, err := mgr.Address(ns, addr)
		require.True(t, IsError(err, ErrAddressNotFound), "Address: %v", err)
		_, err = scopedMgr.Address(ns, addr)
		require.True(t, IsError(err, ErrAddressNotFound), "scoped Address: %v", err)
		_, _, err = mgr.AddrAccount(ns, addr)
		require.True(t, IsError(err, ErrAddressNotFound), "AddrAccount: %v", err)
		_, err = scopedMgr.AddrAccount(ns, addr)
		require.True(t, IsError(err, ErrAddressNotFound), "scoped AddrAccount: %v", err)
		err = mgr.MarkUsed(ns, addr)
		require.True(t, IsError(err, ErrAddressNotFound), "MarkUsed: %v", err)

		// The address iterators skip it.
		require.NoError(t, mgr.ForEachActiveAddress(ns, func(a btcutil.Address) error {
			require.NotEqual(t, addr.String(), a.String())
			return nil
		}))
		require.NoError(t, mgr.ForEachRelevantActiveAddress(ns, func(a btcutil.Address) error {
			require.NotEqual(t, addr.String(), a.String())
			return nil
		}))
		require.NoError(t, mgr.ForEachAccountAddress(ns, ImportedAddrAccount, func(ManagedAddress) error {
			t.Fatal("ForEachAccountAddress returned an address of the imported account")
			return nil
		}))

		// The imported account is unknown.
		var accounts []uint32
		require.NoError(t, scopedMgr.ForEachAccount(ns, func(a uint32) error {
			accounts = append(accounts, a)
			return nil
		}))
		require.Equal(t, []uint32{DefaultAccountNum}, accounts)
		_, err = scopedMgr.LookupAccount(ns, ImportedAddrAccountName)
		require.True(t, IsError(err, ErrAccountNotFound), "LookupAccount: %v", err)
		_, err = scopedMgr.AccountName(ns, ImportedAddrAccount)
		require.True(t, IsError(err, ErrAccountNotFound), "AccountName: %v", err)
		_, err = scopedMgr.AccountProperties(ns, ImportedAddrAccount)
		require.True(t, IsError(err, ErrAccountNotFound), "AccountProperties: %v", err)
		_, err = mgr.IsWatchOnlyAccount(ns, scope, ImportedAddrAccount)
		require.True(t, IsError(err, ErrAccountNotFound), "IsWatchOnlyAccount: %v", err)
		_, err = scopedMgr.NextExternalAddresses(ns, ImportedAddrAccount, 1)
		require.Error(t, err)

		// The name and number stay reserved, because the imported account row stays on disk.
		_, err = scopedMgr.NewAccount(ns, ImportedAddrAccountName)
		require.True(t, IsError(err, ErrInvalidAccount), "NewAccount: %v", err)
		err = scopedMgr.RenameAccount(ns, ImportedAddrAccount, "other")
		require.True(t, IsError(err, ErrInvalidAccount), "RenameAccount: %v", err)
		err = scopedMgr.RenameAccount(ns, DefaultAccountNum, ImportedAddrAccountName)
		require.True(t, IsError(err, ErrDuplicateAccount), "RenameAccount to imported: %v", err)

		// The manager opens again and counts the imported key for its warning.
		numImported, err := checkImportedAddressTypes(ns, &scope)
		require.NoError(t, err)
		require.Equal(t, 1, numImported)
		_, err = Open(ns, pubPassphrase, mgr.ChainParams())
		return err
	})
	require.NoError(t, err)

	require.Equal(t, before, dumpNamespace(t, db))
}
