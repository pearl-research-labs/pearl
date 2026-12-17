// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"encoding/binary"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcec"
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

// TestExportImportedPrivKey checks that the manager exports a private key that an earlier release imported, with the
// compression that release exported it with, only while it is unlocked and without changing a stored row. It also
// checks that nothing is exported for a chained address, for an address without a row, or for a row that holds a
// public key only, and that a malformed row is an error.
func TestExportImportedPrivKey(t *testing.T) {
	t.Parallel()

	teardown, db, mgr := setupManager(t)
	defer teardown()

	scope := KeyScopeBIP0086
	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		return mgr.Unlock(tx.ReadBucket(waddrmgrNamespaceKey), privPassphrase)
	})
	require.NoError(t, err)

	// putRow stores an imported address row with the passed raw data for the passed taproot output key.
	putRow := func(outputKey, rawData []byte) btcutil.Address {
		err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return putAddress(tx.ReadWriteBucket(waddrmgrNamespaceKey), &scope, outputKey, &dbAddressRow{
				addrType: adtImport,
				account:  ImportedAddrAccount,
				addTime:  uint64(time.Now().Unix()),
				rawData:  rawData,
			})
		})
		require.NoError(t, err)
		addr, err := btcutil.NewAddressTaproot(outputKey, mgr.ChainParams())
		require.NoError(t, err)
		return addr
	}
	outputKey := func(wif *btcutil.WIF) []byte {
		return schnorr.SerializePubKey(txscript.ComputeTaprootKeyNoScript(wif.PrivKey.PubKey()))
	}

	// A compressed and an uncompressed key, each stored with its private key.
	compressed, err := btcutil.DecodeWIF("KwdMAjGmerYanjeui5SHS7JkmpZvVipYvB2LJGU1ZxJwYvP98617")
	require.NoError(t, err)
	privKey, _ := btcec.PrivKeyFromBytes(bytes.Repeat([]byte{2}, 32))
	uncompressed, err := btcutil.NewWIF(privKey, mgr.ChainParams(), false)
	require.NoError(t, err)
	stored := make(map[btcutil.Address]*btcutil.WIF)
	for _, wif := range []*btcutil.WIF{compressed, uncompressed} {
		putTestImportedKey(t, db, mgr, &scope, wif)
		addr, err := btcutil.NewAddressTaproot(outputKey(wif), mgr.ChainParams())
		require.NoError(t, err)
		stored[addr] = wif
	}

	// A key stored with its public key only, and a row that is cut short.
	privKey, _ = btcec.PrivKeyFromBytes(bytes.Repeat([]byte{3}, 32))
	pubOnly, err := btcutil.NewWIF(privKey, mgr.ChainParams(), true)
	require.NoError(t, err)
	encryptedPubKey, err := mgr.CryptoKeyPub().Encrypt(pubOnly.SerializePubKey())
	require.NoError(t, err)
	pubOnlyAddr := putRow(outputKey(pubOnly), serializeImportedAddress(encryptedPubKey, nil))
	malformedAddr := putRow(bytes.Repeat([]byte{7}, 32), serializeImportedAddress(encryptedPubKey, nil)[:10])

	// A chained address, and an address the database has no row for.
	var chainedAddr btcutil.Address
	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		scopedMgr, err := mgr.FetchScopedKeyManager(scope)
		if err != nil {
			return err
		}
		addrs, err := scopedMgr.NextExternalAddresses(tx.ReadWriteBucket(waddrmgrNamespaceKey), DefaultAccountNum, 1)
		if err != nil {
			return err
		}
		chainedAddr = addrs[0].Address()
		return nil
	})
	require.NoError(t, err)
	unknownAddr, err := btcutil.NewAddressTaproot(bytes.Repeat([]byte{9}, 32), mgr.ChainParams())
	require.NoError(t, err)

	export := func(addr btcutil.Address) (*btcutil.WIF, error) {
		var wif *btcutil.WIF
		err := walletdb.View(db, func(tx walletdb.ReadTx) error {
			var err error
			wif, err = mgr.ExportImportedPrivKey(tx.ReadBucket(waddrmgrNamespaceKey), addr)
			return err
		})
		return wif, err
	}

	before := dumpNamespace(t, db)

	for addr, want := range stored {
		got, err := export(addr)
		require.NoError(t, err)
		require.Equal(t, want.PrivKey.Serialize(), got.PrivKey.Serialize())
		require.Equal(t, want.CompressPubKey, got.CompressPubKey)
		require.True(t, got.IsForNet(mgr.ChainParams()))
	}
	for name, addr := range map[string]btcutil.Address{
		"public key only": pubOnlyAddr, "chained": chainedAddr, "unknown": unknownAddr,
	} {
		_, err := export(addr)
		require.True(t, IsError(err, ErrAddressNotFound), "%s: %v", name, err)
	}
	_, err = export(malformedAddr)
	require.True(t, IsError(err, ErrDatabase), "malformed: %v", err)

	// A locked manager exports no key.
	require.NoError(t, mgr.Lock())
	for addr := range stored {
		_, err := export(addr)
		require.True(t, IsError(err, ErrLocked), "locked: %v", err)
	}
	_, err = export(pubOnlyAddr)
	require.True(t, IsError(err, ErrAddressNotFound), "locked, public key only: %v", err)

	require.Equal(t, before, dumpNamespace(t, db))
}
