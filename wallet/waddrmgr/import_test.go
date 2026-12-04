// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"encoding/binary"
	"strings"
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

// TestDeserializeImportedAddress ensures imported address rows, as written by releases that could import keys, still
// parse, with and without a private key.
func TestDeserializeImportedAddress(t *testing.T) {
	t.Parallel()

	// Every row starts with <addrType><account><addTime><syncStatus>, for an imported key in the imported account.
	const rowHeader = "01" + "ffffff7f" + "f1a2536900000000" + "00"

	// An encrypted compressed public key takes 73 bytes and an encrypted private key 72 bytes.
	encPubKey := strings.Repeat("a1", 73)
	encPrivKey := strings.Repeat("b2", 72)

	tests := []struct {
		name string

		// row is the serialized address row: <addrType><account><addTime><syncStatus><rdlen><rawdata>, where the raw
		// data is <encpubkeylen><encpubkey><encprivkeylen><encprivkey>.
		row []byte

		wantPubKey  []byte
		wantPrivKey []byte
		wantErr     bool
	}{
		{
			name:        "public and private key",
			row:         hexToBytes(rowHeader + "99000000" + "49000000" + encPubKey + "48000000" + encPrivKey),
			wantPubKey:  hexToBytes(encPubKey),
			wantPrivKey: hexToBytes(encPrivKey),
		},
		{
			name:        "public key only",
			row:         hexToBytes(rowHeader + "51000000" + "49000000" + encPubKey + "00000000"),
			wantPubKey:  hexToBytes(encPubKey),
			wantPrivKey: []byte{},
		},
		{
			name:    "truncated",
			row:     hexToBytes(rowHeader + "07000000" + "49000000" + "a1a1a1"),
			wantErr: true,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			addrRow, err := deserializeAddressRow(test.row)
			require.NoError(t, err)
			require.Equal(t, adtImport, addrRow.addrType)
			require.Equal(t, uint32(ImportedAddrAccount), addrRow.account)
			require.Equal(t, uint64(0x6953a2f1), addrRow.addTime)
			require.Equal(t, ssNone, addrRow.syncStatus)

			row, err := deserializeImportedAddress(addrRow)
			if test.wantErr {
				require.True(t, IsError(err, ErrDatabase), "unexpected error: %v", err)
				return
			}
			require.NoError(t, err)
			require.Equal(t, test.wantPubKey, row.encryptedPubKey)
			require.Equal(t, test.wantPrivKey, row.encryptedPrivKey)

			// The serializer the tests store imported keys with writes the same raw data.
			require.Equal(t, addrRow.rawData, serializeImportedAddress(row.encryptedPubKey, row.encryptedPrivKey))
		})
	}
}

// TestImportedAccountIsNotWatchOnly checks that the imported account does not report as watch-only, whether the manager
// is locked or unlocked. The wallet signs the inputs of accounts that are not watch-only, and imported addresses carry
// their own private keys.
func TestImportedAccountIsNotWatchOnly(t *testing.T) {
	t.Parallel()

	teardown, db, mgr := setupManager(t)
	defer teardown()

	check := func(ns walletdb.ReadBucket) {
		watchOnly, err := mgr.IsWatchOnlyAccount(ns, KeyScopeBIP0086, ImportedAddrAccount)
		require.NoError(t, err)
		require.False(t, watchOnly)
	}

	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		check(ns)

		if err := mgr.Unlock(ns, privPassphrase); err != nil {
			return err
		}
		check(ns)

		return nil
	})
	require.NoError(t, err)
}
