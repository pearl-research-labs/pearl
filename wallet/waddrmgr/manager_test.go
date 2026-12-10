// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"sync"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/wallet/snacl"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// expectedAddr is an address the test seed derives, with its keys as fixed values.
type expectedAddr struct {
	address        string
	addressHash    []byte
	internal       bool
	pubKey         []byte
	privKey        []byte
	privKeyWIF     string
	derivationInfo DerivationPath
}

// TestCreateOpen tests that Open refuses a namespace with no manager and Create one that already has one.
func TestCreateOpen(t *testing.T) {
	t.Parallel()

	db := emptyDB(t)
	err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		_, err := Open(tx.ReadBucket(waddrmgrNamespaceKey), pubPassphrase, &chaincfg.MainNetParams)
		require.True(t, IsError(err, ErrNoExist), "Open without a namespace: %v", err)

		ns, err := tx.CreateTopLevelBucket(waddrmgrNamespaceKey)
		require.NoError(t, err)

		_, err = Open(ns, pubPassphrase, &chaincfg.MainNetParams)
		require.True(t, IsError(err, ErrNoExist), "Open before Create: %v", err)

		create := func() error {
			return Create(ns, rootKey, pubPassphrase, privPassphrase, &chaincfg.MainNetParams, fastScrypt, time.Time{})
		}
		require.NoError(t, create())
		err = create()
		require.True(t, IsError(err, ErrAlreadyExists), "Create again: %v", err)
		return nil
	})
	require.NoError(t, err)
}

// TestLocking tests that Lock refuses a locked manager, that Unlock with the right passphrase unlocks it, also when
// it is unlocked already, and that Unlock with a wrong passphrase fails and leaves it locked.
func TestLocking(t *testing.T) {
	t.Parallel()

	db, mgr := setupManager(t)
	unlock := func(passphrase []byte) error {
		return walletdb.View(db, func(tx walletdb.ReadTx) error {
			return mgr.Unlock(tx.ReadBucket(waddrmgrNamespaceKey), passphrase)
		})
	}

	require.True(t, mgr.IsLocked())
	err := mgr.Lock()
	require.True(t, IsError(err, ErrLocked), "Lock while locked: %v", err)

	for i := 0; i < 2; i++ {
		require.NoError(t, unlock(privPassphrase))
		require.False(t, mgr.IsLocked())
	}

	err = unlock([]byte("invalidpassphrase"))
	require.True(t, IsError(err, ErrWrongPassphrase), "Unlock with a wrong passphrase: %v", err)
	require.True(t, mgr.IsLocked())
}

// TestChangePassphraseKeyGenFails tests that ChangePassphrase fails with ErrCrypto when no secret key can be
// generated for the new passphrase. It does not run in parallel, since it replaces the package's key generator,
// which Create uses too.
func TestChangePassphraseKeyGenFails(t *testing.T) {
	db, mgr := setupManager(t)

	oldKeyGen := SetSecretKeyGen(func(*[]byte, *ScryptOptions) (*snacl.SecretKey, error) {
		return nil, snacl.ErrDecryptFailed
	})
	t.Cleanup(func() { SetSecretKeyGen(oldKeyGen) })

	err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		return mgr.ChangePassphrase(ns, privPassphrase, privPassphrase2, fastScrypt)
	})
	require.True(t, IsError(err, ErrCrypto), "ChangePassphrase: %v", err)
}

// TestNewAccountErrors tests the errors NewAccount returns for a locked manager and for names it does not accept.
func TestNewAccountErrors(t *testing.T) {
	t.Parallel()

	db, mgr := setupManager(t)
	sm := mgr.ScopedKeyManager()
	newAccount := func(name string) error {
		return walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			_, err := sm.NewAccount(tx.ReadWriteBucket(waddrmgrNamespaceKey), name)
			return err
		})
	}

	err := newAccount("test")
	require.True(t, IsError(err, ErrLocked), "NewAccount while locked: %v", err)

	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error { return mgr.Unlock(ns, privPassphrase) })
	require.NoError(t, newAccount("test"))

	tests := []struct {
		name    string
		account string
		want    ErrorCode
	}{
		{"duplicate name", "test", ErrDuplicateAccount},
		{"empty name", "", ErrInvalidAccount},
		{"reserved name", ImportedAddrAccountName, ErrInvalidAccount},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := newAccount(tc.account)
			require.True(t, IsError(err, tc.want), "NewAccount(%q): got %v, want %v", tc.account, err, tc.want)
		})
	}
}

// TestOpenOtherVersion tests that a manager stored with a version other than the latest does not open.
func TestOpenOtherVersion(t *testing.T) {
	t.Parallel()

	for _, version := range []uint32{LatestMgrVersion - 1, LatestMgrVersion + 1} {
		db := createManagerDB(t)
		updateNS(t, db, func(ns walletdb.ReadWriteBucket) error { return putManagerVersion(ns, version) })

		_, err := openManager(t, db)
		require.True(t, IsError(err, ErrUpgrade), "version %d: %v", version, err)
	}
}

// TestTaprootPubKeyDerivation tests that the manager derives the BIP0086 test vector addresses through
// DeriveFromKeyPath, NextExternalAddresses, LastExternalAddress and NextInternalAddresses, and that each can be marked
// used.
func TestTaprootPubKeyDerivation(t *testing.T) {
	t.Parallel()

	// From: https://github.com/bitcoin/bips/blob/master/bip-0086.mediawiki
	// Using zprv format to match our Taproot-only wallet configuration
	rootKey, err := hdkeychain.NewKeyFromString(
		"zprvAWgYBBk7JR8Gjrh4UJQ2uJdG1r3WNRRfURiABBE3RvMXYSrRJL62Xuez" +
			"vGdPvG6GFBZduosCc1YP5wixPox7zhZLfiUm8aunE96BBa4Kei5",
	)
	require.NoError(t, err)

	db := emptyDB(t)

	var mgr *Manager
	err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns, err := tx.CreateTopLevelBucket(waddrmgrNamespaceKey)
		if err != nil {
			return err
		}
		err = Create(ns, rootKey, pubPassphrase, privPassphrase, &chaincfg.MainNetParams, fastScrypt, time.Time{})
		if err != nil {
			return err
		}
		mgr, err = Open(ns, pubPassphrase, &chaincfg.MainNetParams)
		if err != nil {
			return err
		}
		return mgr.Unlock(ns, privPassphrase)
	})
	require.NoError(t, err)
	t.Cleanup(mgr.Close)

	scopedMgr := mgr.ScopedKeyManager()
	path := func(branch uint32) DerivationPath {
		return DerivationPath{Account: hdkeychain.HardenedKeyStart, Branch: branch}
	}
	firstOf := func(addrs []ManagedAddress, err error) (ManagedAddress, error) {
		if err != nil {
			return nil, err
		}
		return addrs[0], nil
	}

	const (
		expectedExternal = "prl1pr6yuq8u2r95wjzzgpdy8cpnncpl7l8zgy6x5q0367pnc53s2famqg7pt74"
		expectedInternal = "prl1puwagcza86exfh3cx6ur08wq7njc32e66ep0zje7le6c7cak8lqeq655gqa"
	)
	tests := []struct {
		name   string
		derive func(ns walletdb.ReadWriteBucket) (ManagedAddress, error)
		want   string
	}{
		{"DeriveFromKeyPath external", func(ns walletdb.ReadWriteBucket) (ManagedAddress, error) {
			return scopedMgr.DeriveFromKeyPath(ns, path(ExternalBranch))
		}, expectedExternal},
		{"NextExternalAddresses", func(ns walletdb.ReadWriteBucket) (ManagedAddress, error) {
			return firstOf(scopedMgr.NextExternalAddresses(ns, 0, 1))
		}, expectedExternal},
		{"LastExternalAddress", func(ns walletdb.ReadWriteBucket) (ManagedAddress, error) {
			return scopedMgr.LastExternalAddress(ns, 0)
		}, expectedExternal},
		{"DeriveFromKeyPath internal", func(ns walletdb.ReadWriteBucket) (ManagedAddress, error) {
			return scopedMgr.DeriveFromKeyPath(ns, path(InternalBranch))
		}, expectedInternal},
		{"NextInternalAddresses", func(ns walletdb.ReadWriteBucket) (ManagedAddress, error) {
			return firstOf(scopedMgr.NextInternalAddresses(ns, 0, 1))
		}, expectedInternal},
	}

	// The cases run in order: LastExternalAddress returns the address NextExternalAddresses created.
	for _, tc := range tests {
		var address ManagedAddress
		updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
			var err error
			address, err = tc.derive(ns)
			return err
		})
		require.Equal(t, tc.want, address.Address().String(), tc.name)

		updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
			require.NoError(t, scopedMgr.MarkUsed(ns, address.Address()))
			require.True(t, address.Used(ns), tc.name)
			return nil
		})
	}
}

// TestManagedAddressValidation tests that Validate refuses an address whose public key or address does not match its
// private key.
func TestManagedAddressValidation(t *testing.T) {
	t.Parallel()

	db, mgr := setupManager(t)
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error { return mgr.Unlock(ns, privPassphrase) })

	tests := []struct {
		name        string
		mutator     func(t *testing.T, addr *managedAddress)
		expectedErr error
	}{
		{
			// Swap out the public key with some other random public key.
			name: "derive diff pubkey",
			mutator: func(t *testing.T, addr *managedAddress) {
				newPriv, err := btcec.NewPrivateKey()
				require.NoError(t, err)
				addr.pubKey = newPriv.PubKey()
			},
			expectedErr: ErrPubKeyMismatch,
		},
		{
			// Swap out the address with another Taproot address that does not match the public key, as a bitflip
			// during the address generation would.
			name: "addr bitflip",
			mutator: func(t *testing.T, addr *managedAddress) {
				tapKeyBytes := schnorr.SerializePubKey(txscript.ComputeTaprootKeyNoScript(addr.pubKey))
				tapKeyBytes[len(tapKeyBytes)-1] ^= 0x01

				var err error
				addr.address, err = btcutil.NewAddressTaproot(tapKeyBytes, &chaincfg.MainNetParams)
				require.NoError(t, err)
			},
			expectedErr: ErrAddrMismatch,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var addr *managedAddress
			updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
				addrs, err := mgr.ScopedKeyManager().NextExternalAddresses(ns, 0, 1)
				if err != nil {
					return err
				}
				addr = addrs[0].(*managedAddress)
				return nil
			})

			privKey, err := addr.PrivKey()
			require.NoError(t, err)

			tc.mutator(t, addr)

			var msg [32]byte
			require.ErrorIs(t, addr.Validate(msg, privKey), tc.expectedErr)
		})
	}
}

// TestPrivKeyCreatedWhileLocked tests that an address created while the manager is locked has no private key until
// the manager is unlocked, then yields the expected one, loses it again on Lock, and gets it back on the next Unlock.
func TestPrivKeyCreatedWhileLocked(t *testing.T) {
	t.Parallel()

	db, mgr := setupManager(t)

	scopedMgr := mgr.ScopedKeyManager()

	var addr *managedAddress
	err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		addrs, err := scopedMgr.NextExternalAddresses(ns, DefaultAccountNum, 1)
		if err != nil {
			return err
		}
		addr = addrs[0].(*managedAddress)
		return nil
	})
	require.NoError(t, err)

	want := expectedExternalAddrs[0]
	require.Equal(t, want.address, addr.Address().String())

	unlock := func() {
		err := walletdb.View(db, func(tx walletdb.ReadTx) error {
			return mgr.Unlock(tx.ReadBucket(waddrmgrNamespaceKey), privPassphrase)
		})
		require.NoError(t, err)
	}
	requireLocked := func() {
		_, err := addr.PrivKey()
		require.True(t, IsError(err, ErrLocked), "PrivKey: got %v, want ErrLocked", err)
		_, err = addr.ExportPrivKey()
		require.True(t, IsError(err, ErrLocked), "ExportPrivKey: got %v, want ErrLocked", err)
	}
	requirePrivKey := func() {
		privKey, err := addr.PrivKey()
		require.NoError(t, err)
		require.Equal(t, want.privKey, privKey.Serialize())
		wif, err := addr.ExportPrivKey()
		require.NoError(t, err)
		require.Equal(t, want.privKeyWIF, wif.String())
	}

	requireLocked()
	unlock()
	requirePrivKey()
	require.NoError(t, mgr.Lock())
	requireLocked()
	unlock()
	requirePrivKey()

	// A private key that does not match the address's public key is refused.
	otherKey, err := btcec.NewPrivateKey()
	require.NoError(t, err)
	addr.pubKey = otherKey.PubKey()
	_, err = addr.PrivKey()
	require.ErrorIs(t, err, ErrPubKeyMismatch)
}

// TestLockUnlockRace verifies there is no data race between Manager.Lock()
// and concurrent ScopedKeyManager.NextExternalAddresses calls.
func TestLockUnlockRace(t *testing.T) {
	db, mgr := setupManager(t)

	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		return mgr.Unlock(ns, privPassphrase)
	})
	require.NoError(t, err)

	scopedMgr := mgr.ScopedKeyManager()

	const iterations = 50

	var wg sync.WaitGroup
	wg.Add(2)

	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			_ = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
				ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
				_, err := scopedMgr.NextExternalAddresses(
					ns, 0, 1,
				)
				return err
			})
		}
	}()

	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			_ = mgr.Lock()

			_ = walletdb.View(db, func(tx walletdb.ReadTx) error {
				ns := tx.ReadBucket(waddrmgrNamespaceKey)
				return mgr.Unlock(ns, privPassphrase)
			})
		}
	}()

	wg.Wait()
}

// requireZeroCryptoKey checks that key is all zeros: what it encrypts, the all-zero key decrypts.
func requireZeroCryptoKey(t *testing.T, key interface{ Encrypt([]byte) ([]byte, error) }) {
	t.Helper()

	ct, err := key.Encrypt([]byte("probe"))
	require.NoError(t, err)
	var zeroKey snacl.CryptoKey
	_, err = zeroKey.Decrypt(ct)
	require.NoError(t, err, "the crypto key is not zero")
}

// TestCryptoKeysZeroed tests that Lock zeroes the crypto private key and keeps the crypto public key, that Unlock
// restores the crypto private key, and that Close zeroes both, whether the manager is locked or unlocked when closed.
func TestCryptoKeysZeroed(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string

		// lockBeforeClose is whether the manager is locked again before Close.
		lockBeforeClose bool
	}{
		{name: "closed while unlocked"},
		{name: "closed while locked", lockBeforeClose: true},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			db, mgr := setupManager(t)

			unlock := func() {
				t.Helper()
				err := walletdb.View(db, func(tx walletdb.ReadTx) error {
					return mgr.Unlock(tx.ReadBucket(waddrmgrNamespaceKey), privPassphrase)
				})
				require.NoError(t, err)
			}

			msg := []byte("secret")
			unlock()
			privCT, err := mgr.cryptoKeyPriv.Encrypt(msg)
			require.NoError(t, err)
			pubCT, err := mgr.cryptoKeyPub.Encrypt(msg)
			require.NoError(t, err)
			var zeroKey snacl.CryptoKey
			_, err = zeroKey.Decrypt(privCT)
			require.ErrorIs(t, err, snacl.ErrDecryptFailed)
			_, err = zeroKey.Decrypt(pubCT)
			require.ErrorIs(t, err, snacl.ErrDecryptFailed)

			require.NoError(t, mgr.Lock())
			requireZeroCryptoKey(t, mgr.cryptoKeyPriv)
			_, err = mgr.cryptoKeyPriv.Decrypt(privCT)
			require.ErrorIs(t, err, snacl.ErrDecryptFailed)
			got, err := mgr.cryptoKeyPub.Decrypt(pubCT)
			require.NoError(t, err)
			require.Equal(t, msg, got)

			unlock()
			got, err = mgr.cryptoKeyPriv.Decrypt(privCT)
			require.NoError(t, err)
			require.Equal(t, msg, got)

			if test.lockBeforeClose {
				require.NoError(t, mgr.Lock())
			}
			mgr.Close()
			requireZeroCryptoKey(t, mgr.cryptoKeyPriv)
			requireZeroCryptoKey(t, mgr.cryptoKeyPub)
		})
	}
}

// TestCreateNilRootKey tests that Create rejects a nil root key.
func TestCreateNilRootKey(t *testing.T) {
	t.Parallel()

	db := emptyDB(t)

	err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns, err := tx.CreateTopLevelBucket(waddrmgrNamespaceKey)
		if err != nil {
			return err
		}
		return Create(
			ns, nil, pubPassphrase, privPassphrase, &chaincfg.MainNetParams, fastScrypt, time.Time{},
		)
	})
	require.True(t, IsError(err, ErrKeyChain), "unexpected error: %v", err)
}

// TestOpenWatchOnlyFlag tests that a manager whose stored watching-only flag byte is set fails to open with
// ErrWatchingOnly, and that a manager whose flag is clear opens and can be unlocked and locked.
func TestOpenWatchOnlyFlag(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name          string
		flag          []byte
		wantWatchOnly bool
	}{
		{
			name:          "flag clear",
			flag:          []byte{0x00},
			wantWatchOnly: false,
		},
		{
			name:          "flag set",
			flag:          []byte{0x01},
			wantWatchOnly: true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			db, _ := setupManager(t)

			// Store the raw flag byte and open the manager again.
			var mgr *Manager
			err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
				ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

				mainBucket := ns.NestedReadWriteBucket(mainBucketName)
				if err := mainBucket.Put(watchingOnlyName, test.flag); err != nil {
					return err
				}

				var err error
				mgr, err = Open(ns, pubPassphrase, &chaincfg.MainNetParams)
				return err
			})
			if test.wantWatchOnly {
				require.True(t, IsError(err, ErrWatchingOnly), "Open: unexpected error: %v", err)
				require.Nil(t, mgr)
				return
			}
			require.NoError(t, err)
			defer mgr.Close()

			err = walletdb.View(db, func(tx walletdb.ReadTx) error {
				ns := tx.ReadBucket(waddrmgrNamespaceKey)
				return mgr.Unlock(ns, privPassphrase)
			})
			require.NoError(t, err)
			require.False(t, mgr.IsLocked())
			require.NoError(t, mgr.Lock())
		})
	}
}

// TestLoadAccountWithoutPrivKey tests that an account row of the default type that holds no encrypted private key
// cannot be loaded, whether the manager is locked or unlocked.
func TestLoadAccountWithoutPrivKey(t *testing.T) {
	t.Parallel()

	db, _ := setupManager(t)

	// Rewrite the default account row without its encrypted private key.
	err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

		row, err := fetchAccountInfo(ns, &KeyScopeBIP0086, DefaultAccountNum)
		if err != nil {
			return err
		}
		return putDefaultAccountInfo(
			ns, &KeyScopeBIP0086, DefaultAccountNum, row.pubKeyEncrypted, nil, row.nextExternalIndex,
			row.nextInternalIndex, row.name,
		)
	})
	require.NoError(t, err)

	err = walletdb.View(db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)

		mgr, err := Open(ns, pubPassphrase, &chaincfg.MainNetParams)
		if err != nil {
			return err
		}
		defer mgr.Close()
		scopedMgr := mgr.ScopedKeyManager()

		_, err = scopedMgr.AccountProperties(ns, DefaultAccountNum)
		require.True(t, IsError(err, ErrDatabase), "locked: unexpected error: %v", err)
		require.ErrorContains(t, err, "account 0 has no private key")

		require.NoError(t, mgr.Unlock(ns, privPassphrase))
		_, err = scopedMgr.AccountProperties(ns, DefaultAccountNum)
		require.True(t, IsError(err, ErrDatabase), "unlocked: unexpected error: %v", err)
		require.ErrorContains(t, err, "account 0 has no private key")
		return nil
	})
	require.NoError(t, err)
}

// TestOpenUnsupportedAddressType tests that opening a manager fails with ErrUnsupportedAddressType when the address
// index of the imported account holds an address row of a type other than a chained or an imported one.
func TestOpenUnsupportedAddressType(t *testing.T) {
	t.Parallel()

	// Every row starts with <addrType><account><addTime><syncStatus><rdlen>, for the imported account.
	const rowHeader = "ffffff7f" + "0000000000000000" + "00"

	tests := []struct {
		name string

		// row is the serialized address row: <addrType><account><addTime><syncStatus><rdlen><rawdata>.
		row []byte

		// wantType is the address type the error reports, or empty if the manager is expected to open.
		wantType string
	}{
		{
			// Address type 1 with the raw data layout <encpubkeylen><encpubkey><encprivkeylen><encprivkey>.
			name: "imported key",
			row:  hexToBytes("01" + rowHeader + "0a000000" + "02000000" + "aabb" + "00000000"),
		},
		{
			// Address type 2 with the raw data layout
			// <witnessversion><issecretscript><encscripthashlen><encscripthash><encscriptlen><encscript>.
			name: "taproot script",
			row: hexToBytes("02" + rowHeader + "0e000000" + "01" + "01" + "02000000" + "aabb" +
				"02000000" + "ccdd"),
			wantType: "2",
		},
		{
			name:     "unknown address type",
			row:      hexToBytes("ff" + rowHeader + "00000000"),
			wantType: "255",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			db, _ := setupManager(t)

			// Write the raw row and index it under the imported account.
			addrHash := bytes.Repeat([]byte{0x11}, 32)
			err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
				ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)

				scopedBucket, err := fetchWriteScopeBucket(ns, &KeyScopeBIP0086)
				if err != nil {
					return err
				}
				addrBucket := scopedBucket.NestedReadWriteBucket(addrBucketName)
				if err := addrBucket.Put(addrHash, test.row); err != nil {
					return err
				}
				return putAddrAccountIndex(ns, &KeyScopeBIP0086, ImportedAddrAccount, addrHash)
			})
			require.NoError(t, err)

			var mgr *Manager
			err = walletdb.View(db, func(tx walletdb.ReadTx) error {
				ns := tx.ReadBucket(waddrmgrNamespaceKey)
				var err error
				mgr, err = Open(ns, pubPassphrase, &chaincfg.MainNetParams)
				return err
			})
			if test.wantType == "" {
				require.NoError(t, err)
				mgr.Close()
				return
			}
			require.True(t, IsError(err, ErrUnsupportedAddressType), "unexpected error: %v", err)
			require.ErrorContains(t, err, "in the imported account of scope m/86'")
			require.ErrorContains(t, err, "unsupported address type "+test.wantType)
		})
	}
}

// TestAccountPathsAndProperties checks the derivation paths of the addresses of the default account and of a second
// account, and the properties of both accounts, as the manager that derived them returns them and after a reopen.
func TestAccountPathsAndProperties(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name               string
		external, internal uint32
	}{
		{name: defaultAccountName, external: 3, internal: 2},
		{name: "second", external: 2, internal: 1},
	}

	db := createManagerDB(t)
	mgr, err := openManager(t, db)
	require.NoError(t, err)

	// addrs holds, for each account in tests, its external addresses followed by its internal ones.
	addrs := make([][]ManagedAddress, len(tests))
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
		require.NoError(t, mgr.Unlock(ns, privPassphrase))
		sm := mgr.ScopedKeyManager()
		for account, test := range tests {
			if account != DefaultAccountNum {
				num, err := sm.NewAccount(ns, test.name)
				require.NoError(t, err)
				require.Equal(t, uint32(account), num)
			}
			ext, err := sm.NextExternalAddresses(ns, uint32(account), test.external)
			require.NoError(t, err)
			in, err := sm.NextInternalAddresses(ns, uint32(account), test.internal)
			require.NoError(t, err)
			addrs[account] = append(ext, in...)
		}
		return nil
	})

	check := func(mgr *Manager, stage string) {
		sm := mgr.ScopedKeyManager()
		err := walletdb.View(db, func(tx walletdb.ReadTx) error {
			ns := tx.ReadBucket(waddrmgrNamespaceKey)
			for account, test := range tests {
				props, err := sm.AccountProperties(ns, uint32(account))
				require.NoError(t, err, stage)
				require.Equal(t, &AccountProperties{
					AccountNumber:    uint32(account),
					AccountName:      test.name,
					ExternalKeyCount: test.external,
					InternalKeyCount: test.internal,
					KeyScope:         KeyScopeBIP0086,
				}, props, stage)

				for i, derived := range addrs[account] {
					want := DerivationPath{
						InternalAccount: uint32(account),
						Account:         hdkeychain.HardenedKeyStart + uint32(account),
						Branch:          ExternalBranch,
						Index:           uint32(i),
					}
					if uint32(i) >= test.external {
						want.Branch, want.Index = InternalBranch, uint32(i)-test.external
					}
					ma, err := sm.Address(ns, derived.Address())
					require.NoError(t, err, stage)
					for _, a := range []ManagedAddress{derived, ma} {
						scope, path := a.DerivationInfo()
						require.Equal(t, KeyScopeBIP0086, scope, stage)
						require.Equal(t, want, path, "%s: account %d address %d", stage, account, i)
					}
				}
			}
			return nil
		})
		require.NoError(t, err)
	}

	check(mgr, "before reopen")
	mgr.Close()

	reopened, err := openManager(t, db)
	require.NoError(t, err)
	defer reopened.Close()
	check(reopened, "after reopen")
}
