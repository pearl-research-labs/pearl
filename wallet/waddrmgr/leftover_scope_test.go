// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"bytes"
	"encoding/hex"
	"fmt"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/btcsuite/btclog"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// legacyScope returns the purpose-222 key scope that releases v1.1.5 through v1.5.3 created next to the BIP0086 scope.
func legacyScope() KeyScope {
	return KeyScope{Purpose: 222, Coin: KeyScopeBIP0086.Coin}
}

// legacySchema is the address schema those releases stored for the purpose-222 scope.
var legacySchema = ScopeAddrSchema{ExternalAddrType: TaprootPubKey, InternalAddrType: TaprootPubKey}

// addLegacyScope stores the purpose-222 scope in the manager's namespace the way those releases stored each of their
// scopes on creation: the address schema in the root scope-schema bucket, the scope bucket with its sub-buckets, the
// last account in its meta bucket, its encrypted coin type keys, and the rows and index entries of its default and
// imported accounts. The manager must be unlocked.
func addLegacyScope(t *testing.T, db walletdb.DB, mgr *Manager) {
	t.Helper()

	scope := legacyScope()
	err := walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		ns := tx.ReadWriteBucket(waddrmgrNamespaceKey)
		scopeKey := scopeToBytes(&scope)
		err := ns.NestedReadWriteBucket(scopeSchemaBucketName).Put(scopeKey[:], scopeSchemaToBytes(&legacySchema))
		if err != nil {
			return err
		}
		if err := createScopedManagerNS(ns.NestedReadWriteBucket(scopeBucketName), &scope); err != nil {
			return err
		}
		if err := putLastAccount(ns, &scope, DefaultAccountNum); err != nil {
			return err
		}
		return createManagerKeyScope(ns, scope, rootKey, mgr.CryptoKeyPub(), mgr.CryptoKeyPriv())
	})
	require.NoError(t, err)
}

// legacyScopedManager returns a scoped manager of the purpose-222 scope, as the releases that loaded the scope built
// it, so that a test can write accounts and addresses to the scope the way those releases did.
func legacyScopedManager(mgr *Manager) *ScopedKeyManager {
	return &ScopedKeyManager{
		scope:       legacyScope(),
		addrSchema:  legacySchema,
		rootManager: mgr,
		addrs:       make(map[addrKey]ManagedAddress),
		acctInfo:    make(map[uint32]*accountInfo),
	}
}

// scopeBucketCounts returns the number of entries in each sub-bucket of the passed scope's bucket.
func scopeBucketCounts(t *testing.T, db walletdb.DB, scope KeyScope) map[string]int {
	t.Helper()

	counts := make(map[string]int)
	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		scopeKey := scopeToBytes(&scope)
		b := tx.ReadBucket(waddrmgrNamespaceKey).NestedReadBucket(scopeBucketName).NestedReadBucket(scopeKey[:])
		require.NotNil(t, b)
		return b.ForEach(func(k, v []byte) error {
			if v != nil {
				return nil
			}
			n := 0
			err := b.NestedReadBucket(k).ForEach(func(_, _ []byte) error {
				n++
				return nil
			})
			counts[string(k)] = n
			return err
		})
	})
	require.NoError(t, err)

	return counts
}

// dumpScope returns everything the namespace stores for the passed scope: its entry in the root scope-schema bucket,
// and every bucket, key and value under its key in the root scope bucket, including a value stored there in place of
// a bucket. Buckets are recorded too, so that an empty bucket that is removed or added shows up.
func dumpScope(t *testing.T, db walletdb.DB, scope KeyScope) map[string][]byte {
	t.Helper()

	rows := make(map[string][]byte)
	var walk func(b walletdb.ReadBucket, path string) error
	walk = func(b walletdb.ReadBucket, path string) error {
		rows["bucket "+path] = []byte{}
		return b.ForEach(func(k, v []byte) error {
			if v == nil {
				return walk(b.NestedReadBucket(k), path+"/"+hex.EncodeToString(k))
			}
			rows["value "+path+"/"+hex.EncodeToString(k)] = bytes.Clone(v)
			return nil
		})
	}
	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket(waddrmgrNamespaceKey)
		scopeKey := scopeToBytes(&scope)
		if v := ns.NestedReadBucket(scopeSchemaBucketName).Get(scopeKey[:]); v != nil {
			rows["schema"] = bytes.Clone(v)
		}
		root := ns.NestedReadBucket(scopeBucketName)
		if b := root.NestedReadBucket(scopeKey[:]); b != nil {
			return walk(b, "scope")
		}
		if v := root.Get(scopeKey[:]); v != nil {
			rows["value scope"] = bytes.Clone(v)
		}
		return nil
	})
	require.NoError(t, err)

	return rows
}

// captureWarnings points the package logger at a buffer for the rest of the test and returns a function that returns
// the warning lines logged so far. Tests that call it must not run in parallel, since the logger is shared.
func captureWarnings(t *testing.T) func() []string {
	t.Helper()

	var buf bytes.Buffer
	saved := log
	logger := btclog.NewBackend(&buf).Logger("AMGR")
	logger.SetLevel(btclog.LevelWarn)
	log = logger
	t.Cleanup(func() { log = saved })

	return func() []string {
		var lines []string
		for _, line := range strings.Split(strings.TrimSpace(buf.String()), "\n") {
			if line != "" {
				lines = append(lines, line)
			}
		}
		return lines
	}
}

// legacyScopeVariant is the content of a leftover purpose-222 scope.
type legacyScopeVariant struct {
	name string

	// add stores the scope in the namespace of the passed unlocked manager.
	add func(t *testing.T, db walletdb.DB, mgr *Manager)

	// counts is the number of entries in each sub-bucket of the scope, if it is checked.
	counts map[string]int

	// addrRows is the number of address rows the open-time warning should name. Zero means no warning.
	addrRows int

	// hasKeys reports whether the scope stores the coin type keys of a scope that those releases created.
	hasKeys bool

	// legacyAddrs returns addresses of the scope that are stored in its address bucket.
	legacyAddrs func(t *testing.T, db walletdb.DB) []btcutil.Address
}

// updateNS runs fn in a read-write transaction on the manager's namespace.
func updateNS(t *testing.T, db walletdb.DB, fn func(ns walletdb.ReadWriteBucket) error) {
	t.Helper()

	require.NoError(t, walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		return fn(tx.ReadWriteBucket(waddrmgrNamespaceKey))
	}))
}

// writeLegacyScopeBucket stores value under key in the named sub-bucket of the purpose-222 scope.
func writeLegacyScopeBucket(t *testing.T, db walletdb.DB, bucket, key, value []byte) {
	t.Helper()

	scope := legacyScope()
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
		scopeKey := scopeToBytes(&scope)
		return ns.NestedReadWriteBucket(scopeBucketName).NestedReadWriteBucket(scopeKey[:]).
			NestedReadWriteBucket(bucket).Put(key, value)
	})
}

// legacyScopeVariants returns the leftover scopes the tests open: the scope as the releases that could not store an
// address in it left it, with more accounts, with address rows, and with contents that cannot be loaded.
func legacyScopeVariants() []legacyScopeVariant {
	const numLegacyAddrs = 5
	legacyAddrs := make(map[walletdb.DB][]btcutil.Address)

	return []legacyScopeVariant{
		{
			name:    "default and imported accounts",
			add:     addLegacyScope,
			hasKeys: true,
			counts: map[string]int{
				"acct": 2, "acctididx": 2, "acctnameidx": 2, "meta": 1, "addr": 0, "addracctidx": 0, "usedaddrs": 0,
			},
		},
		{
			name: "more accounts",
			add: func(t *testing.T, db walletdb.DB, mgr *Manager) {
				addLegacyScope(t, db, mgr)
				sm := legacyScopedManager(mgr)
				updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
					for _, name := range []string{"second", "third"} {
						if _, err := sm.NewAccount(ns, name); err != nil {
							return err
						}
					}
					return sm.RenameAccount(ns, 2, "renamed")
				})
			},
			hasKeys: true,
			counts: map[string]int{
				"acct": 4, "acctididx": 4, "acctnameidx": 4, "meta": 1, "addr": 0, "addracctidx": 0, "usedaddrs": 0,
			},
		},
		{
			name: "address rows",
			add: func(t *testing.T, db walletdb.DB, mgr *Manager) {
				addLegacyScope(t, db, mgr)
				sm := legacyScopedManager(mgr)
				updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
					ext, err := sm.NextExternalAddresses(ns, DefaultAccountNum, 3)
					if err != nil {
						return err
					}
					in, err := sm.NextInternalAddresses(ns, DefaultAccountNum, numLegacyAddrs-3)
					if err != nil {
						return err
					}
					for _, a := range append(ext, in...) {
						legacyAddrs[db] = append(legacyAddrs[db], a.Address())
					}
					return sm.MarkUsed(ns, ext[0].Address())
				})
			},
			hasKeys:  true,
			addrRows: numLegacyAddrs,
			// The address index holds an entry per address and a bucket for the default account.
			counts: map[string]int{
				"acct": 2, "acctididx": 2, "acctnameidx": 2, "meta": 1, "addr": numLegacyAddrs,
				"addracctidx": numLegacyAddrs + 1, "usedaddrs": 1,
			},
			legacyAddrs: func(t *testing.T, db walletdb.DB) []btcutil.Address {
				require.Len(t, legacyAddrs[db], numLegacyAddrs)
				return legacyAddrs[db]
			},
		},
		{
			name: "account row that does not parse",
			add: func(t *testing.T, db walletdb.DB, mgr *Manager) {
				addLegacyScope(t, db, mgr)
				writeLegacyScopeBucket(t, db, acctBucketName, uint32ToBytes(7), []byte{1, 2, 3})
			},
			hasKeys: true,
		},
		{
			name: "account row of an unknown type",
			add: func(t *testing.T, db walletdb.DB, mgr *Manager) {
				addLegacyScope(t, db, mgr)
				row := serializeAccountRow(&dbAccountRow{acctType: 9, rawData: []byte{0}})
				writeLegacyScopeBucket(t, db, acctBucketName, uint32ToBytes(7), row)
			},
			hasKeys: true,
		},
		{
			name: "imported address row of an unknown type",
			add: func(t *testing.T, db walletdb.DB, mgr *Manager) {
				addLegacyScope(t, db, mgr)
				scope := legacyScope()
				updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
					return putAddress(ns, &scope, []byte("unknown"), &dbAddressRow{
						addrType: 9, account: ImportedAddrAccount, rawData: []byte{0},
					})
				})
			},
			hasKeys:  true,
			addrRows: 1,
		},
		{
			name: "address rows that do not parse",
			add: func(t *testing.T, db walletdb.DB, mgr *Manager) {
				addLegacyScope(t, db, mgr)
				writeLegacyScopeBucket(t, db, addrBucketName, []byte("a"), []byte{1})
				writeLegacyScopeBucket(t, db, addrBucketName, []byte("b"), []byte{2})
			},
			hasKeys:  true,
			addrRows: 2,
		},
		{
			name: "bucket in the address bucket",
			add: func(t *testing.T, db walletdb.DB, mgr *Manager) {
				addLegacyScope(t, db, mgr)
				scope := legacyScope()
				updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
					scopeKey := scopeToBytes(&scope)
					_, err := ns.NestedReadWriteBucket(scopeBucketName).NestedReadWriteBucket(scopeKey[:]).
						NestedReadWriteBucket(addrBucketName).CreateBucket([]byte("nested"))
					return err
				})
			},
			hasKeys: true,
		},
		{
			name: "no schema",
			add: func(t *testing.T, db walletdb.DB, mgr *Manager) {
				addLegacyScope(t, db, mgr)
				scope := legacyScope()
				updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
					scopeKey := scopeToBytes(&scope)
					return ns.NestedReadWriteBucket(scopeSchemaBucketName).Delete(scopeKey[:])
				})
			},
			hasKeys: true,
		},
		{
			name: "empty scope bucket",
			add: func(t *testing.T, db walletdb.DB, _ *Manager) {
				scope := legacyScope()
				updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
					scopeKey := scopeToBytes(&scope)
					_, err := ns.NestedReadWriteBucket(scopeBucketName).CreateBucket(scopeKey[:])
					return err
				})
			},
		},
		{
			name: "value in place of the scope bucket",
			add: func(t *testing.T, db walletdb.DB, _ *Manager) {
				scope := legacyScope()
				updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
					scopeKey := scopeToBytes(&scope)
					return ns.NestedReadWriteBucket(scopeBucketName).Put(scopeKey[:], []byte("garbage"))
				})
			},
		},
	}
}

// createLegacyScopeDB creates a manager database, adds the variant's leftover scope, and returns the database.
func createLegacyScopeDB(t *testing.T, v legacyScopeVariant) walletdb.DB {
	t.Helper()

	db, err := walletdb.Create("bdb", filepath.Join(t.TempDir(), "mgrtest.db"), true, defaultDBTimeout, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })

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
	v.add(t, db, mgr)
	mgr.Close()

	return db
}

// openManager opens the manager in db.
func openManager(t *testing.T, db walletdb.DB) (*Manager, error) {
	t.Helper()

	var mgr *Manager
	err := walletdb.View(db, func(tx walletdb.ReadTx) error {
		var err error
		mgr, err = Open(tx.ReadBucket(waddrmgrNamespaceKey), pubPassphrase, &chaincfg.MainNetParams)
		return err
	})
	return mgr, err
}

// TestLeftoverScope opens databases that hold a purpose-222 scope next to the BIP0086 scope, as releases v1.1.5
// through v1.5.3 left them, and checks that the manager opens, warns once if and only if the scope holds address
// rows, works on the BIP0086 scope alone, and never changes what the database stores for the leftover scope, through
// a sequence of operations, a passphrase change and a reopen. It does not run in parallel, since it captures the
// package logger.
func TestLeftoverScope(t *testing.T) {
	for _, v := range legacyScopeVariants() {
		t.Run(v.name, func(t *testing.T) {
			testLeftoverScope(t, v)
		})
	}
}

func testLeftoverScope(t *testing.T, v legacyScopeVariant) {
	scope := legacyScope()
	db := createLegacyScopeDB(t, v)
	if v.counts != nil {
		require.Equal(t, v.counts, scopeBucketCounts(t, db, scope))
	}
	before := dumpScope(t, db, scope)
	require.NotEmpty(t, before)

	// The manager opens, and warns about the scope only if it holds address rows.
	warnings := captureWarnings(t)
	mgr, err := openManager(t, db)
	require.NoError(t, err)
	if v.addrRows == 0 {
		require.Empty(t, warnings())
	} else {
		got := warnings()
		require.Len(t, got, 1)
		require.Contains(t, got[0], "[WRN] AMGR: Ignoring key scope m/222'/808276': it holds "+
			fmt.Sprintf("%d address row(s)", v.addrRows))
	}

	// Only the BIP0086 scope can be fetched.
	sm, err := mgr.FetchScopedKeyManager(KeyScopeBIP0086)
	require.NoError(t, err)
	require.Equal(t, KeyScopeBIP0086, sm.Scope())
	_, err = mgr.FetchScopedKeyManager(scope)
	require.True(t, IsError(err, ErrScopeNotFound), "FetchScopedKeyManager: %v", err)
	require.EqualError(t, err, "scope m/222'/808276' not found")

	// Unlocking decrypts the BIP0086 accounts only.
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error { return mgr.Unlock(ns, privPassphrase) })

	var legacyAddrs []btcutil.Address
	if v.legacyAddrs != nil {
		legacyAddrs = v.legacyAddrs(t, db)
	}

	// Run the operations of a wallet on the BIP0086 scope.
	var wantAddrs []string
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
		ext, err := sm.NextExternalAddresses(ns, DefaultAccountNum, 2)
		require.NoError(t, err)
		in, err := sm.NextInternalAddresses(ns, DefaultAccountNum, 1)
		require.NoError(t, err)
		account, err := sm.NewAccount(ns, "second")
		require.NoError(t, err)
		require.Equal(t, uint32(1), account)
		require.NoError(t, sm.RenameAccount(ns, account, "renamed"))
		second, err := sm.NextExternalAddresses(ns, account, 1)
		require.NoError(t, err)

		for _, a := range append(append(ext, in...), second...) {
			wantAddrs = append(wantAddrs, a.Address().String())

			ma, err := mgr.Address(ns, a.Address())
			require.NoError(t, err)
			require.Equal(t, a.Address().String(), ma.Address().String())
			owner, acct, err := mgr.AddrAccount(ns, a.Address())
			require.NoError(t, err)
			require.Equal(t, KeyScopeBIP0086, owner.Scope())
			require.Equal(t, a.InternalAccount(), acct)
		}
		require.NoError(t, mgr.MarkUsed(ns, ext[0].Address()))

		// The leftover scope's addresses are unknown to the manager.
		for _, a := range legacyAddrs {
			_, err := mgr.Address(ns, a)
			require.True(t, IsError(err, ErrAddressNotFound), "Address: %v", err)
			_, _, err = mgr.AddrAccount(ns, a)
			require.True(t, IsError(err, ErrAddressNotFound), "AddrAccount: %v", err)
			err = mgr.MarkUsed(ns, a)
			require.True(t, IsError(err, ErrAddressNotFound), "MarkUsed: %v", err)
		}

		// Every way of listing addresses returns the BIP0086 addresses.
		var active []string
		require.NoError(t, mgr.ForEachActiveAddress(ns, func(a btcutil.Address) error {
			active = append(active, a.String())
			return nil
		}))
		require.ElementsMatch(t, wantAddrs, active)
		var byAccount []string
		for _, acct := range []uint32{DefaultAccountNum, account} {
			require.NoError(t, mgr.ForEachAccountAddress(ns, acct, func(ma ManagedAddress) error {
				byAccount = append(byAccount, ma.Address().String())
				return nil
			}))
		}
		require.ElementsMatch(t, wantAddrs, byAccount)

		var accounts []uint32
		require.NoError(t, sm.ForEachAccount(ns, func(a uint32) error {
			accounts = append(accounts, a)
			return nil
		}))
		require.Equal(t, []uint32{DefaultAccountNum, account}, accounts)

		require.NoError(t, mgr.SetSyncedTo(ns, &BlockStamp{Height: 1, Hash: chainhash.Hash{1}}))
		return mgr.SetBirthdayBlock(ns, BlockStamp{Height: 1, Hash: chainhash.Hash{1}}, true)
	})

	// Change the passphrase, lock, and unlock with the new one.
	newPassphrase := []byte("new private passphrase")
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
		return mgr.ChangePassphrase(ns, privPassphrase, newPassphrase, fastScrypt)
	})
	require.Equal(t, before, dumpScope(t, db, scope), "ChangePassphrase changed the leftover scope")
	require.NoError(t, mgr.Lock())
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
		require.True(t, IsError(mgr.Unlock(ns, privPassphrase), ErrWrongPassphrase))
		return mgr.Unlock(ns, newPassphrase)
	})

	// The passphrase change re-encrypts the crypto keys but does not change them, so the leftover scope's coin type
	// key, which it leaves as it was, still decrypts with the private crypto key.
	if v.hasKeys {
		err := walletdb.View(db, func(tx walletdb.ReadTx) error {
			_, privEnc, err := fetchCoinTypeKeys(tx.ReadBucket(waddrmgrNamespaceKey), &scope)
			if err != nil {
				return err
			}
			got, err := mgr.CryptoKeyPriv().Decrypt(privEnc)
			if err != nil {
				return err
			}
			want, err := deriveCoinTypeKey(rootKey, scope)
			if err != nil {
				return err
			}
			require.Equal(t, want.String(), string(got))
			return nil
		})
		require.NoError(t, err)
	}
	mgr.Close()

	// Reopen: the manager still opens with the same warnings and knows the BIP0086 addresses.
	mgr, err = openManager(t, db)
	require.NoError(t, err)
	defer mgr.Close()
	if v.addrRows == 0 {
		require.Empty(t, warnings())
	} else {
		require.Len(t, warnings(), 2)
	}
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
		require.NoError(t, mgr.Unlock(ns, newPassphrase))
		for _, s := range wantAddrs {
			a, err := btcutil.DecodeAddress(s, mgr.ChainParams())
			require.NoError(t, err)
			_, err = mgr.Address(ns, a)
			require.NoError(t, err)
		}
		return nil
	})

	require.Equal(t, before, dumpScope(t, db, scope))
}

// TestOpenWithoutBIP0086Scope checks that a database without the BIP0086 scope does not open, with the error that
// fetching the scope gives.
func TestOpenWithoutBIP0086Scope(t *testing.T) {
	t.Parallel()

	db := createLegacyScopeDB(t, legacyScopeVariants()[0])
	updateNS(t, db, func(ns walletdb.ReadWriteBucket) error {
		scopeKey := scopeToBytes(&KeyScopeBIP0086)
		return ns.NestedReadWriteBucket(scopeBucketName).DeleteNestedBucket(scopeKey[:])
	})

	_, err := openManager(t, db)
	require.True(t, IsError(err, ErrScopeNotFound), "Open: %v", err)
	require.EqualError(t, err, "scope m/86'/808276' not found")
}

// TestFetchScopedKeyManager checks that the manager returns its scoped manager for the BIP0086 scope only.
func TestFetchScopedKeyManager(t *testing.T) {
	t.Parallel()

	teardown, _, mgr := setupManager(t)
	defer teardown()

	sm, err := mgr.FetchScopedKeyManager(KeyScopeBIP0086)
	require.NoError(t, err)
	require.Equal(t, KeyScopeBIP0086, sm.Scope())
	again, err := mgr.FetchScopedKeyManager(KeyScopeBIP0086)
	require.NoError(t, err)
	require.Same(t, sm, again)

	for _, scope := range []KeyScope{
		legacyScope(),
		{Purpose: 86, Coin: 1},
		{Purpose: 44, Coin: KeyScopeBIP0086.Coin},
	} {
		got, err := mgr.FetchScopedKeyManager(scope)
		require.Nil(t, got)
		require.True(t, IsError(err, ErrScopeNotFound), "scope %v: %v", scope, err)
		require.EqualError(t, err, fmt.Sprintf("scope %v not found", scope))
	}
}
