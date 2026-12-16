// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/wallet/internal/cfgutil"
	"github.com/pearl-research-labs/pearl/wallet/internal/prompt"
	"github.com/pearl-research-labs/pearl/wallet/netparams"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
	bip39 "github.com/tyler-smith/go-bip39"
)

const (
	// testMnemonic and testMnemonicSeedHex are the BIP39 reference vector for an all-zero 128-bit entropy and an empty
	// passphrase.
	testMnemonic = "abandon abandon abandon abandon abandon abandon " +
		"abandon abandon abandon abandon abandon about"
	testMnemonicSeedHex = "5eb00bbddcf069084889a8ab9155568165f5c453ccb85e70811aaed6f6da5fc1" +
		"9a5ac40b389cd370d086206dec8aa6c43daea6690f20ad3d8d48b2d2ce9e38e4"
	testPrivPass = "private passphrase"
)

// useSimnet points the package-level network at simnet for the duration of the test.
func useSimnet(t *testing.T) {
	t.Helper()
	savedNet := activeNet
	t.Cleanup(func() { activeNet = savedNet })
	activeNet = &netparams.SimNetParams
}

// createFromJSON runs createWalletFromJSON, with fast key derivation, in a fresh data directory and returns what it
// returned and the path of the wallet database it should have written.
func createFromJSON(t *testing.T, seed *string, bday string) (string, string, error) {
	t.Helper()
	useFastKeyGen(t)
	appData := t.TempDir()
	input := map[string]any{"PrivatePassphrase": testPrivPass}
	if bday != "" {
		input["Bday"] = bday
	}
	if seed != nil {
		input["Seed"] = *seed
	}
	data, err := json.Marshal(input)
	require.NoError(t, err)

	cfg := &config{AppDataDir: cfgutil.NewExplicitString(appData), DBTimeout: 10 * time.Second}
	got, err := createWalletFromJSON(cfg, data)
	return got, filepath.Join(networkDir(appData, activeNet.Params), wallet.WalletDBName), err
}

// firstAddress reopens the newly created database and checks its stored birthday.
func firstAddress(t *testing.T, dbPath string) (string, time.Time) {
	t.Helper()
	db, err := walletdb.Open("bdb", dbPath, true, time.Second, true)
	require.NoError(t, err)
	defer db.Close()

	var (
		addr     string
		birthday time.Time
	)
	err = walletdb.View(db, func(tx walletdb.ReadTx) error {
		ns := tx.ReadBucket([]byte("waddrmgr"))
		mgr, err := waddrmgr.Open(ns, []byte(wallet.InsecurePubPassphrase), activeNet.Params)
		if err != nil {
			return err
		}
		defer mgr.Close()
		managed, err := mgr.ScopedKeyManager().DeriveFromKeyPath(ns, waddrmgr.DerivationPath{})
		if err != nil {
			return err
		}
		addr, birthday = managed.Address().EncodeAddress(), mgr.Birthday()
		return nil
	})
	require.NoError(t, err)
	return addr, birthday
}

func TestCreateWalletFromJSONSuppliedSeed(t *testing.T) {
	useSimnet(t)

	const bday = "1700000000"
	clean := testMnemonic
	_, cleanDB, err := createFromJSON(t, &clean, bday)
	require.NoError(t, err)
	wantAddr, birthday := firstAddress(t, cleanDB)
	// The address manager stores the birthday two days early as a safety margin.
	require.Equal(t, time.Unix(1700000000, 0).Add(-48*time.Hour), birthday)

	tests := []struct {
		name, seed, wantReturned string
	}{
		{"clean phrase", testMnemonic, testMnemonic},
		{"doubled space", strings.Replace(testMnemonic, " ", "  ", 1), testMnemonic},
		{
			name: "doubled spaces, tab, newline and upper case",
			seed: "\n ABANDON  abandon\tabandon abandon abandon abandon abandon abandon abandon abandon\nabandon" +
				"  About\n",
			wantReturned: testMnemonic,
		},
		{"hex", testMnemonicSeedHex, testMnemonicSeedHex},
		{"upper-case hex", " " + strings.ToUpper(testMnemonicSeedHex) + "\n", testMnemonicSeedHex},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, dbPath, err := createFromJSON(t, &tc.seed, bday)
			require.NoError(t, err)
			addr, _ := firstAddress(t, dbPath)
			require.Equal(t, wantAddr, addr, "a different wallet was created")
			require.Equal(t, tc.wantReturned, got)
		})
	}
}

func TestCreateWalletFromJSONGeneratedSeed(t *testing.T) {
	useSimnet(t)

	before := time.Now().Truncate(time.Second)
	got, dbPath, err := createFromJSON(t, nil, "")
	require.NoError(t, err)

	// oystercli and the desktop app take the phrase from this exact form of the output.
	require.Len(t, strings.Split(got, " "), 12)
	require.Equal(t, prompt.NormalizeMnemonic(got), got)
	require.True(t, bip39.IsMnemonicValid(got))

	// The phrase handed back must restore the wallet just created.
	addr, created := firstAddress(t, dbPath)
	require.False(t, created.Add(48*time.Hour).Before(before))
	_, restoredDB, err := createFromJSON(t, &got, "")
	require.NoError(t, err)
	restoredAddr, birthday := firstAddress(t, restoredDB)
	require.True(t, birthday.Add(48*time.Hour).Equal(activeNet.Params.GenesisBlock.BlockHeader().Timestamp))
	require.Equal(t, addr, restoredAddr)
}

func TestCreateWalletFromJSONInvalidSeed(t *testing.T) {
	useSimnet(t)

	const wantErr = "invalid seed: must be a BIP39 mnemonic or hex string (128-512 bits)"
	tests := []struct{ name, seed string }{
		{"blank", " \t\n "},
		{"bad checksum", strings.Replace(testMnemonic, "about", "abandon", 1)},
		{"unknown word", strings.Replace(testMnemonic, "about", "aboutt", 1)},
		{"eleven words", strings.TrimSuffix(testMnemonic, " about")},
		{"hex too short", strings.Repeat("ab", 15)},
		{"hex too long", strings.Repeat("ab", 65)},
		{"hex with inner space", testMnemonicSeedHex[:32] + " " + testMnemonicSeedHex[32:]},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, dbPath, err := createFromJSON(t, &tc.seed, "")
			require.EqualError(t, err, wantErr)
			require.NoFileExists(t, dbPath)
		})
	}
}

func TestCreateWalletRejectsAmbiguousInput(t *testing.T) {
	useSimnet(t)
	useFastKeyGen(t)
	for name, data := range map[string]string{
		"misspelled seed":   `{"PrivatePassphrase":"pass","Sead":"` + testMnemonic + `"}`,
		"negative birthday": `{"PrivatePassphrase":"pass","Seed":"` + testMnemonic + `","Bday":"-1"}`,
		"second object":     `{"PrivatePassphrase":"pass"} {"Seed":"` + testMnemonic + `"}`,
	} {
		t.Run(name, func(t *testing.T) {
			cfg := &config{AppDataDir: cfgutil.NewExplicitString(t.TempDir()), DBTimeout: time.Second}
			seed, err := createWalletFromJSON(cfg, []byte(data))
			require.Error(t, err)
			require.Empty(t, seed)
			dbDir := networkDir(cfg.AppDataDir.Value, activeNet.Params)
			require.NoFileExists(t, filepath.Join(dbDir, wallet.WalletDBName))
		})
	}
}

func TestRestoreAccountCount(t *testing.T) {
	useSimnet(t)
	useFastKeyGen(t)
	cfg := &config{AppDataDir: cfgutil.NewExplicitString(t.TempDir()), DBTimeout: time.Second}
	input := map[string]any{"PrivatePassphrase": testPrivPass, "Seed": testMnemonic}
	for _, count := range []any{nil, 0, -1, 1.5, "2", 2147483648} {
		input["AccountCount"] = count
		data, err := json.Marshal(input)
		require.NoError(t, err)
		_, err = createWalletFromJSON(cfg, data)
		require.Error(t, err)
		require.NoFileExists(t, filepath.Join(networkDir(cfg.AppDataDir.Value, activeNet.Params), wallet.WalletDBName))
	}
	input["AccountCount"] = 2
	data, err := json.Marshal(input)
	require.NoError(t, err)
	_, err = createWalletFromJSON(cfg, data)
	require.NoError(t, err)
	loader := wallet.NewLoader(activeNet.Params, networkDir(cfg.AppDataDir.Value, activeNet.Params), time.Second)
	w, err := loader.OpenExistingWallet([]byte(wallet.InsecurePubPassphrase))
	require.NoError(t, err)
	defer func() { require.NoError(t, loader.UnloadWallet()) }()
	id, err := w.AccountNumber("account-1")
	require.NoError(t, err)
	require.Equal(t, uint32(1), id)
}
