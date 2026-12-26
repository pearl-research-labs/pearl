// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/internal/prompt"
	"github.com/pearl-research-labs/pearl/wallet/wallet"
	_ "github.com/pearl-research-labs/pearl/wallet/walletdb/bdb"
)

// networkDir returns the directory name of a network directory to hold wallet
// files.
func networkDir(dataDir string, chainParams *chaincfg.Params) string {
	return filepath.Join(dataDir, chainParams.Name)
}

// A seed alone carries no creation date. Recover from genesis unless the
// caller knows when the original wallet was first used.
func defaultBirthday(restored bool) time.Time {
	if restored {
		return activeNet.Params.GenesisBlock.BlockHeader().Timestamp
	}
	return time.Now()
}

// createWallet prompts the user for information needed to generate a new wallet
// and generates the wallet accordingly.  The new wallet will reside at the
// provided path.
func createWallet(cfg *config) error {
	dbDir := networkDir(cfg.AppDataDir.Value, activeNet.Params)
	loader := wallet.NewLoader(activeNet.Params, dbDir, cfg.DBTimeout)

	// Start by prompting for the private passphrase
	reader := bufio.NewReader(os.Stdin)
	privPass, err := prompt.PrivatePass(reader)
	if err != nil {
		return err
	}

	// Ascertain the public passphrase.  This will either be a value
	// specified by the user or the default hard-coded public passphrase if
	// the user does not want the additional public data encryption.
	pubPass, err := prompt.PublicPass(reader, privPass,
		[]byte(wallet.InsecurePubPassphrase), []byte(cfg.WalletPass))
	if err != nil {
		return err
	}

	// Ascertain the wallet generation seed.  This will either be an
	// automatically generated value the user has already confirmed or a
	// value the user has entered which has already been validated.
	seed, restored, err := prompt.Seed(reader)
	if err != nil {
		return err
	}

	count := uint32(1)
	if restored {
		fmt.Print("Accounts to recover, including default; if unsure enter a higher number [1] — ")
		line, err := reader.ReadString('\n')
		if err != nil && err != io.EOF {
			return err
		}
		if text := strings.TrimSpace(line); text != "" {
			value, err := strconv.ParseUint(text, 10, 32)
			if err != nil || value == 0 {
				return fmt.Errorf("account count must be a positive integer")
			}
			count = uint32(value)
		}
	}
	fmt.Println("Creating the wallet...")
	_, err = loader.CreateWithAccounts(pubPass, privPass, seed, defaultBirthday(restored), count)
	if err != nil {
		return err
	}

	if err := loader.UnloadWallet(); err != nil {
		return err
	}
	fmt.Println("The wallet has been created successfully.")
	return nil
}

// createWalletFromJSON reads a JSON blob with fields:
//
//	{
//	  PrivatePassphrase: string (required)
//	  PublicPassphrase: string (optional)
//	  Seed: string (BIP39 mnemonic or hex, optional)
//	  Bday: string (unix seconds, optional)
//	  AccountCount: integer (seed restore only, defaults to one)
//	}
//
// and creates a wallet accordingly. Returns the seed used: the generated mnemonic, or the given seed normalised.
func createWalletFromJSON(cfg *config, data []byte) (string, error) {
	var input struct {
		AccountCount      json.RawMessage `json:"AccountCount"`
		PrivatePassphrase string          `json:"PrivatePassphrase"`
		PublicPassphrase  *string         `json:"PublicPassphrase"`
		Seed              json.RawMessage `json:"Seed"`
		Bday              *string         `json:"Bday"`
	}
	// An unknown field can be a misspelled Seed, whose omission generates a new wallet.
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&input); err != nil {
		return "", fmt.Errorf("invalid JSON in createfromfile: %w", err)
	}
	if len(bytes.TrimSpace(data[decoder.InputOffset():])) != 0 {
		return "", fmt.Errorf("createfromfile expects one JSON object")
	}

	dbDir := networkDir(cfg.AppDataDir.Value, activeNet.Params)
	loader := wallet.NewLoader(activeNet.Params, dbDir, cfg.DBTimeout)

	// Validate required fields.
	if strings.TrimSpace(input.PrivatePassphrase) == "" {
		return "", fmt.Errorf("PrivatePassphrase is required in createfromfile input")
	}

	privPass := []byte(input.PrivatePassphrase)

	pubPass := []byte(wallet.InsecurePubPassphrase)
	if input.PublicPassphrase != nil && strings.TrimSpace(*input.PublicPassphrase) != "" {
		pubPass = []byte(*input.PublicPassphrase)
	}

	// Only an omitted Seed requests generation. A blank or null value
	// from a failed import must never silently create a different wallet.
	restored := input.Seed != nil
	count := uint32(1)
	if input.AccountCount != nil {
		if !restored {
			return "", fmt.Errorf("AccountCount requires a seed")
		}
		count = 0
		if err := json.Unmarshal(input.AccountCount, &count); err != nil || count == 0 {
			return "", fmt.Errorf("AccountCount must be a positive integer including the default account")
		}
	}
	var seedStr string
	var seed []byte
	var err error
	if restored {
		if err := json.Unmarshal(input.Seed, &seedStr); err != nil {
			return "", fmt.Errorf("invalid Seed in createfromfile: %w", err)
		}
		seedStr = prompt.NormalizeMnemonic(seedStr)
		seed, err = prompt.ParseSeed(seedStr)
	} else {
		seedStr, seed, err = prompt.GenerateSeed()
	}
	if err != nil {
		return "", err
	}

	birthday := defaultBirthday(restored)
	if input.Bday != nil && strings.TrimSpace(*input.Bday) != "" {
		secs, err := strconv.ParseInt(strings.TrimSpace(*input.Bday), 10, 64)
		if err != nil || secs < 0 {
			return "", fmt.Errorf("Bday must be a nonnegative Unix timestamp in seconds")
		}
		birthday = time.Unix(secs, 0)
	}

	// Create the wallet via loader.
	if _, err := loader.CreateWithAccounts(pubPass, privPass, seed, birthday, count); err != nil {
		return "", fmt.Errorf("unable to create wallet: %w", err)
	}

	return seedStr, loader.UnloadWallet()
}

// checkCreateDir checks that the path exists and is a directory.
// If path does not exist, it is created.
func checkCreateDir(path string) error {
	if fi, err := os.Stat(path); err != nil {
		if os.IsNotExist(err) {
			// Attempt data directory creation
			if err = os.MkdirAll(path, 0700); err != nil {
				return fmt.Errorf("cannot create directory: %w", err)
			}
		} else {
			return fmt.Errorf("error checking directory: %w", err)
		}
	} else {
		if !fi.IsDir() {
			return fmt.Errorf("path '%s' is not a directory", path)
		}
	}

	return nil
}
