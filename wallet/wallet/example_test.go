package wallet

import (
	"reflect"
	"testing"
	"time"

	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/snacl"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// defaultDBTimeout specifies the timeout value when opening the wallet
// database.
var defaultDBTimeout = 10 * time.Second

// useFastScrypt replaces the global secret key generator with one that uses
// FastScryptOptions, avoiding expensive production-strength key derivation in
// tests. Returns a cleanup function that restores the original generator.
func useFastScrypt() func() {
	fastKeyGen := func(passphrase *[]byte,
		_ *waddrmgr.ScryptOptions) (*snacl.SecretKey, error) {

		return snacl.NewSecretKey(
			passphrase, waddrmgr.FastScryptOptions.N,
			waddrmgr.FastScryptOptions.R,
			waddrmgr.FastScryptOptions.P,
		)
	}
	oldKeyGen := waddrmgr.SetSecretKeyGen(fastKeyGen)
	return func() { waddrmgr.SetSecretKeyGen(oldKeyGen) }
}

// testWallet creates a test wallet on testnet and unlocks it.
func testWallet(t *testing.T) *Wallet {
	t.Helper()
	return testWalletWithParams(t, &chaincfg.TestNetParams)
}

// testWalletWithParams creates a test wallet on the given network and unlocks it. Its database skips fsync, which
// only matters if the machine crashes mid-test, and is otherwise most of the time these tests take.
func testWalletWithParams(t *testing.T, params *chaincfg.Params) *Wallet {
	t.Helper()
	t.Cleanup(useFastScrypt())

	seed, err := hdkeychain.GenerateSeed(hdkeychain.MinSeedBytes)
	require.NoError(t, err)

	privPass := []byte("world")
	loader := NewLoader(params, t.TempDir(), defaultDBTimeout)
	loader.syncRetryInterval = 10 * time.Millisecond
	w, err := loader.CreateNewWallet([]byte("hello"), privPass, seed, time.Now())
	require.NoError(t, err)
	setBoltNoSync(t, loader.db)
	w.chainClient = &mockChainClient{}
	w.SetChainSynced(true)
	require.NoError(t, w.Unlock(privPass, 10*time.Minute))
	return w
}

// setBoltNoSync turns off fsync on the bbolt database behind db.
func setBoltNoSync(t *testing.T, db walletdb.DB) {
	t.Helper()
	field := reflect.ValueOf(db).Elem().FieldByName("NoSync")
	require.True(t, field.IsValid(), "the database is not a bbolt database")
	field.SetBool(true)
}
