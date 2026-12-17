// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package jsonrpc

import (
	"encoding/hex"
	"encoding/json"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/stretchr/testify/require"
)

// TestValidateAddressAndDumpPrivKey pins the result of validateaddress, as a struct and as JSON, for an external and
// a change address of the wallet, an address that is not the wallet's and a string that is not an address, and that
// dumpprivkey returns the WIF the wallet exports for an address of the wallet.
func TestValidateAddressAndDumpPrivKey(t *testing.T) {
	params := &chaincfg.SimNetParams
	w, db := newChainTestWalletDB(t, params, nil)
	require.NoError(t, w.Unlock([]byte("private"), 0))

	// Wallet.NewAddress needs a chain client, so the addresses come from the address manager.
	var external, change btcutil.Address
	require.NoError(t, walletdb.Update(db, func(dbtx walletdb.ReadWriteTx) error {
		ns := dbtx.ReadWriteBucket([]byte("waddrmgr"))
		sm := w.Manager.ScopedKeyManager()
		ext, err := sm.NextExternalAddresses(ns, waddrmgr.DefaultAccountNum, 1)
		if err != nil {
			return err
		}
		in, err := sm.NextInternalAddresses(ns, waddrmgr.DefaultAccountNum, 1)
		if err != nil {
			return err
		}
		external, change = ext[0].Address(), in[0].Address()
		return nil
	}))

	foreignKey, err := btcec.NewPrivateKey()
	require.NoError(t, err)
	foreign, err := btcutil.NewAddressTaproot(
		schnorr.SerializePubKey(txscript.ComputeTaprootKeyNoScript(foreignKey.PubKey())), params)
	require.NoError(t, err)

	// pubKeyHex returns the compressed public key of an address of the wallet, checked against the address.
	pubKeyHex := func(t *testing.T, addr btcutil.Address) string {
		t.Helper()
		ma, err := w.AddressInfo(addr)
		require.NoError(t, err)
		pubKey := ma.(waddrmgr.ManagedTaprootAddress).PubKey()
		tapKey := txscript.ComputeTaprootKeyNoScript(pubKey)
		require.Equal(t, schnorr.SerializePubKey(tapKey), addr.ScriptAddress())
		return hex.EncodeToString(pubKey.SerializeCompressed())
	}

	tests := []struct {
		name     string
		address  string
		want     btcjson.ValidateAddressWalletResult
		wantJSON string
	}{
		{
			name:    "external",
			address: external.String(),
			want: btcjson.ValidateAddressWalletResult{
				IsValid: true, Address: external.String(), IsMine: true, PubKey: pubKeyHex(t, external),
				IsCompressed: true, Account: "default",
			},
			wantJSON: `{"isvalid":true,"address":"` + external.String() + `","ismine":true,"pubkey":"` +
				pubKeyHex(t, external) + `","iscompressed":true,"account":"default"}`,
		},
		{
			name:    "change",
			address: change.String(),
			want: btcjson.ValidateAddressWalletResult{
				IsValid: true, Address: change.String(), IsMine: true, PubKey: pubKeyHex(t, change),
				IsCompressed: true, Account: "default",
			},
			wantJSON: `{"isvalid":true,"address":"` + change.String() + `","ismine":true,"pubkey":"` +
				pubKeyHex(t, change) + `","iscompressed":true,"account":"default"}`,
		},
		{
			name:     "foreign",
			address:  foreign.String(),
			want:     btcjson.ValidateAddressWalletResult{IsValid: true, Address: foreign.String()},
			wantJSON: `{"isvalid":true,"address":"` + foreign.String() + `"}`,
		},
		{
			name:     "invalid",
			address:  "not an address",
			want:     btcjson.ValidateAddressWalletResult{},
			wantJSON: `{"isvalid":false}`,
		},
	}
	for _, tt := range tests {
		t.Run("validateaddress "+tt.name, func(t *testing.T) {
			resp, rpcErr := callHandler(t, w, "validateaddress", tt.address)
			require.Nil(t, rpcErr)
			require.Equal(t, tt.want, resp)
			got, err := json.Marshal(resp)
			require.NoError(t, err)
			require.Equal(t, tt.wantJSON, string(got))
		})
	}

	for name, addr := range map[string]btcutil.Address{"external": external, "change": change} {
		t.Run("dumpprivkey "+name, func(t *testing.T) {
			wantWIF, err := w.DumpWIFPrivateKey(addr)
			require.NoError(t, err)
			resp, rpcErr := callHandler(t, w, "dumpprivkey", addr.String())
			require.Nil(t, rpcErr)
			require.Equal(t, wantWIF, resp)
		})
	}

	t.Run("dumpprivkey locked", func(t *testing.T) {
		w.Lock()
		_, rpcErr := callHandler(t, w, "dumpprivkey", external.String())
		require.Equal(t, &ErrWalletUnlockNeeded, rpcErr)
	})
}

func TestAddressHistoryIncludesWitnessVersion(t *testing.T) {
	w := openV115Wallet(t)
	utxos, err := w.ListUnspent(1, 100000)
	require.NoError(t, err)
	require.NotEmpty(t, utxos)
	tr, err := btcutil.DecodeAddress(utxos[0].Address, w.ChainParams())
	require.NoError(t, err)
	mr, err := btcutil.NewAddressMerkleRoot(tr.ScriptAddress(), w.ChainParams())
	require.NoError(t, err)
	valid, err := validateAddress(&btcjson.ValidateAddressCmd{Address: mr.EncodeAddress()}, w)
	require.NoError(t, err)
	r, err := listAddressTransactions(&btcjson.ListAddressTransactionsCmd{Addresses: []string{mr.EncodeAddress()}}, w)
	require.NoError(t, err)
	require.False(t, valid.(btcjson.ValidateAddressWalletResult).IsMine)
	require.Empty(t, r)
}

// Address filters select credits by full script and ignore duplicate requests.
func TestAddressHistoryFilter(t *testing.T) {
	w := openV115Wallet(t)
	const addr = "rprl1p0g5cyy302347t7w5stwqcdaf9jk0lpqalu7345hsadxl0lujcu7sw2ncs3"
	query := func(addresses []string) []btcjson.ListTransactionsResult {
		t.Helper()
		resp, rpcErr := callHandler(t, w, "listaddresstransactions", addresses)
		require.Nil(t, rpcErr)
		return resp.([]btcjson.ListTransactionsResult)
	}
	require.Equal(t, []btcjson.ListTransactionsResult{}, query([]string{}))
	rows := query([]string{addr})
	require.NotEmpty(t, rows)
	require.Equal(t, rows, query([]string{addr, addr}))
	tr, err := btcutil.DecodeAddress(addr, w.ChainParams())
	require.NoError(t, err)
	other, err := btcutil.NewAddressTaproot(tr.ScriptAddress(), &chaincfg.TestNetParams)
	require.NoError(t, err)
	for _, bad := range []string{"invalid", other.EncodeAddress()} {
		_, rpcErr := callHandler(t, w, "listaddresstransactions", []string{addr, bad})
		require.NotNil(t, rpcErr)
		require.Equal(t, btcjson.ErrRPCInvalidAddressOrKey, rpcErr.Code)
	}
	_, rpcErr := callHandler(t, w, "listaddresstransactions", []string{addr}, "second")
	require.NotNil(t, rpcErr)
	require.Equal(t, btcjson.ErrRPCInvalidParameter, rpcErr.Code)
}
