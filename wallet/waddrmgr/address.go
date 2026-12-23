// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr

import (
	"encoding/hex"
	"fmt"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcec/schnorr"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

var (
	// ErrPubKeyMismatch is returned when address validation fails as the
	// derived public key doesn't match the key held within the address
	// struct.
	ErrPubKeyMismatch = fmt.Errorf("derived pubkey doesn't match original")

	// ErrAddrMismatch is returned when addr validation fails due to a
	// re-derived address not matching the address
	ErrAddrMismatch = fmt.Errorf("derived addr doesn't match original")

	// ErrInvalidSignature is returned when we go to generate a signature
	// to verify against the public key and that signature comes back as
	// invalid.
	ErrInvalidSignature = fmt.Errorf("private key sig doesn't validate against pubkey")
)

// AddressType represents the various address types waddrmgr is currently able
// to generate, and maintain.
//
// NOTE: These MUST be stable as they're used for scope address schema
// recognition within the database.
type AddressType uint8

const (
	// TaprootPubKey represents a p2tr (pay-to-taproot) address type that
	// uses BIP-0086 (for the derivation path and for calculating the tap
	// root hash/tweak).
	TaprootPubKey AddressType = iota
)

// String returns a human-readbale format of the address type.
func (a AddressType) String() string {
	switch a {
	case TaprootPubKey:
		return "TaprootPubKey"
	default:
		return "Unknown"
	}
}

// ManagedAddress is an interface that provides acces to information regarding
// an address managed by an address manager. Concrete implementations of this
// type may provide further fields to provide information specific to that type
// of address.
type ManagedAddress interface {
	// InternalAccount returns the internal account the address is
	// associated with.
	InternalAccount() uint32

	// Address returns a btcutil.Address for the backing address.
	Address() btcutil.Address

	// AddrHash returns the witness program of the address, which for a
	// pay-to-taproot address is the 32-byte output key.
	AddrHash() []byte

	// Internal returns true if the backing address was created for internal
	// use such as a change output of a transaction.
	Internal() bool

	// Compressed returns true if the backing address is compressed.
	Compressed() bool

	// Used returns true if the backing address has been used in a transaction.
	Used(ns walletdb.ReadBucket) bool

	// AddrType returns the address type of the managed address. This can
	// be used to quickly discern the address type without further
	// processing
	AddrType() AddressType
}

// ManagedPubKeyAddress extends ManagedAddress and additionally provides the
// public and private keys for pubkey-based addresses.
type ManagedPubKeyAddress interface {
	ManagedAddress

	// PubKey returns the public key associated with the address.
	PubKey() *btcec.PublicKey

	// ExportPubKey returns the public key associated with the address
	// serialized as a hex encoded string.
	ExportPubKey() string

	// PrivKey returns the private key for the address.  It can fail if the
	// address manager is locked, or the address does not have any keys.
	PrivKey() (*btcec.PrivateKey, error)

	// ExportPrivKey returns the private key associated with the address
	// serialized as Wallet Import Format (WIF).
	ExportPrivKey() (*btcutil.WIF, error)

	// DerivationInfo contains the information required to derive the key
	// that backs the address via traditional methods from the HD root.
	DerivationInfo() (KeyScope, DerivationPath)
}

// managedAddress represents a public key address derived from an account key of its ScopedKeyManager. It holds no
// private key material: PrivKey derives the private key from the account private key on demand.
type managedAddress struct {
	manager        *ScopedKeyManager
	derivationPath DerivationPath
	address        btcutil.Address
	internal       bool
	compressed     bool
	addrType       AddressType
	pubKey         *btcec.PublicKey
}

// Enforce managedAddress satisfies the ManagedPubKeyAddress interface.
var _ ManagedPubKeyAddress = (*managedAddress)(nil)

// InternalAccount returns the internal account number the address is associated
// with.
//
// This is part of the ManagedAddress interface implementation.
func (a *managedAddress) InternalAccount() uint32 {
	return a.derivationPath.InternalAccount
}

// AddrType returns the address type of the managed address. This can be used
// to quickly discern the address type without further processing
//
// This is part of the ManagedAddress interface implementation.
func (a *managedAddress) AddrType() AddressType {
	return a.addrType
}

// Address returns the btcutil.Address which represents the managed address.
// This will be a pay-to-taproot address.
//
// This is part of the ManagedAddress interface implementation.
func (a *managedAddress) Address() btcutil.Address {
	return a.address
}

// AddrHash returns the witness program of the address, the taproot output key.
//
// This is part of the ManagedAddress interface implementation.
func (a *managedAddress) AddrHash() []byte {
	if taprootAddr, ok := a.address.(*btcutil.AddressTaproot); ok {
		return taprootAddr.WitnessProgram()
	}

	return nil
}

// Internal returns true if the address was created for internal use such as a
// change output of a transaction.
//
// This is part of the ManagedAddress interface implementation.
func (a *managedAddress) Internal() bool {
	return a.internal
}

// Compressed returns true if the address is compressed.
//
// This is part of the ManagedAddress interface implementation.
func (a *managedAddress) Compressed() bool {
	return a.compressed
}

// Used returns true if the address has been used in a transaction.
//
// This is part of the ManagedAddress interface implementation.
func (a *managedAddress) Used(ns walletdb.ReadBucket) bool {
	return a.manager.fetchUsed(ns, a.AddrHash())
}

// PubKey returns the public key associated with the address.
//
// This is part of the ManagedPubKeyAddress interface implementation.
func (a *managedAddress) PubKey() *btcec.PublicKey {
	return a.pubKey
}

// pubKeyBytes returns the serialized public key bytes for the managed address
// based on whether or not the managed address is marked as compressed.
func (a *managedAddress) pubKeyBytes() []byte {
	// For Taproot-only wallet, always use compressed format for consistency
	return a.pubKey.SerializeCompressed()
}

// ExportPubKey returns the public key associated with the address
// serialized as a hex encoded string.
//
// This is part of the ManagedPubKeyAddress interface implementation.
func (a *managedAddress) ExportPubKey() string {
	return hex.EncodeToString(a.pubKeyBytes())
}

// PrivKey returns the private key for the address, derived from the account private key along the address's branch
// and index. It fails with ErrLocked if the address manager is locked. The returned key is a fresh copy the caller
// owns.
//
// This is part of the ManagedPubKeyAddress interface implementation.
func (a *managedAddress) PrivKey() (*btcec.PrivateKey, error) {
	a.manager.mtx.Lock()
	defer a.manager.mtx.Unlock()

	// Account manager must be unlocked to derive the private key.
	if a.manager.rootManager.IsLocked() {
		return nil, managerError(ErrLocked, errLocked, nil)
	}

	// Every address is created after loadAccountInfo has cached its account, and cached accounts are never removed.
	account := a.derivationPath.InternalAccount
	acctInfo, ok := a.manager.acctInfo[account]
	if !ok {
		str := fmt.Sprintf("account %d of address %s is not loaded", account, a.address)
		return nil, managerError(ErrAccountNotFound, str, nil)
	}

	// The account private key is only held while the scoped manager is unlocked.
	if acctInfo.acctKeyPriv == nil {
		return nil, managerError(ErrLocked, errLocked, nil)
	}

	return a.derivePrivKey(acctInfo.acctKeyPriv)
}

// derivePrivKey derives the address's private key from the account private key along the address's branch and index,
// and checks that it belongs to the address's public key.
//
// This function MUST be called with the manager lock held.
func (a *managedAddress) derivePrivKey(acctKeyPriv *hdkeychain.ExtendedKey) (*btcec.PrivateKey, error) {
	addrKey, err := a.manager.deriveKey(acctKeyPriv, a.derivationPath.Branch, a.derivationPath.Index)
	if err != nil {
		return nil, err
	}
	privKey, err := addrKey.ECPrivKey()
	addrKey.Zero()
	if err != nil {
		str := fmt.Sprintf("failed to get private key for address %s", a.address)
		return nil, managerError(ErrKeyChain, str, err)
	}

	// Catch a derived key that does not belong to this address, such as from a corrupted derivation path or a bit
	// flip, before it signs anything.
	if !privKey.PubKey().IsEqual(a.pubKey) {
		privKey.Zero()
		return nil, fmt.Errorf("%w: address %s", ErrPubKeyMismatch, a.address)
	}

	return privKey, nil
}

// ExportPrivKey returns the private key associated with the address in Wallet
// Import Format (WIF).
//
// This is part of the ManagedPubKeyAddress interface implementation.
func (a *managedAddress) ExportPrivKey() (*btcutil.WIF, error) {
	pk, err := a.PrivKey()
	if err != nil {
		return nil, err
	}

	return btcutil.NewWIF(pk, a.manager.rootManager.ChainParams(), a.compressed)
}

// DerivationInfo contains the information required to derive the key that
// backs the address via traditional methods from the HD root.
//
// This is part of the ManagedPubKeyAddress interface implementation.
func (a *managedAddress) DerivationInfo() (KeyScope, DerivationPath) {
	return a.manager.Scope(), a.derivationPath
}

// signature abstracts over a signature that can be verified given a message
// and public key.
type signature interface {
	// Verify returns true if the sig is valid, and false otherwise.
	Verify([]byte, *btcec.PublicKey) bool
}

// Validate takes a random message and a private key and ensures that:
//
//  1. The private key properly maps back to the target address.
//
//  2. The public key generated by the private key matches the public
//     key of the address.
//
//  3. We're able to generate a valid Schnorr signature based on
//     the passed private key validated against the internal public key.
//
// This catches unintended mutations between the derivation process and the ultimate address being created, such as
// a hardware issue or a cosmic ray bit flip.
func (a *managedAddress) Validate(msg [32]byte, priv *btcec.PrivateKey) error {
	// First, we'll obtain the mapping public key from the target private
	// key. This key should match up with the public key we store
	// internally.
	//
	// This can potentially catch an error in the original mapping of the
	// private key to a public key.
	basePubKey := priv.PubKey()
	if !a.pubKey.IsEqual(basePubKey) {
		return fmt.Errorf("%w: expected %x, got %x", ErrPubKeyMismatch,
			basePubKey.SerializeUncompressed(),
			a.pubKey.SerializeUncompressed())
	}

	// Next, we'll verify that if we take the base public key, and generate
	// an address of the corresponding type, that matches up w/ what we've
	// stored internally.
	//
	// This can potentially catch a hardware/software error when mapping
	// the public key to an address.
	addr, err := newManagedAddress(a.manager, a.derivationPath, a.pubKey, a.addrType)
	if err != nil {
		return fmt.Errorf("unable to re-create addr: %w", err)
	}
	if addr.address.String() != a.address.String() {
		return fmt.Errorf("%w: expected %v, got %v", ErrAddrMismatch,
			addr.address.String(), a.address.String())
	}

	// With the two above checks, we'll now execute our final sanity check:
	// make sure we can generate a signature that verifies under the target
	// public key.
	//
	// TODO(roasbeef): potentially run _all_ checks then see which one
	// fails?
	var sig signature

	switch a.addrType {
	// For the taproot addr type, we'll generate a schnorr signature to
	// verify against.
	case TaprootPubKey:
		sig, err = schnorr.Sign(priv, msg[:])
		if err != nil {
			return fmt.Errorf("unable to generate validate "+
				"schnorr sig: %w", err)
		}

	default:
		return fmt.Errorf("unable to validate addr, unknown type: %v",
			a.addrType)
	}

	if !sig.Verify(msg[:], basePubKey) {
		return ErrInvalidSignature
	}

	return nil
}

// newManagedAddress returns a new managed address for the passed public key and derivation path. The address is
// always pay-to-taproot with a compressed public key.
func newManagedAddress(s *ScopedKeyManager, derivationPath DerivationPath, pubKey *btcec.PublicKey,
	addrType AddressType) (*managedAddress, error) {

	tapKey := txscript.ComputeTaprootKeyNoScript(pubKey)
	address, err := btcutil.NewAddressTaproot(schnorr.SerializePubKey(tapKey), s.rootManager.ChainParams())
	if err != nil {
		return nil, err
	}

	return &managedAddress{
		manager:        s,
		address:        address,
		derivationPath: derivationPath,
		internal:       false,
		addrType:       addrType,
		compressed:     true, // Taproot always uses compressed keys
		pubKey:         pubKey,
	}, nil
}
