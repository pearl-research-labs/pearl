package waddrmgr

import (
	"crypto/rand"
	"fmt"
	"sync"

	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/btcutil/hdkeychain"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/wallet/internal/zero"
	"github.com/pearl-research-labs/pearl/wallet/snacl"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

// DerivationPath represents a derivation path from a particular key manager's
// scope.  Each ScopedKeyManager starts key derivation from the end of their
// cointype hardened key: m/purpose'/cointype'. The fields in this struct allow
// further derivation to the next three child levels after the coin type key.
// This restriction is in the spriti of BIP0044 type derivation. We maintain a
// degree of coherency with the standard, but allow arbitrary derivations
// beyond the cointype key. The key derived using this path will be exactly:
// m/purpose'/cointype'/account/branch/index, where purpose' and cointype' are
// bound by the scope of a particular manager.
type DerivationPath struct {
	// InternalAccount is the internal account number used within the
	// wallet's database to identify accounts.
	InternalAccount uint32

	// Account is the account, or the first immediate child from the scoped
	// manager's hardened coin type key.
	Account uint32

	// Branch is the branch to be derived from the account index above. For
	// BIP0044-like derivation, this is either 0 (external) or 1
	// (internal). However, we allow this value to vary arbitrarily within
	// its size range.
	Branch uint32

	// Index is the final child in the derivation path. This denotes the
	// key index within as a child of the account and branch.
	Index uint32
}

// KeyScope represents a restricted key scope from the primary root key within
// the HD chain. From the root manager (m/) we can create a nearly arbitrary
// number of ScopedKeyManagers of key derivation path: m/purpose'/cointype'.
// These scoped managers can then me managed indecently, as they house the
// encrypted cointype key and can derive any child keys from there on.
type KeyScope struct {
	// Purpose is the purpose of this key scope. This is the first child of
	// the master HD key.
	Purpose uint32

	// Coin is a value that represents the particular coin which is the
	// child of the purpose key. With this key, any accounts, or other
	// children can be derived at all.
	Coin uint32
}

// String returns a human readable version describing the keypath encapsulated
// by the target key scope.
func (k KeyScope) String() string {
	return fmt.Sprintf("m/%v'/%v'", k.Purpose, k.Coin)
}

// TaprootScope is the BIP86 derivation scope for this wallet's network.
func TaprootScope(params *chaincfg.Params) KeyScope {
	return KeyScope{Purpose: 86, Coin: params.HDCoinType}
}

// KeyManagerRoot is the interface through which ScopedKeyManager accesses
// the root Manager. It exposes only what is needed: lock state queries,
// crypto keys for encryption/decryption, and chain parameters. This prevents
// ScopedKeyManager from directly accessing Manager's mutex or internal fields.
type KeyManagerRoot interface {
	IsLocked() bool
	ChainParams() *chaincfg.Params
	CryptoKeyPub() *snacl.CryptoKey
	CryptoKeyPriv() *snacl.CryptoKey
}

// (m/purpose'/cointype'). This abstraction allows higher-level applications
// built upon the root key manager to perform their own arbitrary key
// derivation, while still being protected under the encryption of the root key
// manager.
type ScopedKeyManager struct {
	// scope is the scope of this key manager. We can only generate keys
	// that are direct children of this scope.
	scope KeyScope

	// rootManager provides access to the root key manager through the
	// KeyManagerRoot interface. This restricts ScopedKeyManager to using
	// only the methods it needs (crypto keys, lock state, chain params),
	// preventing direct access to Manager's mutex or internal fields.
	rootManager KeyManagerRoot

	// addrs caches managed addresses whose rows are committed, so that no entry outlives a rolled back transaction.
	addrs map[string]ManagedAddress

	// acctInfo houses information about accounts including what is needed
	// to generate deterministic chained keys for each created account.
	acctInfo map[uint32]*accountInfo

	// uncommittedAccts holds the numbers of the accounts created by transactions that have not been seen to commit.
	// The entry of such an account in acctInfo may outlive a rollback of its creation, so loadAccountInfo checks
	// that its row exists before returning it.
	uncommittedAccts map[uint32]struct{}

	mtx sync.RWMutex
}

// Scope returns the exact KeyScope of this scoped key manager.
func (s *ScopedKeyManager) Scope() KeyScope {
	return s.scope
}

// zeroSensitivePublicData performs a best try effort to remove and zero all
// sensitive public data associated with the address manager such as
// hierarchical deterministic extended public keys and the crypto public keys.
func (s *ScopedKeyManager) zeroSensitivePublicData() {
	// Clear all of the account private keys.
	for _, acctInfo := range s.acctInfo {
		acctInfo.acctKeyPub.Zero()
		acctInfo.acctKeyPub = nil
	}
}

// zeroPrivKeys zeroes the account private keys, the only private key material the scoped manager holds.
//
// This function MUST be called with s.mtx held for writes.
func (s *ScopedKeyManager) zeroPrivKeys() {
	for _, acctInfo := range s.acctInfo {
		if acctInfo.acctKeyPriv != nil {
			acctInfo.acctKeyPriv.Zero()
		}
		acctInfo.acctKeyPriv = nil
	}
}

// Lock removes all private key material from memory. It is the thread-safe
// counterpart to the private key restoration done by Unlock.
func (s *ScopedKeyManager) Lock() {
	s.mtx.Lock()
	defer s.mtx.Unlock()

	s.zeroPrivKeys()
}

// Unlock decrypts and restores all account private keys. It is the inverse of
// Lock.
func (s *ScopedKeyManager) Unlock(cryptoKeyPriv *snacl.CryptoKey) error {
	s.mtx.Lock()
	defer s.mtx.Unlock()

	for account, acctInfo := range s.acctInfo {
		decrypted, err := cryptoKeyPriv.Decrypt(
			acctInfo.acctKeyEncrypted,
		)
		if err != nil {
			str := fmt.Sprintf("failed to decrypt account %d "+
				"private key", account)
			return managerError(ErrCrypto, str, err)
		}

		acctKeyPriv, err := hdkeychain.NewKeyFromString(
			string(decrypted),
		)
		zero.Bytes(decrypted)
		if err != nil {
			str := fmt.Sprintf("failed to regenerate account "+
				"%d extended key", account)
			return managerError(ErrKeyChain, str, err)
		}
		acctInfo.acctKeyPriv = acctKeyPriv
	}

	return nil
}

// Close cleanly shuts down the manager.  It makes a best try effort to remove
// and zero all private key and sensitive public key material associated with
// the address manager from memory.
func (s *ScopedKeyManager) Close() {
	s.mtx.Lock()
	defer s.mtx.Unlock()

	s.zeroPrivKeys()
	s.zeroSensitivePublicData()
}

// keyToManaged returns a new managed address for the provided derived public
// key and its derivation path which consists of the account, branch, and index.
//
// The passed derivedKey is zeroed after the new address is created.
//
// This function MUST be called with the manager lock held for writes.
func (s *ScopedKeyManager) keyToManaged(derivedKey *hdkeychain.ExtendedKey,
	path DerivationPath, root []byte) (ManagedAddress, error) {

	defer derivedKey.Zero()
	pubKey, err := derivedKey.ECPubKey()
	if err != nil {
		return nil, err
	}
	return newManagedAddress(s, path, pubKey, root)
}

// validateNewAddress checks a newly derived address against its private key, which is derived independently from the
// account private key: the keys must match, the public key must map back to the address, and a signature made with
// the private key must verify. This catches a faulty derivation, such as from a hardware fault, before the address is
// stored. It is skipped while the manager is locked, when there is no account private key to derive from.
//
// This function MUST be called with the manager lock held for writes.
func (s *ScopedKeyManager) validateNewAddress(acctInfo *accountInfo, addr *managedAddress) error {
	if acctInfo.acctKeyPriv == nil {
		return nil
	}

	privKey, err := addr.derivePrivKey(acctInfo.acctKeyPriv)
	if err != nil {
		return fmt.Errorf("addr validation for addr=%v failed: %w", addr.address, err)
	}
	defer privKey.Zero()

	var msg [32]byte
	if _, err := rand.Read(msg[:]); err != nil {
		return fmt.Errorf("unable to read random challenge for addr validation: %w", err)
	}
	if err := addr.Validate(msg, privKey); err != nil {
		return fmt.Errorf("addr validation for addr=%v failed: %w", addr.address, err)
	}

	return nil
}

// deriveKey returns the extended key derived from the passed account key along
// the given branch and index. The result is a private key if acctKey is
// private, and a public key otherwise.
func (s *ScopedKeyManager) deriveKey(acctKey *hdkeychain.ExtendedKey, branch,
	index uint32) (*hdkeychain.ExtendedKey, error) {

	// Derive and return the key.
	branchKey, err := acctKey.DeriveNonStandard(branch) // nolint:staticcheck
	if err != nil {
		str := fmt.Sprintf("failed to derive extended key branch %d",
			branch)
		return nil, managerError(ErrKeyChain, str, err)
	}

	addressKey, err := branchKey.DeriveNonStandard(index) // nolint:staticcheck

	// Zero branch key after it's used.
	branchKey.Zero()
	if err != nil {
		str := fmt.Sprintf("failed to derive child extended key -- "+
			"branch %d, child %d",
			branch, index)
		return nil, managerError(ErrKeyChain, str, err)
	}

	return addressKey, nil
}

// loadAccountInfo attempts to load and cache information about the given
// account from the database.   This includes what is necessary to derive new
// keys for it and track the state of the internal and external branches.
//
// An account stays cached once loaded, so that the commit callbacks of storeNextAddresses, which update the entry
// they captured, update the one every later caller gets. The entry of an account whose creation has not been seen to
// commit may belong to a creation that rolled back, so it is returned only if the account's row exists in ns, and is
// kept either way: a transaction with an older snapshot does not see an account that has committed.
//
// This function MUST be called with the manager lock held for writes.
func (s *ScopedKeyManager) loadAccountInfo(ns walletdb.ReadBucket,
	account uint32) (*accountInfo, error) {

	// Return the account info from cache if it's available.
	if acctInfo, ok := s.acctInfo[account]; ok {
		if _, uncommitted := s.uncommittedAccts[account]; uncommitted {
			if _, err := fetchAccountInfo(ns, &s.scope, account); err != nil {
				return nil, maybeConvertDbError(err)
			}
		}
		return acctInfo, nil
	}

	// The row of the reserved imported account holds no account keys, so no key can be derived or signed for it.
	if isReservedAccountNum(account) {
		return nil, managerError(ErrAccountNotFound, fmt.Sprintf("account %d not found", account), nil)
	}

	// The account is either invalid or just wasn't cached, so attempt to
	// load the information from the database.
	row, err := fetchAccountInfo(ns, &s.scope, account)
	if err != nil {
		return nil, maybeConvertDbError(err)
	}

	decryptKey := func(cryptoKey *snacl.CryptoKey,
		encryptedKey []byte) (*hdkeychain.ExtendedKey, error) {

		serializedKey, err := cryptoKey.Decrypt(encryptedKey)
		if err != nil {
			return nil, err
		}
		return hdkeychain.NewKeyFromString(string(serializedKey))
	}

	// The account private key is only decrypted while the manager is unlocked.
	hasPrivateKey := !s.rootManager.IsLocked()

	// Only the removed watch-only conversion wrote an account without its encrypted private key.
	if len(row.privKeyEncrypted) == 0 {
		str := fmt.Sprintf("account %d has no private key: watching-only accounts are not supported", account)
		return nil, managerError(ErrDatabase, str, nil)
	}

	// Create the new account info with the known information. The rest of
	// the fields are filled out below.
	acctInfo := &accountInfo{
		acctKeyEncrypted:  row.privKeyEncrypted,
		nextExternalIndex: row.nextExternalIndex,
		nextInternalIndex: row.nextInternalIndex,
	}

	// Use the crypto public key to decrypt the account public
	// extended key.
	acctInfo.acctKeyPub, err = decryptKey(
		s.rootManager.CryptoKeyPub(), row.pubKeyEncrypted,
	)
	if err != nil {
		str := fmt.Sprintf("failed to decrypt public key for "+
			"account %d", account)
		return nil, managerError(ErrCrypto, str, err)
	}

	if hasPrivateKey {
		// Use the crypto private key to decrypt the account
		// private extended keys.
		acctInfo.acctKeyPriv, err = decryptKey(
			s.rootManager.CryptoKeyPriv(), row.privKeyEncrypted,
		)
		if err != nil {
			str := fmt.Sprintf("failed to decrypt private "+
				"key for account %d", account)
			return nil, managerError(ErrCrypto, str, err)
		}
	}

	// Add it to the cache and return it when everything is successful.
	s.acctInfo[account] = acctInfo
	return acctInfo, nil
}

// AccountProperties returns properties associated with the account, such as
// the account number, name, and the number of derived keys. The name is read from the database, as AccountName reads
// it.
func (s *ScopedKeyManager) AccountProperties(ns walletdb.ReadBucket,
	account uint32) (*AccountProperties, error) {

	s.mtx.Lock()
	defer s.mtx.Unlock()

	props := &AccountProperties{
		AccountNumber: account,
		KeyScope:      s.scope,
	}

	acctInfo, err := s.loadAccountInfo(ns, account)
	if err != nil {
		return nil, err
	}
	props.AccountName, err = fetchAccountName(ns, &s.scope, account)
	if err != nil {
		return nil, err
	}
	props.ExternalKeyCount = acctInfo.nextExternalIndex
	props.InternalKeyCount = acctInfo.nextInternalIndex

	return props, nil
}

// DeriveFromKeyPath attempts to derive a maximal child key (under the BIP0044
// scheme) from a given key path. If key derivation isn't possible, then an
// error will be returned.
//
// NOTE: The key will be derived from the account stored in the database under
// the InternalAccount number.
func (s *ScopedKeyManager) DeriveFromKeyPath(ns walletdb.ReadBucket,
	kp DerivationPath) (ManagedAddress, error) {

	s.mtx.Lock()
	defer s.mtx.Unlock()

	acctInfo, err := s.loadAccountInfo(ns, kp.InternalAccount)
	if err != nil {
		return nil, err
	}

	addrKey, err := s.deriveKey(acctInfo.acctKeyPub, kp.Branch, kp.Index)
	if err != nil {
		return nil, err
	}

	return s.keyToManaged(addrKey, kp, nil)
}

// chainAddressRowToManaged returns a new managed address based on chained
// address data loaded from the database.
//
// This function MUST be called with the manager lock held for writes.
func (s *ScopedKeyManager) chainAddressRowToManaged(ns walletdb.ReadBucket,
	row *dbChainAddressRow) (ManagedAddress, error) {

	acctInfo, err := s.loadAccountInfo(ns, row.account)
	if err != nil {
		return nil, err
	}

	var root []byte
	if len(row.encryptedTapscriptRoot) > 0 {
		root, err = s.rootManager.CryptoKeyPub().Decrypt(row.encryptedTapscriptRoot)
		if err != nil {
			return nil, managerError(ErrCrypto, "failed to decrypt stored tapscript root", err)
		}
		if len(root) != 32 {
			return nil, managerError(ErrDatabase, "invalid stored tapscript root length", nil)
		}
	}

	addressKey, err := s.deriveKey(acctInfo.acctKeyPub, row.branch, row.index)
	if err != nil {
		return nil, err
	}

	return s.keyToManaged(
		addressKey, DerivationPath{
			InternalAccount: row.account,
			Account:         acctInfo.acctKeyPub.ChildIndex(),
			Branch:          row.branch,
			Index:           row.index,
		}, root,
	)
}

// loadAndCacheAddress loads the passed address from the database, and caches it if its row is committed.
//
// The row may have been written by the transaction of ns, which can still roll back. The cached next index of a
// branch only moves when a transaction that stored addresses commits, so a row below it is committed. Any other row
// is returned without caching it: if it was written by a transaction that commits, storeNextAddresses caches it then.
//
// This function MUST be called with the manager lock held for writes.
func (s *ScopedKeyManager) loadAndCacheAddress(ns walletdb.ReadBucket,
	address btcutil.Address) (ManagedAddress, error) {

	row, err := fetchAddress(ns, &s.scope, address.ScriptAddress())
	if err != nil {
		return nil, maybeConvertDbError(err)
	}
	managedAddr, err := s.chainAddressRowToManaged(ns, row)
	if err != nil {
		return nil, err
	}

	if managedAddr.Address().EncodeAddress() != address.EncodeAddress() {
		return nil, ErrAddrMismatch
	}

	// chainAddressRowToManaged has cached the account.
	acctInfo := s.acctInfo[row.account]
	committedNext := acctInfo.nextExternalIndex
	if row.branch == InternalBranch {
		committedNext = acctInfo.nextInternalIndex
	}
	if row.index < committedNext {
		s.addrs[managedAddr.Address().EncodeAddress()] = managedAddr
	}

	return managedAddr, nil
}

// loadAddress loads the passed address from the database without caching it.
//
// This function MUST be called with the manager lock held for writes.
func (s *ScopedKeyManager) loadAddress(ns walletdb.ReadBucket, address btcutil.Address) (ManagedAddress, error) {
	addressID := address.ScriptAddress()

	// Attempt to load the raw address information from the database.
	row, err := fetchAddress(ns, &s.scope, addressID)
	if err != nil {
		return nil, maybeConvertDbError(err)
	}

	return s.chainAddressRowToManaged(ns, row)
}

// The BIP86 database keys omit the witness version and network. Check
// both before using a witness program to look up an address.
func (s *ScopedKeyManager) accepts(address btcutil.Address) bool {
	_, ok := address.(*btcutil.AddressTaproot)
	return ok && address.IsForNet(s.ChainParams())
}

var errOutsideScope = managerError(ErrAddressNotFound, "address not found", nil)

// Address returns a managed address given the passed address if it is known to
// the address manager.  A managed address differs from the passed address in
// that it also potentially contains extra information needed to sign
// transactions such as the associated private key.
func (s *ScopedKeyManager) Address(ns walletdb.ReadBucket,
	address btcutil.Address) (ManagedAddress, error) {

	if !s.accepts(address) {
		return nil, errOutsideScope
	}

	// Return the address from cache if it's available.
	//
	// NOTE: Not using a defer on the lock here since a write lock is
	// needed if the lookup fails.
	s.mtx.RLock()
	if ma, ok := s.addrs[address.EncodeAddress()]; ok {
		s.mtx.RUnlock()
		return ma, nil
	}
	s.mtx.RUnlock()

	s.mtx.Lock()
	defer s.mtx.Unlock()

	// Attempt to load the address from the database.
	return s.loadAndCacheAddress(ns, address)
}

// AddrAccount returns the account to which the given address belongs.
func (s *ScopedKeyManager) AddrAccount(ns walletdb.ReadBucket,
	address btcutil.Address) (uint32, error) {

	if !s.accepts(address) {
		return 0, errOutsideScope
	}
	account, err := fetchAddrAccount(ns, &s.scope, address.ScriptAddress())
	if err != nil {
		return 0, maybeConvertDbError(err)
	}
	// The manager ignores the addresses of the imported account.
	if account == ImportedAddrAccount {
		return 0, managerError(ErrAddressNotFound, "imported addresses are not supported", errImportedAddress)
	}

	return account, nil
}

// nextAddresses returns the specified number of next chained address from the
// branch indicated by the internal flag. It returns no address, and creates
// none, when numAddresses is zero.
//
// This function MUST be called with the manager lock held for writes.
func (s *ScopedKeyManager) nextAddresses(ns walletdb.ReadWriteBucket,
	account uint32, numAddresses uint32, internal bool) ([]ManagedAddress,
	error) {

	// The next address can only be generated for accounts that have
	// already been created.
	acctInfo, err := s.loadAccountInfo(ns, account)
	if err != nil {
		return nil, err
	}
	nextIndex, err := fetchBranchNextIndex(ns, &s.scope, account, internal)
	if err != nil {
		return nil, maybeConvertDbError(err)
	}

	// Ensure the requested number of addresses doesn't exceed the maximum
	// allowed for this account.
	if numAddresses > MaxAddressesPerAccount || nextIndex+numAddresses >
		MaxAddressesPerAccount {
		str := fmt.Sprintf("%d new addresses would exceed the maximum "+
			"allowed number of addresses per account of %d",
			numAddresses, MaxAddressesPerAccount)
		return nil, managerError(ErrTooManyAddresses, str, nil)
	}

	addrs, err := s.storeNextAddresses(ns, account, acctInfo, internal, nextIndex,
		func(_, derived uint32) bool { return derived < numAddresses })
	if err != nil {
		return nil, err
	}

	managedAddresses := make([]ManagedAddress, 0, len(addrs))
	for _, ma := range addrs {
		managedAddresses = append(managedAddresses, ma)
	}

	return managedAddresses, nil
}

// extendAddresses ensures that all addresses up to and including the lastIndex
// are derived for either an internal or external branch. If the child at
// lastIndex is invalid, this method will proceed until the next valid child is
// found. An error is returned if method failed to properly extend addresses
// up to the requested index.
//
// This function MUST be called with the manager lock held for writes.
func (s *ScopedKeyManager) extendAddresses(ns walletdb.ReadWriteBucket,
	account uint32, lastIndex uint32, internal bool) error {

	// The next address can only be generated for accounts that have
	// already been created.
	acctInfo, err := s.loadAccountInfo(ns, account)
	if err != nil {
		return err
	}
	nextIndex, err := fetchBranchNextIndex(ns, &s.scope, account, internal)
	if err != nil {
		return maybeConvertDbError(err)
	}

	// If the last index requested is already lower than the next index, every address through it is stored.
	if lastIndex < nextIndex {
		return nil
	}

	// Ensure the requested number of addresses doesn't exceed the maximum
	// allowed for this account.
	if lastIndex > MaxAddressesPerAccount {
		str := fmt.Sprintf("last index %d would exceed the maximum "+
			"allowed number of addresses per account of %d",
			lastIndex, MaxAddressesPerAccount)
		return managerError(ErrTooManyAddresses, str, nil)
	}

	_, err = s.storeNextAddresses(ns, account, acctInfo, internal, nextIndex,
		func(index, _ uint32) bool { return index <= lastIndex })

	return err
}

// storeNextAddresses derives the next addresses of the account's internal or external branch and stores them,
// starting at nextIndex, which must be the branch's next index as stored in the account row in the database. Before
// each address it calls more with the child index to derive next and the number of addresses derived so far, and it
// stops once more returns false. A child index whose key is invalid is skipped. Each address is checked against its
// private key while the manager is unlocked, and against the row read back after it is written.
//
// Storing an address also moves the branch's next index in the account row past it, so a later call in the same
// transaction continues after these addresses, and a call after a rolled back transaction stores again what the
// rollback discarded. The cached next index of the branch and the cache of addresses are updated only when the
// transaction commits, so a rollback leaves them as they were, matching the database.
//
// This function MUST be called with the manager lock held for writes.
func (s *ScopedKeyManager) storeNextAddresses(ns walletdb.ReadWriteBucket, account uint32, acctInfo *accountInfo,
	internal bool, nextIndex uint32, more func(nextIndex, derived uint32) bool) ([]*managedAddress, error) {

	// Choose the branch to derive from.
	branchNum := ExternalBranch
	if internal {
		branchNum = InternalBranch
	}

	// Derive the appropriate branch key and ensure it is zeroed when done.
	branchKey, err := acctInfo.acctKeyPub.DeriveNonStandard(branchNum) // nolint:staticcheck
	if err != nil {
		str := fmt.Sprintf("failed to derive extended key branch %d",
			branchNum)
		return nil, managerError(ErrKeyChain, str, err)
	}
	defer branchKey.Zero() // Ensure branch key is zeroed when done.

	var addrs []*managedAddress
	for more(nextIndex, uint32(len(addrs))) {
		// There is an extremely small chance that a particular child is
		// invalid, so use a loop to derive the next valid child.
		var nextKey *hdkeychain.ExtendedKey
		for {
			// TODO Or: what is the difference between DeriveNonStandard and Derive?
			// Derive the next child in the chain branch.
			key, err := branchKey.DeriveNonStandard(nextIndex) // nolint:staticcheck
			if err != nil {
				// When this particular child is invalid, skip to the
				// next index.
				if err == hdkeychain.ErrInvalidChild {
					nextIndex++
					continue
				}

				str := fmt.Sprintf("failed to generate child %d",
					nextIndex)
				return nil, managerError(ErrKeyChain, str, err)
			}
			key.SetNet(s.rootManager.ChainParams())

			nextIndex++
			nextKey = key
			break
		}

		// Now that we know this key can be used, we'll create the
		// proper derivation path so this information can be available
		// to callers.
		derivationPath := DerivationPath{
			InternalAccount: account,
			Account:         acctInfo.acctKeyPub.ChildIndex(),
			Branch:          branchNum,
			Index:           nextIndex - 1,
		}

		// Create a new managed address from the public key, and zero
		// the next key after creating the managed address from it.
		pubKey, err := nextKey.ECPubKey()
		nextKey.Zero()
		if err != nil {
			return nil, err
		}
		addr, err := newManagedAddress(s, derivationPath, pubKey, nil)
		if err != nil {
			return nil, err
		}
		if err := s.validateNewAddress(acctInfo, addr); err != nil {
			return nil, err
		}
		addrs = append(addrs, addr)
	}

	if len(addrs) == 0 {
		return nil, nil
	}

	// Now that all addresses have been successfully generated, update the
	// database in a single transaction.
	for _, ma := range addrs {
		addressID := ma.Address().ScriptAddress()

		err := putChainedAddress(
			ns, &s.scope, addressID, account, ssFull,
			ma.derivationPath.Branch, ma.derivationPath.Index, adtChain,
		)
		if err != nil {
			return nil, maybeConvertDbError(err)
		}

		// Now that we've written the address, we'll read it back from
		// disk to ensure that it's the same address we have in memory.
		diskAddr, err := s.loadAddress(ns, ma.Address())
		if err != nil {
			return nil, maybeConvertDbError(err)
		}

		if ma.Address().String() != diskAddr.Address().String() {
			return nil, fmt.Errorf("%w (disk read): "+
				"expected %v, got %v", ErrAddrMismatch,
				diskAddr.Address().String(),
				ma.Address().String())
		}
	}

	// Once the transaction commits, cache the new addresses and move the branch's next index past them.
	onCommit := func() {
		// Since this closure will be called when the DB transaction
		// gets committed, we won't longer be holding the manager's
		// mutex at that point. We must therefore re-acquire it before
		// continuing.
		s.mtx.Lock()
		defer s.mtx.Unlock()

		for _, ma := range addrs {
			s.addrs[ma.Address().EncodeAddress()] = ma
		}

		// The next index of a branch only grows. Several calls in one transaction run their callbacks in call
		// order, each with a higher index, but the callbacks of a transaction run after the database lets the next
		// transaction start, so they can run after those of a later transaction. Keeping the highest index makes
		// the cache end at what the database holds either way.
		if internal {
			if nextIndex > acctInfo.nextInternalIndex {
				acctInfo.nextInternalIndex = nextIndex
			}
		} else if nextIndex > acctInfo.nextExternalIndex {
			acctInfo.nextExternalIndex = nextIndex
		}
	}
	ns.Tx().OnCommit(onCommit)

	return addrs, nil
}

// NextExternalAddresses returns the specified number of next chained addresses
// that are intended for external use from the address manager.
func (s *ScopedKeyManager) NextExternalAddresses(ns walletdb.ReadWriteBucket,
	account uint32, numAddresses uint32) ([]ManagedAddress, error) {

	// Enforce maximum account number.
	if account > MaxAccountNum {
		err := managerError(ErrAccountNumTooHigh, errAcctTooHigh, nil)
		return nil, err
	}

	s.mtx.Lock()
	defer s.mtx.Unlock()

	return s.nextAddresses(ns, account, numAddresses, false)
}

// NextInternalAddresses returns the specified number of next chained addresses
// that are intended for internal use such as change from the address manager.
func (s *ScopedKeyManager) NextInternalAddresses(ns walletdb.ReadWriteBucket,
	account uint32, numAddresses uint32) ([]ManagedAddress, error) {

	// Enforce maximum account number.
	if account > MaxAccountNum {
		err := managerError(ErrAccountNumTooHigh, errAcctTooHigh, nil)
		return nil, err
	}

	s.mtx.Lock()
	defer s.mtx.Unlock()

	return s.nextAddresses(ns, account, numAddresses, true)
}

// ExtendExternalAddresses ensures that all valid external keys through
// lastIndex are derived and stored in the wallet. This is used to ensure that
// wallet's persistent state catches up to a external child that was found
// during recovery.
func (s *ScopedKeyManager) ExtendExternalAddresses(ns walletdb.ReadWriteBucket,
	account uint32, lastIndex uint32) error {

	if account > MaxAccountNum {
		err := managerError(ErrAccountNumTooHigh, errAcctTooHigh, nil)
		return err
	}

	s.mtx.Lock()
	defer s.mtx.Unlock()

	return s.extendAddresses(ns, account, lastIndex, false)
}

// ExtendInternalAddresses ensures that all valid internal keys through
// lastIndex are derived and stored in the wallet. This is used to ensure that
// wallet's persistent state catches up to an internal child that was found
// during recovery.
func (s *ScopedKeyManager) ExtendInternalAddresses(ns walletdb.ReadWriteBucket,
	account uint32, lastIndex uint32) error {

	if account > MaxAccountNum {
		err := managerError(ErrAccountNumTooHigh, errAcctTooHigh, nil)
		return err
	}

	s.mtx.Lock()
	defer s.mtx.Unlock()

	return s.extendAddresses(ns, account, lastIndex, true)
}

// LastExternalAddress returns the external address of the account at the index before the branch's cached next index:
// the last one NextExternalAddresses or ExtendExternalAddresses created in a transaction that has committed. The
// address is derived from the account public key on each call. ErrAddressNotFound is returned if the account has no
// external address yet.
//
// This function will return an error if the provided account number is greater
// than the MaxAccountNum constant or there is no account information for the
// passed account.  Any other errors returned are generally unexpected.
func (s *ScopedKeyManager) LastExternalAddress(ns walletdb.ReadBucket,
	account uint32) (ManagedAddress, error) {

	// Enforce maximum account number.
	if account > MaxAccountNum {
		err := managerError(ErrAccountNumTooHigh, errAcctTooHigh, nil)
		return nil, err
	}

	s.mtx.Lock()
	defer s.mtx.Unlock()

	// Load account information for the passed account.  It is typically
	// cached, but if not it will be loaded from the database.
	acctInfo, err := s.loadAccountInfo(ns, account)
	if err != nil {
		return nil, err
	}

	if acctInfo.nextExternalIndex == 0 {
		return nil, managerError(ErrAddressNotFound, "no previous external address", nil)
	}

	index := acctInfo.nextExternalIndex - 1
	key, err := s.deriveKey(acctInfo.acctKeyPub, ExternalBranch, index)
	if err != nil {
		return nil, err
	}

	plain, err := s.keyToManaged(key, DerivationPath{
		InternalAccount: account,
		Account:         acctInfo.acctKeyPub.ChildIndex(),
		Branch:          ExternalBranch,
		Index:           index,
	}, nil)
	if err != nil {
		return nil, err
	}
	// The committed index can be newer than this reader's snapshot. New
	// addresses are cached by the same callback that advances the index.
	if cached, ok := s.addrs[plain.Address().EncodeAddress()]; ok {
		return cached, nil
	}
	// The common BIP86 case is a single lookup. A legacy output committed
	// to a script and was indexed under its tweaked output key instead.
	_, err = fetchAddress(ns, &s.scope, plain.Address().ScriptAddress())
	if err == nil {
		return plain, nil
	}
	if !IsError(err, ErrAddressNotFound) {
		return nil, err
	}
	var last ManagedAddress
	err = forEachAccountAddress(ns, &s.scope, account, func(row *dbChainAddressRow) error {
		if row.branch == ExternalBranch && row.index == index {
			var err error
			last, err = s.chainAddressRowToManaged(ns, row)
			return err
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if last == nil {
		return nil, managerError(ErrDatabase, "missing last external address", nil)
	}
	return last, nil
}

// NewAccount creates and returns a new account stored in the manager based on
// the given account name.  If an account with the same name already exists,
// ErrDuplicateAccount will be returned.  Since creating a new account requires
// access to the cointype keys (from which extended account keys are derived),
// it requires the manager to be unlocked.
func (s *ScopedKeyManager) NewAccount(ns walletdb.ReadWriteBucket, name string) (uint32, error) {
	s.mtx.Lock()
	defer s.mtx.Unlock()

	if s.rootManager.IsLocked() {
		return 0, managerError(ErrLocked, errLocked, nil)
	}

	// Fetch latest account, and create a new account in the same
	// transaction Fetch the latest account number to generate the next
	// account number
	account, err := fetchLastAccount(ns, &s.scope)
	if err != nil {
		return 0, err
	}
	account++

	// With the name validated, we'll create a new account for the new
	// contiguous account.
	if err := s.newAccount(ns, account, name); err != nil {
		return 0, err
	}

	return account, nil
}

// newAccount is a helper function that derives a new precise account number,
// and creates a mapping from the passed name to the account number in the
// database.
//
// NOTE: This function MUST be called with the manager lock held for writes.
func (s *ScopedKeyManager) newAccount(ns walletdb.ReadWriteBucket,
	account uint32, name string) error {

	// Validate the account name.
	if err := ValidateAccountName(name); err != nil {
		return err
	}

	// Check that account with the same name does not exist
	_, err := s.lookupAccount(ns, name)
	if err == nil {
		str := "account with the same name already exists"
		return managerError(ErrDuplicateAccount, str, err)
	}

	// Fetch the cointype key which will be used to derive the next account
	// extended keys
	_, coinTypePrivEnc, err := fetchCoinTypeKeys(ns, &s.scope)
	if err != nil {
		return err
	}

	// Decrypt the cointype key.
	serializedKeyPriv, err := s.rootManager.CryptoKeyPriv().Decrypt(coinTypePrivEnc)
	if err != nil {
		str := "failed to decrypt cointype serialized private key"
		return managerError(ErrLocked, str, err)
	}
	coinTypeKeyPriv, err := hdkeychain.NewKeyFromString(string(serializedKeyPriv))
	zero.Bytes(serializedKeyPriv)
	if err != nil {
		str := "failed to create cointype extended private key"
		return managerError(ErrKeyChain, str, err)
	}

	// Derive the account key using the cointype key
	acctKeyPriv, err := deriveAccountKey(coinTypeKeyPriv, account)
	coinTypeKeyPriv.Zero()
	if err != nil {
		str := "failed to convert private key for account"
		return managerError(ErrKeyChain, str, err)
	}
	acctKeyPub, err := acctKeyPriv.Neuter()
	if err != nil {
		str := "failed to convert public key for account"
		return managerError(ErrKeyChain, str, err)
	}

	// Encrypt the default account keys with the associated crypto keys.
	acctPubEnc, err := s.rootManager.CryptoKeyPub().Encrypt(
		[]byte(acctKeyPub.String()),
	)
	if err != nil {
		str := "failed to  encrypt public key for account"
		return managerError(ErrCrypto, str, err)
	}
	acctPrivEnc, err := s.rootManager.CryptoKeyPriv().Encrypt(
		[]byte(acctKeyPriv.String()),
	)
	if err != nil {
		str := "failed to encrypt private key for account"
		return managerError(ErrCrypto, str, err)
	}

	// The transaction creating the account sees the account before it as the last one, and accounts are never
	// deleted, so an entry cached for this number was left by a creation that rolled back. It is dropped so that the
	// account is loaded from its new row, and nothing holds it: the commit callbacks that captured it were dropped
	// with that rollback.
	delete(s.acctInfo, account)
	s.uncommittedAccts[account] = struct{}{}
	ns.Tx().OnCommit(func() {
		s.mtx.Lock()
		defer s.mtx.Unlock()

		delete(s.uncommittedAccts, account)
	})

	// We have the encrypted account extended keys, so save them to the
	// database
	err = putDefaultAccountInfo(
		ns, &s.scope, account, acctPubEnc, acctPrivEnc, 0, 0, name,
	)
	if err != nil {
		return err
	}

	// Save last account metadata
	return putLastAccount(ns, &s.scope, account)
}

// RenameAccount renames an account stored in the manager based on the given
// account number with the given name.  If an account with the same name
// already exists, ErrDuplicateAccount will be returned.
func (s *ScopedKeyManager) RenameAccount(ns walletdb.ReadWriteBucket,
	account uint32, name string) error {

	s.mtx.Lock()
	defer s.mtx.Unlock()

	// Ensure that a reserved account is not being renamed.
	if isReservedAccountNum(account) {
		str := "reserved account cannot be renamed"
		return managerError(ErrInvalidAccount, str, nil)
	}

	// Check that account with the new name does not exist
	_, err := s.lookupAccount(ns, name)
	if err == nil {
		str := "account with the same name already exists"
		return managerError(ErrDuplicateAccount, str, err)
	}

	// Validate account name
	if err := ValidateAccountName(name); err != nil {
		return err
	}

	row, err := fetchAccountInfo(ns, &s.scope, account)
	if err != nil {
		return err
	}

	// Remove the old name key from the account id index.
	if err = deleteAccountIDIndex(ns, &s.scope, account); err != nil {
		return err
	}

	// Remove the old name key from the account name index.
	if err = deleteAccountNameIndex(ns, &s.scope, row.name); err != nil {
		return err
	}

	return putDefaultAccountInfo(
		ns, &s.scope, account, row.pubKeyEncrypted,
		row.privKeyEncrypted, row.nextExternalIndex,
		row.nextInternalIndex, name,
	)
}

// lookupAccount loads account number stored in the manager for the given
// account name
//
// This function MUST be called with the manager lock held for reads.
func (s *ScopedKeyManager) lookupAccount(ns walletdb.ReadBucket, name string) (uint32, error) {
	return fetchAccountByName(ns, &s.scope, name)
}

// LookupAccount loads account number stored in the manager for the given
// account name
func (s *ScopedKeyManager) LookupAccount(ns walletdb.ReadBucket, name string) (uint32, error) {
	s.mtx.RLock()
	defer s.mtx.RUnlock()

	// The reserved imported account has a row on disk, but the manager does not serve it as an account.
	if isReservedAccountName(name) {
		return 0, managerError(ErrAccountNotFound, fmt.Sprintf("account name '%s' not found", name), nil)
	}
	return s.lookupAccount(ns, name)
}

// fetchUsed returns true if the provided address id was flagged used.
func (s *ScopedKeyManager) fetchUsed(ns walletdb.ReadBucket,
	addressID []byte) bool {

	return fetchAddressUsed(ns, &s.scope, addressID)
}

// MarkUsed updates the used flag for the provided address.
func (s *ScopedKeyManager) MarkUsed(ns walletdb.ReadWriteBucket,
	address btcutil.Address) error {

	if _, err := s.Address(ns, address); err != nil {
		return err
	}
	err := markAddressUsed(ns, &s.scope, address.ScriptAddress())
	if err != nil {
		return maybeConvertDbError(err)
	}
	return nil
}

// ChainParams returns the chain parameters for this address manager.
func (s *ScopedKeyManager) ChainParams() *chaincfg.Params {
	// NOTE: No need for mutex here since the net field does not change
	// after the manager instance is created.

	return s.rootManager.ChainParams()
}

// AccountName returns the account name for the given account number stored in
// the manager.
func (s *ScopedKeyManager) AccountName(ns walletdb.ReadBucket, account uint32) (string, error) {
	// The reserved imported account has a row on disk, but the manager does not serve it as an account.
	if isReservedAccountNum(account) {
		return "", managerError(ErrAccountNotFound, fmt.Sprintf("account %d not found", account), nil)
	}
	return fetchAccountName(ns, &s.scope, account)
}

// ForEachAccount calls the given function with each account stored in the
// manager, breaking early on error.
func (s *ScopedKeyManager) ForEachAccount(ns walletdb.ReadBucket,
	fn func(account uint32) error) error {

	return forEachAccount(ns, &s.scope, func(account uint32) error {
		// Skip the reserved imported account.
		if isReservedAccountNum(account) {
			return nil
		}
		return fn(account)
	})
}

// LastAccount returns the last account stored in the manager.
// If no accounts, returns twos-complement representation of -1
func (s *ScopedKeyManager) LastAccount(ns walletdb.ReadBucket) (uint32, error) {
	return fetchLastAccount(ns, &s.scope)
}

// ForEachAccountAddress calls the given function with each address of the
// given account stored in the manager, breaking early on error.
func (s *ScopedKeyManager) ForEachAccountAddress(ns walletdb.ReadBucket,
	account uint32, fn func(maddr ManagedAddress) error) error {

	s.mtx.Lock()
	defer s.mtx.Unlock()

	addrFn := func(row *dbChainAddressRow) error {
		managedAddr, err := s.chainAddressRowToManaged(ns, row)
		if err != nil {
			return err
		}
		return fn(managedAddr)
	}
	err := forEachAccountAddress(ns, &s.scope, account, addrFn)
	if err != nil {
		return maybeConvertDbError(err)
	}

	return nil
}

// ForEachActiveAddress calls the given function with each active address
// stored in the manager, breaking early on error.
func (s *ScopedKeyManager) ForEachActiveAddress(ns walletdb.ReadBucket,
	fn func(addr btcutil.Address) error) error {

	s.mtx.Lock()
	defer s.mtx.Unlock()

	addrFn := func(row *dbChainAddressRow) error {
		managedAddr, err := s.chainAddressRowToManaged(ns, row)
		if err != nil {
			return err
		}
		return fn(managedAddr.Address())
	}

	err := forEachActiveAddress(ns, &s.scope, addrFn)
	if err != nil {
		return maybeConvertDbError(err)
	}

	return nil
}
