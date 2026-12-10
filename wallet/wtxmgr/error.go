// Copyright (c) 2025-2026 The Pearl Research Labs
// Copyright (c) 2015-2016 The Decred developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wtxmgr

import "errors"

// Kinds of store errors, matched with errors.Is.
var (
	// ErrData means data stored in the transaction store is missing, of the wrong size, or inconsistent with
	// other stored data. Recovering from it requires rebuilding all transaction history or manual database surgery.
	ErrData = errors.New("transaction store data error")

	// ErrNoExists means the store cannot be opened because the namespace holds no store.
	ErrNoExists = errors.New("transaction store does not exist")

	// ErrNeedsUpgrade means the store cannot be opened because it has an older version.
	ErrNeedsUpgrade = errors.New("transaction store needs an upgrade")

	// ErrUnknownVersion means the store cannot be opened because its version is newer than this software knows.
	ErrUnknownVersion = errors.New("transaction store version is unknown")
)

// kindError is an error of one of the kinds above. Its text is desc, followed by the text of err if there is one;
// errors.Is matches both its kind and err.
type kindError struct {
	kind error
	desc string
	err  error
}

func (e kindError) Error() string {
	if e.err != nil {
		return e.desc + ": " + e.err.Error()
	}
	return e.desc
}

func (e kindError) Unwrap() []error {
	if e.err != nil {
		return []error{e.kind, e.err}
	}
	return []error{e.kind}
}

func storeError(kind error, desc string, err error) error {
	return kindError{kind: kind, desc: desc, err: err}
}
