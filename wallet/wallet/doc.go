// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

// Package wallet manages Oyster accounts, follows compact filters and
// records signed payments before announcing them to peers. The transaction
// store tracks reservations until confirmation, conflict or explicit removal.
package wallet
