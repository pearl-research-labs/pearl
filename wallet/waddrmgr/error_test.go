// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package waddrmgr_test

import (
	"errors"
	"testing"

	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestManagerError(t *testing.T) {
	cause := errors.New("write failed")
	err := waddrmgr.ManagerError{
		ErrorCode:   waddrmgr.ErrDatabase,
		Description: "saving account",
		Err:         cause,
	}
	require.ErrorIs(t, err, cause)
	assert.True(t, waddrmgr.IsError(err, waddrmgr.ErrDatabase))
	assert.False(t, waddrmgr.IsError(err, waddrmgr.ErrCrypto))
	assert.False(t, waddrmgr.IsError(cause, waddrmgr.ErrDatabase))
	assert.Contains(t, err.Error(), err.Description)
	assert.Contains(t, err.Error(), cause.Error())
}
