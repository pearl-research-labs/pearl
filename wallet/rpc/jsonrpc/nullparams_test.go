package jsonrpc

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// nullParams returns n parameters that are all JSON null.
func nullParams(n int) []json.RawMessage {
	return slices.Repeat([]json.RawMessage{json.RawMessage("null")}, n)
}

// paramRange returns how many parameters method requires and how many it accepts, found by unmarshalling requests of
// growing length.
func paramRange(t *testing.T, method string) (required, accepted int) {
	t.Helper()

	required = -1
	for n := range 16 {
		_, err := btcjson.UnmarshalCmd(&btcjson.Request{Jsonrpc: "1.0", Method: method, Params: nullParams(n), ID: 1})
		if err != nil {
			continue
		}
		if required < 0 {
			required = n
		}
		accepted = n
	}
	require.GreaterOrEqual(t, required, 0, "no parameter count unmarshals")
	return required, accepted
}

// TestNullOptionalParamsMeanOmitted checks, for every method the wallet handles and every optional parameter of it,
// that a request giving the parameter as JSON null is handled as the request that omits it, as Bitcoin Core does.
func TestNullOptionalParamsMeanOmitted(t *testing.T) {
	t.Parallel()

	positions := 0
	for method := range rpcHandlers {
		required, accepted := paramRange(t, method)
		omitted, err := btcjson.UnmarshalCmd(&btcjson.Request{
			Jsonrpc: "1.0", Method: method, Params: nullParams(required), ID: 1,
		})
		require.NoError(t, err, method)

		for n := required + 1; n <= accepted; n++ {
			request := &btcjson.Request{Jsonrpc: "1.0", Method: method, Params: nullParams(n), ID: 1}
			cmd, err := btcjson.UnmarshalCmd(request)
			require.NoError(t, err, method)
			defaultNullParams(request, cmd)
			assert.Equal(t, omitted, cmd, "%s with %d parameters", method, n)
			positions++
		}
	}
	require.Positive(t, positions, "no method with an optional parameter was checked")
}

// TestNullOptionalParamAnswersLikeOmitted checks through the handler table that a request with a null optional
// parameter gets the answer of the request without it.
func TestNullOptionalParamAnswersLikeOmitted(t *testing.T) {
	w := openV115Wallet(t)

	want, rpcErr := callHandler(t, w, "listaccounts")
	require.Nil(t, rpcErr)
	got, rpcErr := callHandler(t, w, "listaccounts", nil)
	require.Nil(t, rpcErr)
	assert.Equal(t, want, got)
}
