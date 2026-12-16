// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package btcjson_test

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/pearl-research-labs/pearl/node/btcjson"
	"github.com/stretchr/testify/require"
)

// TestIsValidIDType ensures the IsValidIDType function behaves as expected.
func TestIsValidIDType(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		id      interface{}
		isValid bool
	}{
		{"int", int(1), true},
		{"int8", int8(1), true},
		{"int16", int16(1), true},
		{"int32", int32(1), true},
		{"int64", int64(1), true},
		{"uint", uint(1), true},
		{"uint8", uint8(1), true},
		{"uint16", uint16(1), true},
		{"uint32", uint32(1), true},
		{"uint64", uint64(1), true},
		{"string", "1", true},
		{"nil", nil, true},
		{"float32", float32(1), true},
		{"float64", float64(1), true},
		{"bool", true, false},
		{"chan int", make(chan int), false},
		{"complex64", complex64(1), false},
		{"complex128", complex128(1), false},
		{"func", func() {}, false},
	}

	t.Logf("Running %d tests", len(tests))
	for i, test := range tests {
		if btcjson.IsValidIDType(test.id) != test.isValid {
			t.Errorf("Test #%d (%s) valid mismatch - got %v, "+
				"want %v", i, test.name, !test.isValid,
				test.isValid)
			continue
		}
	}
}

// TestMarshalResponse ensures the MarshalResponse function works as expected.
func TestMarshalResponse(t *testing.T) {
	t.Parallel()

	testID := 1
	tests := []struct {
		name     string
		result   interface{}
		jsonErr  *btcjson.RPCError
		expected []byte
	}{
		{
			name:     "ordinary bool result with no error",
			result:   true,
			jsonErr:  nil,
			expected: []byte(`{"jsonrpc":"1.0","result":true,"error":null,"id":1}`),
		},
		{
			name:   "result with error",
			result: nil,
			jsonErr: func() *btcjson.RPCError {
				return btcjson.NewRPCError(btcjson.ErrRPCBlockNotFound, "123 not found")
			}(),
			expected: []byte(`{"jsonrpc":"1.0","result":null,"error":{"code":-5,"message":"123 not found"},"id":1}`),
		},
	}

	t.Logf("Running %d tests", len(tests))
	for i, test := range tests {
		_, _ = i, test
		marshalled, err := btcjson.MarshalResponse(btcjson.RpcVersion1, testID, test.result, test.jsonErr)
		if err != nil {
			t.Errorf("Test #%d (%s) unexpected error: %v", i,
				test.name, err)
			continue
		}

		if !reflect.DeepEqual(marshalled, test.expected) {
			t.Errorf("Test #%d (%s) mismatched result - got %s, "+
				"want %s", i, test.name, marshalled,
				test.expected)
		}
	}
}

// TestMiscErrors tests a few error conditions not covered elsewhere.
func TestMiscErrors(t *testing.T) {
	t.Parallel()

	// Force an error in NewRequest by giving it a parameter type that is
	// not supported.
	_, err := btcjson.NewRequest(btcjson.RpcVersion1, nil, "test", []interface{}{make(chan int)})
	if err == nil {
		t.Error("NewRequest: did not receive error")
		return
	}

	// Force an error in MarshalResponse by giving it an id type that is not
	// supported.
	wantErr := btcjson.Error{ErrorCode: btcjson.ErrInvalidType}
	_, err = btcjson.MarshalResponse(btcjson.RpcVersion1, make(chan int), nil, nil)
	if jerr, ok := err.(btcjson.Error); !ok || jerr.ErrorCode != wantErr.ErrorCode {
		t.Errorf("MarshalResult: did not receive expected error - got "+
			"%v (%[1]T), want %v (%[2]T)", err, wantErr)
		return
	}

	// Force an error in MarshalResponse by giving it a result type that
	// can't be marshalled.
	_, err = btcjson.MarshalResponse(btcjson.RpcVersion1, 1, make(chan int), nil)
	if _, ok := err.(*json.UnsupportedTypeError); !ok {
		wantErr := &json.UnsupportedTypeError{}
		t.Errorf("MarshalResult: did not receive expected error - got "+
			"%v (%[1]T), want %T", err, wantErr)
		return
	}

	// Force an error in Request.UnmarshalJSON by giving it a JSON null,
	// which is not a request object.
	var request btcjson.Request
	err = json.Unmarshal([]byte("null"), &request)
	if jerr, ok := err.(btcjson.Error); !ok || jerr.ErrorCode != wantErr.ErrorCode {
		t.Errorf("Request.UnmarshalJSON: did not receive expected error - "+
			"got %v (%[1]T), want %v (%[2]T)", err, wantErr)
		return
	}
}

// TestRPCError tests the error output for the RPCError type.
func TestRPCError(t *testing.T) {
	t.Parallel()

	tests := []struct {
		in   *btcjson.RPCError
		want string
	}{
		{
			btcjson.ErrRPCInvalidRequest,
			"-32600: Invalid request",
		},
		{
			btcjson.ErrRPCMethodNotFound,
			"-32601: Method not found",
		},
	}

	t.Logf("Running %d tests", len(tests))
	for i, test := range tests {
		result := test.in.Error()
		if result != test.want {
			t.Errorf("Error #%d\n got: %s want: %s", i, result,
				test.want)
			continue
		}
	}
}

func TestRequestPreservesIntegerGrains(t *testing.T) {
	const body = `{"method":"getpaymentquote","params":["address",10000000000000001,1000]}`
	var request btcjson.Request
	require.NoError(t, json.Unmarshal([]byte(body), &request))
	cmd, err := btcjson.UnmarshalCmd(&request)
	require.NoError(t, err)
	require.IsType(t, &btcjson.GetPaymentQuoteCmd{}, cmd)
	require.Equal(t, int64(10_000_000_000_000_001), cmd.(*btcjson.GetPaymentQuoteCmd).Amount)
}

func TestReviewedPaymentGrains(t *testing.T) {
	const body = `{"method":"sendpayment","params":["address",9007199254740993,1000,1,` +
		`{"fee_limit":10000000000000001,"ancestors":[]}]}`
	var request btcjson.Request
	require.NoError(t, json.Unmarshal([]byte(body), &request))
	cmd, err := btcjson.UnmarshalCmd(&request)
	require.NoError(t, err)
	require.IsType(t, &btcjson.SendPaymentCmd{}, cmd)
	payment := cmd.(*btcjson.SendPaymentCmd)
	require.Equal(t, int64(9_007_199_254_740_993), payment.Amount)
	require.Equal(t, int64(10_000_000_000_000_001), payment.Review.FeeLimit)
}

func TestPaymentReviewInputs(t *testing.T) {
	txid := strings.Repeat("ab", 32)
	review := btcjson.PaymentReview{
		FeeLimit:  154,
		Ancestors: []string{},
		Inputs:    []btcjson.TransactionInput{{Txid: txid, Vout: 3}, {Txid: txid, Vout: 0}},
	}
	marshalled, err := btcjson.MarshalCmd(btcjson.RpcVersion1, 1,
		&btcjson.SendPaymentCmd{Address: "address", Amount: 1, FeeRate: 1000, MinConf: 1, Review: review})
	require.NoError(t, err)
	require.Contains(t, string(marshalled),
		`"inputs":[{"txid":"`+txid+`","vout":3},{"txid":"`+txid+`","vout":0}]`)
	var request btcjson.Request
	require.NoError(t, json.Unmarshal(marshalled, &request))
	cmd, err := btcjson.UnmarshalCmd(&request)
	require.NoError(t, err)
	require.Equal(t, review, cmd.(*btcjson.SendPaymentCmd).Review)
}

func TestPaymentReviewArguments(t *testing.T) {
	usage, err := btcjson.MethodUsageText("sendpayment")
	require.NoError(t, err)
	require.Contains(t, usage, `"fee_limit":n`)
	_, err = btcjson.NewCmd("sendpayment", "recipient", 10000, 1000, 1, "null")
	require.Error(t, err, "accepted null payment review")
}

// TestWholeWalletPaymentParams checks that getpaymentquote, getbalancesnapshot and sendpayment decode their positional
// arguments without an account, and that a request in the earlier form, with an account string first, is rejected
// rather than read with every argument shifted by one.
func TestWholeWalletPaymentParams(t *testing.T) {
	const review = `{"fee_limit":154,"max":false,"ancestors":[],"inputs":[]}`
	one, no := 1, false
	for _, tc := range []struct {
		name    string
		method  string
		params  string
		want    any
		errCode btcjson.ErrorCode
		errText string
	}{
		{
			name: "quote", method: "getpaymentquote", params: `["address",100000,1000,0,true]`,
			want: &btcjson.GetPaymentQuoteCmd{Address: "address", Amount: 100000, FeeRate: 1000, MinConf: new(0),
				Max: new(true)},
		},
		{
			name: "quote defaults", method: "getpaymentquote", params: `["address",100000,1000]`,
			want: &btcjson.GetPaymentQuoteCmd{Address: "address", Amount: 100000, FeeRate: 1000, MinConf: &one,
				Max: &no},
		},
		{
			name: "snapshot", method: "getbalancesnapshot", params: `[0]`,
			want: &btcjson.GetBalanceSnapshotCmd{MinConf: new(0)},
		},
		{
			name: "snapshot defaults", method: "getbalancesnapshot", params: `[]`,
			want: &btcjson.GetBalanceSnapshotCmd{MinConf: &one},
		},
		{
			name: "send", method: "sendpayment", params: `["address",100000,1000,1,` + review + `]`,
			want: &btcjson.SendPaymentCmd{Address: "address", Amount: 100000, FeeRate: 1000, MinConf: 1,
				Review: btcjson.PaymentReview{
					FeeLimit: 154, Ancestors: []string{}, Inputs: []btcjson.TransactionInput{},
				}},
		},
		{
			name: "old quote", method: "getpaymentquote", params: `["*","address",100000,1000]`,
			errCode: btcjson.ErrInvalidType, errText: "parameter #2 'amount' must be type int64 (got string)",
		},
		{
			name: "old quote with minconf", method: "getpaymentquote", params: `["","address",100000,1000,1]`,
			errCode: btcjson.ErrInvalidType, errText: "parameter #2 'amount' must be type int64 (got string)",
		},
		{
			name: "old quote with max", method: "getpaymentquote", params: `["default","address",0,1000,1,true]`,
			errCode: btcjson.ErrNumParams, errText: "wrong number of params (expected between 3 and 5, received 6)",
		},
		{
			name: "old snapshot", method: "getbalancesnapshot", params: `["*",1]`,
			errCode: btcjson.ErrNumParams, errText: "wrong number of params (expected between 0 and 1, received 2)",
		},
		{
			name: "old snapshot without minconf", method: "getbalancesnapshot", params: `["*"]`,
			errCode: btcjson.ErrInvalidType, errText: "parameter #1 'minconf' must be type int (got string)",
		},
		{
			name: "old send", method: "sendpayment", params: `["*","address",100000,1000,1,` + review + `]`,
			errCode: btcjson.ErrNumParams, errText: "wrong number of params (expected 5, received 6)",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var request btcjson.Request
			body := `{"jsonrpc":"1.0","id":1,"method":"` + tc.method + `","params":` + tc.params + `}`
			require.NoError(t, json.Unmarshal([]byte(body), &request))
			cmd, err := btcjson.UnmarshalCmd(&request)
			if tc.want != nil {
				require.NoError(t, err)
				require.Equal(t, tc.want, cmd)
				return
			}
			require.Nil(t, cmd)
			var jerr btcjson.Error
			require.ErrorAs(t, err, &jerr)
			require.Equal(t, tc.errCode, jerr.ErrorCode)
			require.Equal(t, tc.errText, jerr.Description)
		})
	}
}
