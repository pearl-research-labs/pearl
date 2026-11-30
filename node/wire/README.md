wire
====

[![Build Status](https://github.com/pearl-research-labs/pearl/workflows/Build%20and%20Test/badge.svg)](https://github.com/pearl-research-labs/pearl/actions)
[![ISC License](http://img.shields.io/badge/license-ISC-blue.svg)](http://copyfree.org)
[![GoDoc](https://img.shields.io/badge/godoc-reference-blue.svg)](https://pkg.go.dev/github.com/pearl-research-labs/pearl/node/wire)
=======

Package wire implements the Pearl wire protocol.  A comprehensive suite of
tests with 100% test coverage is provided to ensure proper functionality.

This package has intentionally been designed so it can be used as a standalone
package for any projects needing to interface with Pearl peers at the wire
protocol level.

## Installation and Updating

This package is part of the `github.com/pearl-research-labs/pearl` module. Use it
as a dependency in your Go module:

```bash
$ go get github.com/pearl-research-labs/pearl/node/wire
```

## Pearl Message Overview

The Pearl protocol consists of exchanging messages between peers over the
BIP324 v2 encrypted transport. Each message is the contents of one transport
packet: a message type, which is a one-byte short ID or a zero byte followed by
the 12-byte command name, and then the payload. The transport frames, encrypts
and authenticates the packets, so a message carries no network magic, length or
checksum of its own. All encoding and decoding of the message type is handled by
this package.

To accomplish this, there is a generic interface for Pearl messages named
`Message` which allows messages of any type to be read, written, or passed
around through channels, functions, etc. In addition, concrete implementations
of most of the currently supported Pearl messages are provided. For these
supported messages, all of the details of marshalling and unmarshalling to and
from the wire using Pearl encoding are handled so the caller doesn't have to
concern themselves with the specifics.

## Reading Messages Example

In order to unmarshal Pearl messages from the wire, use the `ReadV2MessageN`
function. It accepts the decrypted contents of one v2 transport packet.
Example syntax is:

```Go
	// Use the most recent protocol version and message encoding supported
	// by the package.
	pver := wire.ProtocolVersion
	enc := wire.LatestEncoding

	// Reads and validates the Pearl message in plaintext using the
	// protocol version pver and the message encoding enc.  The returns
	// are a wire.Message, a []byte which contains the unmarshalled
	// raw payload, and a possible error.
	msg, rawPayload, err := wire.ReadV2MessageN(plaintext, pver, enc)
	if err != nil {
		// Log and handle the error
	}
```

See the package documentation for details on determining the message type.

## Writing Messages Example

In order to marshal Pearl messages to the wire, use the `WriteV2MessageN`
function. It accepts any `io.Writer`, but typically this will be a buffer whose
contents are then sent as one v2 transport packet. Example syntax to request
addresses from a remote peer is:

```Go
	// Use the most recent protocol version and message encoding supported
	// by the package.
	pver := wire.ProtocolVersion
	enc := wire.LatestEncoding

	// Create a new getaddr Pearl message.
	msg := wire.NewMsgGetAddr()

	// Writes a Pearl message msg to buf using the protocol version
	// pver and the message encoding enc.  The returns are the number
	// of bytes written and a possible error.
	_, err := wire.WriteV2MessageN(&buf, msg, pver, enc)
	if err != nil {
		// Log and handle the error
	}
```

## License

Package wire is licensed under the [copyfree](http://copyfree.org) ISC
License.
