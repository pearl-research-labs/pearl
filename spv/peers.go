package neutrino

import (
	"context"
	"errors"
	"fmt"
	"net"
	"regexp"
	"strconv"
	"strings"
)

var peerLabel = regexp.MustCompile(`(?i)^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$`)

// NormalizePeer validates a configured peer without resolving it.
func NormalizePeer(addr, defaultPort string) (string, error) {
	host, service, err := net.SplitHostPort(addr)
	if err != nil {
		host, service = addr, defaultPort
		if strings.HasPrefix(host, "[") && strings.HasSuffix(host, "]") {
			host = host[1 : len(host)-1]
			if net.ParseIP(host) == nil {
				return "", err
			}
		}
	}
	port, err := strconv.ParseUint(service, 10, 16)
	if err != nil || port == 0 {
		return "", fmt.Errorf("invalid peer port in %q", addr)
	}
	if ip := net.ParseIP(host); ip != nil {
		if ip.IsUnspecified() || ip.IsMulticast() {
			return "", fmt.Errorf("invalid peer IP %q", host)
		}
		host = ip.String()
	} else {
		name := strings.TrimSuffix(strings.ToLower(host), ".")
		if len(name) > 253 || strings.HasSuffix(name, ".onion") || strings.Trim(name, "0123456789.") == "" {
			return "", fmt.Errorf("invalid peer host %q", host)
		}
		for label := range strings.SplitSeq(name, ".") {
			if !peerLabel.MatchString(label) {
				return "", fmt.Errorf("invalid peer host %q", host)
			}
		}
		if name == "localhost" {
			host = "127.0.0.1"
		}
	}
	return net.JoinHostPort(host, strconv.Itoa(int(port))), nil
}

// Keep the configured name on the permanent request. The connection manager
// retries that request with bounded backoff, including after DNS failures.
type peerEndpoint string

func (p peerEndpoint) Network() string { return "tcp" }
func (p peerEndpoint) String() string  { return string(p) }

func (p peerEndpoint) dial(ctx context.Context, resolve func(string) ([]net.IP, error),
	dial func(net.Addr) (net.Conn, error)) (net.Conn, error) {

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	host, service, err := net.SplitHostPort(string(p))
	if err != nil {
		return nil, err
	}
	port, err := strconv.Atoi(service)
	if err != nil {
		return nil, err
	}
	ips := []net.IP{net.ParseIP(host)}
	if ips[0] == nil {
		ips, err = resolve(host)
		if err != nil {
			return nil, err
		}
	}
	err = errors.New("no usable peer addresses")
	for _, ip := range ips {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if ip.To16() == nil || ip.IsUnspecified() || ip.IsMulticast() {
			continue
		}
		var conn net.Conn
		conn, err = dial(&net.TCPAddr{IP: ip, Port: port})
		if err == nil {
			return conn, nil
		}
	}
	return nil, err
}
