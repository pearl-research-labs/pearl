#!/bin/sh
# Install the Pearl Desktop Wallet on macOS or Debian/Ubuntu.
#   curl -fsSL https://raw.githubusercontent.com/pearl-research-labs/pearl/master/apps/apps/pearl-desktop-wallet/install.sh | sh
# Install a specific version:
#   curl -fsSL https://raw.githubusercontent.com/pearl-research-labs/pearl/master/apps/apps/pearl-desktop-wallet/install.sh | sh -s 3.0.0
set -eu

REPO="pearl-research-labs/pearl"
APP="Pearl Wallet.app"
VERSION="${1:-}"

info() { printf 'pearl-wallet-install: %s\n' "$*"; }
die() {
	printf 'pearl-wallet-install: %s\n' "$*" >&2
	exit 1
}
sha256() {
	if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

command -v curl > /dev/null || die "curl is required"

# Wallet releases (pearl-wallet-vX.Y.Z) share this repository with node releases
# (vX.Y.Z), so GitHub's "latest release" is not necessarily a wallet release. Like the in-app
# updater, take the highest pearl-wallet-vX.Y.Z that is not marked as a pre-release.
if [ -z "$VERSION" ]; then
	VERSION=$(curl -fsSL "https://api.github.com/repos/${REPO}/releases?per_page=100" | tr -d '\n' |
		grep -o '"tag_name": *"pearl-wallet-v[0-9]*\.[0-9]*\.[0-9]*",[^{}]*"prerelease": *false' |
		cut -d'"' -f4 | sed 's/^pearl-wallet-v//' | sort -t. -k1,1n -k2,2n -k3,3n | tail -n 1) || true
	[ -n "$VERSION" ] || die "could not find the latest wallet release (GitHub API rate limit?); pass a version: sh -s 3.0.0"
fi
VERSION=${VERSION#pearl-wallet-v}
VERSION=${VERSION#v}
case "$VERSION" in
	'' | *[!0-9.]*) die "invalid version: ${VERSION}" ;;
esac

case "$(uname -s)" in
	Darwin)
		# Check the hardware, not uname -m, so a shell running under Rosetta still gets the arm64 build.
		if [ "$(sysctl -n hw.optional.arm64 2> /dev/null || true)" = "1" ]; then
			ASSET="Pearl.Wallet-${VERSION}-arm64.dmg"
		else
			ASSET="Pearl.Wallet-${VERSION}.dmg"
		fi
		;;
	Linux)
		[ "$(uname -m)" = "x86_64" ] || die "the desktop wallet is only built for x86_64 Linux"
		command -v apt-get > /dev/null || die "only Debian/Ubuntu (apt) is supported; get the .deb from https://github.com/${REPO}/releases"
		ASSET="pearl-desktop-wallet_${VERSION}_amd64.deb"
		;;
	*) die "unsupported OS: $(uname -s) (on Windows, use apps/apps/pearl-desktop-wallet/install.ps1)" ;;
esac

BASE="https://github.com/${REPO}/releases/download/pearl-wallet-v${VERSION}"
TMP=$(mktemp -d)
trap 'hdiutil detach -quiet "$TMP/mnt" 2> /dev/null || true; rm -rf "$TMP"' EXIT

info "downloading ${ASSET} (Pearl Wallet ${VERSION})"
curl -fL --progress-bar -o "${TMP}/${ASSET}" "${BASE}/${ASSET}" || die "download failed: ${BASE}/${ASSET}"
curl -fsSL -o "${TMP}/checksums.txt" "${BASE}/checksums.txt" || die "download failed: ${BASE}/checksums.txt"

# checksums.txt lists build paths ("./electron-macos-arm64/Pearl Wallet-3.0.0-arm64.dmg"), and
# GitHub turns spaces into dots in asset names, so compare on the normalized file name.
EXPECTED=$(awk -v asset="$ASSET" '{ h = $1; sub(/^[^ ]+ +/, ""); gsub(/ /, "."); sub(/.*\//, ""); if ($0 == asset) print h }' \
	"${TMP}/checksums.txt")
[ -n "$EXPECTED" ] && [ "$(sha256 "${TMP}/${ASSET}")" = "$EXPECTED" ] || die "SHA-256 verification failed for ${ASSET}"
info "verified SHA-256"

if [ "$(uname -s)" = "Darwin" ]; then
	# The wallet is not notarized. curl, unlike a browser, does not quarantine what it downloads,
	# so Gatekeeper does not block the app installed this way.
	DEST="/Applications"
	[ -w "$DEST" ] || DEST="${HOME}/Applications"
	DEST="${PEARL_WALLET_APP_DIR:-$DEST}"
	mkdir -p "$DEST"
	! pgrep -x "Pearl Wallet" > /dev/null || die "Pearl Wallet is running; quit it and re-run the installer"
	hdiutil attach -quiet -nobrowse -readonly -mountpoint "${TMP}/mnt" "${TMP}/${ASSET}"
	rm -rf "${DEST:?}/${APP}"
	ditto "${TMP}/mnt/${APP}" "${DEST}/${APP}"
	info "installed ${DEST}/${APP}"
	info "open it from Launchpad, or run: open \"${DEST}/${APP}\""
else
	SUDO=""
	[ "$(id -u)" -eq 0 ] || SUDO="sudo"
	# apt reads local packages as the unprivileged _apt user.
	chmod 755 "$TMP"
	chmod 644 "${TMP}/${ASSET}"
	# --allow-downgrades lets a pinned older version replace a newer one, as on macOS and Windows.
	$SUDO apt-get install -y --allow-downgrades "${TMP}/${ASSET}"
	info "installed; launch \"Pearl Wallet\" from your applications menu"
fi
