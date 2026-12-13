# Install the Pearl Desktop Wallet on Windows.
#   irm https://raw.githubusercontent.com/pearl-research-labs/pearl/master/apps/apps/pearl-desktop-wallet/install.ps1 | iex
# Install a specific version:
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/pearl-research-labs/pearl/master/apps/apps/pearl-desktop-wallet/install.ps1))) 3.0.0
param([string]$Version)

$ErrorActionPreference = 'Stop'
# Windows PowerShell 5.1 draws Invoke-WebRequest progress so slowly that a ~100 MB download crawls.
$ProgressPreference = 'SilentlyContinue'
$Repo = 'pearl-research-labs/pearl'

# Wallet releases (pearl-wallet-vX.Y.Z) share this repository with node releases
# (vX.Y.Z), so GitHub's "latest release" is not necessarily a wallet release. Like the in-app
# updater, take the highest pearl-wallet-vX.Y.Z that is not marked as a pre-release.
if (-not $Version) {
	$Version = (Invoke-RestMethod "https://api.github.com/repos/$Repo/releases?per_page=100") |
		Where-Object { -not $_.prerelease -and $_.tag_name -match '^pearl-wallet-v\d+\.\d+\.\d+$' } |
		ForEach-Object { [version]$_.tag_name.Substring('pearl-wallet-v'.Length) } |
		Sort-Object -Descending | Select-Object -First 1
	if (-not $Version) { throw 'could not find the latest wallet release (GitHub API rate limit?)' }
}
$Version = "$Version" -replace '^(pearl-wallet-)?v', ''
if ($Version -notmatch '^\d+\.\d+\.\d+$') { throw "invalid version: $Version" }

$asset = "Pearl-Wallet-Setup-$Version.exe"
$base = "https://github.com/$Repo/releases/download/pearl-wallet-v$Version"
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("pearl-wallet-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
	Write-Host "pearl-wallet-install: downloading $asset (Pearl Wallet $Version)"
	Invoke-WebRequest -UseBasicParsing "$base/$asset" -OutFile "$tmp\$asset"
	Invoke-WebRequest -UseBasicParsing "$base/checksums.txt" -OutFile "$tmp\checksums.txt"

	# checksums.txt lists build paths ("./electron-windows/Pearl-Wallet-Setup-3.0.0.exe"), and
	# GitHub turns spaces into dots in asset names, so compare on the normalized file name.
	$expected = Get-Content "$tmp\checksums.txt" | ForEach-Object {
		$hash, $path = $_ -split '\s+', 2
		if (($path -split '/')[-1].Replace(' ', '.') -eq $asset) { $hash }
	} | Select-Object -First 1
	$actual = (Get-FileHash "$tmp\$asset" -Algorithm SHA256).Hash
	if (-not $expected -or $actual -ne $expected) { throw "SHA-256 verification failed for $asset" }
	Write-Host 'pearl-wallet-install: verified SHA-256; launching the setup wizard'

	# Files saved by Invoke-WebRequest carry no Mark-of-the-Web, so SmartScreen does not block the installer.
	$proc = Start-Process -FilePath "$tmp\$asset" -Wait -PassThru
	if ($proc.ExitCode -ne 0) { throw "installer exited with code $($proc.ExitCode)" }
	Write-Host 'pearl-wallet-install: done; launch "Pearl Wallet" from the Start menu'
} finally {
	Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
