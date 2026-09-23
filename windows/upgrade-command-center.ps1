[CmdletBinding()]
param(
    [string]$Package = "",

    [Parameter(Mandatory=$true)]
    [string]$Controller,

    [Parameter(Mandatory=$true)]
    [string]$UserName,

    [switch]$Check,
    [switch]$ControllerOnly,
    [switch]$Repair,
    [switch]$Rollback
)

$ErrorActionPreference = "Stop"

function Require-Command([string]$Name) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required Windows command '$Name' was not found. Install the Windows OpenSSH Client feature first."
    }
}

Require-Command ssh
Require-Command scp

$target = "$UserName@$Controller"

if ($Rollback) {
    Write-Host "Requesting rollback on $Controller..." -ForegroundColor Yellow
    & ssh $target 'APP="$HOME/.local/share/dgx-spark-command-center/app"; if [ ! -x "$APP/upgrade" ]; then echo "V5.2+ upgrade engine is not installed." >&2; exit 2; fi; "$APP/upgrade" --rollback --yes'
    if ($LASTEXITCODE -ne 0) { throw "Rollback failed." }
    exit 0
}

if (-not $Package) {
    throw "-Package is required unless -Rollback is used."
}
$resolved = (Resolve-Path $Package).Path
if (-not (Test-Path $resolved -PathType Leaf)) {
    throw "Package not found: $resolved"
}
if ([IO.Path]::GetExtension($resolved).ToLowerInvariant() -ne ".zip") {
    throw "Package must be a Command Center .zip release."
}

$remoteZip = "/tmp/dgxcc-upgrade-$([Guid]::NewGuid().ToString('N')).zip"
$remoteDir = "/tmp/dgxcc-upgrade-$([Guid]::NewGuid().ToString('N'))"

Write-Host "DGX Spark Command Center Windows Upgrade" -ForegroundColor Cyan
Write-Host "Controller: $Controller"
Write-Host "Package:    $resolved"
Write-Host
Write-Host "Uploading release package..."
& scp $resolved "${target}:$remoteZip"
if ($LASTEXITCODE -ne 0) { throw "Package upload failed." }

$flags = @()
if ($Check) { $flags += "--check" } else { $flags += "--yes" }
if ($ControllerOnly) { $flags += "--controller-only" }
if ($Repair) { $flags += "--repair" }
$flagText = ($flags -join " ")

$remote = @"
set -euo pipefail
cleanup() { rm -f '$remoteZip'; rm -rf '$remoteDir'; }
trap cleanup EXIT
rm -rf '$remoteDir'
mkdir -p '$remoteDir'
unzip -q '$remoteZip' -d '$remoteDir'
ROOT=`$(find '$remoteDir' -mindepth 1 -maxdepth 1 -type d | head -n 1)
if [ -z "`$ROOT" ] || [ ! -f "`$ROOT/VERSION" ] || [ ! -x "`$ROOT/upgrade" ]; then
  echo 'Invalid Command Center release package.' >&2
  exit 3
fi
cd "`$ROOT"
./upgrade $flagText
"@

Write-Host "Running version-aware upgrade on the controller..." -ForegroundColor Cyan
& ssh $target $remote
if ($LASTEXITCODE -ne 0) { throw "Command Center upgrade failed. The controller upgrader will have attempted automatic rollback if activation had started." }

if ($Check) {
    Write-Host "Upgrade check complete. No changes were made." -ForegroundColor Green
} else {
    Write-Host "Upgrade complete. Worker Sparks were updated by the controller unless -ControllerOnly was specified." -ForegroundColor Green
    Write-Host "Open the dashboard through your normal SSH tunnel and confirm Cluster Health." -ForegroundColor Green
}
