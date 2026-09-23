param(
  [string]$ZipPath = ".\dgx-spark-command-center-v5.2.2.zip",
  [string]$Controller,
  [string]$UserName,
  [string[]]$Workers = @(),
  [switch]$UploadOnly
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $ZipPath -PathType Leaf)) {
  throw "ZIP not found: $ZipPath"
}
foreach ($command in @("scp", "ssh")) {
  if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
    throw "Windows OpenSSH '$command' is required. Install the OpenSSH Client optional feature."
  }
}

if (-not $UserName) { $UserName = Read-Host "DGX Spark username" }
if (-not $Controller) { $Controller = Read-Host "Controller Spark management IP or hostname" }
if (-not $UserName -or -not $Controller) { throw "A username and controller address are required." }

$resolvedZip = (Resolve-Path -LiteralPath $ZipPath).Path
$zipName = Split-Path -Leaf $resolvedZip
$targets = @($Controller) + @($Workers) | Select-Object -Unique

foreach ($target in $targets) {
  Write-Host "Uploading DGX Spark Command Center to $target..."
  & scp -- $resolvedZip "${UserName}@${target}:~/$zipName"
  if ($LASTEXITCODE -ne 0) { throw "Upload to $target failed." }
}

if (-not $UploadOnly) {
  $remoteInstall = 'set -e; stage="$HOME/dgxcc-stage"; rm -rf -- "$stage"; mkdir -p "$stage"; unzip -oq "$HOME/' + $zipName + '" -d "$stage"; root=$(find "$stage" -mindepth 1 -maxdepth 1 -type d -print -quit); test -n "$root"; chmod +x "$root/install.sh" "$root/upgrade"; if [ -f "$HOME/.local/share/dgx-spark-command-center/app/VERSION" ]; then "$root/upgrade" --yes; else bash "$root/install.sh" --noninteractive --yes; fi'
  Write-Host "Running version-aware controller install/upgrade on $Controller..."
  & ssh "${UserName}@${Controller}" $remoteInstall
  if ($LASTEXITCODE -ne 0) { throw "Controller installation failed. The previous application remains available for rollback." }
}

Write-Host ""
Write-Host "DGX Spark Command Center transfer complete." -ForegroundColor Green
if ($UploadOnly) {
  Write-Host "The package was uploaded but not installed."
} else {
  Write-Host "Next: ssh ${UserName}@${Controller}"
  Write-Host "New install: run ~/.local/bin/dgx-spark setup"
  Write-Host "Existing cluster upgrade: prefer windows\upgrade-command-center.ps1 or the package ./upgrade script"
}
