$ErrorActionPreference = "Stop"

$pluginDir = Join-Path $env:USERPROFILE ".config\opencode\plugins"
New-Item -ItemType Directory -Force $pluginDir | Out-Null

$source = Join-Path $PSScriptRoot "qwen-single-system.js"
$dest = Join-Path $pluginDir "qwen-single-system.js"

Copy-Item $source $dest -Force

Write-Host "Installed Qwen/OpenCode system-message compatibility plugin:" -ForegroundColor Green
Write-Host "  $dest"
Write-Host ""
Write-Host "Completely restart OpenCode Desktop and start a new conversation."
