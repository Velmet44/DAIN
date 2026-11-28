# install-node.ps1 - One-command DainNode install / update (Windows).
#
#   irm https://raw.githubusercontent.com/Velmet44/DAIN/main/Scripts/install-node.ps1 | iex
#
# Ensures Scoop, adds the DAIN bucket, installs (or updates) the node, writes
# coord_url + join_token into the persisted config.json, and prints how to run.
# The onedir bundle lives in %LOCALAPPDATA% (unsynced — Onedrive-safe).
# Re-running updates to the newest build without losing config or shards.
[CmdletBinding()]
param(
    [string]$CoordUrl = "wss://offset-stephanie-favourites-graduate.trycloudflare.com",
    [string]$JoinToken = "88888888",
    [string]$BucketUrl = "https://github.com/Velmet44/scoop-bucket",
    [switch]$Run
)

$ErrorActionPreference = "Stop"

function Ensure-Scoop {
    if (Get-Command scoop -ErrorAction SilentlyContinue) { return }
    Write-Host "  Installing Scoop (per-user, no admin needed)..."
    Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser -Force
    Invoke-RestMethod get.scoop.sh | Invoke-Expression
    $env:PATH = "$env:USERPROFILE\scoop\shims;$env:PATH"
    if (-not (Get-Command scoop -ErrorAction SilentlyContinue)) {
        throw "scoop install finished but scoop is not on PATH - open a new terminal and re-run"
    }
}

Write-Host "== DainNode install ==" -ForegroundColor Cyan
Ensure-Scoop

# An onedir install keeps DainNode.exe and its DLLs open while the node runs;
# Windows refuses to replace locked files, which would fail the update. Stop a
# running node first and remember to bring it back afterwards.
$wasRunning = $false
$nodeProcs = Get-Process -Name "DainNode" -ErrorAction SilentlyContinue
if ($nodeProcs) {
    $wasRunning = $true
    Write-Host "  Stopping running node so the update can replace its files..."
    $nodeProcs | Stop-Process -Force -ErrorAction Stop
    $nodeProcs | Wait-Process -Timeout 15 -ErrorAction SilentlyContinue
}

# Refresh Scoop itself + all bucket metadata so the install below always
# resolves the newest published build (the release is rolling).
Write-Host "  Refreshing Scoop and buckets..."
scoop update 2>&1 | Select-Object -Last 1 | Out-Null

$hasBucket = scoop bucket list 2>$null | Select-String -Pattern "^dain\s"
if (-not $hasBucket) {
    Write-Host "  Adding bucket: $BucketUrl"
    scoop bucket add dain $BucketUrl
}

# Scoop keys its download cache on URL + version, and the rolling `latest`
# release replaces the asset in place. A warm cache therefore reinstalls an
# old zip even when the manifest is current. Always drop the cached download
# for this app before installing/updating so every run fetches the new build.
scoop cache rm dainnode 2>$null | Out-Null

$hasApp = scoop list 2>$null | Select-String -Pattern "^dainnode\s"
if ($hasApp) {
    Write-Host "  Updating dainnode..."
    scoop update dainnode
} else {
    Write-Host "  Installing dainnode..."
    scoop install dainnode
}

$prefix = (scoop prefix dainnode).Trim()
if (-not $prefix) { throw "scoop prefix dainnode returned nothing" }
$exe = Join-Path $prefix "DainNode.exe"
if (-not (Test-Path -LiteralPath $exe)) { throw "DainNode.exe not found under $prefix" }

if (-not $JoinToken) {
    $JoinToken = Read-Host "Join token (from your coordinator operator)"
    if (-not $JoinToken) { throw "a join token is required" }
}

$cfgPath = Join-Path $prefix "config.json"
$cfg = if (Test-Path -LiteralPath $cfgPath) {
    Get-Content -LiteralPath $cfgPath -Raw | ConvertFrom-Json
} else {
    [pscustomobject]@{}
}
$cfg | Add-Member -NotePropertyName "coord_url" -NotePropertyValue $CoordUrl -Force
$cfg | Add-Member -NotePropertyName "join_token" -NotePropertyValue $JoinToken -Force
[System.IO.File]::WriteAllText(
    $cfgPath,
    ($cfg | ConvertTo-Json -Depth 4),
    (New-Object System.Text.UTF8Encoding($false))
)

Write-Host ""
Write-Host "  Installed: $exe" -ForegroundColor Green
Write-Host "  Coordinator: $CoordUrl"
Write-Host "  Config (kept across updates): $cfgPath"
Write-Host ""
Write-Host "  First run downloads the model and warms up - leave it running."
Write-Host ""
if ($Run -or $wasRunning) {
    Write-Host "  Starting node..."
    Start-Process -FilePath $exe -WorkingDirectory $prefix
    Write-Host "  Node restarted with the new build." -ForegroundColor Green
} else {
    Write-Host "  Run it: dainnode"
}
