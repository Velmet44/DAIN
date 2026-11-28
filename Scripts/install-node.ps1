# install-node.ps1 - One-command DainNode install / update (Windows).
#
#   irm https://raw.githubusercontent.com/Velmet44/DAIN/main/Scripts/install-node.ps1 | iex
#
# Downloads the latest DainNode release, extracts it, writes coord_url +
# join_token into config.json (prompted), and prints how to run. Re-running
# updates to the newest build. No admin rights needed.
[CmdletBinding()]
param(
    [string]$Dir = (Join-Path $env:LOCALAPPDATA "DainNode"),
    [string]$CoordUrl = "wss://offset-stephanie-favourites-graduate.trycloudflare.com",
    [string]$JoinToken = "",
    [switch]$Run
)

$ErrorActionPreference = "Stop"

if (-not $JoinToken) {
    $JoinToken = Read-Host "Join token (from your coordinator operator)"
    if (-not $JoinToken) { throw "a join token is required - ask your coordinator operator" }
}

Write-Host "== DainNode install ==" -ForegroundColor Cyan
New-Item -ItemType Directory -Path $Dir -Force | Out-Null

$rel = Invoke-RestMethod "https://api.github.com/repos/Velmet44/DAIN/releases/latest"
$asset = @($rel.assets | Where-Object { $_.name -like "DainNode-*.zip" })[0]
if (-not $asset) { throw "no DainNode-*.zip asset in the latest release" }
Write-Host ("  release: {0}  asset: {1} ({2} MB)" -f $rel.tag_name, $asset.name, ([math]::Round($asset.size / 1MB)))

$zip = Join-Path $Dir "_dainnode.zip"
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zip
Expand-Archive -LiteralPath $zip -DestinationPath $Dir -Force
Remove-Item -LiteralPath $zip -Force

$exe = Get-ChildItem -LiteralPath $Dir -Recurse -Filter "DainNode.exe" | Select-Object -First 1
if (-not $exe) { throw "DainNode.exe not found after extract" }

# Merge connection settings into the shipped config.json (keeps the
# zip's other defaults; never bakes a token into a tracked file).
$cfgPath = Join-Path $exe.DirectoryName "config.json"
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
Write-Host "  Installed to: $($exe.DirectoryName)" -ForegroundColor Green
Write-Host "  Coordinator : $CoordUrl"
Write-Host ""
Write-Host ("  Run it: & '{0}'" -f $exe.FullName)
Write-Host "  First run downloads the model (~810 MB) and warms up - leave it running."
Write-Host ""
if ($Run) {
    Start-Process -FilePath $exe.FullName -WorkingDirectory $exe.DirectoryName
}
