# publish-release.ps1 — Build the node distribution and publish it to GitHub Releases.
#
#   powershell -ExecutionPolicy Bypass -File Scripts\publish-release.ps1 -Version 0.2.0
#   powershell -ExecutionPolicy Bypass -File Scripts\publish-release.ps1 -Version 0.2.0 -Notes "Bug fixes"
#   powershell -ExecutionPolicy Bypass -File Scripts\publish-release.ps1 -Version 0.2.0 -Draft
#
# Prerequisites:
#   - gh CLI authenticated (run: gh auth login)
#   - Node/dain_node/__init__.py __version__ matches -Version (the script updates it)

param(
    [Parameter(Mandatory = $true)]
    [string]$Version,

    [string]$Title = "",

    [string]$Notes = "",

    [switch]$Draft,

    [switch]$SkipBuild,

    [switch]$Force,

    [string]$ZipName = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

# ── 0. Preflight ─────────────────────────────────────────────────────────
foreach ($cmd in @("gh", "git")) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        Write-Host "$cmd not found. Install it first." -ForegroundColor Red
        exit 1
    }
}

$tag = if ($Version -eq "latest") { "latest" } else { "v$Version" }
Write-Host "== publish DainNode $tag ==" -ForegroundColor Cyan

# ── 1. Update __version__ in __init__.py ──────────────────────────────────
$initPy = Join-Path $root "Node\dain_node\__init__.py"
$pattern = '__version__\s*=\s*"([^"]+)"'
$match = Select-String -Path $initPy -Pattern $pattern
if (-not $match) {
    Write-Host "Cannot read version from $initPy" -ForegroundColor Red
    exit 1
}
$currentVer = $match.Matches[0].Groups[1].Value
# Rolling `latest` never rewrites the package version: it is the agent
# build version, decoupled from the release tag.
if ($Version -ne "latest" -and $currentVer -ne $Version) {
    Write-Host "  Updating __init__.py: $currentVer -> $Version"
    $content = Get-Content -LiteralPath $initPy -Raw
    $content = $content -replace '__version__\s*=\s*"[^"]+"', "__version__ = `"$Version`""
    # PowerShell 5.1 Set-Content -Encoding UTF8 writes a UTF-8 BOM, which Python's
    # tomllib rejects in pyproject.toml — write BOM-less UTF-8 explicitly.
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($initPy, $content, $utf8NoBom)
    # Also update pyproject.toml version field.
    $pyproject = Join-Path $root "Node\pyproject.toml"
    if (Test-Path -LiteralPath $pyproject) {
        $ptContent = Get-Content -LiteralPath $pyproject -Raw
        # Anchored to the start of the line so `target-version`/`max-version`
        # keys are never clobbered.
        $ptContent = $ptContent -replace '(?m)^version\s*=\s*"[^"]+"', "version = `"$Version`""
        [System.IO.File]::WriteAllText($pyproject, $ptContent, $utf8NoBom)
    }
} else {
    if ($Version -eq "latest") {
        Write-Host "  Rolling release: keeping package version $currentVer (tag is floating)"
    } else {
        Write-Host "  __init__.py already at $Version"
    }
}

# ── 2. Build the zip (unless skipped) ────────────────────────────────────
if (-not $SkipBuild) {
    Write-Host "`n  Building distribution..."
    $buildScript = Join-Path $PSScriptRoot "build-node.ps1"
    $buildArgs = @()
    if ($ZipName) { $buildArgs += "-ZipName"; $buildArgs += $ZipName }
    & powershell -ExecutionPolicy Bypass -File $buildScript @buildArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Build failed" -ForegroundColor Red
        exit 1
    }
}

# Locate the zip
$buildsDir = Join-Path $root "Builds"
$zipFileName = if ($ZipName) { $ZipName } else { "DainNode-v$Version.zip" }
$zipPath = Join-Path $buildsDir $zipFileName
if (-not (Test-Path -LiteralPath $zipPath)) {
    Write-Host "Expected zip not found: $zipPath" -ForegroundColor Red
    Write-Host "Run without -SkipBuild, or run build-node.ps1 first." -ForegroundColor Yellow
    exit 1
}
$sizeMB = [math]::Round((Get-Item -LiteralPath $zipPath).Length / 1MB, 1)
Write-Host "  Zip: $zipPath ($sizeMB MB)"

# ── 3. Git tag + push ────────────────────────────────────────────────────
Write-Host "`n  Creating git tag $tag ..."
$existingTag = git tag -l $tag 2>$null
if ($existingTag -eq $tag) {
    if (-not $Force) {
        Write-Host "  Tag $tag already exists. Reusing/repointing a released tag is" -ForegroundColor Red
        Write-Host "  destructive (clients already pin this version). Rerun with -Force to" -ForegroundColor Red
        Write-Host "  delete and recreate it." -ForegroundColor Red
        exit 1
    }
    Write-Host "  Tag $tag already exists, deleting remote tag (-Force)..."
    # Remove any existing GitHub release first — gh release create fails with
    # "already exists" if one is still attached to the tag.
    $releaseExists = gh release view $tag --json tagName 2>$null
    if ($LASTEXITCODE -eq 0) {
        gh release delete $tag --yes
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  Failed to delete existing release $tag" -ForegroundColor Red
            exit 1
        }
    }
    git tag -d $tag
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 1) {
        Write-Host "  Failed to delete local tag" -ForegroundColor Red
        exit 1
    }
    git push origin ":refs/tags/$tag"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  Failed to delete remote tag (is $tag already published?)" -ForegroundColor Red
        exit 1
    }
}
git tag -a $tag -m "DainNode $Version"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to create tag $tag" -ForegroundColor Red
    exit 1
}
git push origin $tag
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to push tag $tag" -ForegroundColor Red
    exit 1
}

# ── 4. Build release notes ───────────────────────────────────────────────
if (-not $Title) { $Title = "DainNode $Version" }
if (-not $Notes) {
    $Notes = @"
## DainNode v$Version

### Distribution

Download **DainNode-v$Version.zip**, extract, edit \`config.json\`, then run \`DainNode.exe\`.

| Field | Description |
|---|---|
| \`coord_url\` | WebSocket URL of the coordinator (e.g. \`ws://your-coordinator:8000\`) |
| \`join_token\` | Token to register with the coordinator |
| \`model\` | Model to load (e.g. \`dain-tiny-16L\`) |
| \`cache_dir\` | Where to store model shards |
| \`heartbeat_s\` | Heartbeat interval in seconds |

Editing \`config.json\` while the node is running triggers an automatic restart with the new settings.

### Changes

$Notes
"@
}

# ── 5. Create GitHub release ─────────────────────────────────────────────
$repoUrl = git remote get-url origin
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to resolve origin URL" -ForegroundColor Red
    exit 1
}
Write-Host "`n  Creating GitHub release $tag ..."
$releaseArgs = @(
    "release", "create", $tag,
    $zipPath,
    "--title", $Title,
    "--notes", $Notes,
    "--repo", $repoUrl
)
if ($Draft) {
    $releaseArgs += "--draft"
}
$releaseArgs += "--generate-notes"

& gh @releaseArgs
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to create GitHub release" -ForegroundColor Red
    exit 1
}

$repoUrl = git remote get-url origin
Write-Host ""
Write-Host "  Published!" -ForegroundColor Green
Write-Host "  Release: $repoUrl/releases/tag/$tag"
Write-Host ""
