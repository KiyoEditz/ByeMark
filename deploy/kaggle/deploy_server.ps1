param(
    [string]$KaggleUser = "yantimekarjaya",
    [string]$DatasetSlug = "byemark-code",
    [string]$KernelSlug = "byemark-web-server",
    [string]$Message = "Push ByeMark bundle from local",
    [int]$DurationMinutes = 510,
    [switch]$NoRelay,
    [switch]$SkipWaitUrl,
    [int]$WaitUrlTimeoutSec = 240
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$StageDir = Join-Path $env:TEMP "byemark_kaggle_code_stage"
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

# 1. Package local codebase into clean archive (Kaggle full push from local)
$ZipPath = Join-Path $StageDir "byemark_bundle.zip"
Push-Location $RepoRoot
try {
    Compress-Archive -Path "byemark","server","web","deploy","scripts","requirements.txt","pyproject.toml" -DestinationPath $ZipPath -Force
} finally {
    Pop-Location
}

# 2. Optional ephemeral ntfy.sh topic so Kaggle sends the live QuickTunnel URL back to this terminal
$NotifyTopic = ""
$NotifyUrl = ""
if (-not $NoRelay) {
    $rand = [Guid]::NewGuid().ToString("N").Substring(0, 14)
    $NotifyTopic = "byemark-qt-$rand"
    $NotifyUrl = "https://ntfy.sh/$NotifyTopic"
}

$RuntimeCfg = @{
    mode = "serve"
    duration_minutes = $DurationMinutes
    notify_url = $NotifyUrl
} | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText((Join-Path $StageDir "runtime_config.json"), $RuntimeCfg, [System.Text.UTF8Encoding]::new($false))

$Meta = @{
    title = "ByeMark Code Bundle"
    id = "$KaggleUser/$DatasetSlug"
    licenses = @(@{ name = "CC0-1.0" })
} | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText((Join-Path $StageDir "dataset-metadata.json"), $Meta, [System.Text.UTF8Encoding]::new($false))

# 3. Sync private dataset to Kaggle
Write-Host "[kaggle-push] Syncing private dataset $KaggleUser/$DatasetSlug..."
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$null = & kaggle datasets status "$KaggleUser/$DatasetSlug" 2>&1
$existsCode = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($existsCode -eq 0) {
    & kaggle datasets version -p $StageDir -m $Message
} else {
    & kaggle datasets create -p $StageDir
}
if ($LASTEXITCODE -ne 0) { throw "Failed to sync Kaggle dataset" }

Write-Host "[kaggle-push] Waiting for Kaggle dataset to reach 'ready' state..."
for ($w = 0; $w -lt 20; $w++) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $dsState = (& kaggle datasets status "$KaggleUser/$DatasetSlug" 2>&1) | Out-String
    $ErrorActionPreference = $prevEap
    if ($dsState.Trim() -eq "ready") { break }
    Start-Sleep -Seconds 5
}

# 4. Push headless GPU server kernel
Write-Host "[kaggle-push] Pushing headless GPU kernel $KaggleUser/$KernelSlug..."
& kaggle kernels push -p (Join-Path $RepoRoot "deploy\kaggle")
if ($LASTEXITCODE -ne 0) { throw "Failed to push Kaggle server kernel" }

if ($NoRelay -or $SkipWaitUrl) {
    Write-Host "[kaggle-push] Kernel pushed! Check status with:"
    Write-Host "  kaggle kernels status $KaggleUser/$KernelSlug"
    exit 0
}

# 5. Poll kernel status & ephemeral relay for the live QuickTunnel URL
Write-Host "[kaggle-push] Waiting for Kaggle GPU boot & Cloudflare Quick Tunnel URL (timeout ${WaitUrlTimeoutSec}s)..."
$elapsed = 0
$liveUrl = ""
while ($elapsed -lt $WaitUrlTimeoutSec) {
    Start-Sleep -Seconds 6
    $elapsed += 6

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $st = (& kaggle kernels status "$KaggleUser/$KernelSlug" 2>&1) | Out-String
    $ErrorActionPreference = $prevEap

    if ($st -match "ERROR" -or $st -match "CANCEL") {
        Write-Host "[kaggle-push] Kernel stopped unexpectedly: $($st.Trim())"
        break
    }

    try {
        $resp = Invoke-WebRequest -Uri "https://ntfy.sh/$NotifyTopic/json?poll=1&since=10m" -UseBasicParsing -TimeoutSec 8
        $rawText = if ($resp.Content -is [byte[]]) { [System.Text.Encoding]::UTF8.GetString($resp.Content) } else { [string]$resp.Content }
        foreach ($line in ($rawText -split "`n")) {
            if (-not $line.Trim()) { continue }
            $msgObj = $line | ConvertFrom-Json
            if ($msgObj.message -and $msgObj.message -match "https://[a-zA-Z0-9-]+\.trycloudflare\.com") {
                $liveUrl = $Matches[0]
            }
        }
    } catch {
        # Keep polling quietly
    }

    if ($liveUrl) { break }
    Write-Host "[kaggle-push] (${elapsed}s) $($st.Trim())"
}

if ($liveUrl) {
    Write-Host ""
    Write-Host "================================================================"
    Write-Host "BYEMARK LIVE WEB CONVERTER: $liveUrl"
    Write-Host "================================================================"
    Write-Host "Open the URL above from any phone, tablet, or desktop."
} else {
    Write-Host "[kaggle-push] Tunnel URL did not arrive within ${WaitUrlTimeoutSec}s."
    Write-Host "Check kernel status: kaggle kernels status $KaggleUser/$KernelSlug"
}
