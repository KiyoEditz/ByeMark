param(
    [string]$KaggleUser = "yantimekarjaya",
    [string]$DatasetSlug = "byemark-code",
    [string]$KernelSlug = "byemark-web-server",
    [string]$Message = "Push ByeMark bundle from local",
    [int]$DurationMinutes = 30,
    [int]$HeartbeatTimeoutSec = 90,
    [switch]$Detach,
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

# 2. Ephemeral ntfy.sh topic + secret shutdown token for Ctrl+C & disconnect quota safety
$NotifyTopic = ""
$NotifyUrl = ""
if (-not $NoRelay) {
    $rand = [Guid]::NewGuid().ToString("N").Substring(0, 14)
    $NotifyTopic = "byemark-qt-$rand"
    $NotifyUrl = "https://ntfy.sh/$NotifyTopic"
}

$ShutdownToken = [Guid]::NewGuid().ToString("N")
$EffectiveHbTimeout = if ($Detach -or $NoRelay -or $SkipWaitUrl) { 0 } else { $HeartbeatTimeoutSec }

$RuntimeCfg = @{
    mode = "serve"
    duration_minutes = $DurationMinutes
    notify_url = $NotifyUrl
    shutdown_token = $ShutdownToken
    heartbeat_timeout_sec = $EffectiveHbTimeout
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
Write-Host "[kaggle-push] Pushing headless GPU kernel $KaggleUser/$KernelSlug (auto-shutdown: ${DurationMinutes}m)..."
$pushOut = (& kaggle kernels push -p (Join-Path $RepoRoot "deploy\kaggle") 2>&1) | Out-String
Write-Host $pushOut.Trim()
if ($LASTEXITCODE -ne 0 -or $pushOut -match "Kernel push error") {
    throw "Kaggle rejected kernel push. If 'Maximum batch GPU session count' was reached, stop old active sessions at https://www.kaggle.com/code/$KaggleUser/$KernelSlug"
}

if ($NoRelay -or $SkipWaitUrl) {
    Write-Host "[kaggle-push] Kernel pushed! Auto-shutdown armed for ${DurationMinutes}m."
    Write-Host "  Check status: kaggle kernels status $KaggleUser/$KernelSlug"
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

if (-not $liveUrl) {
    Write-Host "[kaggle-push] Tunnel URL did not arrive within ${WaitUrlTimeoutSec}s."
    Write-Host "Check kernel status: kaggle kernels status $KaggleUser/$KernelSlug"
    exit 1
}

Write-Host ""
Write-Host "================================================================"
Write-Host "BYEMARK LIVE WEB CONVERTER: $liveUrl"
Write-Host "Auto-shutdown timer: ${DurationMinutes} minutes"
Write-Host "================================================================"

if ($Detach) {
    Write-Host "[kaggle-push] Detached mode: server will auto-shutdown after ${DurationMinutes} minutes."
    exit 0
}

# 6. Attached quota-guard loop: heartbeats every 20s + instant remote shutdown on Ctrl+C!
Write-Host "[kaggle-push] Quota guard active. Press Ctrl+C anytime to shut down Kaggle GPU immediately."
$headers = @{ "X-Shutdown-Token" = $ShutdownToken }
$sessionEnd = (Get-Date).AddMinutes($DurationMinutes)

try {
    while ((Get-Date) -lt $sessionEnd) {
        try {
            $null = Invoke-WebRequest -Uri "$liveUrl/api/admin/heartbeat" -Method Post -Headers $headers -UseBasicParsing -TimeoutSec 10
        } catch {
            Write-Host "[kaggle-push] Heartbeat warning (server may have stopped): $($_.Exception.Message)"
        }
        $remaining = [Math]::Max(0, [int](($sessionEnd - (Get-Date)).TotalMinutes))
        Write-Host -NoNewline "`r[kaggle-push] Live | Auto-shutdown in ~${remaining}m | Press Ctrl+C to stop GPU   "
        Start-Sleep -Seconds 20
    }
    Write-Host ""
    Write-Host "[kaggle-push] Session reached ${DurationMinutes}m auto-shutdown limit."
} finally {
    Write-Host ""
    Write-Host "[kaggle-push] Disconnecting -> sending immediate shutdown signal to Kaggle GPU..."
    try {
        $null = Invoke-WebRequest -Uri "$liveUrl/api/admin/shutdown" -Method Post -Headers $headers -UseBasicParsing -TimeoutSec 10
        Write-Host "[kaggle-push] Shutdown signal delivered! Kaggle GPU kernel is stopping now."
    } catch {
        Write-Host "[kaggle-push] Shutdown endpoint unreachable (kernel already stopping or will stop within ${EffectiveHbTimeout}s via heartbeat watchdog)."
    }
}
