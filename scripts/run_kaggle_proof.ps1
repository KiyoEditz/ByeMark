param(
    [string]$KaggleUser = "",
    [string]$DatasetSlug = "byemark-proof-data",
    [string]$KernelSlug = "byemark-milestone-1-proof",
    [int]$MaxWaitSec = 600
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
. (Join-Path $RepoRoot "deploy\kaggle\resolve_kaggle_auth.ps1")

# 0. Resolve Kaggle account (Priority 1: deploy/config/kaggle.json -> Priority 2: Kaggle CLI package)
$auth = Resolve-ByeMarkKaggleAuth -RepoRoot $RepoRoot -OverrideUser $KaggleUser
$KaggleUser = $auth.Username

$StageDir = Join-Path $env:TEMP "byemark_kaggle_proof_stage"
$KernelStageDir = Join-Path $env:TEMP "byemark_kaggle_proof_kernel_stage"
foreach ($d in @($StageDir, $KernelStageDir)) {
    if (Test-Path $d) { Remove-Item -Recurse -Force $d }
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

# 1. Stage secret-free code bundle + sample video
$ZipPath = Join-Path $StageDir "byemark_bundle.zip"
New-ByeMarkCodeBundle -RepoRoot $RepoRoot -DestinationZip $ZipPath

$SampleVideo = Get-ChildItem $RepoRoot -Filter "*.mp4" | Select-Object -First 1
if (-not $SampleVideo) { throw "No sample .mp4 video found in $RepoRoot" }
Copy-Item $SampleVideo.FullName (Join-Path $StageDir $SampleVideo.Name)

$Meta = @{
    title = "ByeMark Milestone 1 Proof Data"
    id = "$KaggleUser/$DatasetSlug"
    licenses = @(@{ name = "CC0-1.0" })
} | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText((Join-Path $StageDir "dataset-metadata.json"), $Meta, [System.Text.UTF8Encoding]::new($false))

# 2. Upload private dataset
Write-Host "[proof] Uploading private dataset $KaggleUser/$DatasetSlug..."
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$null = & kaggle datasets status "$KaggleUser/$DatasetSlug" 2>&1
$existsCode = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($existsCode -eq 0) {
    & kaggle datasets version -p $StageDir -m "Update Milestone 1 proof bundle"
} else {
    & kaggle datasets create -p $StageDir
}
if ($LASTEXITCODE -ne 0) { throw "Failed to upload Kaggle dataset" }

Write-Host "[proof] Waiting for Kaggle dataset to reach 'ready' state..."
for ($w = 0; $w -lt 20; $w++) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $dsState = (& kaggle datasets status "$KaggleUser/$DatasetSlug" 2>&1) | Out-String
    $ErrorActionPreference = $prevEap
    if ($dsState.Trim() -eq "ready") { break }
    Start-Sleep -Seconds 5
}

# 3. Generate dynamic kernel-metadata.json for active account and push GPU proof kernel
Copy-Item (Join-Path $RepoRoot "scripts\kaggle_proof\kaggle_proof_runner.py") (Join-Path $KernelStageDir "kaggle_proof_runner.py") -Force
$KernelMeta = @{
    id = "$KaggleUser/$KernelSlug"
    title = "ByeMark Milestone 1 Proof"
    code_file = "kaggle_proof_runner.py"
    language = "python"
    kernel_type = "script"
    is_private = $true
    enable_gpu = $true
    enable_tpu = $false
    enable_internet = $true
    dataset_sources = @("$KaggleUser/$DatasetSlug")
    competition_sources = @()
    kernel_sources = @()
} | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText((Join-Path $KernelStageDir "kernel-metadata.json"), $KernelMeta, [System.Text.UTF8Encoding]::new($false))

Write-Host "[proof] Pushing headless GPU kernel $KaggleUser/$KernelSlug..."
$pushOut = (& kaggle kernels push -p $KernelStageDir 2>&1) | Out-String
Write-Host $pushOut.Trim()
if ($LASTEXITCODE -ne 0 -or $pushOut -match "Kernel push error") {
    throw "Kaggle rejected proof kernel push."
}

# 4. Poll until COMPLETE or ERROR
$elapsed = 0
$finalStatus = ""
while ($elapsed -lt $MaxWaitSec) {
    Start-Sleep -Seconds 12
    $elapsed += 12
    $out = (& kaggle kernels status "$KaggleUser/$KernelSlug" 2>&1) | Out-String
    Write-Host "[proof] (${elapsed}s) $($out.Trim())"
    if ($out -match "COMPLETE") {
        $finalStatus = "COMPLETE"
        break
    }
    if ($out -match "ERROR" -or $out -match "CANCEL") {
        $finalStatus = "ERROR"
        break
    }
}

$OutputDir = Join-Path $RepoRoot "outputs\proof"
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
Write-Host "[proof] Downloading kernel outputs & logs to $OutputDir..."
& kaggle kernels output "$KaggleUser/$KernelSlug" -p $OutputDir

if ($finalStatus -ne "COMPLETE") {
    throw "Kaggle proof kernel did not complete cleanly (status=$finalStatus). Check logs in $OutputDir."
}
Write-Host "[proof] Milestone 1 proof complete! Check $OutputDir"
