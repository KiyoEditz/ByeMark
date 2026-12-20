param(
    [string]$KaggleUser = "yantimekarjaya",
    [string]$DatasetSlug = "byemark-proof-data",
    [string]$KernelSlug = "byemark-milestone-1-proof",
    [int]$MaxWaitSec = 600
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$StageDir = Join-Path $env:TEMP "byemark_kaggle_proof_stage"
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

# 1. Stage code bundle + sample Bilibili video
$ZipPath = Join-Path $StageDir "byemark_bundle.zip"
Push-Location $RepoRoot
try {
    Compress-Archive -Path "byemark","server","web","deploy","scripts","requirements.txt","pyproject.toml" -DestinationPath $ZipPath -Force
} finally {
    Pop-Location
}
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

Write-Host "[proof] Waiting 12s for Kaggle dataset to become ready..."
Start-Sleep -Seconds 12

# 3. Push GPU proof kernel
Write-Host "[proof] Pushing headless GPU kernel $KaggleUser/$KernelSlug..."
kaggle kernels push -p (Join-Path $RepoRoot "scripts\kaggle_proof")

# 4. Poll until COMPLETE or ERROR
$elapsed = 0
$finalStatus = ""
while ($elapsed -lt $MaxWaitSec) {
    Start-Sleep -Seconds 12
    $elapsed += 12
    $out = (kaggle kernels status "$KaggleUser/$KernelSlug" 2>&1) | Out-String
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
kaggle kernels output "$KaggleUser/$KernelSlug" -p $OutputDir

if ($finalStatus -ne "COMPLETE") {
    throw "Kaggle proof kernel did not complete cleanly (status=$finalStatus). Check logs in $OutputDir."
}
Write-Host "[proof] Milestone 1 proof complete! Check $OutputDir"
