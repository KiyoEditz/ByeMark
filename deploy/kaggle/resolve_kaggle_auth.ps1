<#
.SYNOPSIS
    Resolves Kaggle credentials with clear priority:
      Priority 1: deploy/config/kaggle.json (project-local override)
      Priority 2: Default Kaggle CLI package (~/.kaggle/kaggle.json or KAGGLE_* env vars)

.NOTES
    Never prints API keys or tokens. Exports only non-secret username & source metadata
    and configures process-scoped environment variables for the `kaggle` CLI.
#>

function Resolve-ByeMarkKaggleAuth {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RepoRoot,
        [string]$OverrideUser = ""
    )

    $configDir = Join-Path $RepoRoot "deploy\config"
    $localJsonPath = Join-Path $configDir "kaggle.json"
    $placeholders = @("ISI_USERNAME_KAGGLE_KAMU", "ISI_API_KEY_KAGGLE_KAMU", "YOUR_USERNAME", "YOUR_KEY", "")

    # --- Priority 1: deploy/config/kaggle.json ---
    if (Test-Path $localJsonPath) {
        try {
            $raw = Get-Content -Path $localJsonPath -Raw -Encoding UTF8
            $parsed = $raw | ConvertFrom-Json
            $u = if ($parsed.username) { ([string]$parsed.username).Trim() } else { "" }
            $k = if ($parsed.key) { ([string]$parsed.key).Trim() } elseif ($parsed.token) { ([string]$parsed.token).Trim() } else { "" }

            $validUser = ($u -ne "") -and ($placeholders -notcontains $u)
            $validKey = ($k -ne "") -and ($placeholders -notcontains $k)

            if ($validUser -and $validKey) {
                # Scope credentials strictly to this process so global ~/.kaggle is untouched
                $env:KAGGLE_CONFIG_DIR = $configDir
                if ($k -like "KGAT_*") {
                    $env:KAGGLE_API_TOKEN = $k
                    $env:KAGGLE_USERNAME = $u
                    Remove-Item Env:KAGGLE_KEY -ErrorAction SilentlyContinue
                } else {
                    $env:KAGGLE_USERNAME = $u
                    $env:KAGGLE_KEY = $k
                    Remove-Item Env:KAGGLE_API_TOKEN -ErrorAction SilentlyContinue
                }

                $finalUser = if ($OverrideUser) { $OverrideUser } else { $u }
                Write-Host "[kaggle-auth] Priority 1 active -> deploy/config/kaggle.json (account: $finalUser)"
                return [PSCustomObject]@{
                    Username = $finalUser
                    Source   = "deploy/config/kaggle.json"
                    Priority = 1
                }
            } else {
                Write-Host "[kaggle-auth] deploy/config/kaggle.json found but incomplete/placeholder -> falling back to Kaggle package."
            }
        } catch {
            Write-Host "[kaggle-auth] deploy/config/kaggle.json could not be parsed -> falling back to Kaggle package."
        }
    }

    # --- Priority 2: Global Kaggle CLI package (~/.kaggle/kaggle.json or env) ---
    Remove-Item Env:KAGGLE_CONFIG_DIR -ErrorAction SilentlyContinue
    $resolvedUser = $OverrideUser

    $globalJson = Join-Path $env:USERPROFILE ".kaggle\kaggle.json"
    if (-not $resolvedUser -and (Test-Path $globalJson)) {
        try {
            $gp = (Get-Content -Path $globalJson -Raw -Encoding UTF8) | ConvertFrom-Json
            if ($gp.username) { $resolvedUser = ([string]$gp.username).Trim() }
        } catch {}
    }

    if (-not $resolvedUser -and $env:KAGGLE_USERNAME) {
        $resolvedUser = $env:KAGGLE_USERNAME.Trim()
    }

    if (-not $resolvedUser) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $cfgOut = (& kaggle config view 2>&1) | Out-String
        $ErrorActionPreference = $prevEap
        if ($cfgOut -match "username:\s*([^\r\n\s]+)") {
            $cand = $Matches[1].Trim()
            if ($cand -and $cand -ne "None") { $resolvedUser = $cand }
        }
    }

    if (-not $resolvedUser) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $listOut = (& kaggle kernels list --mine --page-size 1 2>&1) | Out-String
        $ErrorActionPreference = $prevEap
        foreach ($ln in ($listOut -split "`n")) {
            if ($ln -match "^([A-Za-z0-9_-]+)/[A-Za-z0-9_-]+\s+") {
                $resolvedUser = $Matches[1].Trim()
                break
            }
        }
    }

    if (-not $resolvedUser) {
        throw "No Kaggle credentials found. Put your token in deploy/config/kaggle.json or authenticate the Kaggle CLI (~/.kaggle/kaggle.json). See deploy/config/README.md."
    }

    Write-Host "[kaggle-auth] Priority 2 active -> Kaggle CLI package (account: $resolvedUser)"
    return [PSCustomObject]@{
        Username = $resolvedUser
        Source   = "kaggle-cli-package"
        Priority = 2
    }
}

function New-ByeMarkCodeBundle {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RepoRoot,
        [Parameter(Mandatory = $true)]
        [string]$DestinationZip
    )

    # Stage clean code copy WITHOUT deploy/config/kaggle.json or any secrets
    $bundleStage = Join-Path $env:TEMP ("byemark_bundle_src_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
    New-Item -ItemType Directory -Force -Path $bundleStage | Out-Null
    try {
        foreach ($dir in @("byemark", "server", "web", "scripts")) {
            Copy-Item -Path (Join-Path $RepoRoot $dir) -Destination (Join-Path $bundleStage $dir) -Recurse -Force
        }
        # Copy deploy/ excluding deploy/config/kaggle.json
        $deployDst = Join-Path $bundleStage "deploy"
        New-Item -ItemType Directory -Force -Path $deployDst | Out-Null
        Copy-Item -Path (Join-Path $RepoRoot "deploy\launch.py") -Destination (Join-Path $deployDst "launch.py") -Force
        Copy-Item -Path (Join-Path $RepoRoot "deploy\kaggle") -Destination (Join-Path $deployDst "kaggle") -Recurse -Force
        Copy-Item -Path (Join-Path $RepoRoot "deploy\colab") -Destination (Join-Path $deployDst "colab") -Recurse -Force

        foreach ($f in @("requirements.txt", "pyproject.toml")) {
            Copy-Item -Path (Join-Path $RepoRoot $f) -Destination (Join-Path $bundleStage $f) -Force
        }

        # Clean __pycache__ and any stray kaggle.json inside staged bundle
        Get-ChildItem -Path $bundleStage -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
        Get-ChildItem -Path $bundleStage -Recurse -File -Filter "kaggle.json" -ErrorAction SilentlyContinue | Remove-Item -Force

        Push-Location $bundleStage
        try {
            Compress-Archive -Path "*" -DestinationPath $DestinationZip -Force
        } finally {
            Pop-Location
        }
    } finally {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $bundleStage
    }
}
