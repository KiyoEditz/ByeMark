param(
    [string]$KaggleUser = "",
    [string]$DatasetSlug = "byemark-code",
    [string]$KernelSlug = "byemark-web-server",
    [string]$Message = "Push ByeMark bundle from local",
    [int]$IdleMinutes = 30,
    [int]$DurationMinutes = 0,
    [string]$BackupDir = "",
    [switch]$Detach,
    [switch]$NoRelay,
    [int]$WaitUrlTimeoutSec = 240
)

$ErrorActionPreference = "Stop"
$effectiveIdle = if ($DurationMinutes -gt 0) { $DurationMinutes } else { $IdleMinutes }
$controller = Join-Path $PSScriptRoot "controller.py"

$pyArgs = @(
    $controller,
    "--dataset-slug", $DatasetSlug,
    "--kernel-slug", $KernelSlug,
    "--message", $Message,
    "--idle-minutes", "$effectiveIdle",
    "--wait-url-timeout", "$WaitUrlTimeoutSec"
)
if ($KaggleUser) { $pyArgs += @("--kaggle-user", $KaggleUser) }
if ($BackupDir) { $pyArgs += @("--backup-dir", $BackupDir) }
if ($Detach) { $pyArgs += "--detach" }
if ($NoRelay) { $pyArgs += "--no-relay" }

& python @pyArgs
exit $LASTEXITCODE
