<#
.SYNOPSIS
  Delete generated artifacts (models, figures, metrics, reports). Keeps .gitkeep files.
.EXAMPLE
  .\scripts\clean_artifacts.ps1
  .\scripts\clean_artifacts.ps1 -IncludeProcessed -Force
#>
param(
    [switch]$IncludeProcessed,
    [switch]$Force
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$targets = @("artifacts\models", "artifacts\figures", "artifacts\metrics", "artifacts\reports")
if ($IncludeProcessed) { $targets += "data\processed" }

if (-not $Force) {
    $answer = Read-Host "Delete generated files in: $($targets -join ', ')? (y/N)"
    if ($answer -notmatch "^[yY]") { Write-Host "Cancelled."; return }
}
foreach ($folder in $targets) {
    if (Test-Path $folder) {
        Get-ChildItem -Path $folder -Recurse -Force |
            Where-Object { -not $_.PSIsContainer -and $_.Name -ne ".gitkeep" } |
            Remove-Item -Force
        Write-Host "Cleaned $folder"
    }
}
