<#
.SYNOPSIS
  Run the complete ChurnGuard AI pipeline with one command.
.EXAMPLE
  .\scripts\run_pipeline.ps1                      # fast mode (laptop friendly)
  .\scripts\run_pipeline.ps1 -Mode full -NTrials 50
#>
param(
    [ValidateSet("fast", "full")][string]$Mode = "fast",
    [string]$Data = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    [int]$NTrials = 0,
    [switch]$SkipShap
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
if (-not (Test-Path $Data)) {
    throw "Dataset not found: $Data. Download the IBM Telco Customer Churn CSV and place it there (see data\README.md)."
}

$arguments = @("-m", "src.train", "--data", $Data, "--mode", $Mode)
if ($NTrials -gt 0) { $arguments += @("--n-trials", $NTrials) }
if ($SkipShap) { $arguments += "--skip-shap" }

& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Pipeline failed with exit code $LASTEXITCODE (see artifacts\reports\pipeline.log)." }
Write-Host "Done. Open artifacts\reports\final_report.md"
