<#
.SYNOPSIS
  Create a virtual environment and install ChurnGuard AI dependencies (Windows PowerShell).
.EXAMPLE
  .\scripts\setup.ps1            # runtime + dev dependencies, then run the tests
  .\scripts\setup.ps1 -SkipTests
#>
param(
    [switch]$SkipTests
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$python = $null
foreach ($candidate in @("py -3.12", "py -3.13", "py -3.11", "python")) {
    $parts = $candidate.Split(" ")
    try {
        $version = & $parts[0] $parts[1..($parts.Length - 1)] --version 2>$null
        if ($version -match "Python 3\.(11|12|13)\.") { $python = $parts; break }
    } catch { }
}
if (-not $python) { throw "Python 3.11, 3.12, or 3.13 was not found. Install it from https://www.python.org/downloads/." }

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment in .venv ..."
    & $python[0] $python[1..($python.Length - 1)] -m venv .venv
}
$venvPython = ".\.venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements-dev.txt
Write-Host "Dependencies installed."

if (-not $SkipTests) {
    & $venvPython -m pytest
    if ($LASTEXITCODE -ne 0) { throw "Tests failed." }
}
Write-Host "Setup complete. Next: place the dataset in data\raw\ and run .\scripts\run_pipeline.ps1"
