$ErrorActionPreference="Stop"
$PackageRoot=Split-Path -Parent $PSScriptRoot
$SuiteRoot=Split-Path -Parent $PackageRoot
Set-Location -LiteralPath $SuiteRoot
& "$PackageRoot\.venv\Scripts\python.exe" -m seirv_pinn.run_seirv --seeds 2026
