$ErrorActionPreference="Stop"
$PackageRoot=Split-Path -Parent $PSScriptRoot
$SuiteRoot=Split-Path -Parent $PackageRoot
Set-Location -LiteralPath $SuiteRoot
& "$PackageRoot\.venv\Scripts\python.exe" -m seirv_wn_pinn.run_seirv_wn --seeds 2026
