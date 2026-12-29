$ErrorActionPreference = 'Stop'
$py = "$PSScriptRoot/.venv/Scripts/python.exe"
if (!(Test-Path -LiteralPath $py)) { $py = "$PSScriptRoot/../.venv/Scripts/python.exe" }
Push-Location -LiteralPath $PSScriptRoot
try { & $py -E -s -B -m run_pipeline } finally { Pop-Location }
if ($LASTEXITCODE) { throw "Python failed | $LASTEXITCODE" }
