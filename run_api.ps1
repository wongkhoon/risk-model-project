$ErrorActionPreference = 'Stop'
$py = "$PSScriptRoot/.venv/Scripts/python.exe"
if (!(Test-Path -LiteralPath $py)) { $py = "$PSScriptRoot/../.venv/Scripts/python.exe" }
Push-Location -LiteralPath $PSScriptRoot
try { & $py -E -s -B -m uvicorn app:app --host 127.0.0.1 --port 8000 } finally { Pop-Location }
if ($LASTEXITCODE) { throw "Python failed | $LASTEXITCODE" }
