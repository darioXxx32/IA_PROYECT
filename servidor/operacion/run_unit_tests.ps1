$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root
& .\venv\Scripts\python.exe -m unittest discover -s federated/tests -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
