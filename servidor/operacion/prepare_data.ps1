$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root
$Py = Join-Path $Root 'venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { throw "Project venv not found: $Py" }
& $Py -m federated.data_prep.prepare_data --config servidor/operacion/config-local.json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py -m federated.data_prep.prepare_data --config servidor/operacion/config-rabbitmq.json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
