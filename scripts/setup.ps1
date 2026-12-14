$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $projectRoot
uv --cache-dir "$projectRoot\.cache\uv" venv .venv --python 3.12
if ($LASTEXITCODE -ne 0) { throw 'Virtual environment setup failed' }
uv --cache-dir "$projectRoot\.cache\uv" pip install --python .venv\Scripts\python.exe -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed' }
$env:NODE_OPTIONS = '--use-system-ca'
Push-Location frontend
try {
    npm.cmd ci --cache "$projectRoot\.cache\npm" --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) { throw 'Frontend installation failed' }
} finally { Pop-Location }
Write-Host 'Setup finished. No training was run.'
