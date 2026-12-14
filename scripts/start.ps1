$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $projectRoot
New-Item -ItemType Directory -Force logs | Out-Null
$existing = netstat -ano -p tcp | Select-String ':3000\s|:8000\s' | Select-String 'LISTENING'
if ($existing) { throw 'Port 3000 or 8000 is already in use. Close the existing app or run services manually with different ports.' }
$backendCommand = "Set-Location -LiteralPath '$projectRoot'; & '$projectRoot\.venv\Scripts\python.exe' -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
$frontendCommand = "Set-Location -LiteralPath '$projectRoot\frontend'; & npm.cmd run dev"
$backend = Start-Process powershell.exe -WindowStyle Hidden -PassThru -ArgumentList @('-NoProfile','-Command',$backendCommand) -RedirectStandardOutput "$projectRoot\logs\backend.log" -RedirectStandardError "$projectRoot\logs\backend-error.log"
$frontend = Start-Process powershell.exe -WindowStyle Hidden -PassThru -ArgumentList @('-NoProfile','-Command',$frontendCommand) -RedirectStandardOutput "$projectRoot\logs\frontend.log" -RedirectStandardError "$projectRoot\logs\frontend-error.log"
@($backend,$frontend) | ForEach-Object { @{ id = $_.Id; startTicks = $_.StartTime.ToUniversalTime().Ticks } } | ConvertTo-Json | Set-Content logs/processes.json
Write-Host 'SignalPlan is starting. Open http://localhost:3000'
Write-Host 'Logs are in logs/. Run scripts/stop.ps1 to stop these processes.'
