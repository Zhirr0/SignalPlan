$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$recordPath = Join-Path $projectRoot 'logs\processes.json'
if (!(Test-Path -LiteralPath $recordPath)) { Write-Host 'No recorded SignalPlan processes.'; return }
$records = Get-Content -LiteralPath $recordPath -Raw | ConvertFrom-Json
foreach ($record in $records) {
    $process = Get-Process -Id $record.id -ErrorAction SilentlyContinue
    if ($process -and $process.StartTime.ToUniversalTime().Ticks -eq $record.startTicks) {
        taskkill.exe /PID $record.id /T /F
    }
}
Write-Host 'Stopped recorded SignalPlan processes.'
