$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Candidates = @(
    (Join-Path $Root "backend\.venv\Scripts\python.exe"),
    (Join-Path $Root "backend\venv\Scripts\python.exe")
)

$Python = $Candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $Python) {
    $Cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($Cmd) {
        $Python = $Cmd.Source
    }
}

if (-not $Python) {
    Write-Error "Python not found. Create backend\.venv and install backend\requirements.txt, or add Python to PATH."
}

Write-Host "Starting AI4Aging Live Backend at http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8000"
Set-Location (Join-Path $Root "backend")
& $Python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
