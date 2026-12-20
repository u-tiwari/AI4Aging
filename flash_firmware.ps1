$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$FirmwareDir = Join-Path $Root "firmware"

$IdfDir = (Get-ChildItem "C:\Espressif\frameworks" -Directory -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
if (!$IdfDir) {
    Write-Error "ESP-IDF not found under C:\Espressif\frameworks"
}

$PyEnv = (Get-ChildItem "C:\Espressif\python_env" -Directory -ErrorAction SilentlyContinue | Where-Object { Test-Path (Join-Path $_.FullName "idf_version.txt") } | Sort-Object Name -Descending | Select-Object -First 1).FullName
if (!$PyEnv) {
    $PyEnv = (Get-ChildItem "C:\Espressif\python_env" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1).FullName
}
$GitDir = (Get-ChildItem "C:\Espressif\tools\idf-git" -Directory -ErrorAction SilentlyContinue | Select-Object -First 1).FullName

$env:IDF_TOOLS_PATH = "C:\Espressif"
$env:IDF_PATH = $IdfDir
if ($PyEnv) { $env:PATH = "$PyEnv\Scripts;$env:PATH" }
if ($GitDir) { $env:PATH = "$GitDir\cmd;$env:PATH" }

. "$IdfDir\export.ps1"

Set-Location $FirmwareDir
Write-Host "Building & flashing AI4Aging firmware to ESP32..." -ForegroundColor Cyan
idf.py build flash
