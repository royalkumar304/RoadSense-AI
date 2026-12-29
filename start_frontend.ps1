param(
    [int]$Port = 5173,
    [int]$BackendPort = 8000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$FrontendDir = Join-Path $ProjectRoot "frontend"

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Error "npm is not installed or not on PATH."
    exit 1
}

if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "Installing frontend dependencies..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    npm install
    Pop-Location
}

$PortInUse = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($PortInUse) {
    Write-Error "Port $Port is already in use. Stop the existing process or pass -Port <number>."
    exit 1
}

$env:ROADSENSE_FRONTEND_PORT = "$Port"
$env:VITE_API_PROXY_TARGET = "http://127.0.0.1:$BackendPort"

Write-Host "Starting RoadSense AI Frontend on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
Set-Location $FrontendDir
npm run dev -- --port $Port --host 127.0.0.1
