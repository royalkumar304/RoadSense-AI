param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ParentRoot = Split-Path -Parent $ProjectRoot
$VenvPython = Join-Path $ParentRoot "venv\Scripts\python.exe"

Write-Host "=== RoadSense AI Launcher ===" -ForegroundColor Cyan

if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment missing: $VenvPython"
    exit 1
}

$PyVersion = & $VenvPython --version 2>&1
Write-Host "Python Environment : $PyVersion ($VenvPython)"

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Error "Node.js / npm is required to run the frontend."
    exit 1
}

foreach ($p in @($BackendPort, $FrontendPort)) {
    $busy = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
    if ($busy) {
        Write-Error "Port $p is already in use. Free the port or pass custom -BackendPort / -FrontendPort."
        exit 1
    }
}

$FrontendDir = Join-Path $ProjectRoot "frontend"
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "Installing frontend dependencies..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    npm install
    if ($LASTEXITCODE -ne 0) { Pop-Location; exit 1 }
    Pop-Location
}

$BackendProc = Start-Process -FilePath "powershell.exe" `
    -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $ProjectRoot "start_backend.ps1"), "-Port", "$BackendPort" `
    -PassThru -WindowStyle Minimized

$FrontendProc = Start-Process -FilePath "powershell.exe" `
    -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $ProjectRoot "start_frontend.ps1"), "-Port", "$FrontendPort", "-BackendPort", "$BackendPort" `
    -PassThru -WindowStyle Minimized

Write-Host "Waiting for backend health check..."
$Healthy = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    if ($BackendProc.HasExited) {
        Write-Error "Backend process exited unexpectedly (code $($BackendProc.ExitCode))."
        if (-not $FrontendProc.HasExited) { Stop-Process -Id $FrontendProc.Id -Force }
        exit 1
    }
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$BackendPort/api/health" -TimeoutSec 2
        if ($resp.status -eq "ok") {
            $Healthy = $true
            break
        }
    } catch { }
}

if (-not $Healthy) {
    Write-Warning "Backend did not respond on /api/health within 30s; check backend window."
}

Write-Host ""
Write-Host "RoadSense AI is running:" -ForegroundColor Green
Write-Host "  Frontend Dashboard : http://localhost:$FrontendPort"
Write-Host "  Backend API        : http://localhost:$BackendPort"
Write-Host "  API Documentation  : http://localhost:$BackendPort/docs"
Write-Host "  Health Check       : http://localhost:$BackendPort/api/health"
Write-Host ""
Write-Host "Press Ctrl+C in this window or close the spawned backend/frontend windows to stop."

try {
    Wait-Process -Id $BackendProc.Id, $FrontendProc.Id
} finally {
    if (-not $BackendProc.HasExited) { Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue }
    if (-not $FrontendProc.HasExited) { Stop-Process -Id $FrontendProc.Id -Force -ErrorAction SilentlyContinue }
}
