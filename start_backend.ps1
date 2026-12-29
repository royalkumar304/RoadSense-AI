param(
    [int]$Port = 8000,
    [string]$BindHost = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ParentRoot = Split-Path -Parent $ProjectRoot
$VenvPython = Join-Path $ParentRoot "venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Python virtual environment not found at $VenvPython"
    exit 1
}

$EnvFile = Join-Path $ProjectRoot ".env"
if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        if ($_ -match "^\s*([^#][^=]+)=(.*)$") {
            $k = $Matches[1].Trim()
            $v = $Matches[2].Trim()
            if (-not [Environment]::GetEnvironmentVariable($k)) {
                [Environment]::SetEnvironmentVariable($k, $v, "Process")
            }
        }
    }
}

if ($env:ROADSENSE_BACKEND_PORT -and -not $PSBoundParameters.ContainsKey("Port")) {
    $Port = [int]$env:ROADSENSE_BACKEND_PORT
}
if ($env:ROADSENSE_BACKEND_HOST -and -not $PSBoundParameters.ContainsKey("BindHost")) {
    $BindHost = $env:ROADSENSE_BACKEND_HOST
}

$PortInUse = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($PortInUse) {
    Write-Error "Port $Port is already in use. Stop the existing process or pass -Port <number>."
    exit 1
}

Write-Host "Starting RoadSense AI Backend on http://$BindHost`:$Port ..." -ForegroundColor Cyan
Set-Location $ProjectRoot
& $VenvPython -m uvicorn backend.app:app --host $BindHost --port $Port
