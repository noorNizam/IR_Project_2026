# Start all IR microservices in order.
# Preprocessing → Retrieval → Refinement → Evaluation → Gateway
#
# Usage:
#   powershell -File scripts/run_services.ps1

$Host.UI.RawUI.ForegroundColor = "Green"
Write-Output "================================================"
Write-Output "  IR Microservice Launcher"
Write-Output "================================================"
$Host.UI.RawUI.ForegroundColor = "Gray"

$BaseDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

# ---- Configuration ----
$Services = @(
    @{ Name = "Preprocessing"; Port = 8001; Module = "src.services.preprocessing_service.app:app" },
    @{ Name = "Retrieval";     Port = 8002; Module = "src.services.retrieval_service.app:app" },
    @{ Name = "Refinement";    Port = 8003; Module = "src.services.refinement_service.app:app" },
    @{ Name = "Evaluation";    Port = 8004; Module = "src.services.evaluation_service.app:app" },
    @{ Name = "Indexing";      Port = 8005; Module = "src.services.indexing_service.app:app" }
)

$Jobs = @()

# ---- Start background services ----
foreach ($svc in $Services) {
    $Host.UI.RawUI.ForegroundColor = "Yellow"
    Write-Output "Starting $($svc.Name) on port $($svc.Port) ..."
    $Host.UI.RawUI.ForegroundColor = "Gray"

    $job = Start-Process -NoNewWindow -PassThru -FilePath "python" -ArgumentList @(
        "-m", "uvicorn", $svc.Module,
        "--host", "0.0.0.0",
        "--port", $svc.Port.ToString(),
        "--log-level", "warning"
    )
    $Jobs += $job
    Start-Sleep -Seconds 2
}

# ---- Start Gateway (foreground) ----
$Host.UI.RawUI.ForegroundColor = "Yellow"
Write-Output "Starting Gateway on port 8000 (foreground) ..."
$Host.UI.RawUI.ForegroundColor = "Cyan"
Write-Output ""
Write-Output "Gateway:        http://127.0.0.1:8000"
Write-Output "Preprocessing:  http://127.0.0.1:8001"
Write-Output "Retrieval:      http://127.0.0.1:8002"
Write-Output "Refinement:     http://127.0.0.1:8003"
Write-Output "Evaluation:     http://127.0.0.1:8004"
Write-Output "Indexing:       http://127.0.0.1:8005"
Write-Output ""
$Host.UI.RawUI.ForegroundColor = "White"
Write-Output "Press Ctrl+C to stop all services."
$Host.UI.RawUI.ForegroundColor = "Gray"

try {
    python -m uvicorn src.services.gateway.app:app --host 0.0.0.0 --port 8000 --log-level warning
}
finally {
    Write-Output "Stopping background services ..."
    foreach ($job in $Jobs) {
        if (!$job.HasExited) { $job.Kill() }
    }
    Write-Output "All services stopped."
}
