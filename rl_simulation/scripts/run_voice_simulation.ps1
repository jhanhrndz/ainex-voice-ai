<#
.SYNOPSIS
    All-in-one launcher for the AiNex Nelson Digital Twin Voice Simulation.

.DESCRIPTION
    Launches the MuJoCo 3D digital twin simulation server, actively verifies that
    the TCP command socket is listening on loopback (127.0.0.1:9000), and starts
    the voice client application (pc_client/main.py) connected to the simulated robot.

.PARAMETER Headless
    Run the MuJoCo simulation in headless mode without opening the 3D passive viewer window.

.PARAMETER NoCamera
    Disable the synthetic camera HTTP MJPEG/snapshot server on port 8080.

.PARAMETER ServerOnly
    Launch the simulation server only, without starting pc_client/main.py.

.PARAMETER Port
    TCP port for the MuJoCo voice server (default: 9000).

.PARAMETER CameraPort
    HTTP port for the synthetic camera server (default: 8080).

.PARAMETER DryRun
    Validate paths, parameters, and environment settings without spawning simulation processes.

.EXAMPLE
    .\run_voice_simulation.ps1
    Starts both the visual MuJoCo simulation and pc_client/main.py.

.EXAMPLE
    .\run_voice_simulation.ps1 -Headless -ServerOnly
    Starts the simulation server in headless mode for testing or automation.
#>

[CmdletBinding()]
param(
    [switch]$Headless,
    [switch]$NoCamera,
    [switch]$ServerOnly,
    [int]$Port = 9000,
    [int]$CameraPort = 8080,
    [switch]$UseRL,
    [switch]$Obstacles,
    [ValidateSet("raycast", "midas_orion", "depth_anything_metric", "depth_anything_relative")]
    [string]$DepthBackend = "depth_anything_metric",
    [ValidateSet("auto", "cuda", "cpu")]
    [string]$DepthDevice = "auto",
    [switch]$NoHUD,
    [switch]$NoHeatmap,
    [switch]$DryRun
)

# Set strict mode and error handling
$ErrorActionPreference = "Stop"

# Resolve directory paths
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path

# Banner
Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host "     AiNex Nelson - MuJoCo Digital Twin Voice Simulation Launcher   " -ForegroundColor Cyan
Write-Host "====================================================================" -ForegroundColor Cyan

# 1. Resolve Python executable
$VirtualEnvPython = Join-Path $ProjectRoot "rl_simulation\.venv\Scripts\python.exe"
if (Test-Path $VirtualEnvPython) {
    $PythonExe = $VirtualEnvPython
    Write-Host "[SETUP] Using virtual environment Python: $PythonExe" -ForegroundColor Green
} else {
    $SysPython = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($SysPython) {
        $PythonExe = $SysPython.Source
        Write-Host "[SETUP] Virtual environment not found; falling back to system Python: $PythonExe" -ForegroundColor Yellow
    } else {
        Write-Error "[ERROR] Python executable not found. Please create the virtual environment in rl_simulation/.venv."
        exit 1
    }
}

# 2. Safety isolation configuration
$env:ROBOT_BACKEND = "simulation"
$env:ROBOT_PORT = "$Port"
$env:CAMERA_PORT = "$CameraPort"
$env:DEPTH_DEVICE = "$DepthDevice"
$env:EXPLORE_SHOW_HUD = if ($NoHUD) { "0" } else { "1" }
$env:EXPLORE_HUD_HEATMAP = if ($NoHeatmap) { "0" } else { "1" }
Write-Host "[SETUP] Backend mode configured: ROBOT_BACKEND='$($env:ROBOT_BACKEND)'" -ForegroundColor Green
Write-Host "[SETUP] Target Loopback Address: 127.0.0.1:$Port" -ForegroundColor Green
Write-Host "[SETUP] Depth Device: $DepthDevice | Explore HUD: $(if ($NoHUD) {'OFF'} else {'ON'}) | Heatmap: $(if ($NoHeatmap) {'OFF'} else {'ON'})" -ForegroundColor Green
if (-not $NoCamera) {
    Write-Host "[SETUP] Synthetic Camera Target: http://127.0.0.1:$CameraPort" -ForegroundColor Green
}

# Build server arguments
$ServerScript = Join-Path $ProjectRoot "rl_simulation\bridge\interactive_voice_server.py"
$ServerArgs = @(
    "`"$ServerScript`"",
    "--host", "127.0.0.1",
    "--port", "$Port"
)

if ($Headless) {
    $ServerArgs += "--headless"
    Write-Host "[SETUP] Mode: Headless (passive 3D viewer disabled)" -ForegroundColor Gray
} else {
    Write-Host "[SETUP] Mode: Visual 3D Passive Viewer (OpenGL/GLFW)" -ForegroundColor Gray
}

if (-not $NoCamera) {
    $ServerArgs += @("--with-camera", "--camera-port", "$CameraPort")
    Write-Host "[SETUP] Synthetic Camera: Enabled on port $CameraPort" -ForegroundColor Gray
} else {
    Write-Host "[SETUP] Synthetic Camera: Disabled (-NoCamera)" -ForegroundColor Gray
}

if ($Obstacles) {
    $ObstacleScene = Join-Path $ProjectRoot "rl_simulation\assets\scene_obstacles.xml"
    $ServerArgs += @("--scene", "`"$ObstacleScene`"")
    Write-Host "[SETUP] Scene: Obstacles Arena (scene_obstacles.xml)" -ForegroundColor Cyan
}

if ($UseRL) {
    $ServerArgs += @("--use-rl", "--depth-backend", "$DepthBackend")
    $env:DEPTH_BACKEND = "$DepthBackend"
    Write-Host "[SETUP] RL Policies: ENABLED (Tasks 1, 2, 3 | DepthBackend=$DepthBackend)" -ForegroundColor Green
}

# Dry-run validation check
if ($DryRun) {
    Write-Host "`n[DRYRUN] Validation complete. All parameters and environment variables verified." -ForegroundColor Magenta
    Write-Host "[DRYRUN] Python: $PythonExe" -ForegroundColor Magenta
    Write-Host "[DRYRUN] Working Directory: $ProjectRoot" -ForegroundColor Magenta
    Write-Host "[DRYRUN] Server Command: $PythonExe $($ServerArgs -join ' ')" -ForegroundColor Magenta
    Write-Host "[DRYRUN] ROBOT_BACKEND=$($env:ROBOT_BACKEND)" -ForegroundColor Magenta
    return
}

# 3. Launch Simulation Server as background process
Write-Host "`n[START] Launching MuJoCo Simulation Server..." -ForegroundColor Cyan
$ServerProcess = $null

try {
    $ProcessStartInfo = New-Object System.Diagnostics.ProcessStartInfo
    $ProcessStartInfo.FileName = $PythonExe
    $ProcessStartInfo.Arguments = ($ServerArgs -join " ")
    $ProcessStartInfo.WorkingDirectory = $ProjectRoot
    $ProcessStartInfo.UseShellExecute = $false
    $ProcessStartInfo.RedirectStandardError = $false
    $ProcessStartInfo.RedirectStandardOutput = $false
    $ProcessStartInfo.CreateNoWindow = $false

    $ServerProcess = [System.Diagnostics.Process]::Start($ProcessStartInfo)
    if ($null -eq $ServerProcess) {
        throw "Failed to start simulation server process."
    }
    Write-Host "[START] Simulation server process created (PID: $($ServerProcess.Id))." -ForegroundColor Green

    # 4. Probe loopback TCP socket
    Write-Host "[PROBE] Waiting for simulation server to listen on 127.0.0.1:$Port..." -NoNewline -ForegroundColor Yellow
    $MaxWaitSeconds = 45
    $Stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    $ServerListening = $false

    while ($Stopwatch.Elapsed.TotalSeconds -lt $MaxWaitSeconds) {
        if ($ServerProcess.HasExited) {
            Write-Host " FAILED!" -ForegroundColor Red
            throw "Simulation server process terminated unexpectedly with exit code $($ServerProcess.ExitCode)."
        }

        try {
            $TcpClient = New-Object System.Net.Sockets.TcpClient
            $AsyncResult = $TcpClient.BeginConnect("127.0.0.1", $Port, $null, $null)
            $Success = $AsyncResult.AsyncWaitHandle.WaitOne(500, $false)
            if ($Success -and $TcpClient.Connected) {
                $TcpClient.EndConnect($AsyncResult)
                $TcpClient.Close()
                $ServerListening = $true
                break
            }
            $TcpClient.Close()
        } catch {
            # Socket not ready yet
        }

        Write-Host "." -NoNewline -ForegroundColor Yellow
        Start-Sleep -Milliseconds 400
    }

    if (-not $ServerListening) {
        Write-Host " TIMEOUT!" -ForegroundColor Red
        throw "Timed out waiting for Simulation Server on 127.0.0.1:$Port after $MaxWaitSeconds seconds."
    }

    Write-Host " READY!" -ForegroundColor Green
    Write-Host "[ONLINE] MuJoCo Digital Twin Voice Server is active and listening on 127.0.0.1:$Port." -ForegroundColor Green

    # 5. Client Execution or Wait
    if ($ServerOnly) {
        Write-Host "`n[RUN] Running in -ServerOnly mode. Press Ctrl+C to terminate simulation server." -ForegroundColor Magenta
        while (-not $ServerProcess.HasExited) {
            Start-Sleep -Seconds 1
        }
    } else {
        $ClientScript = Join-Path $ProjectRoot "voice_system\pc_client\main.py"
        Write-Host "`n[RUN] Starting Voice AI Client: voice_system/pc_client/main.py..." -ForegroundColor Cyan
        Write-Host "====================================================================" -ForegroundColor Cyan
        & $PythonExe $ClientScript
    }

} finally {
    Write-Host "`n[SHUTDOWN] Cleaning up simulation resources..." -ForegroundColor Yellow
    if ($null -ne $ServerProcess -and -not $ServerProcess.HasExited) {
        Write-Host "[SHUTDOWN] Stopping Simulation Server (PID: $($ServerProcess.Id))..." -ForegroundColor Yellow
        try {
            Stop-Process -Id $ServerProcess.Id -Force -ErrorAction SilentlyContinue
            $ServerProcess.WaitForExit(3000)
        } catch {
            # Process may already be dead
        }
    }
    Write-Host "[SHUTDOWN] Clean exit completed." -ForegroundColor Green
}
