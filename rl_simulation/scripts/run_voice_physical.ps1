<#
.SYNOPSIS
    Launcher for the physical Hiwonder AiNex robot (Nelson) with Voice AI + Task 3 Sim-to-Real Exploration.

.DESCRIPTION
    Configures `ROBOT_BACKEND=physical`, verifies TCP (port 9000) and HTTP camera (port 8080)
    connectivity to Nelson, and starts either:
    - Zero-motion calibration HUD (`-DryRun` -> verify_physical_explore.py --show-hud), OR
    - Full Voice AI client (`voice_system/pc_client/main.py`) using `rl_simulation/.venv`
      (which bundles CUDA Whisper, Silero VAD, ONNX Runtime, and Stable-Baselines3).

.EXAMPLE
    .\rl_simulation\scripts\run_voice_physical.ps1 -RobotIP 192.168.149.1 -DryRun
    Runs zero-motion camera + depth calibration HUD before walking.

.EXAMPLE
    .\rl_simulation\scripts\run_voice_physical.ps1 -RobotIP 192.168.149.1
    Launches Voice AI + Task 3 Autonomous Exploration against physical Nelson.

.EXAMPLE
    .\rl_simulation\scripts\run_voice_physical.ps1 -AutoDiscover
    Auto-discovers Nelson's IP on the local/AudacIA network via find_ip.py and launches Voice AI.
#>

[CmdletBinding()]
param(
    [string]$RobotIP = "192.168.149.1",
    [switch]$AutoDiscover,
    [int]$Port = 9000,
    [int]$CameraPort = 8080,
    [string]$CameraTopic = "/camera/image_raw",
    [ValidateSet("depth_anything_metric", "depth_anything_relative", "midas_orion")]
    [string]$DepthBackend = "depth_anything_metric",
    [ValidateSet("auto", "cuda", "cpu")]
    [string]$DepthDevice = "auto",
    [double]$DepthScale = 1.0,
    [string]$CameraTiltDeg = "-18.0",
    [string]$FloorMargin = "",
    [switch]$NoHUD,
    [switch]$NoHeatmap,
    [switch]$DryRun,
    [switch]$TestHeadScan,
    [switch]$SkipPreflight
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
$VenvPython = Join-Path $ProjectRoot "rl_simulation\.venv\Scripts\python.exe"
$VoiceClientDir = Join-Path $ProjectRoot "voice_system\pc_client"
$VoiceClientScript = Join-Path $VoiceClientDir "main.py"
$VerifyScript = Join-Path $ScriptDir "verify_physical_explore.py"
$FindIpScript = Join-Path $VoiceClientDir "core\find_ip.py"

Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host "    AiNex Nelson - Physical Robot Voice & Task 3 Exploration        " -ForegroundColor Cyan
Write-Host "====================================================================" -ForegroundColor Cyan

if (-not (Test-Path $VenvPython)) {
    Write-Host "[ERROR] Virtual environment Python not found at: $VenvPython" -ForegroundColor Red
    exit 1
}

if ($AutoDiscover) {
    Write-Host "[DISCOVER] Buscando IP de Nelson en la red local..." -ForegroundColor Yellow
    $FoundIp = & $VenvPython -c "import sys; sys.path.insert(0, r'$VoiceClientDir'); from core.find_ip import buscar_ip_robot; print(buscar_ip_robot(mostrar_logs=False))"
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($FoundIp)) {
        $RobotIP = $FoundIp.Trim()
        Write-Host "[DISCOVER] IP detectada: $RobotIP" -ForegroundColor Green
    } else {
        Write-Host "[WARN] Autodeteccion no encontro respuesta; usando IP: $RobotIP" -ForegroundColor Yellow
    }
}

function Test-TcpPort {
    param([string]$TargetHost, [int]$TargetPort, [int]$TimeoutMs = 1500)
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $ar = $client.BeginConnect($TargetHost, $TargetPort, $null, $null)
        $ok = $ar.AsyncWaitHandle.WaitOne($TimeoutMs, $false)
        if ($ok -and $client.Connected) {
            $client.EndConnect($ar)
            $client.Close()
            return $true
        }
        $client.Close()
        return $false
    } catch {
        return $false
    }
}

$env:ROBOT_BACKEND = "physical"
$env:ROBOT_IP = $RobotIP
$env:ROBOT_PORT = "$Port"
$env:CAMERA_PORT = "$CameraPort"
$env:CAMERA_TOPIC = $CameraTopic
$env:DEPTH_BACKEND = $DepthBackend
$env:DEPTH_DEVICE = $DepthDevice
$env:DEPTH_SCALE_FACTOR = "$DepthScale"
$env:EXPLORE_SHOW_HUD = if ($NoHUD) { "0" } else { "1" }
$env:EXPLORE_HUD_HEATMAP = if ($NoHeatmap) { "0" } else { "1" }
if (-not [string]::IsNullOrWhiteSpace($CameraTiltDeg)) {
    $env:DEPTH_CAMERA_TILT_DEG = $CameraTiltDeg
}
if (-not [string]::IsNullOrWhiteSpace($FloorMargin)) {
    $env:DEPTH_FLOOR_MARGIN = $FloorMargin
}

Write-Host "[SETUP] Python Venv   : $VenvPython" -ForegroundColor Green
Write-Host "[SETUP] Backend Mode  : ROBOT_BACKEND='physical'" -ForegroundColor Green
Write-Host "[SETUP] Robot TCP     : ${RobotIP}:${Port}" -ForegroundColor Green
Write-Host "[SETUP] Robot Camera  : http://${RobotIP}:${CameraPort} (topic=$CameraTopic)" -ForegroundColor Green
Write-Host "[SETUP] Depth Backend : $DepthBackend (Device=$DepthDevice, DepthScale=$DepthScale)" -ForegroundColor Green
Write-Host "[SETUP] Explore HUD   : $(if ($NoHUD) {'OFF'} else {'ON'}) | Heatmap: $(if ($NoHeatmap) {'OFF'} else {'ON'})" -ForegroundColor Green

# Diagnostico pasivo de red dual (Wi-Fi Hotspot del robot + Cable Ethernet/USB con internet)
try {
    $defaultRoutes = Get-NetRoute -DestinationPrefix "0.0.0.0/0" -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        ForEach-Object {
            $iface = Get-NetIPInterface -InterfaceIndex $_.InterfaceIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue
            [PSCustomObject]@{
                Alias = $_.InterfaceAlias
                NextHop = $_.NextHop
                EffMetric = ($_.RouteMetric + $(if ($iface) { $iface.InterfaceMetric } else { 0 }))
            }
        } | Sort-Object EffMetric

    if ($defaultRoutes -and $defaultRoutes.Count -ge 2) {
        $primary = $defaultRoutes[0]
        if ($primary.NextHop -like "192.168.149.*") {
            Write-Host "`n[RED DUAL] AVISO: Windows prioriza la puerta de enlace del robot ($($primary.Alias) -> $($primary.NextHop), metrica=$($primary.EffMetric)) para Internet." -ForegroundColor Yellow
            Write-Host "           Google Speech podria dar timeout (Whisper GPU seguira funcionando). Para priorizar tu cable de Internet ejecuta como Admin:" -ForegroundColor Yellow
            Write-Host "           Set-NetIPInterface -InterfaceAlias `"$($primary.Alias)`" -InterfaceMetric 500" -ForegroundColor Cyan
        } else {
            Write-Host "[RED DUAL] Internet priorizado por '$($primary.Alias)' ($($primary.NextHop), metrica=$($primary.EffMetric)) -> Google Speech + Nelson OK." -ForegroundColor Green
        }
    }
} catch {
    # Ignorar si cmdlets NetTCPIP no estan disponibles
}

if (-not $SkipPreflight) {
    Write-Host "`n[PREFLIGHT] Verificando puertos del robot fisico Nelson..." -ForegroundColor Yellow
    $tcpOk = Test-TcpPort -TargetHost $RobotIP -TargetPort $Port
    $camOk = Test-TcpPort -TargetHost $RobotIP -TargetPort $CameraPort
    if (-not $tcpOk) {
        Write-Host "[ERROR] Puerto TCP ${RobotIP}:${Port} no responde. Verifica Wi-Fi/Hotspot y 'sudo systemctl status nelson_control.service'." -ForegroundColor Red
        exit 2
    }
    Write-Host "  [OK] Servidor TCP activo en ${RobotIP}:${Port}" -ForegroundColor Green
    if (-not $camOk) {
        Write-Host "  [WARN] Puerto HTTP de camara ${RobotIP}:${CameraPort} no respondio al sondeo TCP." -ForegroundColor Yellow
    } else {
        Write-Host "  [OK] Camara HTTP activa en ${RobotIP}:${CameraPort}" -ForegroundColor Green
    }
}

if ($DryRun) {
    Write-Host "`n[DRY-RUN] Iniciando calibracion visual SIN MOVIMIENTO DE PIERNAS..." -ForegroundColor Yellow
    $argsList = @(
        $VerifyScript,
        "--ip", $RobotIP,
        "--port", "$Port",
        "--camera-port", "$CameraPort",
        "--camera-topic", $CameraTopic,
        "--backend", $DepthBackend,
        "--device", $DepthDevice,
        "--show-hud"
    )
    if ($NoHeatmap) {
        $argsList += "--no-heatmap"
    }
    if ($TestHeadScan) {
        $argsList += "--test-head-scan"
    }
    & $VenvPython @argsList
    exit $LASTEXITCODE
}

Write-Host "`n[SEGURIDAD] Recuerda: di 'Nelson, para' o presiona Ctrl+C para parada inmediata (watchdog activo en 1.8s)." -ForegroundColor Yellow
Write-Host "[RUN] Iniciando cliente de voz conectado al robot fisico Nelson...`n" -ForegroundColor Cyan

Push-Location $VoiceClientDir
try {
    & $VenvPython $VoiceClientScript
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
