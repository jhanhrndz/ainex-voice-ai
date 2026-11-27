<#
.SYNOPSIS
    Deploys voice_system/robot_embedded/T800_gait_client.py safely to physical AiNex Nelson via SSH/SCP.

.DESCRIPTION
    1. Creates a timestamped backup of the current T800_gait_client.py on the Raspberry Pi 4B.
    2. Uploads the updated T800_gait_client.py using `scp`.
    3. Verifies Python 3 syntax on the Raspberry Pi (`python3 -m py_compile`).
    4. Restarts `ainex-gait.service` and displays service status + recent logs.

.EXAMPLE
    .\rl_simulation\scripts\deploy_robot_server.ps1 -RobotIP 192.168.149.1
#>

[CmdletBinding()]
param(
    [string]$RobotIP = "192.168.149.1",
    [string]$RobotUser = "ubuntu",
    [string]$RemoteDir = "/home/ubuntu/ros_ws/src/ainex_tutorial/scripts/gait_control",
    [string]$ServiceName = "nelson_control.service",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
$LocalScript = Join-Path $ProjectRoot "voice_system\robot_embedded\T800_gait_client.py"
$RemoteFile = "$RemoteDir/T800_gait_client.py"
$Target = "${RobotUser}@${RobotIP}"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"

Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host "    AiNex Nelson - Safe SSH/SCP Deployment (T800_gait_client.py)    " -ForegroundColor Cyan
Write-Host "====================================================================" -ForegroundColor Cyan

if (-not (Test-Path $LocalScript)) {
    Write-Host "[ERROR] Local script not found: $LocalScript" -ForegroundColor Red
    exit 1
}

Write-Host "[INFO] Origen local  : $LocalScript" -ForegroundColor Green
Write-Host "[INFO] Destino Pi    : ${Target}:${RemoteFile}" -ForegroundColor Green
Write-Host "[INFO] Servicio ROS  : $ServiceName" -ForegroundColor Green

if ($DryRun) {
    Write-Host "`n[DRY-RUN] Comandos que se ejecutarian:" -ForegroundColor Yellow
    Write-Host "  1. ssh $Target `"cp -f '$RemoteFile' '${RemoteFile}.bak_${Stamp}'`""
    Write-Host "  2. scp `"$LocalScript`" `"${Target}:${RemoteFile}`""
    Write-Host "  3. ssh $Target `"python3 -m py_compile '$RemoteFile' && chmod +x '$RemoteFile' && sudo systemctl restart $ServiceName && sleep 2 && sudo systemctl status $ServiceName --no-pager -n 15`""
    exit 0
}

Write-Host "`n[1/4] Creando respaldo remoto (${RemoteFile}.bak_${Stamp})..." -ForegroundColor Yellow
& ssh -o ConnectTimeout=6 $Target "if [ -f '$RemoteFile' ]; then cp -f '$RemoteFile' '${RemoteFile}.bak_${Stamp}'; fi"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Fallo la conexion SSH a $Target. Verifica red/credenciales." -ForegroundColor Red
    exit 1
}

Write-Host "[2/4] Copiando T800_gait_client.py via SCP..." -ForegroundColor Yellow
& scp -o ConnectTimeout=6 "$LocalScript" "${Target}:${RemoteFile}"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Fallo la transferencia SCP." -ForegroundColor Red
    exit 2
}

Write-Host "[3/4] Verificando sintaxis Python 3 en la Raspberry Pi..." -ForegroundColor Yellow
& ssh -o ConnectTimeout=6 $Target "python3 -m py_compile '$RemoteFile' && chmod +x '$RemoteFile'"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Error de sintaxis remoto! Restaurando respaldo..." -ForegroundColor Red
    & ssh $Target "if [ -f '${RemoteFile}.bak_${Stamp}' ]; then cp -f '${RemoteFile}.bak_${Stamp}' '$RemoteFile'; fi"
    exit 3
}

Write-Host "[4/4] Reiniciando servicio $ServiceName y comprobando estado..." -ForegroundColor Yellow
& ssh -o ConnectTimeout=6 $Target "sudo systemctl restart $ServiceName && sleep 2 && sudo systemctl status $ServiceName --no-pager -n 20"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[WARN] Revisa el estado del servicio con: ssh $Target 'journalctl -u $ServiceName -n 40 --no-pager'" -ForegroundColor Yellow
    exit 4
}

Write-Host "`n[OK] Despliegue completado con exito en ${RobotIP}!" -ForegroundColor Green
