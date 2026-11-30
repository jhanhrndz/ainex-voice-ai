# 🚀 Guía de Instalación, Despliegue y Solución de Problemas

Esta guía detalla la instalación limpia del entorno en el **PC Host (Windows 11 + GPU NVIDIA)**, el despliegue automatizado al **robot físico Nelson (Raspberry Pi 4B / ROS Noetic)** y la configuración de red dual.

---

## 1. Requisitos de Infraestructura y Puertos

| Recurso | Especificación |
|---|---|
| **PC Host** | Windows 10/11 64-bit, Python `3.13` (o `3.10+`), GPU NVIDIA CUDA (probado en GTX 1650 Ti 4 GB VRAM, 24 GB RAM). |
| **CUDA en PC** | NVIDIA CUDA Toolkit `v13.0` (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64`) + `nvidia-cudnn-cu12` / `nvidia-cublas-cu12` en `.venv`. |
| **Ollama (PC)** | Instalado en `http://127.0.0.1:11434` con modelo `qwen2.5vl:3b` (se usa bajo demanda solo en `"describe"`). |
| **Robot Embebido** | Raspberry Pi 4B con Ubuntu 20.04 LTS + ROS Noetic + `nelson_control.service` + `web_video_server`. |
| **Puertos** | `TCP 9000` (control robot), `TCP 8080`/`8085` (cámara MJPEG), `TCP 22` (SSH/SCP), `TCP 11434` (Ollama local). |

---

## 2. Instalación en el PC Host (`rl_simulation/.venv`)

El entorno unificado `rl_simulation/.venv` contiene tanto el stack de simulación/RL como el cliente de voz y la aceleración GPU:

```powershell
# 1. Crear y activar el entorno virtual
python -m venv rl_simulation\.venv
.\rl_simulation\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias de RL/Simulación y Voz
pip install -r rl_simulation\requirements_rl.txt
pip install -r voice_system\requirements_voice.txt

# 3. Asegurar inferencia de profundidad en GPU (sin conflicto con onnxruntime CPU)
pip uninstall -y onnxruntime
pip install onnxruntime-gpu

# 4. Descargar el modelo VLM bajo demanda para el comando "Nelson, describe"
ollama pull qwen2.5vl:3b

# 5. Verificar entorno y pruebas automatizadas
.\rl_simulation\.venv\Scripts\python.exe rl_simulation\scripts\verify_rl_ready.py
.\rl_simulation\.venv\Scripts\python.exe -m pytest rl_simulation\tests -q
```

> [!NOTE]
> `DepthPerceptionBridge` registra automáticamente `CUDA\v13.0\bin\x64` y `Lib\site-packages\nvidia\*\bin` en Windows al cargar `CUDAExecutionProvider`, y cae de forma transparente a `CPUExecutionProvider` si no hay GPU NVIDIA disponible.

---

## 3. Despliegue Automatizado en el Robot Físico Nelson (SSH/SCP)

El proyecto incluye **`rl_simulation/scripts/deploy_robot_server.ps1`**, que realiza de forma segura:
1. Respaldo con marca de tiempo del `T800_gait_client.py` anterior en la Raspberry Pi.
2. Subida vía SCP de `voice_system/robot_embedded/T800_gait_client.py` a `/home/ubuntu/ros_ws/src/ainex_tutorial/scripts/gait_control/`.
3. Verificación de sintaxis remota (`python3 -m py_compile`).
4. Reinicio controlado de **`nelson_control.service`** y comprobación del puerto TCP `9000`.

```powershell
# Con la PC conectada al Wi-Fi/Hotspot de Nelson (192.168.149.1):
.\rl_simulation\scripts\deploy_robot_server.ps1 -RobotIP 192.168.149.1
```

### Comandos útiles de diagnóstico en la Raspberry Pi (`ssh ubuntu@192.168.149.1`)
```bash
# Ver estado del servicio de control
sudo systemctl status nelson_control.service

# Ver logs en vivo del servidor TCP y guardia /imu
journalctl -u nelson_control.service -f

# Reiniciar manualmente tras un cambio
sudo systemctl restart nelson_control.service

# Verificar cámara ROS (debe haber 1 solo suscriptor estable en modo MJPEG)
curl -I "http://127.0.0.1:8080/snapshot?topic=/camera/image_raw"
```

---

## 4. Configuración de Red Dual en Windows (Hotspot del Robot + Cable con Internet)

Si te conectas por **Wi-Fi al Hotspot de Nelson (`192.168.149.1`)** y al mismo tiempo usas **Ethernet o tethering USB** para tener internet (Google Speech):
- `run_voice_physical.ps1` inspecciona automáticamente las rutas `0.0.0.0/0` de Windows.
- Si Windows asigna menor métrica al Wi-Fi del robot, las consultas a internet salen por el Hotspot y Google Speech dará timeout (`1.8 s`, tras lo cual Whisper GPU toma el relevo).
- Para priorizar tu cable de internet permanentemente sin perder conexión con `192.168.149.1`, ejecuta una sola vez en **PowerShell como Administrador**:
  ```powershell
  Set-NetIPInterface -InterfaceAlias "Wi-Fi" -InterfaceMetric 500
  ```

---

## 5. Solución de Problemas Frecuentes (Troubleshooting)

| Síntoma | Causa Probable | Solución |
|---|---|---|
| `Puerto TCP 192.168.149.1:9000 no responde` | El robot aún está en el `sleep 20` de arranque o `nelson_control.service` detenido. | Espera 45 s desde encendido o ejecuta `sudo systemctl restart nelson_control.service`. |
| `Depth` corre en `[CPU]` (~250 ms) en vez de `[CUDA]` (~19 ms) | Falta `onnxruntime-gpu` o CUDA Toolkit `v13.0` en Windows. | Reinstala `onnxruntime-gpu` (desinstalando antes `onnxruntime`) o ejecuta con `-DepthDevice cpu` temporalmente. |
| `Google Speech excedió 1.8s` | Windows prioriza el Wi-Fi Hotspot de Nelson como puerta de enlace por defecto. | Whisper GPU seguirá funcionando normal; para reactivar Google en red dual, aplica `Set-NetIPInterface -InterfaceAlias "Wi-Fi" -InterfaceMetric 500`. |
| Cámara congelada en el robot (`>1.2s sin frames`) | Microcorte Wi-Fi o caída de `web_video_server`. | El cliente frena automáticamente (`parar`); si persiste, reinicia el nodo de cámara en la Raspberry Pi. |
| Error `CUDA out of memory` durante `"describe"` | Otra aplicación ocupa VRAM en la GPU de 4 GB. | Cierra procesos GPU externos; `"explora"` y `"describe"` nunca mantienen ambos modelos cargados simultáneamente gracias a `keep_alive="0"` y `depth_bridge.close()`. |
