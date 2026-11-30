# AiNex Humanoid Autonomous Robotics Monorepo ("Nelson")

[![Python Version](https://img.shields.io/badge/python-3.10%2B%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Physics Engine](https://img.shields.io/badge/MuJoCo-3%2B-black.svg)](https://mujoco.org/)
[![RL Framework](https://img.shields.io/badge/Gymnasium%20%7C%20SB3-PPO-green.svg)](https://gymnasium.farama.org/)
[![CUDA Depth](https://img.shields.io/badge/ONNX%20GPU-CUDA%2013-76B900.svg)](https://onnxruntime.ai/)
[![Framework](https://img.shields.io/badge/ROS-Noetic-brightgreen.svg)](https://www.ros.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<p align="center">
  <img src="docs/images/banner.png" alt="AiNex Autonomous Voice & Vision AI Robot" width="100%" />
</p>

Monorepo de ingeniería, visión artificial, voz e inteligencia artificial embebida para el robot humanoide **Hiwonder AiNex ("Nelson")** de 24 grados de libertad (24-DOF), desarrollado en el **Centro de Inteligencia Artificial y Robótica (AudacIA)** de la Universidad Simón Bolívar.

```mermaid
graph LR
    subgraph VoiceSubsystem["1. voice_system/ (HRI & Control Físico)"]
        PC["pc_client (Silero VAD + Whisper CUDA + NLP + Ollama On-Demand + YuNet)"]
        PI["robot_embedded (T800 TCP :9000 + VelSmoother + /imu + Watchdog 1.8s)"]
        PC <-->|TCP :9000 & MJPEG :8080| PI
    end

    subgraph RLSubsystem["2. rl_simulation/ (Gemelo Digital, RL 3 Tareas & Percepción)"]
        MJ["MuJoCo 24-DOF + 3 Políticas PPO (Marcha, Standup, Exploración)"]
        PER["perception/ (Depth-Anything-V2-Metric CUDA ~19ms + FSM + ExploreHUD 25 FPS)"]
        MJ <--> PER
    end

    subgraph SharedBridge["3. shared/ (Contratos de Hardware)"]
        CFG["shared/configs (Límites 24-DOF & Posturas Canónicas)"]
    end

    PER -->|Comandos 'vel' 10 Hz| PC
    CFG -.->|Calibración & Posturas| RLSubsystem
    CFG -.->|Límites de Pulsos| VoiceSubsystem
```

---

## 📚 Documentación Centralizada (`docs/`)

Toda la documentación técnica, guías de uso, arquitectura, entrenamiento RL y auditoría del robot físico vive en **[`docs/`](docs/README.md)**:

- **[Índice General de Documentación](docs/README.md)**
- **[1. Arquitectura del Sistema v2.1](docs/ARCHITECTURE.md)** — Voz, GPU VRAM, ASR red dual, Ollama bajo demanda, HUD 25 FPS y FSM Sim-to-Real.
- **[2. Manual de Uso y Operación](docs/USER_GUIDE.md)** — Cómo lanzar simulación MuJoCo, Dry-Run, robot físico, comandos de voz y lectura del HUD.
- **[3. Gemelo Digital, RL y Percepción](docs/RL_SIMULATION_AND_TRAINING.md)** — Tareas 1–3 PPO, `DepthPerceptionBridge`, `ExploreSim2RealController`, scripts y pruebas.
- **[4. Cinemática, Hardware y Custom Actions](docs/KINEMATICS_AND_HARDWARE.md)** — Mapeo 24-DOF (`HX-35H`/`HX-35HM`/`HX-12H`), simetría en espejo y creación de gestos.
- **[5. Auditoría del Robot Físico y `local_data/`](docs/PHYSICAL_ROBOT_AUDIT.md)** — Fotos reales de Nelson, adquisiciones `local_data/`, calibración óptica y `VelSmoother` + `/imu`.
- **[6. Protocolo de Comunicación TCP/HTTP](docs/COMMUNICATION_PROTOCOL.md)** — Puerto `9000` (`vel` 10 Hz + Watchdog), MJPEG persistente `:8080` y guardia loopback.
- **[7. Referencia de API y Módulos](docs/API_REFERENCE.md)** — Clases, métodos y variables de entorno.
- **[8. Guía de Instalación y Despliegue](docs/DEPLOYMENT_GUIDE.md)** — Setup PC CUDA, despliegue SSH `deploy_robot_server.ps1`, red dual y troubleshooting.

---

## ⚡ Inicio Rápido

### Probar en Simulación 3D (MuJoCo + RL + Voz + HUD)
```powershell
.\rl_simulation\scripts\run_voice_simulation.ps1 -UseRL -Obstacles -CameraPort 8085
```

### Calibración Visual en el Robot Físico Nelson (sin mover piernas)
```powershell
.\rl_simulation\scripts\run_voice_physical.ps1 -RobotIP 192.168.149.1 -DryRun
```

### Operar el Robot Físico Nelson con Voz y Exploración Autónoma
```powershell
.\rl_simulation\scripts\run_voice_physical.ps1 -RobotIP 192.168.149.1
```

### Ejecutar Suite Completa de Pruebas
```powershell
.\rl_simulation\.venv\Scripts\python.exe -m pytest rl_simulation\tests -q
```

---

## 🗂️ Estructura del Monorepo

```text
ainex-voice-ai/
├── docs/                           # TODA LA DOCUMENTACIÓN OFICIAL CONSOLIDADA
│   ├── images/                     # Banner oficial + fotos reales del robot físico Nelson
│   ├── README.md                   # Índice maestro
│   ├── ARCHITECTURE.md             # Arquitectura v2.1 y diagramas Mermaid
│   ├── USER_GUIDE.md               # Manual de uso, comandos de voz y lectura del HUD
│   ├── RL_SIMULATION_AND_TRAINING.md # Gemelo MuJoCo, Tareas 1-3 RL y percepción CUDA
│   ├── KINEMATICS_AND_HARDWARE.md  # Mapa 24-DOF y guía de Custom Actions
│   ├── PHYSICAL_ROBOT_AUDIT.md     # Auditoría física real y datos en local_data/
│   ├── COMMUNICATION_PROTOCOL.md   # Especificación TCP :9000 y HTTP MJPEG :8080
│   ├── API_REFERENCE.md            # Referencia de clases, métodos y variables
│   └── DEPLOYMENT_GUIDE.md         # Instalación PC CUDA y despliegue SSH Raspberry Pi
│
├── voice_system/                   # SUBSISTEMA 1: VOZ, VISIÓN Y CONTROL EMBEBIDO
│   ├── pc_client/                  # Cliente IA PC (VAD, Whisper+Google, NLP, TTS, Ollama, YuNet)
│   ├── robot_embedded/             # T800_gait_client.py (VelSmoother, /imu, Watchdog) + custom_actions/
│   └── README.md
│
├── rl_simulation/                  # SUBSISTEMA 2: GEMELO DIGITAL, RL Y PERCEPCIÓN SIM-TO-REAL
│   ├── assets/                     # Modelo MuJoCo (ainex.xml, scene*.xml, mallas STL, .d6a)
│   ├── bridge/                     # Servidor TCP/MuJoCo, cámara sintética y marcha/standup simulados
│   ├── config/                     # Calibración 24-DOF, parámetros de actuadores y backend
│   ├── core/                       # Adaptador de pulsos y modelo dinámico de servomotores
│   ├── perception/                 # DepthPerceptionBridge (CUDA), ExploreSim2RealController y ExploreHUD
│   ├── rl/                         # Entornos y scripts PPO: locomotion/, standup/, navigation/, common/
│   ├── logs/                       # Checkpoints entrenados, TensorBoard, media y calibration_archive/
│   ├── scripts/                    # Lanzadores .ps1, calibrador Dry-Run y despliegue SSH
│   ├── tests/                      # Suite de pruebas automatizadas (137+ tests)
│   └── README.md
│
├── shared/                         # SUBSISTEMA 3: CONTRATOS DE HARDWARE COMPARTIDOS
│   ├── configs/                    # hardware_limits.yaml y postures.yaml
│   └── README.md
│
├── local_data/                     # (Ignorado por Git) Adquisiciones binarias locales del robot físico
└── LICENSE                         # Licencia MIT
```
