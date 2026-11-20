# AiNex Humanoid Autonomous Robotics Monorepo ("Nelson")

[![Python Version](https://img.shields.io/badge/python-3.10%2B%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Physics Engine](https://img.shields.io/badge/MuJoCo-4.0.0-black.svg)](https://mujoco.org/)
[![RL Framework](https://img.shields.io/badge/Gymnasium-1.4%20%7C%20SB3-green.svg)](https://gymnasium.farama.org/)
[![Framework](https://img.shields.io/badge/ROS-Noetic-brightgreen.svg)](https://www.ros.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<p align="center">
  <img src="docs/images/banner.png" alt="AiNex Autonomous Voice & Vision AI Robot" width="100%" />
</p>

Monorepo de ingeniería y robótica humanoide para la plataforma **Hiwonder AiNex (Nelson)** de 24 grados de libertad (24-DOF), desarrollado en el **Centro de Inteligencia Artificial y Robótica (AudacIA)** de la Universidad Simón Bolívar.

El proyecto está organizado en **dos subsistemas totalmente independientes y desacoplados**, enlazados mediante un puente de contratos de hardware y artefactos entrenados:

```mermaid
graph LR
    subgraph VoiceSubsystem["1. voice_system/ (HRI & Control Físico)"]
        PC["pc_client (Whisper + NLP + Vision)"]
        PI["robot_embedded (Raspberry Pi 4B / ROS)"]
        PC <-->|TCP Socket 9000| PI
    end

    subgraph SharedBridge["shared/ (Contratos & Modelos)"]
        CFG["shared/configs (Límites LX-16A & Posturas)"]
        MDL["shared/models (ainex_bipedal_policy.onnx)"]
    end

    subgraph RLSubsystem["2. rl_simulation/ (Gemelo Digital & RL)"]
        MJ["MuJoCo 4.0 (assets/ainex.xml)"]
        RL["Gymnasium + Stable-Baselines3 (PPO)"]
        MJ <--> RL
    end

    RL -->|Exporta Política Entrenada| MDL
    MDL -->|Inferencia ONNX < 2ms| PI
    CFG -.->|Posturas de calibración cero| RL
    CFG -.->|Límites de pulsos [0, 1000]| PI
```

---

## Estructura Modular del Monorepo

```text
ainex-voice-ai/
├── shared/                                 # CONTRATOS Y ARTEFACTOS COMPARTIDOS
│   ├── configs/
│   │   ├── hardware_limits.yaml            # Límites de pulsos [0, 1000], par y velocidad de servos LX-16A
│   │   └── postures.yaml                   # Definición canónica de 'walk_ready' y reposo
│   ├── models/
│   │   └── .gitkeep                        # Almacén de modelos exportados (ej. ainex_bipedal_policy.onnx)
│   └── README.md
│
├── voice_system/                           # SUBSISTEMA 1: INTERACCIÓN POR VOZ Y CONTROL OPERACIONAL
│   ├── pc_client/                          # Cliente de IA en PC (Audio, Whisper, NLP, Visión)
│   ├── robot_embedded/                     # Servidor TCP, daemon systemd y hardware en Raspberry Pi
│   ├── requirements_voice.txt              # Dependencias aisladas del sistema de voz
│   └── README.md
│
├── rl_simulation/                          # SUBSISTEMA 2: GEMELO DIGITAL Y APRENDIZAJE POR REFUERZO
│   ├── assets/                             # Modelo físico (ainex.xml, meshes STL, texturas)
│   ├── envs/                               # Entornos de Gymnasium (AiNexBipedalEnv)
│   ├── bridge/                             # Servidores mock TCP y streaming de cámara sintética
│   ├── config/                             # Parámetros de simulación y calibración de servos
│   ├── core/                               # Adaptador de pulsos y modelo físico de actuadores
│   ├── docs/                               # Hoja de ruta técnica de entrenamiento y diseño de recompensas
│   ├── logs/                               # Reportes de validación, curvas de TensorBoard y checkpoints
│   ├── scripts/                            # Lanzadores interactivos y validación del gemelo
│   ├── tests/                              # Suite de pruebas automatizadas
│   ├── requirements_rl.txt                 # Dependencias aisladas de RL (MuJoCo, Torch, Gymnasium, SB3)
│   └── README.md
│
├── docs/                                   # Documentación técnica e institucional de AudacIA
├── .gitignore                              # Exclusión estricta de entornos virtuales y temporales
├── LICENSE                                 # Licencia MIT
└── README.md                               # Este archivo
```

---

## 1. Subsistema de Voz e Interacción (`voice_system/`)

Dota al robot de capacidades conversacionales, reconocimiento de comandos orales en lenguaje natural con la palabra de activación *"Nelson"*, navegación visual con modelos de visión-lenguaje (VLM Qwen2.5-VL) y vigilancia facial proactiva (OpenCV YuNet).
- **Entorno de ejecución:** PC Host (Windows 11 con GPU) + Raspberry Pi 4B (ROS Noetic).
- **Documentación y puesta en marcha:** Consulte [`voice_system/README.md`](voice_system/README.md).

---

## 2. Subsistema de Gemelo Digital y RL (`rl_simulation/`)

Simulación física de alta fidelidad en **MuJoCo 4.0** del robot Nelson de 24 grados de libertad. Entrena políticas neuronales de equilibrio y marcha bípeda mediante **Gymnasium** y **Stable-Baselines3 (PPO)** con vectorización paralela de 4 procesos en CPU (`SubprocVecEnv`).
- **Entorno de ejecución:** Estación de simulación (Python 3.13 con MuJoCo y Torch).
- **Documentación y hoja de ruta:** Consulte [`rl_simulation/README.md`](rl_simulation/README.md) y [`rl_simulation/docs/hoja_de_ruta_entrenamiento_rl.md`](rl_simulation/docs/hoja_de_ruta_entrenamiento_rl.md).

---

## 3. Contratos Compartidos (`shared/`)

Asegura la interoperabilidad desacoplada entre el entrenamiento en simulación y la ejecución física en el robot real sin dependencias circulares.
- Consulte [`shared/README.md`](shared/README.md).
