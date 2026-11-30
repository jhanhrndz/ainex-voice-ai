# 📚 Centro de Documentación Técnica — AiNex Nelson (`ainex-voice-ai`)

Bienvenido a la documentación oficial del monorepo **AiNex Humanoid Autonomous Robotics ("Nelson")**, desarrollado en el **Centro de Inteligencia Artificial y Robótica (AudacIA)** de la Universidad Simón Bolívar.

Toda la documentación del proyecto —**interacción por voz (`voice_system/`)**, **gemelo digital y aprendizaje por refuerzo (`rl_simulation/`)**, **contratos compartidos (`shared/`)** y **auditoría del robot físico (`local_data/`)**— está centralizada y sincronizada aquí bajo la **Arquitectura v2.1**.

---

## 🗺️ Mapa General de Documentación

| # | Documento | Contenido Principal | Audiencia |
|:-:|---|---|---|
| **1** | [**Arquitectura del Sistema (`ARCHITECTURE.md`)**](ARCHITECTURE.md) | Arquitectura distribuida v2.1 (PC Host GPU + Raspberry Pi / MuJoCo), concurrencia, ASR red dual, Ollama bajo demanda, HUD 25 FPS, despachador de 4 niveles y FSM Sim-to-Real. | Arquitectos, Investigadores, Desarrolladores |
| **2** | [**Manual de Uso y Operación (`USER_GUIDE.md`)**](USER_GUIDE.md) | Cómo ejecutar simulación MuJoCo, calibración Dry-Run y robot físico; parámetros `.ps1`, catálogo de 25 comandos de voz, lectura del HUD en vivo y protocolo de seguridad. | Operadores, Visitantes de Demos, Investigadores |
| **3** | [**Gemelo Digital, RL y Percepción (`RL_SIMULATION_AND_TRAINING.md`)**](RL_SIMULATION_AND_TRAINING.md) | Documentación integral de `rl_simulation/`: MuJoCo 24-DOF, Tareas 1–3 PPO (Marcha, Standup, Exploración), visión monocular CUDA (`Depth-Anything-V2-Metric`), `ExploreHUD`, scripts y suite de pruebas. | Investigadores RL, Ingenieros de Simulación |
| **4** | [**Cinemática, Hardware y Custom Actions (`KINEMATICS_AND_HARDWARE.md`)**](KINEMATICS_AND_HARDWARE.md) | Mapeo de los 24 servomotores (`HX-35H`, `HX-35HM`, `HX-12H`), perfiles `nelson_empirical` vs `hiwonder_urdf_raw`, simetría en espejo, velocidades seguras de cuello y creación de gestos. | Ingenieros Robóticos, Desarrolladores |
| **5** | [**Auditoría del Robot Físico (`PHYSICAL_ROBOT_AUDIT.md`)**](PHYSICAL_ROBOT_AUDIT.md) | Registro fotográfico real de Nelson, auditoría de adquisiciones `local_data/`, servicios ROS/systemd (`nelson_control.service`), calibración óptica real, `VelSmoother` y guardia `/imu`. | Ingenieros de Campo, Auditoría Sim-to-Real |
| **6** | [**Protocolo de Comunicación (`COMMUNICATION_PROTOCOL.md`)**](COMMUNICATION_PROTOCOL.md) | Especificación TCP puerto `9000` (comandos discretos + `vel` continuo a 10 Hz + Watchdog `1.8 s`), HTTP MJPEG persistente puerto `8080`, guardia de loopback y catálogo completo. | Ingenieros de Redes y Sistemas Embebidos |
| **7** | [**Referencia de API y Módulos (`API_REFERENCE.md`)**](API_REFERENCE.md) | Clases, firmas, configuraciones y variables de entorno de `voice_system/pc_client/`, `voice_system/robot_embedded/` y `rl_simulation/perception/`. | Desarrolladores de Software |
| **8** | [**Guía de Instalación y Despliegue (`DEPLOYMENT_GUIDE.md`)**](DEPLOYMENT_GUIDE.md) | Instalación paso a paso en PC Host (CUDA 13.0, `onnxruntime-gpu`, Whisper, Ollama), despliegue automatizado SSH/SCP a Raspberry Pi (`deploy_robot_server.ps1`), red dual y troubleshooting. | Administradores, Operadores |

---

## 🎯 Resumen Ejecutivo del Sistema (v2.1)

El proyecto integra en una sola plataforma de 24 grados de libertad (24-DOF) tres capacidades clave:

1. **Interacción Natural por Voz y Visión Multimodal (`voice_system/`):**
   - Pipeline productor-consumidor no bloqueante con **Silero VAD** + **ASR híbrido inteligente** (**Faster-Whisper `small float16` CUDA** + **Google Speech** con timeout de `1.8 s` y **bypass de parada de emergencia en `~0.35 s`**).
   - Comprensión de lenguaje natural tolerante a ruido fonético (**RapidFuzz**, wake word `"Nelson"`, 25 intenciones activas).
   - **Ollama VLM (`qwen2.5vl:3b`) bajo demanda:** solo se carga en VRAM durante `"Nelson, describe"` (en paralelo al barrido panorámico de 3 fotos) y se libera automáticamente al responder (`keep_alive="0"`).
   - **Vigilancia facial proactiva:** detección en `<15 ms` con **OpenCV YuNet ONNX** tras 45 s de inactividad (solo cuando el robot está detenido).
2. **Gemelo Digital MuJoCo y 3 Políticas de Aprendizaje por Refuerzo (`rl_simulation/`):**
   - **Tarea 1 (Locomoción Bípeda):** Residual PPO sobre marcha analítica con balanceo dinámico de brazos.
   - **Tarea 2 (Auto-Recuperación / Standup):** Residual RL continuo con 100% de recuperación desde 5 modos de caída.
   - **Tarea 3 (Exploración Autónoma Sim-to-Real `"Nelson, explora"`):** Visión monocular en GPU (**`Depth-Anything-V2-Metric-Hypersim-Small`**, **`18.6 ms` mediana en GTX 1650 Ti**, coexistiendo con Whisper en solo `1,176 MiB` de VRAM) + enmascaramiento geométrico del piso + máquina de estados **`CRUISE → YIELD → EVADE/PIVOT → HEAD_SCAN`** + política PPO residual + **HUD en vivo desacoplado (~25 FPS)** con mapa de profundidad 3D calibrado.
3. **Despliegue Seguro en el Robot Físico Nelson (`voice_system/robot_embedded/`):**
   - Servidor embebido `T800_gait_client.py` con despachador en cascada de 4 niveles, suavizador biomecánico **`VelSmoother`** (engranaje constante `gear=3`, giro suave `5.5°`, pausa neutra en inversión de giro), guardia de equilibrio en lazo cerrado sobre ROS **`/imu` (`11°`)** y **`VelWatchdog` (`1.8 s`)** ante pérdida de señal Wi-Fi.

---

## ⚡ Rutas Rápidas

- **¿Quieres probarlo ahora en simulación 3D (sin hardware)?** → Ve a [Manual de Uso — Modo Simulación MuJoCo](USER_GUIDE.md#1-ejecución-en-simulación-3d-mujoco).
- **¿Vas a operar el robot físico Nelson en laboratorio?** → Ve a [Manual de Uso — Modo Robot Físico](USER_GUIDE.md#2-ejecución-en-el-robot-físico-nelson).
- **¿Vas a instalar desde cero o desplegar por SSH a la Raspberry Pi?** → Ve a [Guía de Instalación y Despliegue](DEPLOYMENT_GUIDE.md).
- **¿Vas a entrenar o evaluar modelos RL?** → Ve a [Gemelo Digital, RL y Percepción](RL_SIMULATION_AND_TRAINING.md).
