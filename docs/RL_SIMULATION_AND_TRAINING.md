# 🤖 Gemelo Digital MuJoCo, Aprendizaje por Refuerzo (RL) y Percepción Sim-to-Real (`rl_simulation/`)

Este documento consolida toda la documentación técnica del subsistema **`rl_simulation/`**: modelo físico MuJoCo 24-DOF, arquitectura de las **3 tareas de Aprendizaje por Refuerzo (PPO)**, pipeline de **percepción monocular en GPU**, controlador **Sim-to-Real**, **HUD desacoplado**, scripts operativos y suite de verificación.

---

## 1. Arquitectura de `rl_simulation/`

```text
rl_simulation/
├── assets/                   # Modelo físico inmutable (ainex.xml), scene.xml, scene_obstacles.xml, scene_multi4.xml, mallas STL y ActionGroups .d6a
├── config/                   # servo_calibration.yaml, actuator_params.yaml, simulation_backend.yaml
├── core/                     # pulse_adapter.py (pulsos [0,1000] <-> rad) y servo_model.py (dinámica + latencia UART)
├── bridge/                   # interactive_voice_server.py, synthetic_camera_server.py, simulated_gait.py, simulated_standup.py, rl_policy_controller.py, action_runner.py
├── perception/               # Pipeline Sim-to-Real: depth_bridge.py, explore_controller.py, explore_hud.py
├── rl/
│   ├── common/               # Callbacks de telemetría TensorBoard y visor en vivo
│   ├── locomotion/           # TAREA 1: Marcha bípeda dinámica (AiNexBipedalEnv + PPO)
│   ├── standup/              # TAREA 2: Auto-recuperación de caídas en 5 modos (AiNexStandupEnv + PPO)
│   └── navigation/           # TAREA 3: Exploración y evasión 360° (AiNexNavigationEnv + PPO)
├── logs/                     # Checkpoints entrenados (.zip + VecNormalize .pkl), TensorBoard, media y calibration_archive/
├── scripts/                  # Lanzadores PowerShell y utilidades de validación/calibración/despliegue
└── tests/                    # Suite de 15 archivos de pruebas automatizadas (pytest)
```

> [!IMPORTANT]
> **Regla de Inmutabilidad Física ("Doble 100%"):** `rl_simulation/assets/ainex.xml` y `rl_simulation/assets/scene.xml` reflejan la cinemática y geometría oficial del URDF de Hiwonder y **no deben alterarse** para compensar controladores; las mejoras se implementan en el espacio de políticas, calibración (`config/`) y controladores (`bridge/`, `perception/`).

---

## 2. Gemelo Digital MuJoCo (`core/` + `bridge/`)

- **Frecuencia de física:** `500 Hz` (`dt = 0.002 s`) con acumulador de tiempo real desacoplado del refresco VSync de `60 Hz` del visor GLFW.
- **Modelo de actuadores (`core/servo_model.py` + `config/actuator_params.yaml`):**
  - Modela las tres familias reales de servos (`HX-35H`, `HX-35HM`, `HX-12H`), cuantización entera de pulsos (`1 tick = 0.24°`), límite de velocidad angular y búfer de latencia UART (`~8 ms ± 2 ms`).
  - Conversión exacta en `core/pulse_adapter.py`: `q_rad = urdf_sign * (pulse + offset_ticks - init_pulse) * (240° * pi / 180° / 1000)`.
- **Servidor Interactivo (`bridge/interactive_voice_server.py`):**
  - Emula el socket TCP `:9000` con el mismo despachador de 4 niveles del robot físico (`vel`, `adelante/atras/izquierda/derecha`, `custom_actions`, `.d6a`, `parar`, `servo_*`).
  - Integra `SimulatedGaitManager` (giros en coseno antifase biomecánico), `SimulatedStandupManager` y `RLPolicyController` (carga las 3 políticas entrenadas cuando se pasa `--use-rl`).
- **Cámara Sintética (`bridge/synthetic_camera_server.py`):**
  - Renderiza `head_cam` (`640×480`, FOV `75.2° × 60°`) fuera del lock de física y sirve endpoints `/snapshot` y `/stream` MJPEG compatibles con `RobotVision` y `LatestHttpFrameReader`.

---

## 3. Las 3 Tareas de Aprendizaje por Refuerzo (Gymnasium + Stable-Baselines3 PPO)

El entrenamiento utiliza **Stable-Baselines3 PPO** con vectorización paralela en CPU (`SubprocVecEnv`, 4 procesos sobre los 4 núcleos físicos) + normalización `VecNormalize` + Randomización de Dominio (DR: masa, fricción, centro de masa, latencia).

### Tarea 1: Marcha Bípeda Dinámica (`rl/locomotion/`)
- **Objetivo:** caminar de forma estable hacia adelante cancelando el momento angular de guiñada y manteniendo el torso erguido.
- **Paradigma:** *Residual RL* sobre `SimulatedGaitManager`, con postura natural de brazos flexionados, balanceo de hombros en contrafase y filtro pasa-bajas (`α = 0.65`) contra vibraciones de servos.
- **Anti-Reward-Hacking:** penalización de derivadas de acción (*jitter*), velocidad acoplada a `cos(pitch)·cos(roll)`, bono de despeje vertical de pies (*foot clearance*) y penalización por desviación de altura nominal (`z ≈ 0.207 m`).
- **Artefactos finales:**
  - `rl_simulation/logs/checkpoints/locomotion/ainex_bipedal_baseline.zip`
  - `rl_simulation/logs/checkpoints/locomotion/ainex_vec_normalize.pkl`
- **Comandos:**
  ```powershell
  .\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/locomotion/train.py --total-timesteps 100000
  .\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/locomotion/evaluate.py --episodes 10
  .\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/locomotion/visualize.py
  ```

### Tarea 2: Auto-Recuperación de Caídas (`rl/standup/`)
- **Objetivo:** levantarse de forma autónoma y volver a postura erguida estable desde cualquier caída.
- **Modos entrenados (5 modos con DR):** decúbito prono (boca abajo), decúbito supino (boca arriba), cuclillas (*crouch*), arrodillado y perturbaciones aleatorias, controlando 20 DOFs (12 piernas + 8 brazos) con penalización de *jerk* de 2.º orden.
- **Resultado validado:** **100% de tasa de recuperación** en los 5 modos.
- **Artefactos finales:**
  - `rl_simulation/logs/checkpoints/standup/ainex_standup_policy.zip`
  - `rl_simulation/logs/checkpoints/standup/ainex_standup_norm.pkl`
- **Comandos:**
  ```powershell
  .\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/standup/train.py --timesteps 200000 --fall-mode random
  .\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/standup/evaluate.py
  ```

### Tarea 3: Navegación Autónoma y Exploración Sim-to-Real (`rl/navigation/`)
- **Qué aprende el agente:** a partir de **16 sectores frontales de distancia** (2 bandas verticales × 8 columnas horizontales, rango `[0, 2.0 m]`), orientación IMU y acción previa, decide comandos continuos de velocidad `(v_x, v_y, ω_z)` para caminar por espacios con muebles y personas sin chocar ni quedarse atascado.
- **Escenario de entrenamiento (`assets/scene_obstacles.xml`):** arena 360° de `6 m × 6 m` con mesas, sillas, cajas, papeleras, zapatos bajos, persona estática (`obs_person_standing`) y peatón caminando (`obs_person_walking`).
- **Resultado validado:** `100%` tasa de éxito en entrenamiento (`ep_len_mean = 300/300`, 0 caídas, 0 colisiones en pruebas E2E de esquinas profundas, zapatos bajos y paredes paralelas).
- **Artefactos finales:**
  - `rl_simulation/logs/checkpoints/navigation/ainex_explore_sim2real_policy.zip` *(política activa en `"Nelson, explora"`)*
  - `rl_simulation/logs/checkpoints/navigation/ainex_explore_sim2real_norm.pkl`
- **Comandos:**
  ```powershell
  .\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/navigation/train.py --timesteps 122880
  .\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/navigation/evaluate.py
  ```

---

## 4. Pipeline de Percepción Sim-to-Real y Control (`rl_simulation/perception/`)

Este paquete reemplaza completamente el LiDAR sintético de entrenamiento por la **cámara RGB real de la cabeza de Nelson**, sin depender de MuJoCo en tiempo de ejecución:

### 4.1. `depth_bridge.py` (`DepthPerceptionBridge` + `LatestHttpFrameReader`)
1. **Captura HTTP persistente (`LatestHttpFrameReader`):** abre una sola conexión MJPEG `/stream?topic=/camera/image_raw` descartando frames atrasados (evita fugas `CLOSE-WAIT` en `web_video_server`), con fallback a `/snapshot`.
2. **Backends ONNX soportados (GPU CUDA con fallback automático a CPU):**
   - **`depth_anything_metric` (por defecto):** `Depth-Anything-V2-Metric-Hypersim-Small` (`CodeChefJeff/depth2depth-vits-hypersim`, `280×210`, profundidad métrica lineal directa). En **GTX 1650 Ti (CUDA 13.0 + cuDNN 9)** corre en **`18.6 ms` mediana** (`26.7 ms` E2E), con tope de arena de `768 MB` y warmup de 1 frame al cargar.
   - **`depth_anything_relative`:** `onnx-community/depth-anything-v2-small` INT8 (`224×224`, calibración afín inversa).
   - **`midas_orion`:** `Heliosoph/midas-small-onnx` (`256×256`, familia ORION).
3. **Anclaje geométrico al piso inmune a objetos cercanos:** ajusta la escala métrica contra la perspectiva conocida del suelo (`h ≈ 0.338 m`, `tilt = -26.8°` sim / `-18.0°` físico) usando **`P72`**, guardia de uniformidad (`P75/P25 <= 1.35`) y suavizado **EMA (`0.20`)** cuando hay pendiente (`slope > 1.15`); congela la última escala limpia si un objeto invade la franja baja o frente a paredes verticales lisas.
4. **Máscara de piso plano + filtros temporales:**
   - Clasifica el piso caminable (`>= floor_margin_ratio × perfil_piso`, default `0.80` con `20%` de colchón anti-cabeceo y guardia `fg_wall_occluded`) como despejado (`2.0 m`) y conserva intacta la distancia real de cualquier objeto que sobresalga.
   - Extrae 16 sectores (`22%–56%` banda superior con **`P10`**, `56%–91%` banda inferior con **`P6`** para objetos pequeños/delgados), aplica **mediana temporal de 3 frames** en banda inferior (rechaza cabeceo de pasos), **bypass de frenado rápido en 1 frame** en banda superior central (`< 0.60 m` para personas cruzando) y suavizado **IIR (`α = 0.65`)**.

### 4.2. `explore_controller.py` (`ExploreSim2RealController`)
Máquina de estados en tiempo real acoplada al residual PPO (`10 Hz` en GPU):
- **`CRUISE`:** avance fluido con repulsión lateral suave ante paredes paralelas (`r[0..1]`/`r[6..7] < 0.72 m`).
- **`YIELD` (`0.90 s`, cooldown `5.0 s`):** pausa cortés (`parar`) cuando una persona entra bruscamente en un corredor previamente libre (`>1.05 m → <0.58 m`).
- **`EVADE` / `PIVOT`:** giro comprometido al detectar obstáculo frontal (`<0.98 m` × 2 frames o `<0.68 m` inmediato) hasta confirmar salida libre (`>1.12 m` centro y `>0.72 m` amplio durante `0.45 s`). Incluye **micro-memoria estricta de punto ciego (`0.75 s`)** únicamente cuando un objeto bajo (`<0.60 m` abajo con banda superior `>1.20 m`) desaparece de golpe a `>=1.60 m` viniendo de `CRUISE` recto.
- **`HEAD_SCAN`:** si tras **`6.5 s`** en evasión el frente sigue bloqueado, detiene las piernas, gira la cabeza Izquierda → Derecha → Centro midiendo despeje lateral compensado (`-21.9°`), elige el lado más libre y mantiene memoria anti-ping-pong de `15 s` (máximo 2 continuaciones) para escapar de esquinas de `120°–180°`.

### 4.3. `explore_hud.py` (`ExploreHUD`)
Ventana OpenCV dedicada en hilo propio (`~25 FPS`), reutilizada tanto en `"Nelson, explora"` como en `verify_physical_explore.py --show-hud`:
- Vista `640×480` con etiquetas claras (`LIBRE`, `>2m` o distancia real `0.XXm` con sombra y borde por severidad).
- Panel lateral `240×480` **`PROFUNDIDAD 3D (Vista bruta incluye piso)`** con mapa `TURBO` `4:3` y barra de escala `0.2m – 2.0m`, alternable en vivo con la tecla **`h`** (`q` cierra solo la ventana).

---

## 5. Scripts Operativos (`rl_simulation/scripts/`)

| Script | Propósito |
|---|---|
| `run_voice_simulation.ps1` | Lanzador todo-en-uno del Gemelo Digital MuJoCo + cliente de voz (`-UseRL`, `-Obstacles`, `-CameraPort`, `-NoHUD`, `-NoHeatmap`, `-DepthDevice`, `-DryRun`). |
| `run_voice_physical.ps1` | Lanzador para el robot físico Nelson con preflight TCP/HTTP, diagnóstico de red dual y modo calibración `-DryRun`. |
| `verify_physical_explore.py` | Calibración y diagnóstico visual **sin movimiento de piernas** (`--show-hud`, `--test-head-scan`, `--device`, `--no-heatmap`). |
| `deploy_robot_server.ps1` | Despliegue automatizado por SSH/SCP de `T800_gait_client.py` a la Raspberry Pi con respaldo timestamped y reinicio de `nelson_control.service`. |
| `validate_twin.py` / `view_twin.py` | Validación física del modelo MuJoCo y visor interactivo 3D. |
| `replay_actions.py` | Reproducción y auditoría de acciones `.d6a` y `custom_actions` en simulación. |
| `verify_rl_ready.py` | Verificación rápida del entorno Python/CUDA/Gymnasium/SB3/MuJoCo. |
| `test_voice_integration.py` | Pruebas de integración rápida del enlace de voz contra el servidor simulado. |

---

## 6. Suite de Pruebas Automatizadas (`rl_simulation/tests/`)

Para ejecutar la suite completa de regresión (**137+ pruebas** cubriendo entornos Gymnasium, calibración 24-DOF, cámara sintética, percepción CUDA/CPU, `ExploreHUD`, protocolos TCP, servidor físico `VelSmoother + /imu`, ASR red dual y Ollama bajo demanda):

```powershell
.\rl_simulation\.venv\Scripts\python.exe -m pytest rl_simulation/tests -v
```
- Telemetría de entrenamientos en TensorBoard:
  ```powershell
  .\rl_simulation\.venv\Scripts\tensorboard.exe --logdir=rl_simulation/logs/tensorboard
  ```
