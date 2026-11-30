# 🏛️ Arquitectura del Sistema — AiNex Nelson (v2.1 Clean Architecture)

Este documento describe la arquitectura distribuida del sistema de control por voz, visión computacional y navegación autónoma Sim-to-Real del robot humanoide **Hiwonder AiNex ("Nelson")**, incluyendo sus patrones de diseño, presupuesto de GPU/VRAM, concurrencia y máquinas de estado.

---

## 1. Vista General de la Arquitectura Distribuida

El monorepo opera bajo una **arquitectura desacoplada de dos nodos** (Estación PC Host con GPU NVIDIA + Nodo Robot Embebido o Gemelo Digital MuJoCo) conectados por TCP (`9000`) y HTTP MJPEG (`8080`), compartiendo especificaciones de hardware mediante `shared/configs/`.

```mermaid
graph TB
    subgraph Host_Node["Estación PC Host (Windows 11 / CUDA GPU)"]
        subgraph Input_Layer["Capa Sensorial y Entrada"]
            MIC["Micrófono 16 kHz (sounddevice)"]
            VAD["Silero VAD ONNX"]
            HTTP_READER["LatestHttpFrameReader (MJPEG /stream 1 socket)"]
        end

        subgraph Voice_Layer["Capa de Voz y Lenguaje (voice_system/pc_client)"]
            STT["STTEngine (Whisper CUDA + Google 1.8s + Bypass Parada)"]
            NLP["NLPEngine (RapidFuzz Wake Word + 25 Intents)"]
            TTS["TTSEngine (SAPI.SpVoice / pyttsx3)"]
            VIG["Vigilancia Facial (YuNet ONNX < 15ms)"]
            VLM["Ollama VLM Bajo Demanda (qwen2.5vl:3b, solo 'describe')"]
        end

        subgraph Perception_RL["Capa de Navegación Autónoma Sim-to-Real (rl_simulation/perception)"]
            DEPTH["DepthPerceptionBridge (DA2-Metric ONNX CUDA ~19ms / CPU fallback)"]
            FSM["ExploreSim2RealController (FSM 4 estados + Residual PPO 10 Hz)"]
            HUD["ExploreHUD (Hilo OpenCV dedicado ~25 FPS + Mapa 3D)"]
        end

        subgraph Orchestration["Orquestación Central"]
            MAIN["main.py (Colas + Eventos + Prioridad Voz)"]
            CLI["RobotClient (TCP Keep-Alive + Guardia Loopback)"]
            VIS["RobotVision (3 fotos + CLAHE para 'describe')"]
        end
    end

    subgraph Target_Node["Nodo Destino Intercambiable (ROBOT_BACKEND)"]
        subgraph Physical["Modo physical (Raspberry Pi 4B / ROS Noetic)"]
            T800["T800_gait_client.py (TCP :9000 + VelSmoother + /imu + Watchdog 1.8s)"]
            CAM_PI["web_video_server (HTTP :8080 /camera/image_raw)"]
            BUS["Bus Serie UART 24-DOF (HX-35H / HX-35HM / HX-12H)"]
        end
        subgraph Simulation["Modo simulation (127.0.0.1 Loopback)"]
            SIM_SRV["InteractiveVoiceSimulationServer (MuJoCo 500 Hz + RL Tasks 1-3)"]
            SIM_CAM["SyntheticCameraServer (HTTP :8080 / :8085)"]
        end
    end

    MIC --> VAD --> STT --> NLP --> MAIN
    MAIN --> TTS
    MAIN --> CLI
    MAIN -->|'describe'| VIS
    MAIN -->|'describe' paralelo| VLM
    VIS --> VLM
    MAIN -->|Inactividad > 45s| VIG
    MAIN -->|'explora'| HTTP_READER
    HTTP_READER --> DEPTH --> FSM --> CLI
    HTTP_READER --> HUD
    DEPTH -.->|Telemetría + Depth Map| HUD

    CLI <==|TCP :9000 (comandos + vel 10 Hz)|==> T800
    CLI <==|TCP 127.0.0.1:9000|==> SIM_SRV
    CAM_PI -.->|MJPEG :8080| HTTP_READER
    SIM_CAM -.->|MJPEG :8080| HTTP_READER
    T800 --> BUS
```

---

## 2. Presupuesto de Hardware y Gestión de VRAM (GTX 1650 Ti — 4 GB)

La **Arquitectura v2.1** resuelve el conflicto histórico entre voz local, visión VLM y profundidad monocular separando los ciclos de vida en GPU:

| Estado Operativo | Modelos Activos en GPU (CUDA) | VRAM Usada (medida) | VRAM Libre |
|---|---|---:|---:|
| **En espera (Idle / Escucha activa)** | `Faster-Whisper small float16` | ~`400 MiB` | ~`3,530 MiB` |
| **`"Nelson, explora"` (Navegación RL)** | `Faster-Whisper` + `Depth-Anything-V2-Metric` (tope arena `768 MB`) | **`1,176 MiB`** | **`2,760 MiB`** |
| **`"Nelson, describe"` (Escena VLM)** | `Faster-Whisper` + `Ollama qwen2.5vl:3b` (cargado al vuelo y liberado con `keep_alive="0"`) | ~`3,100 MiB` *(transitorio)* | ~`900 MiB` |

- **Cero precarga de Ollama al arranque:** ahorra `~2.7 GB` de VRAM desde el inicio.
- **Precarga paralela oculta:** cuando el usuario dice `"Nelson, describe"`, se lanza `llm.precalentar_modelo(keep_alive="2m")` en segundo plano mientras Nelson toma las 3 fotos panorámicas (`~5 s`); al terminar `identificar_persona()`, envía `keep_alive="0"` y libera la VRAM inmediatamente.
- **Liberación determinista al detener exploración:** `hilo_exploracion()` llama a `llm.descargar_modelo()` antes de cargar la sesión CUDA de profundidad, y ejecuta `depth_bridge.close()` en su bloque `finally:`.

---

## 3. Patrones de Diseño Clave

### 3.1. Productor-Consumidor de Audio y VAD (`AudioCapture` → `hilo_procesamiento_voz`)
- `AudioCapture` lee audio PCM a `16 kHz` (bloques de `512` muestras / `32 ms`) con **Silero VAD ONNX** en un hilo dedicado y deposita segmentos cerrados en `segmentos_pendientes`.
- `hilo_procesamiento_voz` descarta segmentos más viejos que `MAX_ANTIGUEDAD_SEGMENTO_SEG` (`6.0 s`) para impedir ejecución de órdenes atrasadas.

### 3.2. ASR Paralelo Inteligente para Red Dual (`STTEngine`)
Cuando la PC está conectada simultáneamente al **Wi-Fi Hotspot de Nelson (`192.168.149.1`, sin internet)** y a **Ethernet/USB (con internet)**, Windows puede enrutar DNS por el Hotspot y colgar las llamadas a Google Speech. Para garantizar respuesta inmediata:
1. Lanza **Faster-Whisper CUDA** y **Google Speech** en paralelo.
2. **Bypass de parada de emergencia (`_es_parada_emergencia`):** si Whisper GPU termina primero (`~0.35 s`) con `"para"`, `"detente"`, `"stop"`, `"alto"` o `"quieto"`, retorna de inmediato sin esperar a Google.
3. **Timeout corto + enfriamiento:** para comandos normales, Google tiene tope de **`GOOGLE_TIMEOUT_SEG = 1.8 s`** (antes `7.0 s`). Si agota tiempo o falla por red, usa el resultado de Whisper y activa un enfriamiento de `60 s` antes de reintentar Google.

### 3.3. Desacoplamiento Visual del HUD (`ExploreHUD`)
- En Windows/Win32, las ventanas OpenCV deben pertenecer a un único hilo GUI y no bloquear el hilo de inferencia ni el de voz.
- `LatestHttpFrameReader` mantiene **una sola conexión HTTP MJPEG persistente** (`/stream?topic=/camera/image_raw`), entregando el último frame fresco sin saturar `web_video_server` en la Raspberry Pi.
- `ExploreHUD` corre en su propio hilo a **`~25 FPS`** leyendo los frames frescos y superponiendo la última telemetría (`HudTelemetry`) publicada por el ciclo RL (`10 Hz` en GPU / `~7 Hz` en CPU).

### 3.4. Despachador en Cascada de 4 Niveles (`T800_gait_client.py` e `InteractiveVoiceSimulationServer`)
Tanto el robot físico como el gemelo digital comparten exactamente la misma jerarquía de comandos TCP (`:9000`):
1. **Nivel 1 (Hardware Base y Marcha Continua):** `adelante`, `atras`, `izquierda`, `derecha`, `parar`, comandos de cuello (`servo_*`, incluyendo `servo_explora`) y control continuo **`vel <a_vx> <a_vy> <a_w>`** (con `VelSmoother`, guardia `/imu` y `VelWatchdog`).
2. **Nivel 2 (Acciones Personalizadas Dinámicas):** carga dinámica de `custom_actions/<comando>.py` (9 gestos: `guardia`, `victoria`, `aplauso`, `reverencia`, `senala`, `pensativo`, `duda`, `levanta_mano`, `meme_67`).
3. **Nivel 3 (Cinemáticas Oficiales `.d6a`):** reproducción de archivos SQLite en `ActionGroups/` (`greet`, `twist`, `wave`, `right_shot`, `stand`, `walk_ready`, `lie_to_stand`, `recline_to_stand`, `hand_back`).
4. **Nivel 4 (Fail-Safe):** cualquier comando desconocido se registra en log sin cerrar el socket ni desestabilizar el bus de servos.

### 3.5. Selección Segura de Backend Dual (`ROBOT_BACKEND`)
- `ROBOT_BACKEND=physical` (valor por defecto): conecta a `ROBOT_IP` (`192.168.149.1` o autodescubierta).
- `ROBOT_BACKEND=simulation`: fuerza estrictamente `127.0.0.1` y bloquea cualquier intento de enviar comandos a IPs remotas (guardia verificada en `test_backend_selection.py`).

---

## 4. Diagrama de Secuencia: `"Nelson, explora"` (v2.1)

```mermaid
sequenceDiagram
    autonumber
    actor Usuario
    participant Voice as STT/NLP (Whisper CUDA)
    participant Main as hilo_exploracion (main.py)
    participant Reader as LatestHttpFrameReader
    participant Depth as DepthPerceptionBridge (CUDA)
    participant Ctrl as ExploreSim2RealController
    participant HUD as ExploreHUD (25 FPS)
    participant Robot as T800 / MuJoCo (:9000)

    Usuario->>Voice: "Nelson, explora"
    Voice->>Main: Intent 'explora'
    Main->>Main: llm.descargar_modelo() (limpia VRAM)
    Main->>Robot: servo_centro + servo_explora
    Main->>Reader: start() (1 conexión MJPEG persistente)
    Main->>HUD: start() (ventana OpenCV desacoplada)

    loop Cada 100 ms (10 Hz en GPU)
        Reader-->>Main: frame RGB fresco (< 1.2 s)
        Main->>Depth: process_frame(rgb, return_depth_map=True)
        Depth-->>Main: 16 sectores métricos + depth_map (~19 ms)
        Main->>Ctrl: compute_command(sectors)
        Ctrl-->>Main: ExploreCommand (estado FSM + vel)
        Main->>HUD: update_telemetry(HudTelemetry)
        alt Estado normal (CRUISE / EVADE / PIVOT)
            Main->>Robot: "vel <vx> <vy> <w>\n"
        else Persona repentina (< 0.58 m)
            Main->>Robot: "parar\n" (YIELD 0.9 s)
        else Bloqueado > 6.5 s (HEAD_SCAN)
            Main->>Robot: parar + servo_izquierda/derecha/centro/explora
        end
    end

    Usuario->>Voice: "Nelson, para"
    Note over Voice: Bypass emergencia Whisper (~0.35 s)
    Voice->>Robot: "parar\n" + centrar_cabeza()
    Main->>HUD: stop()
    Main->>Reader: stop()
    Main->>Depth: close() (libera VRAM)
```

---

## 5. Máquina de Estados Finita (FSM)

### 5.1. Estados Globales del Cliente de Voz (`main.py`)

```mermaid
stateDiagram-v2
    [*] --> Escucha_Activa: Inicialización (Whisper GPU + VAD)

    Escucha_Activa --> Accion_Discreta: Intent comando (saluda, guardia, adelante...)
    Accion_Discreta --> Escucha_Activa: Completado

    Escucha_Activa --> Descripcion_VLM: Intent 'describe'
    state Descripcion_VLM {
        [*] --> Captura_3_Fotos_y_Precarga_Ollama
        Captura_3_Fotos_y_Precarga_Ollama --> Inferencia_Qwen25VL
        Inferencia_Qwen25VL --> TTS_y_Descarga_VRAM: keep_alive="0"
        TTS_y_Descarga_VRAM --> [*]
    }
    Descripcion_VLM --> Escucha_Activa

    Escucha_Activa --> Exploracion_RL: Intent 'explora'
    Exploracion_RL --> Parada_Emergencia: "Nelson, para" (Bypass < 0.4s)

    Escucha_Activa --> Vigilancia_YuNet: Inactividad > 45s (solo en reposo)
    Vigilancia_YuNet --> Escucha_Activa: Ronda completa o voz detectada

    Parada_Emergencia --> Escucha_Activa: Reset + liberar VRAM + centrar cabeza
```

### 5.2. Sub-máquina de Navegación Sim-to-Real (`ExploreSim2RealController`)

```mermaid
stateDiagram-v2
    [*] --> CRUISE
    CRUISE --> YIELD: Persona repentina banda superior (>1.05m -> <0.58m, cooldown 5s)
    CRUISE --> EVADE: Obstáculo frontal (<0.98m x2 frames, o <0.68m inmediato)
    YIELD --> CRUISE: Corredor despejado (>1.05m)
    YIELD --> EVADE: Permanece bloqueado >= 0.90s
    EVADE --> CRUISE: Corredor libre (>1.12m centro y >0.72m amplio por 0.45s)
    EVADE --> HEAD_SCAN: Bloqueado >= 6.5s sin despejar
    HEAD_SCAN --> EVADE: Elige lado más abierto (memoria anti-ping-pong max 2 veces)
```
