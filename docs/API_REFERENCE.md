# 📖 Referencia de API y Módulos del Sistema (v2.1)

Referencia técnica de configuración, clases y métodos públicos de **`voice_system/pc_client/`**, **`voice_system/robot_embedded/`** y **`rl_simulation/perception/`**.

---

## 1. Configuración (`voice_system/pc_client/config/settings.py`)

| Variable | Por Defecto | Env Var | Descripción |
|---|---|---|---|
| `ROBOT_BACKEND` | `"physical"` | `ROBOT_BACKEND` | `"physical"` o `"simulation"` (forza `127.0.0.1`). |
| `DIR_IP` / `ROBOT_PORT` | `"192.168.149.1"` / `9000` | `ROBOT_IP`, `ROBOT_PORT` | Dirección y puerto TCP del robot. |
| `CAMERA_PORT` / `CAMERA_TOPIC` | `8080` / `"/camera/image_raw"` | `CAMERA_PORT`, `CAMERA_TOPIC` | Puerto HTTP y tópico ROS de cámara. |
| `DEPTH_BACKEND` | `"depth_anything_metric"` | `DEPTH_BACKEND` | `"depth_anything_metric"`, `"depth_anything_relative"` o `"midas_orion"`. |
| `DEPTH_DEVICE` | `"auto"` | `DEPTH_DEVICE` | `"auto"` (CUDA → CPU), `"cuda"` o `"cpu"`. |
| `EXPLORE_SHOW_HUD` | `True` | `EXPLORE_SHOW_HUD` | Activa (`1`) o desactiva (`0`) la ventana OpenCV en `"explora"`. |
| `EXPLORE_HUD_HEATMAP` | `True` | `EXPLORE_HUD_HEATMAP` | Muestra el panel lateral de profundidad 3D al abrir el HUD. |
| `MAX_FRAME_AGE_S` | `1.2` | `MAX_FRAME_AGE_S` | Tiempo máximo sin video fresco antes de enviar `parar`. |
| `GOOGLE_TIMEOUT_SEG` | `1.8` | `GOOGLE_TIMEOUT_SEG` | Timeout de Google Speech antes de usar Whisper local (y enfriamiento `60 s`). |
| `NOMBRE_ROBOT` | `"Nelson"` | — | Wake word principal (`WAKE_WORD_THRESHOLD = 70`). |
| `MODEL_SIZE` / `COMPUTE_TYPE` | `"small"` / `"float16"` | — | Configuración Faster-Whisper en GPU CUDA. |
| `TIEMPO_INACTIVIDAD_MAX` | `45` | — | Segundos de reposo antes de lanzar vigilancia facial YuNet. |

---

## 2. Subsistema de Voz (`voice_system/pc_client/`)

### `core.audio_capture.AudioCapture`
- `AudioCapture(segmentos_pendientes_queue)` — Captura PCM `16 kHz` (`512` muestras / `32 ms`) con **Silero VAD ONNX**.
- `iniciar_captura() -> None` / `detener() -> None`.

### `core.stt_engine.STTEngine`
- `transcribir_audio(audio_bytes: bytes) -> tuple[str, str]` — Ejecuta Faster-Whisper CUDA y Google Speech en paralelo.
- `_es_parada_emergencia(texto: str) -> bool` — Si Whisper detecta `"para"`, `"detente"`, `"stop"`, `"alto"` o `"quieto"`, retorna de inmediato (`whisper[small]-emergencia`) sin esperar el timeout de Google.

### `core.nlp_engine.NLPEngine`
- `normalizar_texto(texto: str) -> str`
- `contiene_wake_word(texto_norm: str) -> tuple[bool, str | None]`
- `quitar_wake_word(texto_norm: str, palabra_detectada: str) -> str`
- `clasificar_intencion(texto_norm: str) -> tuple[str | None, float, bool]` — Matching difuso RapidFuzz (`INTENT_THRESHOLD = 75`, `AMBIGUEDAD_MARGEN = 8`) sobre las 25 intenciones de `config/intents.py`.
- `es_orden_de_parar(texto_norm: str) -> bool`

### `core.tts_engine.TTSEngine`
- `speak(texto: str) -> None` — Síntesis asíncrona en hilo demonio vía Windows `SAPI.SpVoice` (fallback `pyttsx3`).

### `core.vigilancia_facial_yunet`
- `detectar_rostro_en_imagen(ruta_imagen: str) -> tuple[bool, int, float]` — Inferencia OpenCV YuNet ONNX (`<15 ms`).
- `ejecutar_ronda_vigilancia_yunet(controlador, funcion_tomar_foto, funcion_saludar, cancelar_evento=None)` — Barrido cancelable en cualquier instante por voz; pausa de estabilización adaptada (`0.95 s` en físico, `0.50 s` en sim).

### `llm.ollama_client.OllamaClient` *(Bajo Demanda v2.1)*
- `precalentar_modelo(keep_alive: str = "2m") -> bool` — Llamado únicamente en paralelo al iniciar `"Nelson, describe"` (no al arranque).
- `identificar_persona(imagen_base64: str, keep_alive: str = "0") -> str` — Describe la escena panorámica con `qwen2.5vl:3b` y libera automáticamente la VRAM (`keep_alive="0"`).
- `descargar_modelo(timeout: float = 2.0) -> None` — Fuerza descarga inmediata de Ollama en VRAM (usado antes de `"explora"` y al cerrar la app).
*(El antiguo método `preguntar_direccion()` fue eliminado al migrar `"explora"` a Sim-to-Real RL).*

### `robot.robot_client.RobotClient` y `robot.vision.RobotVision`
- `RobotClient`: `enviar_comando(cmd)`, `mover_camara(pos)`, `inclinar_camara(inc)`, `centrar_cabeza(forzar=False)`, `cerrar()`.
- `RobotVision`: `tomar_foto(nombre)`, `capturar_tres_fotos(detener_evento, en_blanco_y_negro=False)`, `convertir_imagen_a_base64(ruta)`.

---

## 3. Percepción Sim-to-Real y HUD (`rl_simulation/perception/`)

### `depth_bridge.LatestHttpFrameReader`
- `LatestHttpFrameReader(host, port, poll_hz=20.0, timeout_s=0.8, camera_topic="/camera/image_raw")`
- `start()` / `stop()` / `get_latest_frame() -> tuple[np.ndarray | None, float]` / `fetch_once() -> np.ndarray | None`.

### `depth_bridge.DepthPerceptionBridge`
- `DepthPerceptionBridge(backend="depth_anything_metric", device="auto", gpu_mem_limit_mb=768, lazy_load=True, ...)`
- Atributo `active_provider`: `"CUDA"`, `"DML"`, `"CPU"` o `"UNLOADED"`.
- `process_frame(rgb_uint8: np.ndarray, return_depth_map: bool = False) -> DepthSectorResult` — Retorna 16 sectores normalizados `[0, 1]`, `min_distance_m`, `latency_ms`, `backend` y opcionalmente `depth_map (H, W)`.
- `estimate_static_clearance(rgb_uint8, lateral_scan=True) -> float` — Lectura sin estado para `HEAD_SCAN` compensando inclinación lateral (`-21.9°`).
- `reset()` — Limpia historial de mediana/IIR y escala de piso.
- `close()` — Destruye la sesión ONNX Runtime y libera inmediatamente la VRAM CUDA.

### `explore_controller.ExploreSim2RealController`
- `compute_command(depth_sectors, imu_roll_pitch_wz=(0.0, 0.17, 0.0), deterministic=True) -> ExploreCommand`
- `apply_head_scan_result(left_clearance_m, right_clearance_m) -> float`
- `ExploreCommand.to_tcp_line() -> str` — Formatea `"vel <a_vx> <a_vy> <a_w>"`.

### `explore_hud.ExploreHUD`
- `ExploreHUD(frame_reader, window_name=..., show_heatmap=True, target_fps=25.0)` — Hilo OpenCV independiente.
- `start()` / `stop()` / `update_telemetry(HudTelemetry)` / propiedades `is_running`, `closed_by_user`.
- `render_hud_frame(rgb, telemetry=None, show_heatmap=True, hud_fps=0.0) -> np.ndarray` — Función pura reutilizable.

---

## 4. Servidor Embebido (`voice_system/robot_embedded/T800_gait_client.py`)

- `parse_vel_command(comando: str) -> tuple[float, float, float] | None`
- `map_vel_to_physical_gait(a_vx, a_vy, a_w, ...) -> tuple[int, float, float, float]`
- `VelSmoother`: suavizado biomecánico (`gear=3` constante, acoplamiento continuo `x ↔ rot`, pausa neutra `0.30 s` en inversión de signo).
- `ImuBalanceGuard`: suscriptor ROS `/imu` (`11°` umbral preventivo → pausa neutra `0.45 s` hasta `< 5.5°`).
- `VelWatchdog`: parada de seguridad automática si transcurren `> 1.8 s` sin comandos `vel`.
