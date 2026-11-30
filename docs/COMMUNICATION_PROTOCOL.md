# 📡 Especificación del Protocolo de Comunicación y Seguridad de Red

Este documento define los canales TCP (`9000`) y HTTP (`8080`) usados entre el PC Host (`voice_system/pc_client/` + `rl_simulation/perception/`) y el nodo destino (**Raspberry Pi física** o **Servidor MuJoCo loopback**).

---

## 1. Topología de Canales

```mermaid
graph LR
    subgraph PC["PC Host (Windows 11 / GPU)"]
        CLI["RobotClient (TCP Keep-Alive)"]
        RDR["LatestHttpFrameReader (1 conexión MJPEG persistente)"]
        VIS["RobotVision (/snapshot o MJPEG para 'describe'/YuNet)"]
    end

    subgraph Destino["Robot Físico (192.168.149.1) o MuJoCo (127.0.0.1)"]
        SRV["Puerto TCP 9000 (T800_gait_client.py / InteractiveVoiceSimulationServer)"]
        CAM["Puerto HTTP 8080/8085 (web_video_server / SyntheticCameraServer)"]
    end

    CLI <==|Comandos discretos + vel 10 Hz|==> SRV
    RDR <---|HTTP MJPEG /stream?topic=/camera/image_raw|--- CAM
    VIS <---|HTTP /snapshot o /stream|--- CAM
```

### Guardia de Aislamiento de Red (`ROBOT_BACKEND`)
- **`ROBOT_BACKEND=physical` (por defecto):** permite conectar a `ROBOT_IP` en LAN/Hotspot (`192.168.149.1`).
- **`ROBOT_BACKEND=simulation`:** `RobotClient` **bloquea cualquier IP que no sea `127.0.0.1` o `localhost`**, garantizando que pruebas de simulación nunca envíen comandos accidentales al robot físico.

---

## 2. Canal de Control TCP (Puerto `9000`)

- **Codificación:** UTF-8 / ASCII plano delimitado por salto de línea `\n` (`0x0A`).
- **TCP Keep-Alive:** activo a nivel de socket (`SIO_KEEPALIVE_VALS (1, 5000, 2000)` en Windows; `TCP_KEEPIDLE=5s`, `TCP_KEEPINTVL=2s` en Linux).
- **Reconexión Thread-Safe (`RobotClient`):** ante `ConnectionResetError` / `BrokenPipeError`, cierra el socket y realiza hasta 3 reintentos controlados sin interrumpir el hilo de voz.

### 2.1. Comandos de Nivel 1: Marcha Continua Sim-to-Real (`vel`) y Seguridad
Usado a **`10 Hz`** (GPU) durante `"Nelson, explora"`:
```text
vel <a_vx> <a_vy> <a_w>\n
```
- Valores normalizados en **`[-1.0, +1.0]`**:
  - `a_vx`: velocidad frontal (`-1.0` = `0.0 m/paso` giro en sitio; `+1.0` = `VEL_MAX_X_AMP = 0.020 m/paso`).
  - `a_vy`: desplazamiento lateral (en físico `VEL_MAX_Y_AMP = 0.0` para evitar inestabilidad lateral).
  - `a_w`: giro (`+` izquierda, `-` derecha; mapeado a `±5.5°` en físico con suavizado `VelSmoother` y pausa neutra de `0.30 s` en inversión de signo).
- **`VelWatchdog` (`1.8 s`):** si dejan de llegar tramas `vel` por pérdida de Wi-Fi o caída del cliente, el servidor detiene automáticamente la marcha.
- **Fail-safe de desconexión y `SIGTERM`:** al cerrarse el socket cliente o detenerse el servicio, ejecuta `parar` de inmediato.

### 2.2. Comandos de Nivel 1: Marcha Discreta y Cabeza
| Comando TCP | Acción |
|---|---|
| `adelante`, `atras`, `izquierda`, `derecha` | Marcha o giro continuo con `GaitManager` / `SimulatedGaitManager`. |
| `parar` | **Parada de emergencia:** detiene piernas, resetea `VelSmoother` y watchdog. |
| `servo_centro` / `servo_frente` | Centra cabeza (Pan `500`, Tilt `500`). |
| `servo_explora` | Inclina cámara al ángulo de exploración (`480` físico / `430` sim). |
| `servo_arriba` / `servo_abajo` | Tilt vertical (`630` para vigilancia facial / `350` mirar abajo). |
| `servo_izquierda` / `servo_derecha` | Paneo horizontal suave (`1100 ms` desde centro, `1800 ms` extremo a extremo). |

### 2.3. Comandos de Nivel 2 (`custom_actions/*.py`) y Nivel 3 (`ActionGroups/*.d6a`)
- **Nivel 2 (Python dinámico):** `guardia`, `victoria`, `senala`, `aplauso`, `pensativo`, `reverencia`, `duda`, `meme_67`, `levanta_mano`.
- **Nivel 3 (`.d6a` oficiales):** `greet`, `twist`, `wave`, `right_shot`, `stand`, `walk_ready`, `lie_to_stand`, `recline_to_stand`, `hand_back`.
- **Nivel 4 (Fail-Safe):** comandos no reconocidos se registran sin cerrar el socket.

---

## 3. Canal de Visión HTTP (Puerto `8080` / `8085`)

- **Endpoints soportados:**
  - Preferido en exploración (`LatestHttpFrameReader`): **`GET /stream?topic=/camera/image_raw`** (una única conexión MJPEG persistente que descarta frames rezagados y evita acumulación de sockets `CLOSE-WAIT` en `web_video_server`).
  - Fallback / capturas puntuales: `GET /snapshot?topic=/camera/image_raw`, `/snapshot`, `/snapshot.jpg`.
- **Guardia de frescura de video (`MAX_FRAME_AGE_S = 1.2 s`):** si no llega ningún frame fresco en `1.2 s` durante `"explora"`, el cliente envía `parar` preventivamente hasta que el stream se recupere.
- **Ensamblado panorámico (`"Nelson, describe"`):** `RobotVision.capturar_tres_fotos()` barre izquierda/centro/derecha respetando el margen de asentamiento físico del servo suave, aplica ecualización **CLAHE** y ensambla el panorama cuadrado `960×960` para `qwen2.5vl:3b`.
