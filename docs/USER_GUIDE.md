# 🎮 Manual de Uso y Operación — AiNex Nelson

Esta guía práctica explica cómo operar a **Nelson** tanto en el **Gemelo Digital 3D (MuJoCo)** como en el **robot físico real**, cómo interpretar el **HUD en vivo** durante demostraciones y cuáles son todos los comandos de voz soportados.

---

## 1. Ejecución en Simulación 3D (MuJoCo)

No requiere conexión física con el robot; todo corre en loopback seguro (`127.0.0.1`). Desde la raíz del repositorio en PowerShell:

### Modo Recomendado (Arena 360° con muebles, personas y políticas RL)
```powershell
.\rl_simulation\scripts\run_voice_simulation.ps1 -UseRL -Obstacles -CameraPort 8085
```

### Otras variantes útiles
```powershell
# Solo validar rutas y variables sin abrir ventanas
.\rl_simulation\scripts\run_voice_simulation.ps1 -UseRL -Obstacles -DryRun

# Sin ventana HUD durante "Nelson, explora"
.\rl_simulation\scripts\run_voice_simulation.ps1 -UseRL -Obstacles -CameraPort 8085 -NoHUD

# HUD sin panel lateral de mapa de calor 3D
.\rl_simulation\scripts\run_voice_simulation.ps1 -UseRL -Obstacles -CameraPort 8085 -NoHeatmap

# Forzar inferencia de profundidad en CPU (en vez de CUDA automático)
.\rl_simulation\scripts\run_voice_simulation.ps1 -UseRL -Obstacles -CameraPort 8085 -DepthDevice cpu

# Cambiar modelo de profundidad (por defecto: depth_anything_metric)
.\rl_simulation\scripts\run_voice_simulation.ps1 -UseRL -Obstacles -CameraPort 8085 -DepthBackend midas_orion

# Levantar únicamente el servidor de simulación (sin cliente de voz)
.\rl_simulation\scripts\run_voice_simulation.ps1 -UseRL -Obstacles -ServerOnly
```

> [!TIP]
> Se sugiere `-CameraPort 8085` en Windows para evitar colisiones si algún servicio local ocupa el puerto `8080`.

---

## 2. Ejecución en el Robot Físico Nelson

### Paso 0: Lista de verificación previa
1. Enciende a Nelson sobre una **superficie plana y seca** y espera ~`45 s` a que arranque Ubuntu + ROS Noetic + `nelson_control.service`.
2. Conecta tu PC al Wi-Fi/Hotspot oficial de Nelson:
   - **Red Wi-Fi (SSID):** `HW-DD6F1DB8` *(IP fija del robot: `192.168.149.1`)*
   - **Contraseña:** `hiwonder`
   - Si además conectas un cable Ethernet/USB para tener internet (Google Speech), revisa el diagnóstico `[RED DUAL]` que imprimirá el lanzador.
3. Mantén despejada el área inicial y ten siempre listo el comando de voz **`"Nelson, para"`** o `Ctrl+C`.

### Paso 1 (Recomendado): Calibración Visual DRY-RUN (piernas bloqueadas)
Verifica cámara, profundidad GPU y sectores métricos **sin enviar ningún comando de marcha**:
```powershell
.\rl_simulation\scripts\run_voice_physical.ps1 -RobotIP 192.168.149.1 -DryRun
```
- Opcional: agrega `-TestHeadScan` para probar también el paneo suave de cabeza Izquierda → Derecha → Centro sin caminar.
- Verifica que frente al piso despejado los 8 recuadros inferiores marquen **`LIBRE`** en verde y que al poner una caja/silla a `0.50 m` y `1.00 m` el HUD muestre distancias consistentes en rojo/amarillo.

### Paso 2: Operación Completa por Voz + Exploración Autónoma
```powershell
.\rl_simulation\scripts\run_voice_physical.ps1 -RobotIP 192.168.149.1
```

### Parámetros Principales de `run_voice_physical.ps1`

| Parámetro | Por Defecto | Descripción |
|---|---|---|
| `-RobotIP` | `192.168.149.1` | IP del robot Nelson (Hotspot o LAN). |
| `-AutoDiscover` | `false` | Busca automáticamente la IP del robot en la red local vía `find_ip.py`. |
| `-DryRun` | `false` | Abre `verify_physical_explore.py --show-hud` sin mover piernas. |
| `-DepthBackend` | `depth_anything_metric` | Modelo ONNX: `depth_anything_metric`, `depth_anything_relative`, `midas_orion`. |
| `-DepthDevice` | `auto` | Dispositivo ONNX: `auto` (CUDA → CPU), `cuda`, `cpu`. |
| `-CameraTiltDeg` | `-18.0` | Inclinación calibrada para `servo_explora = 480` en óptica real. |
| `-DepthScale` | `1.0` | Factor fino multiplicativo de escala métrica (`DEPTH_SCALE_FACTOR`). |
| `-NoHUD` / `-NoHeatmap` | `false` | Desactiva la ventana HUD o el panel lateral del mapa de profundidad. |
| `-SkipPreflight` | `false` | Omite la verificación TCP inicial de puertos `9000` y `8080`. |

---

## 3. Cómo Leer el HUD en Vivo (`ExploreHUD`)

Al decir **`"Nelson, explora"`** se abre automáticamente la ventana **`AiNex Nelson - Vision Autonoma (Tarea 3)`** a **`~25 FPS`** (desacoplada de la inferencia para video fluido):

- **Panel izquierdo (`640×480` — Obstáculos filtrados sin piso):**
  - Barra superior: `EXPLORA | <ESTADO_FSM> | Min=<dist> | Cmd=(vx, w) | <ms>[CUDA/CPU] | HUD:<fps>`.
  - **16 recuadros** (8 superiores + 8 inferiores, ordenados de derecha a izquierda):
    - **`>2m`** (fila superior) / **`LIBRE`** (fila inferior) en verde suave: sector despejado (más allá de `2.0 m` o piso plano caminable filtrado geométricamente).
    - **`0.58m`** en **rojo** (borde grueso): obstáculo cercano (`< 0.65 m`) → giro inmediato (`PIVOT`).
    - **`0.92m`** en **amarillo** (borde grueso): zona de precaución (`0.65 – 1.10 m`) → evasión progresiva (`EVADE`).
    - **`1.45m`** en **verde**: obstáculo lejano (`1.10 – 1.95 m`) → marcha libre (`CRUISE`).
- **Panel derecho (`240×480` — `PROFUNDIDAD 3D`):**
  - Muestra la **vista bruta** estimada por la red neuronal **incluyendo el piso** (colores cálidos rojo/naranja = cerca `0.2 m`; azul = lejos `2.0 m`), junto con la barra de escala calibrada y la leyenda de colores.
- **Controles de teclado en la ventana HUD:**
  - **`h`**: mostrar u ocultar el panel lateral de profundidad 3D en vivo.
  - **`q`** (o botón `X`): cerrar **solo la ventana del HUD** sin detener a Nelson ni su exploración.

---

## 4. Catálogo Completo de Comandos de Voz

Todos los comandos requieren la palabra de activación **`"Nelson"`** (configurable en `NOMBRE_ROBOT`):

### Navegación, Visión y Control Crítico
| Intención | Ejemplos de Frases | Acción |
|---|---|---|
| **`explora`** | *"Nelson, explora"*, *"camina solo"*, *"navega"* | Activa exploración autónoma Sim-to-Real (GPU Depth + FSM + PPO + HUD). |
| **`parar`** | *"Nelson, para"*, *"detente"*, *"stop"*, *"alto"*, *"quieto"* | **Parada de emergencia inmediata** (bypass Whisper `~0.35 s`), detiene marcha y centra cabeza. |
| **`describe`** | *"Nelson, describe"*, *"qué ves"*, *"quién está ahí"* | Toma 3 fotos panorámicas, consulta Ollama (`qwen2.5vl:3b`), narra la escena y libera VRAM. |
| **`adelante`** | *"Nelson, adelante"*, *"avanza"*, *"camina adelante"* | Marcha frontal continua. |
| **`atras`** | *"Nelson, atrás"*, *"retrocede"* | Retroceso continuo. |
| **`izquierda`** | *"Nelson, izquierda"*, *"gira izquierda"* | Giro continuo hacia la izquierda. |
| **`derecha`** | *"Nelson, derecha"*, *"gira derecha"* | Giro continuo hacia la derecha. |

### Posturas y Recuperación
| Intención | Ejemplos de Frases | Comando Socket |
|---|---|---|
| **`firmes`** | *"Nelson, firmes"*, *"posición firme"* | `stand` |
| **`listo`** | *"Nelson, listo"*, *"preparado"*, *"posición caminar"* | `walk_ready` |
| **`levantate`** | *"Nelson, levántate"*, *"recupérate"*, *"ponte de pie"* | `lie_to_stand` *(RL Standup en sim)* |
| **`parate`** | *"Nelson, párate"*, *"puente"* | `recline_to_stand` |
| **`brazos_atras`** | *"Nelson, brazos atrás"*, *"guarda brazos"* | `hand_back` |

### Ademanes y Acciones Expresivas
| Intención | Ejemplos de Frases | Tipo / Comando |
|---|---|---|
| **`saluda`** | *"Nelson, saluda"*, *"hola"* | `.d6a` (`greet`) |
| **`baila_twist`** | *"Nelson, muévete"*, *"twist"*, *"menea"* | `.d6a` (`twist`) |
| **`pase_robot`** | *"Nelson, baila"*, *"pase del robot"* | `.d6a` (`wave`) |
| **`patea`** | *"Nelson, patea"*, *"chuta"* | `.d6a` (`right_shot`) |
| **`levanta_mano`** | *"Nelson, levanta la mano"*, *"pide la palabra"* | Custom (`levanta_mano.py`) |
| **`victoria`** | *"Nelson, victoria"*, *"celebra"*, *"ganamos"* | Custom (`victoria.py`) |
| **`senala`** | *"Nelson, señala"*, *"apunta"* | Custom (`senala.py`) |
| **`aplauso`** | *"Nelson, aplaude"*, *"bravo"* | Custom (`aplauso.py`) |
| **`guardia`** | *"Nelson, en guardia"*, *"boxea"* | Custom (`guardia.py`) |
| **`pensativo`** | *"Nelson, piensa"*, *"pensativo"* | Custom (`pensativo.py`) |
| **`reverencia`** | *"Nelson, reverencia"*, *"agradece"* | Custom (`reverencia.py`) |
| **`duda`** | *"Nelson, no sé"*, *"duda"* | Custom (`duda.py`) |
| **`meme_67`** | *"Nelson, 67"*, *"meme 67"*, *"aura"* | Custom (`meme_67.py`) |

---

## 5. Reglas de Seguridad Operacional

1. **Parada instantánea por voz:** `"Nelson, para"` tiene prioridad absoluta sobre vigilancia facial, exploración y espera de Google Speech.
2. **Watchdog local (`1.8 s`) en el robot:** si se cae el Wi-Fi o se cierra el PC durante `"explora"`, `T800_gait_client.py` detiene las piernas automáticamente.
3. **Protección de cámara congelada (`1.2 s`):** si el stream MJPEG deja de entregar frames nuevos, el cliente envía `parar` preventivamente hasta recuperar el video.
4. **Guardia de equilibrio `/imu` (`11°`):** si Nelson inclina el torso en un giro sobre piso liso, el robot neutraliza el paso durante `0.45 s` hasta volver a `< 5.5°` antes de seguir caminando.

---

## 6. Modos Alternativos de Control Oficial (App WonderROS y Control Remoto)

Además del sistema de voz e IA en PC (`ainex-voice-ai`), Nelson conserva intactos sus dos modos nativos de control de fábrica Hiwonder:

### 6.1. Aplicación Móvil Oficial (**WonderROS**)
Permite controlar manualmente la marcha, el movimiento de cabeza, ver la cámara en vivo y ejecutar demos/acciones integradas directamente desde el celular (Android / iOS):
1. Enciende a Nelson y espera ~`45 s` a que inicie ROS.
2. En el celular, **desactiva los datos móviles / internet** (la red del robot es un punto de acceso local sin salida a internet; si el teléfono mantiene datos activos o cambia automáticamente a otra red con internet, la app no logrará enlazar con `192.168.149.1`).
3. Conéctate a la red Wi-Fi oficial de Nelson:
   - **Red Wi-Fi (SSID):** `HW-DD6F1DB8`
   - **Contraseña:** `hiwonder`
   - *(Si el teléfono avisa "Sin acceso a internet", selecciona **Mantener conexión**).*
4. Abre la app **WonderROS**, selecciona el robot **AiNex** y conéctate en modo directo (`192.168.149.1`).

### 6.2. Control Remoto Inalámbrico (Gamepad Oficial)
Nelson también puede operarse de forma directa mediante su **control remoto inalámbrico** oficial emparejado por receptor USB (marcha manual, giros y disparo de acciones preprogramadas) sin necesidad de PC ni teléfono celular.

> [!NOTE]
> Evita enviar órdenes simultáneamente desde **WonderROS** / **control remoto** y el cliente de voz en PC (`main.py`) al mismo tiempo para prevenir conflictos de control sobre `GaitManager`.
