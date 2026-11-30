# 🔍 Auditoría del Robot Físico Nelson y Datos de Adquisición (`local_data/`)

Este documento registra los hallazgos técnicos de la auditoría del hardware real del humanoide **Hiwonder AiNex ("Nelson" — Edición Negra AudacIA)**, el inventario de adquisiciones locales en `local_data/ainex_physical/` y las calibraciones empíricas validadas en laboratorio para el despliegue Sim-to-Real.

---

## 1. Registro Visual de Laboratorio (Hardware Auditado)

| Vista Frontal (AudacIA Black Edition) | Vista Lateral (Servos `HX-12H`, Batería y Óptica) |
| :---: | :---: |
| ![Nelson Físico - Vista Frontal](images/nelson_physical_front.jpg) | ![Nelson Físico - Vista Lateral](images/nelson_physical_side.jpg) |

---

## 2. Inventario y Propósito de `local_data/`

El directorio `local_data/` está excluido intencionalmente de Git (`.gitignore`) porque almacena copias binarias pesadas y respaldos de la Raspberry Pi del robot real:

```text
local_data/
└── ainex_physical/
    ├── acquisition_20261111T213134Z/      # Primera captura de estructura rootfs (11/11/2026)
    └── acquisition_20261113T131905Z/      # Captura completa de auditoría (13/11/2026)
        └── rootfs/
            └── home/ubuntu/
                ├── ros_ws/src/ainex_driver/ainex_kinematics/src/ainex_kinematics/
                │   ├── kinematics.so      # Binario ARM de cinemática inversa Hiwonder (713 KB)
                │   └── walking_module.so  # Binario ARM del generador de marcha ROS (3.17 MB)
                └── software/ainex_controller/images/  # Recursos gráficos oficiales Hiwonder
```

- **Por qué existe `local_data/`:** permitió cruzar la configuración oficial del robot físico (`servo_controller.yaml`, `init_pose.yaml`, `ainex_controller.py`, `ActionGroups/*.d6a`) contra el gemelo digital en `rl_simulation/config/servo_calibration.yaml` y `rl_simulation/config/actuator_params.yaml` sin subir librerías propietarias `.so` ni archivos binarios de terceros al repositorio público.

---

## 3. Especificación Real Auditada de la Raspberry Pi (Nodo Embebido)

| Componente | Estado Auditado en Nelson Físico |
|---|---|
| **Computador a bordo** | Raspberry Pi 4B — Ubuntu 20.04 LTS + **ROS Noetic** |
| **Red Wi-Fi Hotspot / IP** | SSID `HW-DD6F1DB8` · Clave `hiwonder` · IP `192.168.149.1` (SSH `ubuntu@192.168.149.1:22`) |
| **Servicio `systemd` real** | **`nelson_control.service`** (ejecuta `/bin/bash /home/ubuntu/start_gait.sh` con espera inicial `sleep 20` para ROS) |
| **Script servidor embebido** | `/home/ubuntu/ros_ws/src/ainex_tutorial/scripts/gait_control/T800_gait_client.py` (TCP `:9000`) |
| **Cámara USB de cabeza** | Resolución `640×480` (dispositivo USB `ID 32e6:9005`), publicada por ROS `web_video_server` en `:8080` (`/stream?topic=/camera/image_raw` y `/snapshot?topic=/camera/image_raw`) |
| **Sensor IMU** | Tópico ROS **`/imu`** (`sensor_msgs/Imu`, publicado a `100 Hz` por `complementary_filter_node`) |
| **Bus de servomotores** | STM32 por `/dev/rrc` (`1,000,000 bps`) → Bus serie TTL half-duplex (`115,200 bps`) hacia 24 servos |
| **Familias de servos verificadas** | Piernas: `HX-35H` (IDs `1–10`, `35 kg·cm`) + `HX-35HM` encoder magnético (IDs `11–12`); Tren superior y cabeza: `HX-12H` (IDs `13–24`, `12 kg·cm`, ver etiqueta en foto lateral) |

---

## 4. Hallazgos Críticos de Hardware y Calibraciones Sim-to-Real Aplicadas

Durante la auditoría física y las primeras pruebas en laboratorio se descubrieron 6 discrepancias reales que fueron resueltas sistemáticamente:

### 4.1. Bug documentado en firmware oficial (`joint21` / `connected_ids`)
- En el archivo original de Hiwonder `servo_controller.yaml`, `joint21` (`l_gripper`) declara `id: 21`, pero la lista `connected_ids` omitía `21` y repetía `22` dos veces.
- **Solución:** `rl_simulation/config/servo_calibration.yaml` registra explícitamente los **24 IDs (`1..24`)** sin duplicados y verifica el mapa completo en `test_calibration.py`.

### 4.2. Diferencia de mapeo de codos entre `.d6a` y `custom_actions/`
- Las acciones oficiales `.d6a` usan el mapeo `hiwonder_urdf_raw` (`17/18 -> pitch`, `19/20 -> yaw`), mientras que los 9 gestos empíricos de Nelson (`custom_actions/*.py`) y `ui_ainex.py` usan el perfil `nelson_empirical` (`17/18 -> flexión`, `19/20 -> rotación axial`).
- **Solución:** `PulseAdapter` soporta ambos perfiles de forma explícita y verificable (`default_profile: "nelson_empirical"`).

### 4.3. Protección del cable USB de la cámara en el cuello (Servo 23 y 24)
- **Hallazgo:** barridos rápidos del cuello provocaban desconexiones intermitentes `-71 (-EPROTO)` en el cable USB de la cámara (`ID 32e6:9005`).
- **Solución:** velocidades de cuello escaladas suavemente en `T800_gait_client.py` (`1100 ms` medio giro, `1800 ms` recorrido completo izquierda↔derecha, `1000 ms` inclinación vertical), sincronizadas con los tiempos de espera en `main.py`, `vision.py` y `vigilancia_facial_yunet.py`.

### 4.4. Fugas de sockets `CLOSE-WAIT` en ROS `web_video_server`
- **Hallazgo:** consultar `/snapshot` a 12 Hz acumulaba ~25 sockets `CLOSE-WAIT` y congelaba el servidor de video de la Raspberry Pi.
- **Solución:** `LatestHttpFrameReader` (`rl_simulation/perception/depth_bridge.py`) mantiene **una sola conexión MJPEG persistente** (`/stream?topic=/camera/image_raw`), dejando exactamente 1 suscriptor ROS y entregando `20–25 FPS` continuos sin fugas.

### 4.5. Calibración óptica real de `servo_explora` (`480` y `-18.0°`)
- **Hallazgo:** el pulso de simulación (`430`) inclinaba la cámara física demasiado hacia el suelo.
- **Solución validada en piso real del laboratorio:** `SERVO_EXPLORA_PULSE = 480` en `T800_gait_client.py` + `CameraTiltDeg = "-18.0"` por defecto en `run_voice_physical.ps1` → los 8 sectores inferiores sobre piso despejado marcan `LIBRE` (`2.00 m` verde) y los obstáculos reales a `0.50 m` y `1.00 m` se detectan limpiamente.

### 4.6. Estabilidad biomecánica en giros sobre piso liso (`VelSmoother` + `/imu`)
- **Hallazgo:** al girar durante `"Nelson, explora"`, cambiar el engranaje `gear 3 ↔ 2` a mitad de paso y frenar `x_amp` de golpe producía un cabeceo lateral que podía hacerle perder el equilibrio.
- **Solución implementada en `T800_gait_client.py` (verificada con 5 pruebas en `test_physical_gait_server.py`):**
  - Engranaje constante **`VEL_STEP_GEAR = 3`** (sin saltos de cadencia).
  - Desplazamiento lateral desactivado (**`VEL_MAX_Y_AMP = 0.0`**) y giro suave (**`VEL_MAX_ROT_DEG = 5.5°`**).
  - Acoplamiento continuo `x ↔ rot` antes de la rampa suave (`VEL_SLEW_X_PER_S = 0.012 m/s`, `VEL_SLEW_ROT_PER_S = 5.0°/s`).
  - Pausa neutra de **`0.30 s`** (`VEL_SIGN_FLIP_HOLD_S`) al invertir sentido de giro (`+rot ↔ -rot`).
  - **Guardia de equilibrio en lazo cerrado (`ImuBalanceGuard`):** suscrito a ROS `/imu`; si `|Δroll|` o `|Δpitch|` supera **`11.0°`**, neutraliza el paso a `(3, 0, 0, 0)` durante al menos **`0.45 s`** hasta recuperar `< 5.5°` (tope `2.0 s` anti-bloqueo).

---

## 5. Auditoría de Cámara Monocular y Detección de Objetos Pequeños / Cercanos

Durante las pruebas con Nelson físico se identificó un fenómeno propio de robots humanoides con una sola cámara en la cabeza: **los objetos más bajos que el robot (cajas pequeñas, zapatos, botellas, patas delgadas) se detectan bien a media distancia (`0.70–1.50 m`), pero pueden perderse al quedar muy cerca (`< 0.45 m`)**. A continuación se documentan sus causas físicas/algorítmicas, las mejoras aplicadas y las vías de evolución futura.

### 5.1. Desde dónde se mide la distancia real
- La distancia que reporta el sistema y el HUD es la **distancia euclidiana en línea recta desde el lente óptico de la cámara de la cabeza (`head_cam`, altura `h ≈ 33.8 cm`) hasta la superficie del objeto** (no desde la punta de los pies sobre el piso).
- En obstáculos a altura media/alta (paredes, sillas, mesas, personas), el rayo es casi horizontal y coincide con la distancia medida con metro desde el torso.
- En objetos bajos apoyados en el piso, el rayo baja en diagonal: un objeto a `50 cm` horizontales frente al robot equivale a $\sqrt{0.50^2 + 0.30^2} \approx 0.58\text{ m}$ desde la cámara (`1.00 m` horizontal $\approx 1.04\text{ m}$).

### 5.2. Problemas Detectados (5 Causas Encadenadas)

| # | Problema Detectado | Qué lo Genera |
|:-:|:---|:---|
| **1** | **Auto-borrado por contaminación de la escala del piso** | En `raw_to_metric_depth()`, el anclaje usaba la mediana (`P50`) de la franja inferior `76%–88%`. Al acercarse un objeto pequeño a `30–55 cm`, entraba en esa franja, bajaba `P50`, inflaba `_last_floor_scale` y empujaba su propia profundidad hasta que la máscara de piso lo borraba como `LIBRE`. |
| **2** | **Punto ciego óptico + recorte inferior `y2`** | Con la cámara fija en `servo_explora = 480` (`tilt = -18°`, `FOVy = 60°`), el borde físico inferior de la imagen (`y = 1.00`) solo ve el suelo desde **`30.4 cm`**. Además, recortar la banda inferior en `y2 = 0.88` descartaba el último `12%` y subía el punto ciego efectivo a **`37.9 cm`**. |
| **3** | **Techo ciego de altura por máscara de piso (`floor_margin_ratio = 0.80`)** | Por triángulos semejantes ($d_{\text{obj}} / d_{\text{piso}} = 1 - H / h_{\text{cámara}}$), un colchón del `20%` necesario para absorber el cabeceo al caminar implica que **objetos `< 6.8 cm` de alto quedan geométricamente dentro del margen del piso**, y objetos de `8–12 cm` quedan cerca de la frontera por el suavizado de bordes de la red neuronal. |
| **4** | **Baja sensibilidad espacial de `P10` en celdas grandes** | Cada recuadro inferior cubre ~`80×154 px`. Con percentil `P10`, un objeto pequeño o delgado que cubra menos del `10%` del área de la celda (ej. `6–8%`) quedaba opacado por los píxeles de piso borrado (`2.00 m`). |
| **5** | **Desaparición súbita al entrar al punto ciego inferior** | Si un objeto bajo pasa a `< 30 cm` y sale físicamente por debajo del borde de la cámara, el recuadro vuelve inmediatamente a `LIBRE`, permitiendo que el robot avance sobre él si no existe retención temporal. |

### 5.3. Mejoras Implementadas (Conservadoras para Marcha Dinámica)

Para mejorar la detección de objetos pequeños **sin generar falsos positivos en movimiento** (cabeceo al caminar, reflejos en baldosas, personas cruzando y muebles fijos), se aplicó un paquete quirúrgico en el PC Host (`depth_bridge.py`, `explore_controller.py`, `explore_hud.py`):

1. **Anclaje de escala inmune a objetos cercanos y cabeceo ([`depth_bridge.py`](../rl_simulation/perception/depth_bridge.py)):**
   - Se reemplazó `P50` por **`P72`** en la franja `76%–88%` (prioriza píxeles de piso más lejanos sin exponerse a reflejos extremos de `P85+`).
   - **Guardia de uniformidad (`P75 / P25 <= 1.35`):** cuando un objeto o pierna invade la zona baja y dispara la dispersión lateral, la escala **se congela** en el último valor limpio.
   - **Suavizado EMA lento (`0.80` anterior + `0.20` nueva):** elimina saltos de escala cuadro a cuadro por el cabeceo de la marcha.
2. **Banda inferior afinada conservando el `20%` de colchón anti-cabeceo ([`depth_bridge.py`](../rl_simulation/perception/depth_bridge.py), [`explore_hud.py`](../rl_simulation/perception/explore_hud.py)):**
   - Extensión moderada de la banda inferior de `y2 = 0.88` a **`y2 = 0.91`** (acerca el alcance efectivo de `37.9 cm` a `~35.1 cm` sin entrar en la zona extrema `0.94` propensa a suelo fantasma al cabecear).
   - Percentil espacial **`P6`** exclusivamente en la banda inferior (`P10` se mantiene arriba), manteniendo intactos **`floor_margin_ratio = 0.80`** y la **mediana temporal de 3 frames**.
3. **Micro-memoria estricta de objeto bajo en punto ciego ([`explore_controller.py`](../rl_simulation/perception/explore_controller.py)):**
   - Si un obstáculo **bajo** (`min_lower_center < 0.60 m` con banda superior despejada `> 1.20 m`) salta bruscamente a `LIBRE` (`>= 1.60 m`) viniendo de **`CRUISE` recto** (o en los primeros `0.40 s` tras salir de `CRUISE`), se activa una retención corta de giro (`0.75 s`) para rodearlo en vez de pisarlo.
   - **Protección contra sobre-giro:** jamás se dispara durante giros normales alrededor de paredes, sillas o esquinas (`EVADE/PIVOT > 0.40 s`) ni cuando el obstáculo también ocupa la banda superior.

> [!NOTE]
> **Compromisos evitados intencionalmente:** no se subió `floor_margin_ratio` globalmente a `0.85` ni `y2` a `0.94` porque, aunque en pruebas estáticas (`Dry-Run`) detectan objetos más bajos, durante la marcha real reducen el colchón contra cabeceo y reflejos del piso. Queda disponible `-FloorMargin` en `run_voice_physical.ps1` para calibración en superficies mate.

### 5.4. Posibles Mejoras Futuras (Software y Hardware)
- **Calibración óptica opcional:** bajar `servo_explora` de `480` a `465` (`tilt ≈ -21.5°`) reduce el punto ciego físico frente a los pies de `38 cm` a `~29.5 cm` si el entorno tiene pocos obstáculos altos.
- **Detección de gradiente vertical local:** complementar la máscara de piso detectando escalones bruscos de profundidad ($\Delta d / \Delta y$) en el mapa crudo para captar objetos de `4–7 cm` sin subir el margen global.
- **Mejora definitiva por hardware (eliminación total del punto ciego `< 30 cm`):** añadir un sensor de corto alcance en el pecho/cintura (ToF láser **VL53L1X / VL53L5CX** I2C o ultrasónico) apuntando a la zona de `5–45 cm` frente a los zapatos, fusionado en el servidor ROS con los 16 sectores de visión monocular.
