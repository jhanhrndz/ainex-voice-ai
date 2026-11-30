# 🦾 Cinemática, Hardware 24-DOF y Creación de Acciones Personalizadas

Este documento especifica la distribución mecánica de los **24 grados de libertad (24-DOF)** de **Hiwonder AiNex ("Nelson")**, las familias reales de servomotores, las reglas de simetría en espejo, las velocidades seguras de cuello y la guía para crear nuevas acciones en `voice_system/robot_embedded/custom_actions/`.

---

## 1. Especificaciones Físicas y de Actuadores

- **Plataforma:** Hiwonder AiNex Humanoid Robot (`24-DOF`, altura nominal `~0.40 m`, altura de cámara `~0.338 m`).
- **Controlador Embebido:** Raspberry Pi 4B (Ubuntu 20.04 + ROS Noetic) ↔ placa controladora STM32 (`/dev/rrc` a `1 Mbps`) ↔ bus serie TTL half-duplex (`115,200 bps`).
- **Ley de Conversión Pulso ↔ Ángulo:**
  - Rango de pulso: **`[0, 1000]`** (centro neutro en `500`), recorrido mecánico **`240°`** (`4.1888 rad`).
  - Resolución: **`0.24° / tick`** (`0.0041888 rad / tick`, `238.732 ticks / rad`).
- **Familias de Servomotores Verificadas (`rl_simulation/config/actuator_params.yaml`):**
  - **`HX-35H` (IDs `1–10`, piernas — tobillo, rodilla, cadera pitch/roll):** `35 kg·cm` (`3.43 N·m`) a `11.1 V`, potenciómetro.
  - **`HX-35HM` (IDs `11–12`, cadera yaw):** `35 kg·cm` (`3.43 N·m`) a `11.1 V`, encoder magnético de 12 bits.
  - **`HX-12H` (IDs `13–24`, brazos, manos y cabeza):** `12 kg·cm` (`1.18 N·m`) a `11.1 V`, doble eje compacto.

---

## 2. Mapa Articular Completo (24 Servomotores)

### 2.1. Tren Inferior (Piernas y Cadera — 12 DOF)

| ID | Articulación URDF | Lado | Familia | Pulso `walk_ready` |
|:---:|---|:---:|:---:|:---:|
| `1` / `2` | `l_ank_roll` / `r_ank_roll` | Izq / Der | `HX-35H` | `500` / `500` |
| `3` / `4` | `l_ank_pitch` / `r_ank_pitch` | Izq / Der | `HX-35H` | `634` / `366` |
| `5` / `6` | `l_knee` / `r_knee` | Izq / Der | `HX-35H` | Flexionado simétrico |
| `7` / `8` | `l_hip_pitch` / `r_hip_pitch` | Izq / Der | `HX-35H` | Flexionado simétrico |
| `9` / `10` | `l_hip_roll` / `r_hip_roll` | Izq / Der | `HX-35H` | `500` / `500` |
| `11` / `12` | `l_hip_yaw` / `r_hip_yaw` | Izq / Der | `HX-35HM` | `500` / `500` |

*(Los límites seguros exactos y signos de cada articulación se encuentran centralizados en [`rl_simulation/config/servo_calibration.yaml`](../rl_simulation/config/servo_calibration.yaml) y [`shared/configs/hardware_limits.yaml`](../shared/configs/hardware_limits.yaml)).*

### 2.2. Tren Superior y Cabeza (Perfil `nelson_empirical` — 12 DOF)

| Articulación | ID Servo | Reposo | Rango Seguro | Dirección del Movimiento |
|---|:---:|:---:|:---:|---|
| **Cabeza - Pan (Horizontal)** | `23` | `500` | `250 – 750` | `< 500`: Derecha \| `> 500`: Izquierda |
| **Cabeza - Tilt (Vertical)** | `24` | `500` | `300 – 630` | `480` (`servo_explora` físico), `430` (sim), `630` (`arriba`) |
| **Hombro Derecho - Pitch** | `14` | `165` | `125 – 850` | `125`: Abajo \| `500`: Al frente \| `850`: Arriba |
| **Hombro Derecho - Roll** | `16` | `170` | `150 – 350` | `170`: Pegado \| `250+`: Apertura lateral |
| **Codo Derecho - Flexión** | `18` | `500` | `220 – 550` | `500`: Recto \| `240 – 260`: Flexión máxima |
| **Muñeca Derecha - Yaw** | `20` | `930` | `700 – 1000` | Rotación de antebrazo / palma |
| **Hombro Izquierdo - Pitch** | `13` | `835` | `150 – 875` | `835`: Abajo \| `500`: Al frente \| `150`: Arriba |
| **Hombro Izquierdo - Roll** | `15` | `830` | `650 – 850` | `830`: Pegado \| `750-`: Apertura lateral |
| **Codo Izquierdo - Flexión** | `17` | `500` | `450 – 780` | `500`: Recto \| `740 – 760`: Flexión máxima |
| **Muñeca Izquierda - Yaw** | `19` | `70` | `0 – 300` | Rotación de antebrazo / palma |
| **Pinzas / Manos** | `21` / `22` | `500` | `0 – 1000` | `l_gripper` / `r_gripper` |

> [!WARNING]
> **Velocidad segura de cuello (Servo 23/24):** En el robot físico, los movimientos de cabeza deben usar duraciones suaves (**`1100 ms`** medio recorrido, **`1800 ms`** extremo a extremo, **`1000 ms`** tilt) para evitar tensión y fallos USB `-EPROTO` en el cable de la cámara.

---

## 3. Principio de Simetría en Espejo (*Mirror Symmetry*)

Los servomotores izquierdo y derecho están montados físicamente en **orientación invertida**:
1. **Hombro Pitch (elevar al frente):** Derecho (`14`) **aumenta** (`165 → 500 → 850`); Izquierdo (`13`) **disminuye** (`835 → 500 → 150`).
2. **Hombro Roll (abrir hacia afuera):** Derecho (`16`) **aumenta** (`170 → 250`); Izquierdo (`15`) **disminuye** (`830 → 750`).
3. **Codo Flexión:** Derecho (`18`) usa valores **bajos** (`500 → 260`); Izquierdo (`17`) usa valores **altos** (`500 → 740`).

---

## 4. Protocolo de Concurrencia con `GaitManager`

Nunca envíes pulsos manuales a los servos mientras `GaitManager` está activo, ya que produce colisiones en el bus UART. Toda acción personalizada debe seguir estrictamente:

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ejemplo de acción personalizada en voice_system/robot_embedded/custom_actions/."""
from time import sleep

def run(gait_manager, setBusServoPulse, setServoPulse=None):
    gait_manager.stop()
    gait_manager.disable()
    try:
        # 1. Ejecutar trayectoria con duraciones suaves (ms)
        setBusServoPulse(14, 550, 800)
        setBusServoPulse(16, 220, 800)
        setBusServoPulse(18, 280, 800)
        sleep(1.0)

        # 2. Retornar siempre a reposo antes de reactivar GaitManager
        setBusServoPulse(14, 165, 1000)
        setBusServoPulse(16, 170, 1000)
        setBusServoPulse(18, 500, 1000)
        sleep(1.2)
    finally:
        gait_manager.enable()
```

### Cómo agregar un gesto nuevo en 3 pasos
1. Crea `voice_system/robot_embedded/custom_actions/<nombre>.py` siguiendo la plantilla anterior.
2. Registra sus frases de voz en `CANONICOS` y su comando en `COMANDO_SOCKET` dentro de `voice_system/pc_client/config/intents.py`.
3. Transfiere la carpeta `custom_actions/` a la Raspberry Pi (o pruébala primero en MuJoCo).
