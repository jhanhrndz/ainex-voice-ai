# AiNex (Nelson) 24-DOF Digital Twin in MuJoCo (`sim_mujoco/`)

Entorno aislado de simulación física en **MuJoCo 4.0** para el robot humanoide **Hiwonder AiNex (Nelson)** de 24 grados de libertad (24-DOF).

Este directorio contiene exclusivamente las **Fases 1 y 2** autorizadas del proyecto Sim-to-Real:
- **Fase 1:** Construcción y validación del gemelo digital mecánico y dinámico (`ainex.xml`, `scene.xml`, adaptador de pulsos y modelo configurable de servomotores `HX-35H`, `HX-35HM` y `HX-12H`).
- **Fase 2:** Reproducción y comparación cinemática vs. dinámica de los movimientos existentes de Nelson (`robot_embedded/custom_actions/*.py` y grupos `.d6a`) más servidor TCP local de prueba (`127.0.0.1:19000`).

> **Garantía de aislamiento:** Ningún archivo de `pc_client/` ni de `robot_embedded/` ha sido modificado, y ningún script de `sim_mujoco/` se conecta a la IP física del robot (`192.168.149.1`).

---

## 1. Estructura del Directorio

```text
sim_mujoco/
├── .venv/                         # Entorno virtual Python aislado (mujoco, numpy, PyYAML, pytest, pillow)
├── requirements.txt               # Dependencias exactas de Fases 1 y 2 (sin librerías RL aún)
├── assets/
│   ├── ainex_raw_reference.urdf   # URDF original de Hiwonder sin modificar (referencia de auditoría)
│   ├── ainex.urdf                 # URDF con macro Xacro resuelta en joint "imu"
│   ├── ainex.xml                  # Modelo nativo MJCF de 24-DOF con freejoint, colisiones y sensores
│   ├── scene.xml                  # Escena MuJoCo con plano de contacto e iluminación
│   ├── meshes/                    # 25 mallas geométricas .STL oficiales de AiNex
│   └── action_groups/             # 10 archivos SQLite .d6a oficiales de Hiwonder
├── config/
│   ├── servo_calibration.yaml     # Tabla verificable de los 24 servos (IDs 1..24, rangos, perfiles)
│   └── actuator_params.yaml       # Parámetros documentados, derivados y estimados por familia de servo
├── core/
│   ├── pulse_adapter.py           # Conversión bidireccional pulso (0..1000) <-> radianes URDF
│   └── servo_model.py             # Modelo dinámico configurable (slew-rate, cuantización, latencia UART)
├── bridge/
│   ├── action_runner.py           # Cargador y ejecutor sandbox para acciones .py y .d6a
│   └── tcp_mock_server.py         # Servidor TCP local (127.0.0.1:19000) compatible con T800_gait_client
├── scripts/
│   ├── validate_twin.py           # Validación física de Fase 1 + benchmarks reales (1, 4 y 8 entornos)
│   ├── replay_actions.py          # Reproducción y comparación cinemática vs dinámica de Fase 2
│   └── view_twin.py               # Visor 3D interactivo de MuJoCo
├── tests/
│   └── test_calibration.py        # 35 pruebas unitarias automatizadas con pytest
└── logs/                          # Reportes JSON y galerías PNG de evidencia generadas
```

---

## 2. Ejecución de Pruebas y Scripts

Todos los comandos se ejecutan desde la raíz del repositorio (`ainex-voice-ai`) utilizando el intérprete del entorno virtual aislado `sim_mujoco\.venv\Scripts\python.exe`:

### 2.1. Ejecutar la suite de pruebas unitarias (35 tests)
```powershell
.\sim_mujoco\.venv\Scripts\python.exe -m pytest sim_mujoco/tests/test_calibration.py -v
```

### 2.2. Ejecutar la validación de Fase 1 y benchmarks (1, 4 y 8 entornos)
```powershell
.\sim_mujoco\.venv\Scripts\python.exe sim_mujoco/scripts/validate_twin.py
```
Genera `sim_mujoco/logs/phase1_validation_report.json` y `sim_mujoco/logs/phase1_poses_validation.png`.

### 2.3. Ejecutar la reproducción de acciones de Fase 2 y prueba del servidor TCP local
```powershell
.\sim_mujoco\.venv\Scripts\python.exe sim_mujoco/scripts/replay_actions.py
```
Genera `sim_mujoco/logs/phase2_replay_report.json` y `sim_mujoco/logs/phase2_actions_gallery.png`.

### 2.4. Abrir el visor 3D interactivo de MuJoCo
```powershell
# Inspeccionar la pose de reposo personalizada de Nelson
.\sim_mujoco\.venv\Scripts\python.exe sim_mujoco/scripts/view_twin.py --pose nelson_rest

# Reproducir en bucle una acción personalizada de Nelson con física y gravedad reales
.\sim_mujoco\.venv\Scripts\python.exe sim_mujoco/scripts/view_twin.py --action reverencia --mode dynamic
.\sim_mujoco\.venv\Scripts\python.exe sim_mujoco/scripts/view_twin.py --action guardia --mode dynamic
.\sim_mujoco\.venv\Scripts\python.exe sim_mujoco/scripts/view_twin.py --action victoria --mode dynamic
```
