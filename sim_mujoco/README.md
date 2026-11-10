# AiNex (Nelson) 24-DOF Digital Twin in MuJoCo (`sim_mujoco/`)

Entorno aislado de simulación física en **MuJoCo 4.0** para el robot humanoide **Hiwonder AiNex (Nelson)** de 24 grados de libertad (24-DOF), integrado completamente con el sistema de control por voz de `ainex-voice-ai`.

Este directorio contiene:
- **Fase 1:** Construcción y validación del gemelo digital mecánico y dinámico (`ainex.xml`, `scene.xml`, adaptador de pulsos y modelo configurable de servomotores `HX-35H`, `HX-35HM` y `HX-12H`).
- **Fase 2:** Reproducción y comparación cinemática vs. dinámica de los movimientos existentes de Nelson (`robot_embedded/custom_actions/*.py` y grupos `.d6a`).
- **Fase de Integración por Voz:** Servidor TCP interactivo (`InteractiveVoiceSimulationServer`), motor de marcha bípeda analítica (`SimulatedGaitManager`), servidor de cámara sintética MJPEG (`SyntheticCameraServer`), lanzador unificado PowerShell (`run_voice_simulation.ps1`) y suite de pruebas E2E (75 tests automatizados).

> **Garantía de aislamiento:**
> - En modo físico (`ROBOT_BACKEND=physical`, por defecto), el robot real continúa operando sin alteración alguna hacia `192.168.149.1`.
> - En modo simulación (`ROBOT_BACKEND=simulation`), todo el tráfico queda estrictamente restringido al loopback local (`127.0.0.1`). Cualquier intento de conexión a la IP de hardware es bloqueado inmediatamente mediante excepciones de seguridad (`RuntimeError` / `ValueError`).

---

## 1. Estructura del Directorio

```text
sim_mujoco/
├── .venv/                         # Entorno virtual Python aislado (mujoco, numpy, PyYAML, pytest, pillow, opencv-python)
├── requirements.txt               # Dependencias del gemelo digital y simulación
├── assets/
│   ├── ainex_raw_reference.urdf   # URDF original de Hiwonder sin modificar (referencia de auditoría)
│   ├── ainex.urdf                 # URDF con macro Xacro resuelta en joint "imu"
│   ├── ainex.xml                  # Modelo MJCF nativo (24-DOF, cámara head_cam, IMU, colisiones)
│   ├── scene.xml                  # Escena MuJoCo con plano de contacto e iluminación
│   ├── meshes/                    # 25 mallas geométricas .STL oficiales de AiNex
│   └── action_groups/             # 10 archivos SQLite .d6a oficiales de Hiwonder
├── config/
│   ├── servo_calibration.yaml     # Tabla verificable de los 24 servos (IDs 1..24, rangos, perfiles)
│   ├── actuator_params.yaml       # Parámetros por familia de servo (HX-35H, HX-35HM, HX-12H)
│   └── simulation_backend.yaml    # Configuración del backend de simulación por voz
├── core/
│   ├── pulse_adapter.py           # Conversión bidireccional pulso (0..1000) <-> radianes URDF
│   └── servo_model.py             # Modelo dinámico configurable (slew-rate, cuantización, latencia UART)
├── bridge/
│   ├── action_runner.py           # Cargador y ejecutor sandbox para acciones .py y .d6a
│   ├── simulated_gait.py          # Generador analítico de marcha bípeda con balanceo y cinemática cíclica
│   ├── interactive_voice_server.py# Servidor TCP (puerto 9000) con despachador en cascada de 4 niveles y visor 3D
│   ├── synthetic_camera_server.py # Servidor HTTP (puerto 8080) MJPEG/JPEG para comandos multimodales ("explora")
│   └── tcp_mock_server.py         # Servidor TCP mock para pruebas de Fase 2
├── scripts/
│   ├── run_voice_simulation.ps1   # Lanzador PowerShell todo en uno (Servidor 3D + pc_client por voz)
│   ├── test_voice_integration.py  # Ejecutor CLI de las 6 pruebas de aceptación E2E con tabla ASCII
│   ├── validate_twin.py           # Validación física de Fase 1 + benchmarks reales
│   ├── replay_actions.py          # Reproducción de acciones de Fase 2
│   └── view_twin.py               # Visor 3D interactivo de MuJoCo
├── tests/
│   ├── test_backend_selection.py  # 10 tests: selección de backend y barreras de seguridad
│   ├── test_calibration.py        # 35 tests: calibración, cinemática y dinámica de actuadores
│   ├── test_simulated_gait.py     # 4 tests: generador de marcha y estabilidad dinámica
│   ├── test_voice_server_protocol.py # 6 tests: despachador de 4 niveles y comandos por socket
│   ├── test_synthetic_camera.py   # 8 tests: cámara sintética y compatibilidad con RobotVision
│   ├── test_launcher_script.py    # 5 tests: sintaxis AST de PowerShell y orquestación
│   └── test_e2e_voice_integration.py # 7 tests: integración de voz extremo a extremo
└── logs/                          # Reportes JSON y galerías PNG de evidencia generadas
```

---

## 2. Ejecución del Sistema de Voz con el Gemelo Digital

### 2.1. Lanzador Todo en Uno (Modo Interactivo Recomendado)

Abre una terminal de PowerShell en la raíz del repositorio y ejecuta:

```powershell
.\sim_mujoco\scripts\run_voice_simulation.ps1
```

Este comando automáticamente:
1. Valida los requisitos y activa `$env:ROBOT_BACKEND = "simulation"`.
2. Inicia el servidor interactivo de MuJoCo con visor 3D pasivo a 60 FPS y servidor de cámara sintética en el puerto 8080.
3. Sondea localmente el puerto TCP 9000 hasta que el servidor esté listo.
4. Inicia el cliente de voz `pc_client/main.py` escuchando el micrófono de tu computadora.
5. Puedes hablarle al micrófono: *"Nelson, saluda"*, *"Nelson, camina adelante"*, *"Nelson, en guardia"*, *"Nelson, para"*, o *"Nelson, que ves"*.
6. Al presionar `Ctrl+C`, todos los procesos se terminan de forma limpia.

### 2.2. Opciones del Lanzador PowerShell

```powershell
# Iniciar solo el servidor de simulación 3D (sin abrir el micrófono de pc_client)
.\sim_mujoco\scripts\run_voice_simulation.ps1 -ServerOnly

# Iniciar en modo headless (sin ventana gráfica de MuJoCo, ideal para pruebas continuas)
.\sim_mujoco\scripts\run_voice_simulation.ps1 -Headless

# Desactivar la cámara sintética HTTP
.\sim_mujoco\scripts\run_voice_simulation.ps1 -NoCamera

# Cambiar puertos si 9000 u 8080 están ocupados
.\sim_mujoco\scripts\run_voice_simulation.ps1 -Port 9001 -CameraPort 8081
```

---

## 3. Suite Completa de Pruebas Automatizadas

Todos los comandos se ejecutan utilizando el entorno virtual aislado:

### 3.1. Ejecutar las 75 pruebas unitarias y de integración (pytest)
```powershell
.\sim_mujoco\.venv\Scripts\python.exe -m pytest sim_mujoco/tests/ -v
```

### 3.2. Ejecutar la suite de pruebas de aceptación E2E con reporte formateado
```powershell
.\sim_mujoco\.venv\Scripts\python.exe sim_mujoco/scripts/test_voice_integration.py
```
