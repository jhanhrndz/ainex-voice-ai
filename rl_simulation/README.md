# Subsistema 2: Gemelo Digital, Aprendizaje por Refuerzo y Percepción Sim-to-Real (`rl_simulation/`)

Contiene el gemelo digital en **MuJoCo** del robot humanoide **Hiwonder AiNex (Nelson)** de 24-DOF, las **3 políticas PPO entrenadas** (Marcha Bípeda, Standup en 5 modos y Navegación/Exploración 360°), el pipeline de **percepción monocular acelerado por GPU CUDA** (`Depth-Anything-V2-Metric`), el **HUD en vivo desacoplado (~25 FPS)** y las herramientas de despliegue al robot físico.

> 📚 **Toda la documentación técnica de este subsistema está consolidada en [`docs/RL_SIMULATION_AND_TRAINING.md`](../docs/RL_SIMULATION_AND_TRAINING.md).**
> Consulte también el [Manual de Uso](../docs/USER_GUIDE.md) y la [Auditoría del Robot Físico](../docs/PHYSICAL_ROBOT_AUDIT.md).

---

## Estructura del Directorio

```text
rl_simulation/
├── assets/         # Modelo físico inmutable (ainex.xml), scene.xml, scene_obstacles.xml, scene_multi4.xml, STL y .d6a
├── bridge/         # InteractiveVoiceSimulationServer, SyntheticCameraServer, SimulatedGait/Standup y RLPolicyController
├── config/         # servo_calibration.yaml (24-DOF), actuator_params.yaml y simulation_backend.yaml
├── core/           # pulse_adapter.py y servo_model.py
├── perception/     # depth_bridge.py (CUDA/CPU), explore_controller.py (FSM+PPO) y explore_hud.py (25 FPS)
├── rl/             # Entornos Gymnasium y entrenamiento PPO: locomotion/, standup/, navigation/, common/
├── logs/           # Checkpoints finales (.zip + .pkl), TensorBoard, media y calibration_archive/
├── scripts/        # Lanzadores .ps1 (simulación, físico, despliegue SSH) y utilidades de calibración
├── tests/          # Suite de regresión (137+ pruebas automatizadas en pytest)
└── requirements_rl.txt
```

## Comandos Clave
- **Simulación interactiva con voz y RL:** `.\rl_simulation\scripts\run_voice_simulation.ps1 -UseRL -Obstacles -CameraPort 8085`
- **Calibración física sin movimiento:** `.\rl_simulation\scripts\run_voice_physical.ps1 -RobotIP 192.168.149.1 -DryRun`
- **Despliegue del servidor a la Raspberry Pi:** `.\rl_simulation\scripts\deploy_robot_server.ps1 -RobotIP 192.168.149.1`
- **Suite de pruebas:** `.\rl_simulation\.venv\Scripts\python.exe -m pytest rl_simulation\tests -q`
