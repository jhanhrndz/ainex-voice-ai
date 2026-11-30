# Paquete de Aprendizaje por Refuerzo (`rl_simulation/rl/`)

Organiza los 3 dominios de entrenamiento PPO (**Gymnasium + Stable-Baselines3**) sobre el gemelo digital MuJoCo de **AiNex Nelson**, manteniendo inmutables `ainex.xml` y `scene.xml`.

> 📚 **Para la explicación completa de arquitecturas, recompensas, métricas y resultados Sim-to-Real, consulta [`docs/RL_SIMULATION_AND_TRAINING.md`](../../docs/RL_SIMULATION_AND_TRAINING.md).**

---

## Módulos

- **`common/`:** Callbacks de telemetría TensorBoard y visor 3D (`callbacks.py`).
- **`locomotion/` (Tarea 1 — Marcha Bípeda):** `AiNexBipedalEnv` (Residual PPO + balanceo dinámico de brazos + filtro pasa-bajas). Checkpoint: `rl_simulation/logs/checkpoints/locomotion/ainex_bipedal_baseline.zip`.
- **`standup/` (Tarea 2 — Recuperación de Caídas):** `AiNexStandupEnv` (Residual RL continuo, 5 modos de caída, 100% recuperación). Checkpoint: `rl_simulation/logs/checkpoints/standup/ainex_standup_policy.zip`.
- **`navigation/` (Tarea 3 — Exploración y Evasión 360°):** `AiNexNavigationEnv` (arena con muebles y peatones, 16 sectores frontales). Checkpoint activo Sim-to-Real: `rl_simulation/logs/checkpoints/navigation/ainex_explore_sim2real_policy.zip`.

## Comandos de Entrenamiento y Evaluación

```powershell
# Tarea 1: Locomoción bípeda
.\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/locomotion/train.py --total-timesteps 100000
.\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/locomotion/evaluate.py --episodes 10

# Tarea 2: Standup (5 modos)
.\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/standup/train.py --timesteps 200000 --fall-mode random

# Tarea 3: Exploración / Navegación Sim-to-Real
.\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/navigation/train.py --timesteps 122880
.\rl_simulation\.venv\Scripts\python.exe rl_simulation/rl/navigation/evaluate.py
```
