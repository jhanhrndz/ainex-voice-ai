# AiNex Reinforcement Learning Architecture

Este paquete organiza de forma modular y profesional los 3 dominios de entrenamiento por refuerzo (RL) del robot humanoide AiNex en MuJoCo, garantizando el cumplimiento estricto del estándar **Doble 100%** de fidelidad física y cinemática sin tocar los modelos URDF ni las geometrías de colisión.

---

## 🏗️ Estructura Modular del Paquete `rl_simulation/rl`

```
rl_simulation/rl/
├── common/                     # Utilidades transversales y callbacks
│   ├── __init__.py
│   └── callbacks.py            # AiNexTelemetryCallback, LiveViewerCallback
├── locomotion/                 # TAREA 1: Marcha Bípeda Dinámica (PPO + Residual RL)
│   ├── __init__.py             # Exporta AiNexBipedalEnv
│   ├── env.py                  # Entorno Gymnasium (Residual RL, balance de brazos, filtro de acción)
│   ├── train.py                # Entrenamiento PPO headless (SubprocVecEnv 4 workers)
│   ├── train_live.py           # Entrenamiento interactivo en tiempo real con visor 3D MuJoCo
│   ├── evaluate.py             # Benchmark de desempeño (distancia, velocidad, estabilidad)
│   ├── visualize.py            # Visualizador 3D interactivo con seguimiento de cámara
│   └── record.py               # Renderizador offscreen para GIF animado y MP4
├── standup/                    # TAREA 2: Auto-Recuperación de Caídas (Humanoid Standup)
│   ├── __init__.py             # Exporta AiNexStandupEnv
│   ├── env.py                  # Entorno Gymnasium (decúbito prono y decúbito supino, 20 DOFs activos)
│   └── train.py                # Script de entrenamiento PPO para standup
├── navigation/                 # TAREA 3: Navegación Autónoma y Evasión de Obstáculos
│   ├── __init__.py             # Exporta AiNexNavigationEnv
│   ├── env.py                  # Entorno Gymnasium (escaneo LiDAR 2D, campo de obstáculos)
│   ├── train.py                # Script de entrenamiento PPO para navegación
│   └── evaluate.py             # Script de evaluación de evasión y alcance de objetivos
└── README.md                   # Este documento de arquitectura
```

---

## 🎯 Las 3 Tareas de Aprendizaje

### 1. `locomotion/` (Marcha Bípeda Dinámica)
- **Paradigma**: Residual Reinforcement Learning sobre el generador de marcha cinemático `SimulatedGaitManager`.
- **Biomecánica**:
  - Codos flexionados hacia adelante (~65°, $X \approx +5.5\text{ cm}$) a la altura del pecho.
  - Balanceo dinámico de hombros en contrafase ($\pm 60\text{ ticks}$) para cancelar el momento angular de guiñada ($L_z$).
- **Estabilidad**:
  - Filtro pasa-bajas de 1er orden ($\alpha = 0.65$) para eliminar vibraciones y jitter de servos.
  - Penalización estricta por balanceo lateral (roll $< 3.5^\circ$).
- **Ejecución**:
  ```bash
  # Entrenamiento headless
  python rl_simulation/rl/locomotion/train.py --total-timesteps 100000
  
  # Entrenamiento visual interactivo
  python rl_simulation/rl/locomotion/train_live.py --timesteps 50000
  
  # Evaluación
  python rl_simulation/rl/locomotion/evaluate.py --episodes 10
  
  # Grabación GIF
  python rl_simulation/rl/locomotion/record.py
  ```

---

### 2. `standup/` (Humanoid Standup / Auto-Recuperación)
- **Objetivo**: Aprender a levantarse de forma autónoma tras sufrir una caída.
- **Posiciones Iniciales**:
  - *Decúbito prono* (boca abajo, pitch $\approx -90^\circ$).
  - *Decúbito supino* (boca arriba, pitch $\approx +90^\circ$).
- **Control**: 20 servomotores activos (12 en piernas + 8 en brazos para apoyarse y empujar el suelo).
- **Ejecución**:
  ```bash
  python rl_simulation/rl/standup/train.py --timesteps 200000 --fall-mode random
  ```

---

### 3. `navigation/` (Navegación Autónoma y Evasión)
- **Objetivo**: Guiar al robot hacia objetivos procedimentales esquivando mesas, sillas, calzado y obstáculos domésticos.
- **Percepción**: LiDAR sintético 2D de 16 rayos con $180^\circ$ de campo de visión en la cabeza/torso.
- **Escenario**: `assets/scene_obstacles.xml`.
- **Ejecución**:
  ```bash
  python rl_simulation/rl/navigation/train.py --timesteps 300000
  ```
