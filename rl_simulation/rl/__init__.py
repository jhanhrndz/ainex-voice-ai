"""
AiNex Reinforcement Learning Subsystem.

Structured into 3 canonical learning domains:
1. `locomotion`: Task 1 - Dynamic Bipedal Locomotion (Marcha bípeda con Residual RL y balance de brazos).
2. `standup`:    Task 2 - Humanoid Standup Recovery (Auto-recuperación de caídas decúbito prono/supino).
3. `navigation`: Task 3 - Autonomous Navigation & Obstacle Avoidance (Navegación con escaneo LiDAR 2D).
"""
from rl_simulation.rl.locomotion.env import AiNexBipedalEnv
from rl_simulation.rl.navigation.env import AiNexNavigationEnv
from rl_simulation.rl.standup.env import AiNexStandupEnv

__all__ = [
    "AiNexBipedalEnv",
    "AiNexNavigationEnv",
    "AiNexStandupEnv",
]
