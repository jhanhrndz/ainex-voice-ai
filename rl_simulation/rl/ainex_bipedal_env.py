"""
Backward-compatibility facade for AiNexBipedalEnv.
Canonical implementation is now in `rl_simulation.rl.locomotion.env`.
"""
from rl_simulation.rl.locomotion.env import AiNexBipedalEnv

__all__ = ["AiNexBipedalEnv"]
