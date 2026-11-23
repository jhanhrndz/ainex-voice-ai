"""
Backward-compatibility facade for AiNexNavigationEnv.
Canonical implementation is now in `rl_simulation.rl.navigation.env`.
"""
from rl_simulation.rl.navigation.env import AiNexNavigationEnv

__all__ = ["AiNexNavigationEnv"]
