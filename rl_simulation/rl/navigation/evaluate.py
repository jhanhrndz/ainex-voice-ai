"""
Evaluation Script for AiNex Autonomous Navigation Policy.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

RL_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = RL_DIR.parent
for p in [PROJECT_ROOT, RL_DIR]:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from rl_simulation.rl.navigation.env import AiNexNavigationEnv


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AiNex Navigation Policy")
    parser.add_argument("--model", type=str, default=str(RL_DIR / "logs" / "checkpoints" / "navigation" / "ainex_navigation_policy.zip"))
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()

    env = AiNexNavigationEnv()
    print(f"Evaluating navigation policy across {args.episodes} episodes...")


if __name__ == "__main__":
    main()
