"""
Training Script for AiNex Autonomous Navigation and Obstacle Avoidance.

Task 3: Autonomous Navigation & Obstacle Avoidance (PPO + LiDAR 2D)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor

RL_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = RL_DIR.parent
for p in [PROJECT_ROOT, RL_DIR]:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from rl_simulation.rl.navigation.env import AiNexNavigationEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AiNex Navigation & Obstacle Avoidance Policy (PPO)")
    parser.add_argument("--timesteps", type=int, default=300000, help="Total timesteps to train")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="PPO learning rate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 70)
    print("  AINEX AUTONOMOUS NAVIGATION & OBSTACLE AVOIDANCE TRAINING (PPO)")
    print("=" * 70)
    print(f"Total Timesteps: {args.timesteps:,}")

    log_dir = RL_DIR / "logs"
    tb_dir = log_dir / "tensorboard" / "navigation"
    chk_dir = log_dir / "checkpoints" / "navigation"
    tb_dir.mkdir(parents=True, exist_ok=True)
    chk_dir.mkdir(parents=True, exist_ok=True)

    raw_env = AiNexNavigationEnv()
    dummy_env = DummyVecEnv([lambda: raw_env])
    monitored = VecMonitor(dummy_env)
    vec_env = VecNormalize(monitored, norm_obs=True, norm_reward=True)

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=args.learning_rate,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        tensorboard_log=str(tb_dir),
        verbose=1,
    )

    try:
        model.learn(total_timesteps=args.timesteps)
    finally:
        save_file = chk_dir / "ainex_navigation_policy.zip"
        norm_file = chk_dir / "ainex_navigation_norm.pkl"
        model.save(str(save_file))
        vec_env.save(str(norm_file))
        print(f"[OK] Navigation policy saved: {save_file}")
        vec_env.close()


if __name__ == "__main__":
    main()
