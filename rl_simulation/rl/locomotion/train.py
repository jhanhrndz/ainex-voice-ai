"""
Training Script for AiNex Bipedal Locomotion using PPO in MuJoCo.

Task 1: Dynamic Bipedal Locomotion
- Residual Reinforcement Learning on top of SimulatedGaitManager.
- Natural forward-flexed arms with dynamic anti-phase momentum swing.
- Vectorized parallel training via SubprocVecEnv (4 workers).
- Observation and Reward Normalization via VecNormalize.
- Domain Randomization (Center of Mass, Torso Mass, Ground Friction, Arm Postures).
- 15 ms UART hardware latency buffer.
- Real-time telemetry logging to TensorBoard.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize, VecMonitor

# Ensure project paths
RL_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = RL_DIR.parent
for p in [PROJECT_ROOT, RL_DIR]:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from rl_simulation.rl.locomotion.env import AiNexBipedalEnv
from rl_simulation.rl.common.callbacks import AiNexTelemetryCallback


def make_ainex_env(
    rank: int,
    seed: int = 0,
    target_velocity: float = 0.08,
    max_episode_steps: int = 500,
    enable_domain_randomization: bool = True,
) -> Callable[[], gym.Env]:
    """Factory to create isolated environment instances for SubprocVecEnv."""
    def _init() -> gym.Env:
        env = AiNexBipedalEnv(
            target_velocity=target_velocity,
            max_episode_steps=max_episode_steps,
            enable_domain_randomization=enable_domain_randomization,
        )
        env.reset(seed=seed + rank)
        return env
    return _init


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AiNex Bipedal Locomotion Policy (PPO)")
    parser.add_argument("--total-timesteps", type=int, default=300000, help="Total training steps")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--target-velocity", type=float, default=0.08, help="Target forward walking speed (m/s)")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="PPO learning rate")
    parser.add_argument("--n-steps", type=int, default=2048, help="Rollout buffer size per environment")
    parser.add_argument("--batch-size", type=int, default=64, help="PPO mini-batch size")
    parser.add_argument("--n-epochs", type=int, default=10, help="Epochs per optimization cycle")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda factor")
    parser.add_argument("--clip-range", type=float, default=0.2, help="PPO clipping parameter")
    parser.add_argument("--ent-coef", type=float, default=0.001, help="Entropy bonus coefficient")
    parser.add_argument("--exp-name", type=str, default="tb_ainex_residual_ppo", help="Experiment name")
    parser.add_argument("--no-dr", action="store_true", help="Disable Domain Randomization")
    return parser.parse_args()


def train(args: argparse.Namespace) -> None:
    print("=" * 70)
    print("  AINEX BIPEDAL LOCOMOTION RESIDUAL RL TRAINING (PPO + MUJOCO)")
    print("=" * 70)
    print(f"Total Timesteps:        {args.total_timesteps:,}")
    print(f"Parallel Envs:          {args.n_envs}")
    print(f"Target Velocity:        {args.target_velocity} m/s")
    print(f"Domain Randomization:   {not args.no_dr}")
    print(f"Experiment Name:        {args.exp_name}")
    print(f"Random Seed:            {args.seed}")

    log_dir = RL_DIR / "logs"
    tb_log_dir = log_dir / "tensorboard" / "locomotion" / args.exp_name
    checkpoint_dir = log_dir / "checkpoints" / "locomotion"
    tb_log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build Vectorized Environments
    env_fns = [
        make_ainex_env(
            rank=i,
            seed=args.seed,
            target_velocity=args.target_velocity,
            enable_domain_randomization=not args.no_dr,
        )
        for i in range(args.n_envs)
    ]

    if args.n_envs > 1:
        vec_env = SubprocVecEnv(env_fns, start_method="spawn")
    else:
        vec_env = DummyVecEnv(env_fns)

    vec_env = VecMonitor(vec_env)
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=args.gamma,
    )

    # 2. Evaluation Environment
    eval_env = DummyVecEnv([
        make_ainex_env(
            rank=999,
            seed=args.seed + 999,
            target_velocity=args.target_velocity,
            enable_domain_randomization=not args.no_dr,
        )
    ])
    eval_env = VecMonitor(eval_env)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)

    # 3. Callbacks
    telemetry_cb = AiNexTelemetryCallback(verbose=0)
    checkpoint_cb = CheckpointCallback(
        save_freq=max(10000, 20480 // args.n_envs),
        save_path=str(checkpoint_dir),
        name_prefix="ainex_ppo_step",
        save_vecnormalize=True,
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(checkpoint_dir),
        log_path=str(tb_log_dir),
        eval_freq=max(5000, 10240 // args.n_envs),
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    # 4. Neural Network Architecture (MLP 256x256 with Tanh activation)
    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
        activation_fn=torch.nn.Tanh,
    )

    # 5. Instantiate PPO
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(log_dir / "tensorboard" / "locomotion"),
        verbose=1,
        seed=args.seed,
    )

    print("\n[INFO] Starting PPO optimization loop...")
    t_start = time.time()
    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=[telemetry_cb, checkpoint_cb, eval_cb],
            tb_log_name=args.exp_name,
            reset_num_timesteps=True,
        )
    except KeyboardInterrupt:
        print("\n[WARN] Training interrupted by user. Saving emergency checkpoint...")
    finally:
        elapsed = time.time() - t_start
        print(f"\n[OK] Training completed in {elapsed:.1f} s ({elapsed / 60.0:.2f} min).")

        # Save final model & normalizer in both checkpoints/locomotion and root logs/
        final_model_path = checkpoint_dir / "ainex_bipedal_baseline.zip"
        final_norm_path = checkpoint_dir / "ainex_vec_normalize.pkl"
        root_model_path = log_dir / "ainex_bipedal_baseline.zip"
        root_norm_path = log_dir / "ainex_vec_normalize.pkl"

        model.save(str(final_model_path))
        vec_env.save(str(final_norm_path))
        model.save(str(root_model_path))
        vec_env.save(str(root_norm_path))

        print(f"[SAVED] Policy model:       {final_model_path}")
        print(f"[SAVED] VecNormalize stats: {final_norm_path}")

        vec_env.close()
        eval_env.close()


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
