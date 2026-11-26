"""
Training Script for AiNex Hierarchical Autonomous Navigation & Obstacle Avoidance (PPO).

Task 3: Autonomous Navigation & Obstacle Avoidance (PPO + LiDAR 2D + GaitManager)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

RL_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = RL_DIR.parent
for p in [PROJECT_ROOT, RL_DIR]:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from rl_simulation.rl.common.callbacks import AiNexTelemetryCallback
from rl_simulation.rl.navigation.env import AiNexNavigationEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AiNex Navigation & Obstacle Avoidance Policy (PPO)")
    parser.add_argument("--timesteps", type=int, default=300000, help="Total timesteps to train")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="PPO learning rate")
    parser.add_argument("--n-steps", type=int, default=2048, help="Rollout steps per env")
    parser.add_argument("--batch-size", type=int, default=128, help="PPO minibatch size")
    parser.add_argument("--ent-coef", type=float, default=0.005, help="Entropy coefficient")
    parser.add_argument("--no-dr", action="store_true", help="Disable Domain Randomization")
    parser.add_argument(
        "--mode",
        type=str,
        default="goal",
        choices=["goal", "explore_sim2real"],
        help="Navigation task mode: 'goal' (28D) or 'explore_sim2real' (22D head_cam + IMU only)",
    )
    parser.add_argument("--resume", type=str, default=None, help="Path to existing policy .zip to resume from")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 70)
    print("  AINEX HIERARCHICAL NAVIGATION & OBSTACLE AVOIDANCE TRAINING (PPO)")
    print("=" * 70)
    print(f"Total Timesteps:     {args.timesteps:,}")
    print(f"Parallel Envs:       {args.n_envs}x")
    print(f"Learning Rate:       {args.learning_rate}")
    print(f"Batch Size:          {args.batch_size}")
    print(f"Domain Random.:      {not args.no_dr}")
    if args.resume:
        print(f"Resuming from:       {args.resume}")

    log_dir = RL_DIR / "logs"
    tb_dir = log_dir / "tensorboard" / "navigation"
    chk_dir = log_dir / "checkpoints" / "navigation"
    tb_dir.mkdir(parents=True, exist_ok=True)
    chk_dir.mkdir(parents=True, exist_ok=True)

    n_envs = max(1, args.n_envs)
    enable_dr = not args.no_dr
    task_mode = args.mode
    policy_stem = "ainex_explore_sim2real" if task_mode == "explore_sim2real" else "ainex_navigation"
    ckpt_prefix = "explore_ckpt" if task_mode == "explore_sim2real" else "nav_ckpt"
    print(f"Task Mode:           {task_mode}")

    def make_env():
        return AiNexNavigationEnv(enable_domain_randomization=enable_dr, task_mode=task_mode)

    if n_envs > 1:
        sub_env = SubprocVecEnv([make_env for _ in range(n_envs)])
    else:
        sub_env = DummyVecEnv([make_env])
    monitored = VecMonitor(sub_env)

    norm_file = chk_dir / f"{policy_stem}_norm.pkl"
    if args.resume and norm_file.is_file():
        print(f"[INFO] Loading existing VecNormalize statistics from {norm_file}")
        vec_env = VecNormalize.load(str(norm_file), monitored)
        vec_env.training = True
        vec_env.norm_reward = True
    else:
        vec_env = VecNormalize(
            monitored,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
            clip_reward=10.0,
            gamma=0.99,
        )

    policy_kwargs = dict(
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
        activation_fn=torch.nn.Tanh,
    )

    def linear_lr(progress_remaining: float) -> float:
        return args.learning_rate * (0.2 + 0.8 * progress_remaining)

    if args.resume:
        model = PPO.load(
            args.resume,
            env=vec_env,
            device="auto",
            learning_rate=linear_lr,
            ent_coef=args.ent_coef,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
        )
    else:
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=linear_lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(tb_dir),
            verbose=1,
        )

    telem_cb = AiNexTelemetryCallback(verbose=0)
    chk_cb = CheckpointCallback(
        save_freq=max(1000, 25000 // n_envs),
        save_path=str(chk_dir),
        name_prefix=ckpt_prefix,
        save_vecnormalize=True,
    )

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[telem_cb, chk_cb],
            tb_log_name=f"nav_{task_mode}",
            reset_num_timesteps=not bool(args.resume),
        )
    except KeyboardInterrupt:
        print("\n[INFO] Entrenamiento interrumpido por el usuario.")
    finally:
        save_file = chk_dir / f"{policy_stem}_policy.zip"
        model.save(str(save_file))
        vec_env.save(str(norm_file))
        print(f"\n[OK] Navigation policy saved: {save_file}")
        print(f"[OK] Normalizer saved:        {norm_file}")
        vec_env.close()


if __name__ == "__main__":
    main()
