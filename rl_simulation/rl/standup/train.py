"""
Headless Training script for AiNex Humanoid Standup Recovery policy (PPO).

Task 2: Auto-recuperación de caídas (Standup Recovery)
- Supports training from prone (decúbito prono), supine (decúbito supino), or randomized falls.
- Vectorized normalized observation and reward wrapping.
- Logs fine-grained telemetry to TensorBoard.
- Checkpoints saved under logs/checkpoints/standup/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, VecMonitor

RL_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = RL_DIR.parent
for p in [PROJECT_ROOT, RL_DIR]:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from rl_simulation.rl.standup.env import AiNexStandupEnv
from rl_simulation.rl.common.callbacks import AiNexTelemetryCallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AiNex Humanoid Standup Recovery Policy (PPO)")
    parser.add_argument("--timesteps", type=int, default=200000, help="Total timesteps to train")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments (accelerates training)")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="PPO learning rate")
    parser.add_argument("--n-steps", type=int, default=2048, help="PPO rollout steps per update across envs")
    parser.add_argument("--batch-size", type=int, default=64, help="PPO minibatch size")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy coefficient")
    parser.add_argument(
        "--fall-mode",
        type=str,
        default="random",
        choices=["prone", "crouch", "supine", "random"],
        help="Initial fall position: prone, crouch, supine, or random",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 70)
    print("  AINEX HUMANOID STANDUP RECOVERY TRAINING (PPO - HEADLESS)")
    print("=" * 70)
    print(f"Total Timesteps:     {args.timesteps:,}")
    print(f"Fall Mode:           {args.fall_mode}")
    print(f"Parallel Envs:       {args.n_envs}x")
    print(f"Learning Rate:       {args.learning_rate}")
    print(f"Rollout n_steps:     {args.n_steps}")
    print(f"Batch Size:          {args.batch_size}")

    log_dir = RL_DIR / "logs"
    tb_dir = log_dir / "tensorboard" / "standup"
    chk_dir = log_dir / "checkpoints" / "standup"
    tb_dir.mkdir(parents=True, exist_ok=True)
    chk_dir.mkdir(parents=True, exist_ok=True)

    n_envs = max(1, args.n_envs)
    def make_env():
        return AiNexStandupEnv(initial_fall_mode=args.fall_mode)

    subproc_env = SubprocVecEnv([make_env for _ in range(n_envs)])
    monitored = VecMonitor(subproc_env)
    vec_env = VecNormalize(
        monitored,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )

    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
        activation_fn=torch.nn.Tanh,
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(tb_dir),
        verbose=1,
    )

    telem_cb = AiNexTelemetryCallback(verbose=0)
    chk_cb = CheckpointCallback(
        save_freq=max(1000, 50000 // n_envs),
        save_path=str(chk_dir),
        name_prefix="standup_ckpt",
        save_vecnormalize=True,
    )

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[telem_cb, chk_cb],
            tb_log_name=f"standup_{args.fall_mode}",
            reset_num_timesteps=True,
        )
    except KeyboardInterrupt:
        print("\n[INFO] Entrenamiento interrumpido por el usuario.")
    finally:
        save_file = chk_dir / "ainex_standup_policy.zip"
        norm_file = chk_dir / "ainex_standup_norm.pkl"
        model.save(str(save_file))
        vec_env.save(str(norm_file))
        print(f"[OK] Standup policy saved: {save_file}")
        print(f"[OK] Normalizer stats saved: {norm_file}")
        vec_env.close()


if __name__ == "__main__":
    main()
