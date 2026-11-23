"""
Live Visual Training Script for AiNex Humanoid Standup Recovery.

Runs PPO training while rendering the 3D simulation in real time
via MuJoCo's native interactive viewer on the user's screen:
- 3D physics rendering with camera tracking the robot as it pushes off the ground.
- Interactive mouse controls: orbit (LMB), pan (RMB), zoom (scroll).
- Fall recovery modes: prone (decúbito prono), supine (decúbito supino), or random.
- Safe keyboard/window termination that preserves learned policy weights.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor

RL_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = RL_DIR.parent
for p in [PROJECT_ROOT, RL_DIR]:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from rl_simulation.rl.standup.env import AiNexStandupEnv
from rl_simulation.rl.common.callbacks import LiveViewerCallback, AiNexTelemetryCallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live 3D Visual Training for AiNex Standup Recovery")
    parser.add_argument("--timesteps", type=int, default=100000, help="Timesteps to train while visualizing")
    parser.add_argument("--fps", type=int, default=50, help="Display frame rate (Hz)")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments for accelerated training")
    parser.add_argument("--speed", type=float, default=1.0, help="Simulation playback speed multiplier (e.g. 1.0 = real-time, 2.0 = 2x, 0 = max uncapped)")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy coefficient for active movement exploration")
    parser.add_argument(
        "--fall-mode",
        type=str,
        default="random",
        choices=["prone", "supine", "random"],
        help="Initial fall position: prone (boca abajo), supine (boca arriba), or random",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 70)
    print("  AINEX LIVE 3D VISUAL TRAINING - HUMANOID STANDUP RECOVERY")
    print("=" * 70)
    print(f"Modo de caída:       {args.fall_mode}")
    print(f"Total Timesteps:     {args.timesteps:,}")
    print(f"Entornos en paralelo:{args.n_envs}x (Acelerado por CPU)")
    print(f"Control Rate (FPS):  {args.fps} Hz (Velocidad: {args.speed}x)")
    print(f"Exploración motora:  ent_coef={args.ent_coef}")
    print("-" * 70)
    print("Controles del visor interactivo 3D:")
    print("  - Clic Izquierdo + Arrastrar : Rotar vista de cámara (Orbit)")
    print("  - Clic Derecho + Arrastrar   : Desplazar cámara (Pan)")
    print("  - Rueda del ratón             : Zoom acercar / alejar")
    print("  - Barra espaciadora           : Pausar / reanudar simulación")
    print("  - Cerrar ventana              : Guarda y finaliza el entrenamiento limpiamente")
    print("=" * 70)

    # 1. Parallel Vectorized Environments
    n_envs = max(1, args.n_envs)
    raw_envs = [AiNexStandupEnv(initial_fall_mode=args.fall_mode) for _ in range(n_envs)]
    primary_env = raw_envs[0]

    dummy_env = DummyVecEnv([lambda e=e: e for e in raw_envs])
    monitored_env = VecMonitor(dummy_env)
    vec_env = VecNormalize(
        monitored_env,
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

    log_dir = RL_DIR / "logs"
    tb_dir = log_dir / "tensorboard" / "standup"
    chk_dir = log_dir / "checkpoints" / "standup"
    tb_dir.mkdir(parents=True, exist_ok=True)
    chk_dir.mkdir(parents=True, exist_ok=True)

    rollout_n_steps = max(256, 2048 // n_envs)
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=args.learning_rate,
        n_steps=rollout_n_steps,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(tb_dir),
        verbose=1,
    )

    # 2. Launch Passive Viewer attached to primary environment
    print("\n[INFO] Lanzando visor 3D interactivo en pantalla (mostrando Entorno #1)...")
    with mujoco.viewer.launch_passive(primary_env.model, primary_env.data) as viewer:
        viewer.cam.distance = 0.90
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 125.0

        live_cb = LiveViewerCallback(
            viewer=viewer,
            env=primary_env,
            fps=args.fps,
            speed=args.speed,
            min_z=0.08,
            max_z=0.35,
        )
            fps=args.fps,
            speed=args.speed,
            min_z=0.08,
            max_z=0.35,
        )
        telem_cb = AiNexTelemetryCallback(verbose=0)

        try:
            model.learn(
                total_timesteps=args.timesteps,
                callback=[live_cb, telem_cb],
                tb_log_name=f"live_{args.fall_mode}",
                reset_num_timesteps=True,
            )
        except KeyboardInterrupt:
            print("\n[INFO] Entrenamiento interrumpido por el usuario.")
        finally:
            save_path = chk_dir / "ainex_standup_policy.zip"
            norm_path = chk_dir / "ainex_standup_norm.pkl"
            model.save(str(save_path))
            vec_env.save(str(norm_path))
            print(f"[OK] Modelo guardado en: {save_path}")
            print(f"[OK] Estadísticas VecNormalize: {norm_path}")
            vec_env.close()


if __name__ == "__main__":
    main()
