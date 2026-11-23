"""
Live Visual Training Script for AiNex Bipedal Locomotion.

Runs PPO training while simultaneously rendering the 3D simulation in real time
via MuJoCo's native interactive viewer on your screen:
- Real-time 3D physics rendering with automatic camera tracking.
- Mouse orbit/pan/zoom interactive controls.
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

from rl_simulation.rl.locomotion.env import AiNexBipedalEnv
from rl_simulation.rl.common.callbacks import LiveViewerCallback, AiNexTelemetryCallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live Visual Training for AiNex Bipedal Locomotion")
    parser.add_argument("--timesteps", type=int, default=50000, help="Timesteps to train while visualizing")
    parser.add_argument("--fps", type=int, default=50, help="Display frame rate")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--no-dr", action="store_true", help="Disable domain randomization for cleaner visual")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 70)
    print("  AINEX LIVE 3D VISUAL TRAINING (LOCOMOTION)")
    print("=" * 70)
    print("Controles del visor interactivo:")
    print("  - Clic Izquierdo + Arrastrar : Rotar cámara orbital")
    print("  - Clic Derecho + Arrastrar   : Desplazar cámara (Pan)")
    print("  - Rueda del ratón             : Zoom acercar / alejar")
    print("  - Barra espaciadora           : Pausar / reanudar simulación")
    print("  - Cerrar la ventana           : Guarda y detiene el entrenamiento limpiamente")
    print("=" * 70)

    # 1. Base Environment
    raw_env = AiNexBipedalEnv(
        target_velocity=0.08,
        enable_domain_randomization=not args.no_dr,
    )

    dummy_env = DummyVecEnv([lambda: raw_env])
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
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=args.learning_rate,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.001,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(log_dir / "tensorboard" / "locomotion"),
        verbose=1,
    )

    # Launch passive viewer
    print("\n[INFO] Lanzando visor 3D interactivo en pantalla...")
    with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
        viewer.cam.distance = 0.85
        viewer.cam.elevation = -16.0
        viewer.cam.azimuth = 135.0

        live_cb = LiveViewerCallback(viewer=viewer, env=raw_env, fps=args.fps)
        telem_cb = AiNexTelemetryCallback(verbose=0)

        try:
            model.learn(
                total_timesteps=args.timesteps,
                callback=[live_cb, telem_cb],
                tb_log_name="live_visual_run",
                reset_num_timesteps=True,
            )
        except KeyboardInterrupt:
            print("\n[INFO] Interrumpido por teclado.")
        finally:
            save_path = log_dir / "checkpoints" / "locomotion" / "live_visual_model.zip"
            norm_path = log_dir / "checkpoints" / "locomotion" / "live_visual_norm.pkl"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            model.save(str(save_path))
            vec_env.save(str(norm_path))
            print(f"[OK] Modelo guardado en: {save_path}")
            vec_env.close()


if __name__ == "__main__":
    main()
