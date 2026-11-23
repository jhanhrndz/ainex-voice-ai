"""
Live Visual Training Script for AiNex Humanoid Standup Recovery.

Runs PPO training with parallel vectorized environments while rendering
in real-time 3D via MuJoCo's native interactive viewer:
- Multi-robot Arena: Displays 4 robots in a 2x2 grid simultaneously on the same floor.
- Decoupled Observer: The training physics run at full CPU speed (~700 FPS) while the
  viewer renders at smooth 50 FPS without slowing down the learning process.
- Single Policy: A single PPO agent collects diverse experiences from all 4 environments.
- Interactive mouse controls: orbit (LMB), pan (RMB), zoom (scroll).
- Safe window/keyboard termination that preserves learned policy weights.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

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
from rl_simulation.rl.common.callbacks import (
    LiveViewerCallback,
    MultiViewerCallback,
    AiNexTelemetryCallback,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live 3D Visual Training for AiNex Standup Recovery")
    parser.add_argument("--timesteps", type=int, default=100000, help="Timesteps to train while visualizing")
    parser.add_argument("--fps", type=int, default=50, help="Viewer display refresh rate (Hz)")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments (default: 4)")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (when realtime lock active)")
    parser.add_argument("--realtime", action="store_true", help="Lock training physics strictly to real-world clock (slower)")
    parser.add_argument("--headless", action="store_true", help="Disable 3D viewer for maximum headless training speed")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy coefficient for active motor exploration")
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
    print("  AINEX LIVE 3D VISUAL TRAINING - MULTI-ROBOT STANDUP ARENA")
    print("=" * 70)
    print(f"Modo de caída:        {args.fall_mode}")
    print(f"Total Timesteps:      {args.timesteps:,}")
    print(f"Entornos en paralelo: {args.n_envs}x (Acelerado por CPU)")
    print(f"Modo Visual:          {'Headless (Sin visor)' if args.headless else '3D Arena Activo (Multi-Robot)'}")
    print(f"Sincronización reloj: {'1.0x Tiempo real estricto' if args.realtime else 'Desacoplado (Física max FPS / Render 50 FPS)'}")
    print(f"Exploración motora:   ent_coef={args.ent_coef}")
    print("-" * 70)
    if not args.headless:
        print("Controles del visor interactivo 3D:")
        print("  - Clic Izquierdo + Arrastrar : Rotar vista de cámara orbital (360°)")
        print("  - Clic Derecho + Arrastrar   : Desplazar cámara (Pan horizontal/vertical)")
        print("  - Rueda del ratón             : Zoom acercar / alejar a cualquier robot")
        print("  - Barra espaciadora           : Pausar / reanudar simulación")
        print("  - Cerrar ventana              : Guarda y finaliza el entrenamiento limpiamente")
        print("=" * 70)

    # 1. Parallel Vectorized Environments (Training Physics)
    n_envs = max(1, args.n_envs)
    raw_envs = [AiNexStandupEnv(initial_fall_mode=args.fall_mode) for _ in range(n_envs)]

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

    telem_cb = AiNexTelemetryCallback(verbose=0)

    # 2. Visualization Setup
    multi_xml = RL_DIR / "assets" / "scene_multi4.xml"
    callbacks = [telem_cb]

    if args.headless:
        # Pure headless execution
        try:
            model.learn(
                total_timesteps=args.timesteps,
                callback=callbacks,
                tb_log_name=f"standup_{args.fall_mode}_headless",
                reset_num_timesteps=True,
            )
        except KeyboardInterrupt:
            print("\n[INFO] Entrenamiento interrumpido por el usuario.")
    elif n_envs == 4 and multi_xml.is_file():
        # Multi-Robot 4-Robot Arena Visualizer
        print("\n[INFO] Lanzando visor 3D interactivo: Mostrando los 4 ROBOTS en cuadrícula 2x2...")
        v_model = mujoco.MjModel.from_xml_path(str(multi_xml))
        v_data = mujoco.MjData(v_model)

        offsets: List[Tuple[float, float]] = [
            (-0.45, -0.45),  # Robot 0 (Front-Left)
            (0.45, -0.45),   # Robot 1 (Front-Right)
            (-0.45, 0.45),   # Robot 2 (Back-Left)
            (0.45, 0.45),    # Robot 3 (Back-Right)
        ]

        with mujoco.viewer.launch_passive(v_model, v_data) as viewer:
            viewer.cam.distance = 1.90
            viewer.cam.elevation = -26.0
            viewer.cam.azimuth = 135.0
            viewer.cam.lookat[0] = 0.0
            viewer.cam.lookat[1] = 0.0
            viewer.cam.lookat[2] = 0.15

            multi_cb = MultiViewerCallback(
                viewer=viewer,
                visual_model=v_model,
                visual_data=v_data,
                envs=raw_envs,
                offsets=offsets,
                fps=args.fps,
                realtime_lock=args.realtime,
                speed=args.speed,
            )
            callbacks.insert(0, multi_cb)

            try:
                model.learn(
                    total_timesteps=args.timesteps,
                    callback=callbacks,
                    tb_log_name=f"live_multi4_{args.fall_mode}",
                    reset_num_timesteps=True,
                )
            except KeyboardInterrupt:
                print("\n[INFO] Entrenamiento interrumpido por el usuario.")
    else:
        # Single-Robot Viewer fallback
        primary_env = raw_envs[0]
        print(f"\n[INFO] Lanzando visor 3D interactivo individual...")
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
            callbacks.insert(0, live_cb)

            try:
                model.learn(
                    total_timesteps=args.timesteps,
                    callback=callbacks,
                    tb_log_name=f"live_{args.fall_mode}",
                    reset_num_timesteps=True,
                )
            except KeyboardInterrupt:
                print("\n[INFO] Entrenamiento interrumpido por el usuario.")

    # 3. Clean Save
    save_path = chk_dir / "ainex_standup_policy.zip"
    norm_path = chk_dir / "ainex_standup_norm.pkl"
    model.save(str(save_path))
    vec_env.save(str(norm_path))
    print(f"\n[OK] Modelo guardado en: {save_path}")
    print(f"[OK] Estadísticas VecNormalize: {norm_path}")
    vec_env.close()


if __name__ == "__main__":
    main()
