"""
Interactive 3D Visualizer for Trained AiNex Standup Recovery Policy (Residual RL).

Opens a native OpenGL window to watch the robot recover from chaotic floor falls
to upright bipedal standing using continuous closed-loop Residual RL at 50 Hz.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

RL_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = RL_DIR.parent
for p in [PROJECT_ROOT, RL_DIR]:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from rl_simulation.rl.standup.env import AiNexStandupEnv
from rl_simulation.rl.standup.evaluate import load_standup_policy, predict_standup_action


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize trained AiNex Standup policy in interactive 3D")
    parser.add_argument(
        "--model",
        type=str,
        default=str(RL_DIR / "logs" / "checkpoints" / "standup" / "ainex_standup_policy.zip"),
        help="Path to trained model zip",
    )
    parser.add_argument(
        "--vec-norm",
        type=str,
        default=str(RL_DIR / "logs" / "checkpoints" / "standup" / "ainex_standup_norm.pkl"),
        help="Path to VecNormalize statistics",
    )
    parser.add_argument(
        "--fall-mode",
        type=str,
        default="prone",
        choices=["crouch", "prone", "supine", "lateral_left", "lateral_right", "random"],
        help="Initial fall mode to visualize",
    )
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to display")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    norm_path = Path(args.vec_norm)

    if not model_path.is_file():
        print(f"[ERROR] Archivo del modelo no encontrado: {model_path}")
        sys.exit(1)

    print("=" * 70)
    print("  AINEX 3D INTERACTIVE VISUALIZER - RESIDUAL RL STANDUP")
    print("=" * 70)
    print(f"Modelo:       {model_path.name}")
    print(f"Normalizador: {norm_path.name}")
    print(f"Modo caída:   {args.fall_mode}")
    print(f"Episodios:    {args.episodes}")
    print("=" * 70)

    raw_env = AiNexStandupEnv(initial_fall_mode=args.fall_mode, max_episode_steps=480)
    model, vec_norm = load_standup_policy(model_path, norm_path, raw_env)

    print("\n[INFO] Abriendo ventana interactiva 3D de MuJoCo...")
    with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
        viewer.cam.distance = 0.95
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 130.0

        for ep in range(1, args.episodes + 1):
            raw_obs, _ = raw_env.reset()
            terminated = False
            truncated = False
            steps = 0

            mode_actual = raw_env.current_fall_mode
            print(f"\n=======================================================")
            print(f"  Episodio {ep}/{args.episodes} | Modo Caída: {mode_actual.upper()}")
            print(f"=======================================================")

            t_start = time.perf_counter()
            while time.perf_counter() - t_start < 0.6 and viewer.is_running():
                viewer.sync()
                time.sleep(0.02)

            print("  [RESIDUAL RL] Ejecutando recuperación continua en bucle cerrado...")
            while not terminated and not truncated and steps < raw_env.max_episode_steps and viewer.is_running():
                step_t0 = time.perf_counter()

                action = predict_standup_action(model, vec_norm, raw_obs, deterministic=True)
                raw_obs, _, terminated, truncated, info = raw_env.step(action)
                steps += 1

                viewer.cam.lookat[0] = float(raw_env.data.qpos[0])
                viewer.cam.lookat[1] = float(raw_env.data.qpos[1])
                viewer.cam.lookat[2] = min(0.35, max(0.08, float(raw_env.data.qpos[2])))
                viewer.sync()

                elapsed = time.perf_counter() - step_t0
                remain = raw_env.control_dt - elapsed
                if remain > 0:
                    time.sleep(remain)

            # Hold final standing balance actively with RL for 1.0s
            for _ in range(50):
                if not viewer.is_running():
                    break
                step_t0 = time.perf_counter()
                action = predict_standup_action(model, vec_norm, raw_obs, deterministic=True)
                raw_obs, _, _, _, _ = raw_env.step(action)
                viewer.sync()
                elapsed = time.perf_counter() - step_t0
                if raw_env.control_dt - elapsed > 0:
                    time.sleep(raw_env.control_dt - elapsed)

            z_final = float(raw_env.data.qpos[2])
            R = raw_env.data.xmat[raw_env.base_link_id].reshape(3, 3)
            pitch_deg = math.degrees(math.atan2(-float(R[2, 0]), float(R[2, 2])))
            roll_deg = math.degrees(math.asin(float(np.clip(R[2, 1], -1.0, 1.0))))
            print(f"  [RESULTADO FINAL] T={steps * raw_env.control_dt:.2f}s | Z={z_final:.3f}m | Pitch={pitch_deg:+5.1f}° | Roll={roll_deg:+5.1f}°")

            if not viewer.is_running():
                break

    raw_env.close()
    print("\n[INFO] Visor interactivo cerrado.")


if __name__ == "__main__":
    main()
