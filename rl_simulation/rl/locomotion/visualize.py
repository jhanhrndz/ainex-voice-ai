"""
Interactive 3D Visualizer for Trained AiNex Locomotion Policy.

Opens a native OpenGL window to watch the robot walk in real-time 3D:
- Physics stepping synchronized to 50 Hz control rate.
- Camera smoothly tracks the robot base.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

RL_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = RL_DIR.parent
for p in [PROJECT_ROOT, RL_DIR]:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from rl_simulation.rl.locomotion.env import AiNexBipedalEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize trained AiNex locomotion policy in 3D")
    parser.add_argument("--model", type=str, default=str(RL_DIR / "logs" / "checkpoints" / "locomotion" / "ainex_bipedal_baseline.zip"))
    parser.add_argument("--vec-norm", type=str, default=str(RL_DIR / "logs" / "checkpoints" / "locomotion" / "ainex_vec_normalize.pkl"))
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to display")
    parser.add_argument("--no-dr", action="store_true", help="Disable domain randomization for clean visualization")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        alt_file = RL_DIR / "logs" / model_path.name
        if alt_file.is_file():
            model_path = alt_file

    norm_path = Path(args.vec_norm)
    if not norm_path.is_file():
        alt_norm = RL_DIR / "logs" / norm_path.name
        if alt_norm.is_file():
            norm_path = alt_norm

    print("=" * 70)
    print("  AINEX 3D VISUALIZER - BIPEDAL LOCOMOTION")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Norm:  {norm_path}")

    raw_env = AiNexBipedalEnv(enable_domain_randomization=not args.no_dr)
    dummy_env = DummyVecEnv([lambda: raw_env])

    if norm_path.is_file():
        vec_env = VecNormalize.load(str(norm_path), dummy_env)
        vec_env.training = False
        vec_env.norm_reward = False
    else:
        vec_env = dummy_env

    model = PPO.load(str(model_path), env=vec_env, device="cpu")

    print("\n[INFO] Lanzando visor MuJoCo...")
    with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
        viewer.cam.distance = 0.85
        viewer.cam.elevation = -16.0
        viewer.cam.azimuth = 135.0

        for ep in range(1, args.episodes + 1):
            obs = vec_env.reset()
            done = False
            total_reward = 0.0
            steps = 0
            x_start = float(raw_env.data.qpos[0])

            print(f"\n--- Episodio {ep}/{args.episodes} ---")

            while not done and viewer.is_running():
                step_t0 = time.perf_counter()

                action, _ = model.predict(obs, deterministic=True)
                obs, reward, dones, infos = vec_env.step(action)
                done = dones[0]
                total_reward += float(reward[0])
                steps += 1

                # Update camera lookat
                robot_x = float(raw_env.data.qpos[0])
                robot_y = float(raw_env.data.qpos[1])
                robot_z = float(raw_env.data.qpos[2])
                viewer.cam.lookat[0] = robot_x
                viewer.cam.lookat[1] = robot_y
                viewer.cam.lookat[2] = min(0.32, max(0.16, robot_z))

                viewer.sync()

                elapsed = time.perf_counter() - step_t0
                target_dt = raw_env.control_dt
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)

            x_end = float(raw_env.data.qpos[0])
            dist = x_end - x_start
            print(f"Episodio {ep} finalizado: Distancia = {dist:.3f} m, Pasos = {steps}, Recompensa = {total_reward:.1f}")

            if not viewer.is_running():
                break

    vec_env.close()


if __name__ == "__main__":
    main()
