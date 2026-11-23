"""
Interactive 3D Visualizer for Trained AiNex Standup Recovery Policy.

Opens a native OpenGL window to watch the robot recover from falls in real-time 3D:
- Physics stepping synchronized to 50 Hz control rate.
- Interactive camera tracking with smooth pan/orbit/zoom.
- Supports evaluating prone (decúbito prono) or supine (decúbito supino) recovery.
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

from rl_simulation.rl.standup.env import AiNexStandupEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize trained AiNex Standup policy in 3D")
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
        default="random",
        choices=["prone", "crouch", "supine", "random"],
        help="Initial fall mode to visualize",
    )
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to display")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    norm_path = Path(args.vec_norm)

    if not model_path.is_file():
        print(f"[ERROR] Model file not found: {model_path}")
        sys.exit(1)

    print("=" * 70)
    print("  AINEX 3D VISUALIZER - HUMANOID STANDUP RECOVERY")
    print("=" * 70)
    print(f"Modelo:       {model_path}")
    print(f"Normalizador: {norm_path}")
    print(f"Modo caída:   {args.fall_mode}")
    print(f"Episodios:    {args.episodes}")
    print("-" * 70)
    print("Controles del visor interactivo 3D:")
    print("  - Clic Izquierdo + Arrastrar : Rotar vista orbital")
    print("  - Clic Derecho + Arrastrar   : Desplazar cámara (Pan)")
    print("  - Rueda del ratón             : Zoom acercar / alejar")
    print("  - Barra espaciadora           : Pausar / reanudar")
    print("=" * 70)

    raw_env = AiNexStandupEnv(initial_fall_mode=args.fall_mode)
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
        viewer.cam.distance = 0.90
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 125.0

        for ep in range(1, args.episodes + 1):
            obs = vec_env.reset()
            done = False
            total_reward = 0.0
            steps = 0

            print(f"\n--- Episodio {ep}/{args.episodes} ---")

            while not done and viewer.is_running():
                step_t0 = time.perf_counter()

                action, _ = model.predict(obs, deterministic=True)
                obs, reward, dones, infos = vec_env.step(action)
                done = dones[0]
                total_reward += float(reward[0])
                steps += 1
                info = infos[0]

                # Update camera lookat tracking robot base
                robot_x = float(raw_env.data.qpos[0])
                robot_y = float(raw_env.data.qpos[1])
                robot_z = float(raw_env.data.qpos[2])

                viewer.cam.lookat[0] = robot_x
                viewer.cam.lookat[1] = robot_y
                viewer.cam.lookat[2] = min(0.35, max(0.08, robot_z))

                viewer.sync()

                # Sync to 50 Hz control rate
                elapsed = time.perf_counter() - step_t0
                remain = raw_env.control_dt - elapsed
                if remain > 0:
                    time.sleep(remain)

            z_final = float(raw_env.data.qpos[2])
            pitch_deg = info.get("pitch_deg", 0.0)
            roll_deg = info.get("roll_deg", 0.0)
            is_success = info.get("is_success", False)
            print(f"Fin Ep {ep}: Pasos={steps} ({steps*raw_env.control_dt:.2f}s) | "
                  f"Z={z_final:.3f}m | Pitch={pitch_deg:+5.1f}° | Roll={roll_deg:+5.1f}° | "
                  f"{'ÉXITO' if is_success else 'FALLO'}")

            if not viewer.is_running():
                break

    vec_env.close()


if __name__ == "__main__":
    main()
