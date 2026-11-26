"""
GIF Recorder for AiNex Hierarchical Autonomous Navigation & Obstacle Avoidance.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

RL_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = RL_DIR.parent
for p in [PROJECT_ROOT, RL_DIR]:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from rl_simulation.rl.navigation.env import AiNexNavigationEnv
from rl_simulation.rl.navigation.evaluate import (
    load_navigation_policy,
    predict_navigation_action,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record GIF of AiNex Hierarchical Navigation Policy")
    parser.add_argument(
        "--model",
        type=str,
        default=str(RL_DIR / "logs" / "checkpoints" / "navigation" / "ainex_navigation_policy.zip"),
    )
    parser.add_argument(
        "--norm",
        type=str,
        default=str(RL_DIR / "logs" / "checkpoints" / "navigation" / "ainex_navigation_norm.pkl"),
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--no-dr", action="store_true")
    parser.add_argument(
        "--output-gif",
        type=str,
        default=str(RL_DIR / "logs" / "media" / "ainex_navigation.gif"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    enable_dr = not args.no_dr
    model, vec_norm = load_navigation_policy(args.model, args.norm, enable_dr=enable_dr)
    raw_env = AiNexNavigationEnv(enable_domain_randomization=enable_dr)

    renderer = mujoco.Renderer(raw_env.model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [1.0, 0.0, 0.15]
    cam.distance = 2.6
    cam.azimuth = 125.0
    cam.elevation = -32.0

    frames = []
    print(f"Grabando {args.episodes} episodio(s) de navegacion jerarquica...")

    for ep in range(1, args.episodes + 1):
        obs, info = raw_env.reset(seed=args.seed + ep - 1)
        renderer.update_scene(raw_env.data, camera=cam)
        frames.append(renderer.render())

        for step_idx in range(raw_env.max_episode_steps):
            action = predict_navigation_action(model, vec_norm, obs, deterministic=True)
            obs, _, terminated, truncated, info = raw_env.step(action)

            renderer.update_scene(raw_env.data, camera=cam)
            frames.append(renderer.render())

            if terminated or truncated:
                # Hold final frame briefly
                for _ in range(10):
                    frames.append(frames[-1])
                break

        status = "GOAL" if info.get("goal_reached") else ("COLISION" if info.get("collision") else ("CAIDA" if info.get("has_fallen") else "TIMEOUT"))
        print(f"  Ep {ep}: {status} | Dist={info['dist_to_goal']:.2f}m | Pasos={step_idx + 1}")

    out_path = Path(args.output_gif)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_path), frames, fps=args.fps, loop=0)
    print(f"[OK] GIF guardado en: {out_path} ({len(frames)} frames @ {args.fps} fps)")

    renderer.close()
    raw_env.close()


if __name__ == "__main__":
    main()
