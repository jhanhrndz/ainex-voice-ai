"""
Record evaluation episode of the trained AiNex locomotion policy into animated GIF and MP4.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import imageio
import mujoco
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


def record_episode(
    output_gif: str,
    output_mp4: str | None = None,
    max_steps: int = 300,
    fps: int = 25,
    width: int = 640,
    height: int = 480,
) -> str:
    print(f"Recording AiNex walking policy (max {max_steps} steps @ {fps} fps)...")

    # 1. Instantiate environment
    env = AiNexBipedalEnv(enable_domain_randomization=False)
    dummy_env = DummyVecEnv([lambda: env])

    # 2. Load Normalizer & Model
    vec_norm_file = RL_DIR / "logs" / "checkpoints" / "locomotion" / "ainex_vec_normalize.pkl"
    if not vec_norm_file.is_file():
        vec_norm_file = RL_DIR / "logs" / "ainex_vec_normalize.pkl"

    model_file = RL_DIR / "logs" / "checkpoints" / "locomotion" / "ainex_bipedal_baseline.zip"
    if not model_file.is_file():
        model_file = RL_DIR / "logs" / "ainex_bipedal_baseline.zip"

    if vec_norm_file.is_file():
        vec_env = VecNormalize.load(str(vec_norm_file), dummy_env)
        vec_env.training = False
        vec_env.norm_reward = False
    else:
        vec_env = dummy_env

    model = PPO.load(str(model_file), env=vec_env, device="cpu")

    # 3. Offscreen Renderer Setup
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    scene_cam = mujoco.MjvCamera()
    scene_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    scene_cam.distance = 0.85
    scene_cam.elevation = -16.0
    scene_cam.azimuth = 135.0

    obs = vec_env.reset()
    frames = []

    stride = 2
    x_start = float(env.data.qpos[0])

    for step in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, dones, infos = vec_env.step(action)

        if step % stride == 0:
            robot_x = float(env.data.qpos[0])
            robot_y = float(env.data.qpos[1])
            robot_z = float(env.data.qpos[2])

            scene_cam.lookat[0] = robot_x
            scene_cam.lookat[1] = robot_y
            scene_cam.lookat[2] = min(0.32, max(0.16, robot_z))

            renderer.update_scene(env.data, camera=scene_cam)
            rgb = renderer.render()
            frames.append(rgb)

        if dones[0]:
            print(f"Episode terminated at step {step}")
            break

    x_end = float(env.data.qpos[0])
    dist = x_end - x_start
    print(f"Done! Captured {len(frames)} frames. Walked: {dist:+.3f} m in {len(frames)*stride*env.control_dt:.2f} s")

    # Save GIF
    gif_path = Path(output_gif)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    duration_per_frame = 1.0 / fps
    imageio.mimsave(str(gif_path), frames, duration=duration_per_frame, loop=0)
    print(f"[OK] GIF saved to: {gif_path.resolve()}")

    if output_mp4:
        mp4_path = Path(output_mp4)
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(mp4_path), frames, fps=fps)
        print(f"[OK] MP4 saved to: {mp4_path.resolve()}")

    vec_env.close()
    return str(gif_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record AiNex walking GIF/MP4")
    parser.add_argument("--gif", type=str, default=str(RL_DIR / "logs" / "media" / "ainex_walking.gif"))
    parser.add_argument("--mp4", type=str, default=None)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()

    record_episode(
        output_gif=args.gif,
        output_mp4=args.mp4,
        max_steps=args.steps,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
