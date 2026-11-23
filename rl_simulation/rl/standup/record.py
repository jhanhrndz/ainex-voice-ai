"""
Record evaluation episode of the trained AiNex Standup policy into animated GIF and MP4.
"""
from __future__ import annotations

import argparse
import sys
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

from rl_simulation.rl.standup.env import AiNexStandupEnv


def record_standup_episode(
    output_gif: str,
    output_mp4: str | None = None,
    fall_mode: str = "prone",
    max_steps: int = 250,
    fps: int = 25,
    width: int = 640,
    height: int = 480,
) -> str:
    print(f"Recording AiNex standup recovery (mode={fall_mode}, max {max_steps} steps @ {fps} fps)...")

    env = AiNexStandupEnv(initial_fall_mode=fall_mode, max_episode_steps=max_steps)
    dummy_env = DummyVecEnv([lambda: env])

    vec_norm_file = RL_DIR / "logs" / "checkpoints" / "standup" / "ainex_standup_norm.pkl"
    model_file = RL_DIR / "logs" / "checkpoints" / "standup" / "ainex_standup_policy.zip"

    if vec_norm_file.is_file():
        vec_env = VecNormalize.load(str(vec_norm_file), dummy_env)
        vec_env.training = False
        vec_env.norm_reward = False
    else:
        vec_env = dummy_env

    if not model_file.is_file():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    model = PPO.load(str(model_file), env=vec_env, device="cpu")

    # Offscreen Renderer Setup
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    scene_cam = mujoco.MjvCamera()
    scene_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    scene_cam.distance = 0.90
    scene_cam.elevation = -18.0
    scene_cam.azimuth = 125.0

    obs = vec_env.reset()
    frames = []
    stride = 2

    for step in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, dones, infos = vec_env.step(action)

        if step % stride == 0:
            robot_x = float(env.data.qpos[0])
            robot_y = float(env.data.qpos[1])
            robot_z = float(env.data.qpos[2])

            scene_cam.lookat[0] = robot_x
            scene_cam.lookat[1] = robot_y
            scene_cam.lookat[2] = min(0.35, max(0.08, robot_z))

            renderer.update_scene(env.data, camera=scene_cam)
            rgb = renderer.render()
            frames.append(rgb)

        if dones[0]:
            print(f"Episode completed at step {step} ({step * env.control_dt:.2f} s)")
            break

    # Save GIF
    gif_path = Path(output_gif)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(gif_path), frames, fps=fps, loop=0)
    print(f"[OK] GIF saved: {gif_path} ({len(frames)} frames)")

    if output_mp4 is not None:
        mp4_path = Path(output_mp4)
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(mp4_path), frames, fps=fps, codec="libx264")
        print(f"[OK] MP4 saved: {mp4_path}")

    vec_env.close()
    return str(gif_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record AiNex Standup recovery episode to GIF/MP4")
    parser.add_argument(
        "--output-gif",
        type=str,
        default=str(RL_DIR / "logs" / "media" / "ainex_standup.gif"),
        help="Output GIF path",
    )
    parser.add_argument(
        "--output-mp4",
        type=str,
        default=None,
        help="Optional output MP4 path",
    )
    parser.add_argument("--fall-mode", type=str, default="prone", choices=["prone", "crouch", "supine"])
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()

    record_standup_episode(
        output_gif=args.output_gif,
        output_mp4=args.output_mp4,
        fall_mode=args.fall_mode,
        max_steps=args.max_steps,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
