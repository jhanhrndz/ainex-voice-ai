"""
Record comprehensive evaluation episode of AiNex Standup recovery into animated GIF and MP4.

Demonstrates the unified closed-loop Residual RL recovery from fallen posture
all the way to upright bipedal standing, with initial fallen pause and final standing hold.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import imageio
import mujoco

RL_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = RL_DIR.parent
for p in [PROJECT_ROOT, RL_DIR]:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from rl_simulation.rl.standup.env import AiNexStandupEnv
from rl_simulation.rl.standup.evaluate import load_standup_policy, predict_standup_action

ARTIFACT_DIR = Path("C:/Users/jchrn/.gemini/antigravity-cli/brain/e24e8e3e-26df-499a-8576-87e54b37a86c")


def record_standup_episode(
    output_gif: str,
    output_mp4: str | None = None,
    fall_mode: str = "prone",
    fps: int = 20,
    width: int = 640,
    height: int = 480,
) -> str:
    print(f"Grabando secuencia de recuperación Residual RL AiNex (modo={fall_mode})...")

    raw_env = AiNexStandupEnv(initial_fall_mode=fall_mode, max_episode_steps=480)

    vec_norm_file = RL_DIR / "logs" / "checkpoints" / "standup" / "ainex_standup_norm.pkl"
    model_file = RL_DIR / "logs" / "checkpoints" / "standup" / "ainex_standup_policy.zip"

    if not model_file.is_file():
        raise FileNotFoundError(f"Archivo de modelo no encontrado: {model_file}")

    model, vec_norm = load_standup_policy(model_file, vec_norm_file, raw_env)

    renderer = mujoco.Renderer(raw_env.model, height=height, width=width)
    scene_cam = mujoco.MjvCamera()
    scene_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    scene_cam.distance = 0.92
    scene_cam.elevation = -16.0
    scene_cam.azimuth = 135.0

    frames = []

    def capture_frame():
        scene_cam.lookat[0] = float(raw_env.data.qpos[0])
        scene_cam.lookat[1] = float(raw_env.data.qpos[1])
        scene_cam.lookat[2] = min(0.30, max(0.08, float(raw_env.data.qpos[2])))
        renderer.update_scene(raw_env.data, camera=scene_cam)
        frames.append(renderer.render())

    raw_obs, _ = raw_env.reset()

    print("  [INTRO] Capturando postura inicial de caída...")
    for _ in range(12):
        capture_frame()

    print("  [RESIDUAL RL] Ejecutando política RL continua hasta bipedestación...")
    steps = 0
    stride = 2
    terminated = False
    truncated = False
    while steps < raw_env.max_episode_steps and not terminated and not truncated:
        action = predict_standup_action(model, vec_norm, raw_obs, deterministic=True)
        raw_obs, _, terminated, truncated, info = raw_env.step(action)
        steps += 1

        if steps % stride == 0:
            capture_frame()

        if info.get("is_success", False):
            break

    z_final = float(raw_env.data.qpos[2])
    print(f"  [COMPLETADO] Pasos: {steps} ({steps * raw_env.control_dt:.2f} s) | Altura Z={z_final:.3f} m")

    print("  [FINAL] Sosteniendo bipedestación nominal erguida...")
    for _ in range(25):
        action = predict_standup_action(model, vec_norm, raw_obs, deterministic=True)
        raw_obs, _, _, _, _ = raw_env.step(action)
        capture_frame()

    gif_path = Path(output_gif)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(gif_path), frames, fps=fps, loop=0)
    print(f"[OK] GIF extendido guardado en: {gif_path} ({len(frames)} frames @ {fps} fps = {len(frames)/fps:.2f} s)")

    if ARTIFACT_DIR.is_dir():
        art_gif = ARTIFACT_DIR / gif_path.name
        if gif_path.resolve() != art_gif.resolve():
            shutil.copy2(gif_path, art_gif)
        print(f"[OK] GIF sincronizado al directorio de artefactos: {art_gif}")

    if output_mp4 is not None:
        mp4_path = Path(output_mp4)
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(mp4_path), frames, fps=fps, codec="libx264")
        print(f"[OK] MP4 guardado en: {mp4_path}")

    raw_env.close()
    return str(gif_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record AiNex Standup recovery episode to GIF/MP4")
    parser.add_argument(
        "--output-gif",
        type=str,
        default=str(RL_DIR / "logs" / "media" / "ainex_standup.gif"),
        help="Output GIF path",
    )
    parser.add_argument("--output-mp4", type=str, default=None, help="Optional output MP4 path")
    parser.add_argument(
        "--fall-mode",
        type=str,
        default="prone",
        choices=["crouch", "prone", "supine", "lateral_left", "lateral_right"],
    )
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    record_standup_episode(
        output_gif=args.output_gif,
        output_mp4=args.output_mp4,
        fall_mode=args.fall_mode,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
