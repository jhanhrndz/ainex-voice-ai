"""
3D Interactive Visualizer for AiNex Hierarchical Autonomous Navigation Policy.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco.viewer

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
    parser = argparse.ArgumentParser(description="Visualize AiNex Hierarchical Navigation Policy in 3D")
    parser.add_argument("--mode", type=str, default="goal", choices=["goal", "explore_sim2real"])
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--norm", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--no-dr", action="store_true")
    args = parser.parse_args()

    stem = "ainex_explore_sim2real" if args.mode == "explore_sim2real" else "ainex_navigation"
    model_path = args.model or str(RL_DIR / "logs" / "checkpoints" / "navigation" / f"{stem}_policy.zip")
    norm_path = args.norm or str(RL_DIR / "logs" / "checkpoints" / "navigation" / f"{stem}_norm.pkl")

    enable_dr = not args.no_dr
    model, vec_norm = load_navigation_policy(model_path, norm_path, enable_dr=enable_dr, task_mode=args.mode)
    raw_env = AiNexNavigationEnv(enable_domain_randomization=enable_dr, task_mode=args.mode)

    with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
        viewer.cam.lookat[:] = [1.0, 0.0, 0.15]
        viewer.cam.distance = 2.6
        viewer.cam.azimuth = 125.0
        viewer.cam.elevation = -32.0

        for ep in range(1, args.episodes + 1):
            if not viewer.is_running():
                break
            obs, info = raw_env.reset()
            print(f"[Ep {ep}/{args.episodes}] Target: {info['target_pos'][:2]} | Dist: {info['dist_to_goal']:.2f}m")

            for step_idx in range(raw_env.max_episode_steps):
                if not viewer.is_running():
                    break
                t0 = time.perf_counter()
                action = predict_navigation_action(model, vec_norm, obs, deterministic=True)
                obs, _, terminated, truncated, info = raw_env.step(action)
                viewer.sync()

                elapsed = time.perf_counter() - t0
                if elapsed < raw_env.control_dt:
                    time.sleep(raw_env.control_dt - elapsed)

                if terminated or truncated:
                    status = "GOAL" if info.get("goal_reached") else ("COLISION" if info.get("collision") else ("CAIDA" if info.get("has_fallen") else "TIMEOUT"))
                    print(f"  -> {status} en {(step_idx + 1) * raw_env.control_dt:.1f}s (dist={info['dist_to_goal']:.2f}m)")
                    time.sleep(1.0)
                    break

    raw_env.close()


if __name__ == "__main__":
    main()
