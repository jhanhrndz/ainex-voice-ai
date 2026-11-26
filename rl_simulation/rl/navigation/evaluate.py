"""
Evaluation Script for AiNex Hierarchical Autonomous Navigation Policy.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

RL_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = RL_DIR.parent
for p in [PROJECT_ROOT, RL_DIR]:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from rl_simulation.rl.navigation.env import AiNexNavigationEnv


def load_navigation_policy(
    model_path: str,
    norm_path: str,
    enable_dr: bool = True,
    task_mode: str = "goal",
) -> Tuple[PPO, Optional[VecNormalize]]:
    """Load trained navigation PPO policy and optional VecNormalize wrapper."""
    dummy = DummyVecEnv(
        [lambda: AiNexNavigationEnv(enable_domain_randomization=enable_dr, task_mode=task_mode)]
    )
    vec_norm: Optional[VecNormalize] = None
    if Path(norm_path).is_file():
        vec_norm = VecNormalize.load(norm_path, dummy)
        vec_norm.training = False
        vec_norm.norm_reward = False
    model = PPO.load(model_path, device="cpu")
    dummy.close()
    return model, vec_norm


def predict_navigation_action(
    model: PPO,
    vec_norm: Optional[VecNormalize],
    raw_obs: np.ndarray,
    deterministic: bool = True,
) -> np.ndarray:
    """Normalize raw observation if VecNormalize is present and predict action."""
    obs_in = vec_norm.normalize_obs(raw_obs) if vec_norm is not None else raw_obs
    action, _ = model.predict(obs_in, deterministic=deterministic)
    return action


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AiNex Hierarchical Navigation Policy")
    parser.add_argument(
        "--mode",
        type=str,
        default="goal",
        choices=["goal", "explore_sim2real"],
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--norm", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--no-dr", action="store_true")
    parser.add_argument(
        "--with-rgb-depth",
        action="store_true",
        help="Feed real rendered RGB head_cam frames through DepthPerceptionBridge (Sim-to-Real test)",
    )
    parser.add_argument(
        "--depth-backend",
        type=str,
        default="midas_orion",
        choices=["midas_orion", "depth_anything_metric"],
    )
    args = parser.parse_args()

    stem = "ainex_explore_sim2real" if args.mode == "explore_sim2real" else "ainex_navigation"
    model_path = args.model or str(RL_DIR / "logs" / "checkpoints" / "navigation" / f"{stem}_policy.zip")
    norm_path = args.norm or str(RL_DIR / "logs" / "checkpoints" / "navigation" / f"{stem}_norm.pkl")

    enable_dr = not args.no_dr
    deterministic = not args.stochastic

    print("=" * 74)
    print(f"  AINEX HIERARCHICAL NAVIGATION BENCHMARK ({args.mode.upper()})")
    print("=" * 74)
    print(f"Modelo:       {model_path}")
    print(f"Normalizador: {norm_path}")
    print(f"Modo accion:  {'Determinista' if deterministic else 'Estocastico'}")
    print(f"Domain Rand.: {'Activado' if enable_dr else 'Desactivado'}")
    if args.with_rgb_depth:
        print(f"Percepcion:   RGB head_cam -> DepthPerceptionBridge ({args.depth_backend})")
    print()

    model, vec_norm = load_navigation_policy(model_path, norm_path, enable_dr=enable_dr, task_mode=args.mode)
    raw_env = AiNexNavigationEnv(enable_domain_randomization=enable_dr, task_mode=args.mode)

    rgb_renderer = None
    depth_bridge = None
    if args.with_rgb_depth:
        import mujoco
        from rl_simulation.perception.depth_bridge import DepthPerceptionBridge

        rgb_renderer = mujoco.Renderer(raw_env.model, height=480, width=640)
        depth_bridge = DepthPerceptionBridge(backend=args.depth_backend, lazy_load=False)

    goals = 0
    safe_explores = 0
    collisions = 0
    falls = 0
    times_to_goal = []
    min_clearances = []
    final_dists = []
    path_lengths = []
    depth_latencies = []

    for ep in range(1, args.episodes + 1):
        obs, info = raw_env.reset()
        if depth_bridge is not None:
            depth_bridge.reset()
        ep_ret = 0.0
        min_clear = info.get("min_lidar_dist", 2.0)

        for step_idx in range(raw_env.max_episode_steps):
            if rgb_renderer is not None and depth_bridge is not None:
                rgb_renderer.update_scene(raw_env.data, camera="head_cam")
                rgb_frame = rgb_renderer.render()
                res = depth_bridge.process_frame(rgb_frame)
                depth_latencies.append(res.latency_ms)
                raw_env.external_depth_sectors = res.sectors
                obs = obs.copy()
                obs[0:16] = res.sectors
                raw_env._last_obs = obs.copy()

            action = predict_navigation_action(model, vec_norm, obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = raw_env.step(action)
            ep_ret += reward
            min_clear = min(min_clear, info.get("min_lidar_dist", 2.0))
            if terminated or truncated:
                break

        t_elapsed = (step_idx + 1) * raw_env.control_dt
        dist_final = info["dist_to_goal"]
        plen = info.get("path_length", 0.0)
        final_dists.append(dist_final)
        min_clearances.append(min_clear)
        path_lengths.append(plen)

        if info.get("goal_reached", False):
            goals += 1
            times_to_goal.append(t_elapsed)
            status = f"GOAL ALCANZADO ({t_elapsed:.1f}s)"
        elif info.get("collision", False):
            collisions += 1
            status = f"COLISION ({t_elapsed:.1f}s)"
        elif info.get("has_fallen", False):
            falls += 1
            status = f"CAIDA ({t_elapsed:.1f}s)"
        else:
            if args.mode == "explore_sim2real":
                safe_explores += 1
                status = f"EXPLORACION SEGURA ({t_elapsed:.1f}s, {plen:.2f}m)"
            else:
                status = f"TIMEOUT (dist={dist_final:.2f}m)"

        print(
            f"  Ep {ep:2d}: Ret={ep_ret:6.1f} | T={t_elapsed:4.1f}s | "
            f"Path={plen:4.2f}m | MinD={min_clear:4.2f}m | {status}"
        )

    if rgb_renderer is not None:
        rgb_renderer.close()
    raw_env.close()

    n = max(1, args.episodes)
    print("\n" + "=" * 74)
    print(f"  RESUMEN FINAL ({args.mode.upper()})")
    print("=" * 74)
    if args.mode == "explore_sim2real":
        print(f"  Collision-Free Rate:   {100.0 * safe_explores / n:5.1f}% ({safe_explores}/{n})")
        print(f"  Mean Path Explored:    {np.mean(path_lengths):5.2f}m")
    else:
        print(f"  Goal Reached Rate:     {100.0 * goals / n:5.1f}% ({goals}/{n})")
        if times_to_goal:
            print(f"  Mean Time to Goal:     {np.mean(times_to_goal):5.2f}s")
    print(f"  Collision Rate:        {100.0 * collisions / n:5.1f}% ({collisions}/{n})")
    print(f"  Fall Rate:             {100.0 * falls / n:5.1f}% ({falls}/{n})")
    print(f"  Mean Min Clearance:    {np.mean(min_clearances):5.2f}m")
    if depth_latencies:
        print(f"  Mean Depth Latency:    {np.mean(depth_latencies):5.1f}ms ({1000.0 / np.mean(depth_latencies):.1f} FPS)")
    print("=" * 74)


if __name__ == "__main__":
    main()
