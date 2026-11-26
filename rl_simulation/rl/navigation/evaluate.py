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
) -> Tuple[PPO, Optional[VecNormalize]]:
    """Load trained navigation PPO policy and optional VecNormalize wrapper."""
    dummy = DummyVecEnv([lambda: AiNexNavigationEnv(enable_domain_randomization=enable_dr)])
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
        "--model",
        type=str,
        default=str(RL_DIR / "logs" / "checkpoints" / "navigation" / "ainex_navigation_policy.zip"),
    )
    parser.add_argument(
        "--norm",
        type=str,
        default=str(RL_DIR / "logs" / "checkpoints" / "navigation" / "ainex_navigation_norm.pkl"),
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--no-dr", action="store_true")
    args = parser.parse_args()

    enable_dr = not args.no_dr
    deterministic = not args.stochastic

    print("=" * 74)
    print("  AINEX HIERARCHICAL AUTONOMOUS NAVIGATION BENCHMARK EVALUATION")
    print("=" * 74)
    print(f"Modelo:       {args.model}")
    print(f"Normalizador: {args.norm}")
    print(f"Modo accion:  {'Determinista' if deterministic else 'Estocastico'}")
    print(f"Domain Rand.: {'Activado' if enable_dr else 'Desactivado'}")
    print()

    model, vec_norm = load_navigation_policy(args.model, args.norm, enable_dr=enable_dr)
    raw_env = AiNexNavigationEnv(enable_domain_randomization=enable_dr)

    goals = 0
    collisions = 0
    falls = 0
    times_to_goal = []
    min_clearances = []
    final_dists = []

    for ep in range(1, args.episodes + 1):
        obs, info = raw_env.reset()
        ep_ret = 0.0
        min_clear = info.get("min_lidar_dist", 2.0)

        for step_idx in range(raw_env.max_episode_steps):
            action = predict_navigation_action(model, vec_norm, obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = raw_env.step(action)
            ep_ret += reward
            min_clear = min(min_clear, info.get("min_lidar_dist", 2.0))
            if terminated or truncated:
                break

        t_elapsed = (step_idx + 1) * raw_env.control_dt
        dist_final = info["dist_to_goal"]
        final_dists.append(dist_final)
        min_clearances.append(min_clear)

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
            status = f"TIMEOUT (dist={dist_final:.2f}m)"

        print(
            f"  Ep {ep:2d}: Ret={ep_ret:6.1f} | T={t_elapsed:4.1f}s | "
            f"Dist={dist_final:4.2f}m | MinLiDAR={min_clear:4.2f}m | {status}"
        )

    raw_env.close()

    n = max(1, args.episodes)
    print("\n" + "=" * 74)
    print("  RESUMEN FINAL DE NAVEGACION AUTONOMA JERARQUICA")
    print("=" * 74)
    print(f"  Goal Reached Rate:     {100.0 * goals / n:5.1f}% ({goals}/{n})")
    print(f"  Collision Rate:        {100.0 * collisions / n:5.1f}% ({collisions}/{n})")
    print(f"  Fall Rate:             {100.0 * falls / n:5.1f}% ({falls}/{n})")
    if times_to_goal:
        print(f"  Mean Time to Goal:     {np.mean(times_to_goal):5.2f}s")
    print(f"  Mean Min Clearance:    {np.mean(min_clearances):5.2f}m")
    print(f"  Mean Final Distance:   {np.mean(final_dists):5.2f}m")
    print("=" * 74)


if __name__ == "__main__":
    main()
