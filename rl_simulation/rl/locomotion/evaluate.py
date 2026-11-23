"""
Evaluation Script for Trained AiNex Bipedal Locomotion Policies.

Computes physical performance metrics:
- Mean and std of episode return
- Survival duration (time before fall or full 10s episode)
- Total distance walked forward (m)
- Average forward walking speed (m/s)
- Torso roll and pitch stability
- Fall rate (%)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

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


def evaluate(
    model_path: str,
    vec_normalize_path: str,
    n_episodes: int = 10,
    deterministic: bool = True,
    enable_dr: bool = True,
) -> Dict[str, Any]:
    print("=" * 70)
    print("  AINEX BIPEDAL LOCOMOTION POLICY EVALUATION")
    print("=" * 70)
    print(f"Model Checkpoint:       {model_path}")
    print(f"VecNormalize Stats:     {vec_normalize_path}")
    print(f"Test Episodes:          {n_episodes}")
    print(f"Deterministic:          {deterministic}")
    print(f"Domain Randomization:   {enable_dr}")

    model_file = Path(model_path)
    if not model_file.is_file():
        # Fallback to checkpoints/locomotion
        alt_file = RL_DIR / "logs" / "checkpoints" / "locomotion" / model_file.name
        if alt_file.is_file():
            model_file = alt_file
        else:
            raise FileNotFoundError(f"Model file not found: {model_file}")

    def _env_fn():
        return AiNexBipedalEnv(enable_domain_randomization=enable_dr)

    dummy_env = DummyVecEnv([_env_fn])
    norm_file = Path(vec_normalize_path)
    if not norm_file.is_file():
        alt_norm = RL_DIR / "logs" / "checkpoints" / "locomotion" / norm_file.name
        if alt_norm.is_file():
            norm_file = alt_norm

    if norm_file.is_file():
        vec_env = VecNormalize.load(str(norm_file), dummy_env)
        vec_env.training = False
        vec_env.norm_reward = False
        print("[OK] VecNormalize statistics loaded and set to eval mode.")
    else:
        print("[WARN] VecNormalize stats not found, using raw observations.")
        vec_env = dummy_env

    model = PPO.load(str(model_file), env=vec_env, device="cpu")

    ep_returns: List[float] = []
    ep_lengths: List[int] = []
    forward_dists: List[float] = []
    avg_speeds: List[float] = []
    max_abs_rolls: List[float] = []
    max_abs_pitch_diffs: List[float] = []
    ep_self_collisions: List[int] = []
    falls: int = 0

    underlying_env: AiNexBipedalEnv = vec_env.envs[0].unwrapped  # type: ignore

    for ep in range(1, n_episodes + 1):
        obs = vec_env.reset()
        done = False
        total_ret = 0.0
        steps = 0
        x_start = float(underlying_env.data.qpos[0])

        ep_rolls: List[float] = []
        ep_pitches: List[float] = []
        ep_collisions = 0
        last_x = x_start

        while not done:
            last_x = float(underlying_env.data.qpos[0])
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, dones, infos = vec_env.step(action)
            done = dones[0]
            info = infos[0]

            total_ret += float(reward[0])
            steps += 1

            if int(info.get("collision_count", 0)) > 0:
                ep_collisions += int(info["collision_count"])

            ep_rolls.append(abs(float(info.get("roll_deg", 0.0))))
            ep_pitches.append(abs(float(info.get("pitch_diff_deg", 0.0))))

        # If terminal info has robot_x, use it, else last_x
        x_end = float(info.get("robot_x", last_x))
        dist = x_end - x_start
        duration = steps * underlying_env.control_dt
        speed = dist / max(duration, 1e-4)
        fell = (steps < underlying_env.max_episode_steps)

        if fell:
            falls += 1

        ep_returns.append(total_ret)
        ep_lengths.append(steps)
        forward_dists.append(dist)
        avg_speeds.append(speed)
        ep_self_collisions.append(ep_collisions)
        max_abs_rolls.append(max(ep_rolls) if ep_rolls else 0.0)
        max_abs_pitch_diffs.append(max(ep_pitches) if ep_pitches else 0.0)

        status_str = "FALL" if fell else "COMPLETE"
        print(f"  Ep {ep:02d}: Dist={dist:+.3f}m | Speed={speed:.3f}m/s | Steps={steps:3d} ({duration:.1f}s) | Status={status_str} | Collisions={ep_collisions} | Ret={total_ret:+.1f}")

    results = {
        "mean_return": float(np.mean(ep_returns)),
        "std_return": float(np.std(ep_returns)),
        "mean_distance_m": float(np.mean(forward_dists)),
        "mean_speed_mps": float(np.mean(avg_speeds)),
        "mean_duration_s": float(np.mean(ep_lengths)) * underlying_env.control_dt,
        "fall_rate_pct": float(falls / n_episodes * 100.0),
        "total_self_collisions": int(np.sum(ep_self_collisions)),
        "mean_max_roll_deg": float(np.mean(max_abs_rolls)),
        "mean_max_pitch_diff_deg": float(np.mean(max_abs_pitch_diffs)),
    }

    print("-" * 70)
    print("  SUMMARY BENCHMARK RESULTS")
    print("-" * 70)
    print(f"Mean Return:              {results['mean_return']:.2f} +/- {results['std_return']:.2f}")
    print(f"Mean Distance Walked:     {results['mean_distance_m']:.3f} m")
    print(f"Mean Forward Speed:       {results['mean_speed_mps']:.3f} m/s")
    print(f"Mean Duration:            {results['mean_duration_s']:.2f} s / 10.0 s")
    print(f"Fall Rate:                {results['fall_rate_pct']:.1f}% ({falls}/{n_episodes})")
    print(f"Total Self-Collisions:    {results['total_self_collisions']} (across {n_episodes} episodes)")
    print(f"Mean Max Torso Roll:      {results['mean_max_roll_deg']:.2f} deg")
    print(f"Mean Max Torso Pitch Err: {results['mean_max_pitch_diff_deg']:.2f} deg")
    print("=" * 70)

    vec_env.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained AiNex bipedal policy")
    parser.add_argument("--model", type=str, default=str(RL_DIR / "logs" / "checkpoints" / "locomotion" / "ainex_bipedal_baseline.zip"))
    parser.add_argument("--vec-norm", type=str, default=str(RL_DIR / "logs" / "checkpoints" / "locomotion" / "ainex_vec_normalize.pkl"))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--no-dr", action="store_true")
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        vec_normalize_path=args.vec_norm,
        n_episodes=args.episodes,
        deterministic=not args.stochastic,
        enable_dr=not args.no_dr,
    )


if __name__ == "__main__":
    main()
