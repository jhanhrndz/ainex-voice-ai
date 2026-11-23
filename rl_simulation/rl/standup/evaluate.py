"""
Evaluation Script for AiNex Humanoid Standup Recovery Policy.

Evaluates standup recovery from prone and supine positions:
- Success rate (%)
- Mean time to stand up (s)
- Final torso height (m)
- Pitch and roll angular stability (deg)
- Foot contact stability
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

from rl_simulation.rl.standup.env import AiNexStandupEnv


def evaluate_mode(
    model: PPO,
    vec_norm_file: Path,
    mode: str,
    n_episodes: int = 5,
    deterministic: bool = True,
) -> Dict[str, Any]:
    print(f"\n--- Evaluando Caídas: {mode.upper()} ({n_episodes} episodios) ---")

    raw_env = AiNexStandupEnv(initial_fall_mode=mode)
    dummy_env = DummyVecEnv([lambda: raw_env])

    if vec_norm_file.is_file():
        vec_env = VecNormalize.load(str(vec_norm_file), dummy_env)
        vec_env.training = False
        vec_env.norm_reward = False
    else:
        vec_env = dummy_env

    successes = 0
    recovery_times: List[float] = []
    final_heights: List[float] = []
    final_pitches: List[float] = []
    final_rolls: List[float] = []
    returns: List[float] = []

    for ep in range(1, n_episodes + 1):
        obs = vec_env.reset()
        done = False
        total_ret = 0.0
        steps = 0
        success = False

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, dones, infos = vec_env.step(action)
            done = dones[0]
            total_ret += float(reward[0])
            steps += 1
            info = infos[0]

            if info.get("is_success", False):
                success = True

        z_final = float(info.get("torso_height", raw_env.data.qpos[2]))
        pitch_final = float(info.get("pitch_deg", 0.0))
        roll_final = float(info.get("roll_deg", 0.0))
        t_sec = steps * raw_env.control_dt

        returns.append(total_ret)
        final_heights.append(z_final)
        final_pitches.append(pitch_final)
        final_rolls.append(roll_final)

        if success:
            successes += 1
            recovery_times.append(t_sec)
            status_str = f"ÉXITO ({t_sec:.2f}s)"
        else:
            status_str = "NO COMPLETADO"

        print(f"  Ep {ep:2d}: Ret={total_ret:6.1f} | Pasos={steps:3d} ({t_sec:.2f}s) | "
              f"Z={z_final:.3f}m | Pitch={pitch_final:+5.1f}° | Roll={roll_final:+5.1f}° | {status_str}")

    vec_env.close()

    success_rate = (successes / n_episodes) * 100.0
    mean_time = float(np.mean(recovery_times)) if recovery_times else 0.0

    return {
        "mode": mode,
        "n_episodes": n_episodes,
        "success_rate": success_rate,
        "mean_recovery_time": mean_time,
        "mean_height": float(np.mean(final_heights)),
        "mean_pitch_deg": float(np.mean(final_pitches)),
        "mean_roll_deg": float(np.mean(final_rolls)),
        "mean_return": float(np.mean(returns)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AiNex Standup Policy")
    parser.add_argument(
        "--model",
        type=str,
        default=str(RL_DIR / "logs" / "checkpoints" / "standup" / "ainex_standup_policy.zip"),
        help="Path to trained PPO policy zip",
    )
    parser.add_argument(
        "--vec-norm",
        type=str,
        default=str(RL_DIR / "logs" / "checkpoints" / "standup" / "ainex_standup_norm.pkl"),
        help="Path to VecNormalize statistics",
    )
    parser.add_argument("--episodes", type=int, default=5, help="Number of test episodes per mode")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["crouch", "prone", "supine"],
        help="Fall modes to evaluate (e.g. crouch prone supine)",
    )
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic actions instead of deterministic")
    args = parser.parse_args()

    model_path = Path(args.model)
    norm_path = Path(args.vec_norm)

    if not model_path.is_file():
        print(f"[ERROR] Model file not found: {model_path}")
        sys.exit(1)

    print("=" * 70)
    print("  AINEX HUMANOID STANDUP POLICY BENCHMARK EVALUATION")
    print("=" * 70)
    print(f"Modelo:       {model_path}")
    print(f"Normalizador: {norm_path}")
    print(f"Modo acción:  {'Estocástico' if args.stochastic else 'Determinista'}")

    # Load model
    dummy_env = DummyVecEnv([lambda: AiNexStandupEnv()])
    model = PPO.load(str(model_path), env=dummy_env, device="cpu")
    dummy_env.close()

    results = []
    for mode in args.modes:
        res = evaluate_mode(
            model=model,
            vec_norm_file=norm_path,
            mode=mode,
            n_episodes=args.episodes,
            deterministic=not args.stochastic,
        )
        results.append(res)

    print("\n" + "=" * 70)
    print("  RESUMEN FINAL DE RECUPERACIÓN DE CAÍDAS (STANDUP)")
    print("=" * 70)
    print(f"{'Modo':<12} | {'Tasa Éxito':<12} | {'Tiempo Medio':<14} | {'Altura Torso':<14} | {'Pitch Final':<12}")
    print("-" * 70)
    for r in results:
        t_str = f"{r['mean_recovery_time']:.2f} s" if r["success_rate"] > 0 else "N/A"
        print(f"{r['mode']:<12} | {r['success_rate']:>10.1f} % | {t_str:>14} | "
              f"{r['mean_height']:>12.3f} m | {r['mean_pitch_deg']:>10.1f}°")
    print("=" * 70)


if __name__ == "__main__":
    main()
