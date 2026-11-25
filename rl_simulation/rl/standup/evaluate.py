"""
Evaluation Benchmark for AiNex Humanoid Fall Recovery (Continuous Residual RL).

Evaluates the unified closed-loop PPO Residual RL policy from initial floor fall
(prone, supine, lateral_left, lateral_right, crouch) all the way to stable
upright bipedal standing under Domain Randomization (mass, CoM, floor friction).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def load_standup_policy(
    model_path: Path,
    vec_norm_path: Path,
    raw_env: AiNexStandupEnv,
) -> Tuple[PPO, Optional[VecNormalize]]:
    """Load PPO policy and optional VecNormalize wrapper for direct-env inference without auto-reset."""
    dummy_env = DummyVecEnv([lambda: raw_env])
    vec_norm: Optional[VecNormalize] = None
    if vec_norm_path.is_file():
        vec_norm = VecNormalize.load(str(vec_norm_path), dummy_env)
        vec_norm.training = False
        vec_norm.norm_reward = False
    model = PPO.load(str(model_path), device="cpu")
    return model, vec_norm


def predict_standup_action(
    model: PPO,
    vec_norm: Optional[VecNormalize],
    raw_obs: np.ndarray,
    deterministic: bool = True,
) -> np.ndarray:
    """Predict action from raw single-env observation, applying VecNormalize stats if loaded."""
    obs_in = vec_norm.normalize_obs(raw_obs) if vec_norm is not None else raw_obs
    action, _ = model.predict(obs_in, deterministic=deterministic)
    return np.asarray(action, dtype=np.float32)


def evaluate_mode(
    model: Optional[PPO],
    vec_norm_file: Path,
    mode: str,
    n_episodes: int = 5,
    deterministic: bool = True,
    enable_dr: bool = True,
    model_file: Optional[Path] = None,
) -> Dict[str, Any]:
    print(f"\n--- Evaluando Caídas: {mode.upper()} ({n_episodes} episodios, DR={'ON' if enable_dr else 'OFF'}) ---")

    raw_env = AiNexStandupEnv(initial_fall_mode=mode, enable_domain_randomization=enable_dr)
    vec_norm: Optional[VecNormalize] = None
    if vec_norm_file.is_file():
        dummy_env = DummyVecEnv([lambda: raw_env])
        vec_norm = VecNormalize.load(str(vec_norm_file), dummy_env)
        vec_norm.training = False
        vec_norm.norm_reward = False
    if model is None and model_file is not None:
        model = PPO.load(str(model_file), device="cpu")
    assert model is not None

    full_successes = 0
    total_times: List[float] = []
    final_heights: List[float] = []
    final_pitches: List[float] = []
    final_rolls: List[float] = []
    returns: List[float] = []

    for ep in range(1, n_episodes + 1):
        raw_obs, _ = raw_env.reset()
        terminated = False
        truncated = False
        total_ret = 0.0
        steps = 0

        # Unified closed-loop Residual RL rollout from floor -> upright standing
        while not terminated and not truncated and steps < raw_env.max_episode_steps:
            action = predict_standup_action(model, vec_norm, raw_obs, deterministic=deterministic)
            raw_obs, reward, terminated, truncated, info = raw_env.step(action)
            total_ret += float(reward)
            steps += 1

        tot_time = steps * raw_env.control_dt
        z_final = float(raw_env.data.qpos[2])
        R = raw_env.data.xmat[raw_env.base_link_id].reshape(3, 3)
        pitch_final = math.degrees(math.atan2(-float(R[2, 0]), float(R[2, 2])))
        roll_final = math.degrees(math.asin(float(np.clip(R[2, 1], -1.0, 1.0))))

        is_standing = bool(
            z_final >= 0.188
            and abs(pitch_final) < 16.0
            and abs(roll_final) < 16.0
        )

        returns.append(total_ret)
        final_heights.append(z_final)
        final_pitches.append(pitch_final)
        final_rolls.append(roll_final)

        if is_standing:
            full_successes += 1
            total_times.append(tot_time)
            status_str = f"ÉXITO TOTAL ({tot_time:.2f}s)"
        else:
            status_str = f"FALLO (Z={z_final:.3f}m)"

        print(f"  Ep {ep:2d}: Ret={total_ret:6.1f} | T={tot_time:4.2f}s | "
              f"Z={z_final:.3f}m | Pitch={pitch_final:+5.1f}° | Roll={roll_final:+5.1f}° | {status_str}")

    raw_env.close()

    full_rate = (full_successes / n_episodes) * 100.0
    mean_tot_t = float(np.mean(total_times)) if total_times else 0.0

    return {
        "mode": mode,
        "n_episodes": n_episodes,
        "full_rate": full_rate,
        "mean_total_time": mean_tot_t,
        "mean_height": float(np.mean(final_heights)),
        "mean_pitch_deg": float(np.mean(final_pitches)),
        "mean_roll_deg": float(np.mean(final_rolls)),
        "mean_return": float(np.mean(returns)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AiNex Standup Policy (Continuous Residual RL)")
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
        default=["prone", "supine", "lateral_left", "lateral_right", "crouch"],
        help="Fall modes to evaluate",
    )
    parser.add_argument("--no-dr", action="store_true", help="Disable Domain Randomization during evaluation")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic actions instead of deterministic")
    args = parser.parse_args()

    model_path = Path(args.model)
    norm_path = Path(args.vec_norm)

    if not model_path.is_file():
        print(f"[ERROR] Model file not found: {model_path}")
        sys.exit(1)

    print("=" * 72)
    print("  AINEX HUMANOID RESIDUAL RL STANDUP BENCHMARK EVALUATION")
    print("=" * 72)
    print(f"Modelo:       {model_path}")
    print(f"Normalizador: {norm_path}")
    print(f"Modo acción:  {'Estocástico' if args.stochastic else 'Determinista'}")
    print(f"Domain Rand.: {'Desactivado' if args.no_dr else 'Activado (masa/CoM/fricción)'}")

    loaded_model = PPO.load(str(model_path), device="cpu")
    results = []
    for mode in args.modes:
        res = evaluate_mode(
            model=loaded_model,
            vec_norm_file=norm_path,
            mode=mode,
            n_episodes=args.episodes,
            deterministic=not args.stochastic,
            enable_dr=not args.no_dr,
        )
        results.append(res)

    print("\n" + "=" * 75)
    print("  RESUMEN FINAL DE RECUPERACIÓN DE CAÍDAS (RESIDUAL RL CONTINUO)")
    print("=" * 75)
    print(f"{'Modo':<15} | {'Éxito Standup %':<15} | {'T_Medio':<10} | {'Altura Z':<9} | {'Pitch Final':<11} | {'Roll Final'}")
    print("-" * 75)
    for r in results:
        t_tot_str = f"{r['mean_total_time']:.2f}s" if r['mean_total_time'] > 0 else "N/A"
        print(f"{r['mode']:<15} | {r['full_rate']:13.1f} % | {t_tot_str:<10} | {r['mean_height']:7.3f} m | {r['mean_pitch_deg']:+9.1f}° | {r['mean_roll_deg']:+8.1f}°")
    print("=" * 75)


if __name__ == "__main__":
    main()
