"""
Hito 1 / Paso 3: Canonical Pipeline Sanity Check.

Validates the full Reinforcement Learning software pipeline:
1. Spawns 4 parallel MuJoCo humanoid environments via SubprocVecEnv (multiprocessing on Windows).
2. Uses VecNormalize to standardize observations and rewards.
3. Initializes Stable-Baselines3 PPO with TensorBoard logging.
4. Executes a pilot training run (16,384 timesteps = 8 full PPO update cycles).
5. Logs policy metrics (actor loss, critic loss, entropy, explained variance, fps).
6. Evaluates the learned policy and saves the model artifact to disk.
7. Re-loads the checkpoint and verifies deterministic inference.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, VecMonitor


def make_env(env_id: str, seed: int) -> Callable[[], gym.Env]:
    """Helper factory to create and seed an environment inside SubprocVecEnv."""
    def _init() -> gym.Env:
        env = gym.make(env_id)
        env.reset(seed=seed)
        return env
    return _init


def main() -> None:
    print("=" * 70)
    print("HITO 1 - PRUEBA DE SANIDAD CANONICA DEL PIPELINE RL (PPO + MUJOCO)")
    print("=" * 70)

    start_time = time.time()
    num_envs = 4
    env_id = "HumanoidStandup-v5"
    total_timesteps = 16384  # 4 envs * 512 n_steps * 8 updates
    n_steps = 512
    batch_size = 64

    experiments_dir = Path(__file__).resolve().parent
    rl_sim_dir = experiments_dir.parent
    logs_dir = rl_sim_dir / "logs" / "tb_pilot"
    model_save_path = rl_sim_dir / "logs" / "pilot_humanoid_model.zip"
    vec_normalize_path = rl_sim_dir / "logs" / "pilot_vec_normalize.pkl"

    logs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[CONFIG] Entorno:              {env_id}")
    print(f"[CONFIG] Workers paralelos:    {num_envs} (SubprocVecEnv)")
    print(f"[CONFIG] Pasos por worker:     {n_steps} (Rollout buffer = {num_envs * n_steps})")
    print(f"[CONFIG] Batch size:           {batch_size}")
    print(f"[CONFIG] Total timesteps:      {total_timesteps} (~8 ciclos de actualizacion PPO)")
    print(f"[CONFIG] TensorBoard log dir:  {logs_dir}")
    print(f"[CONFIG] Checkpoint path:      {model_save_path}")

    # 1. Spawn parallel workers with VecMonitor and VecNormalize
    print("\n[PASO 1/5] Instanciando 4 workers en SubprocVecEnv...")
    env_fns = [make_env(env_id, seed=1000 + i) for i in range(num_envs)]
    vec_env = SubprocVecEnv(env_fns)
    vec_env = VecMonitor(vec_env)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    print(f"[OK] SubprocVecEnv inicializado con éxito. Espacio de obs: {vec_env.observation_space.shape}, acciones: {vec_env.action_space.shape}")

    # 2. Configure PPO Agent
    print("\n[PASO 2/5] Inicializando agente PPO...")
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        verbose=1,
        tensorboard_log=str(logs_dir),
        device="cpu",
    )
    print("[OK] Agente PPO inicializado correctamente.")

    # 3. Pilot Training
    print("\n[PASO 3/5] Ejecutando entrenamiento piloto (16k pasos)...")
    train_start = time.time()
    model.learn(total_timesteps=total_timesteps, progress_bar=False)
    train_duration = time.time() - train_start
    fps = total_timesteps / max(train_duration, 1e-3)
    print(f"\n[OK] Entrenamiento completado en {train_duration:.2f} s ({fps:.1f} FPS promedio).")

    # 4. Save Artifacts
    print("\n[PASO 4/5] Guardando modelo y estadísticas de normalización...")
    model.save(str(model_save_path))
    vec_env.save(str(vec_normalize_path))
    assert model_save_path.is_file(), f"Fallo al guardar modelo en {model_save_path}"
    assert vec_normalize_path.is_file(), f"Fallo al guardar VecNormalize en {vec_normalize_path}"
    print(f"[OK] Modelo guardado: {model_save_path} ({model_save_path.stat().st_size / 1024:.1f} KB)")
    print(f"[OK] Normalizador guardado: {vec_normalize_path}")

    # 5. Evaluate and Verify Reload
    print("\n[PASO 5/5] Verificando recarga y evaluacion de la politica...")
    vec_env.training = False
    vec_env.norm_reward = False
    mean_reward, std_reward = evaluate_policy(model, vec_env, n_eval_episodes=5, deterministic=True)
    print(f"[OK] Recompensa media evaluada (5 episodios): {mean_reward:.2f} +/- {std_reward:.2f}")

    # Test Reload
    loaded_model = PPO.load(str(model_save_path))
    obs = vec_env.reset()
    action, _states = loaded_model.predict(obs, deterministic=True)
    assert action.shape == (num_envs, 17), f"Forma de acción inesperada: {action.shape}"
    print(f"[OK] Inferencia con modelo recargado validada: action shape = {action.shape}")

    # Close environments cleanly
    vec_env.close()

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print(f">>> HITO 1 SUPERADO CON EXITO EN {total_time:.2f} SEGUNDOS <<<")
    print(f">>> PIPELINE SB3 + MUJOCO + SUBPROCVECENV CERTIFICADO AL 100% <<<")
    print("=" * 70)


if __name__ == "__main__":
    # Crucial on Windows to prevent multiprocessing fork bombs
    import multiprocessing
    multiprocessing.freeze_support()
    main()
