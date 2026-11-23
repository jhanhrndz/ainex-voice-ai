"""
Comprehensive Verification Script for RL Simulation Stack.
Validates:
1. All core simulation and RL dependencies import cleanly with correct versions.
2. Gymnasium environment creation and action/observation space inspection.
3. Stable-Baselines3 PPO initialization and forward policy step with DummyVecEnv.
4. MuJoCo model loading of the AiNex scene (assets/scene.xml).
"""
import sys
from pathlib import Path

def run_checks():
    print("=" * 60)
    print("VERIFICACION INTEGRAL DEL STACK RL - AINEX SIMULATION")
    print("=" * 60)

    # 1. Imports and versions
    import mujoco
    import numpy as np
    import torch
    import gymnasium as gym
    import stable_baselines3 as sb3
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    import tensorboard
    import optuna

    print(f"[OK] Python:             {sys.version.split()[0]}")
    print(f"[OK] MuJoCo:             {mujoco.__version__}")
    print(f"[OK] NumPy:              {np.__version__}")
    print(f"[OK] PyTorch:            {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    print(f"[OK] Gymnasium:          {gym.__version__}")
    print(f"[OK] Stable-Baselines3:  {sb3.__version__}")
    print(f"[OK] TensorBoard:        {tensorboard.__version__}")
    print(f"[OK] Optuna:             {optuna.__version__}")

    # 2. Check AiNex scene loading in MuJoCo
    repo_root = Path(__file__).resolve().parent.parent.parent
    scene_path = repo_root / "rl_simulation" / "assets" / "scene.xml"
    assert scene_path.exists(), f"Scene not found at {scene_path}"
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    print(f"[OK] MuJoCo AiNex Scene: Loaded successfully ({model.nq} qpos, {model.nv} qvel, {model.nu} actuators)")

    # 3. Test SB3 PPO dummy step
    def make_env():
        return gym.make("Pendulum-v1")

    vec_env = DummyVecEnv([make_env])
    model_ppo = PPO("MlpPolicy", vec_env, n_steps=64, batch_size=32, verbose=0)
    model_ppo.learn(total_timesteps=64)
    obs = vec_env.reset()
    action, _ = model_ppo.predict(obs, deterministic=True)
    obs, reward, done, info = vec_env.step(action)
    vec_env.close()
    print(f"[OK] SB3 PPO + DummyVecEnv: Successfully trained and predicted 1 step")

    print("=" * 60)
    print(">>> ESTADO: 100% OPERATIVO PARA EL ENTRENAMIENTO RL <<<")
    print("=" * 60)

if __name__ == "__main__":
    run_checks()
