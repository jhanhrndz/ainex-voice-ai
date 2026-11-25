"""
Tests for Task 2 / Humanoid Standup: AiNexStandupEnv Custom Gymnasium Environment.
"""
from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_simulation.rl.standup.env import AiNexStandupEnv


@pytest.fixture
def standup_env() -> AiNexStandupEnv:
    env = AiNexStandupEnv(initial_fall_mode="prone")
    yield env
    env.close()


def test_standup_gymnasium_compliance(standup_env: AiNexStandupEnv):
    """Certify Gymnasium compliance for AiNexStandupEnv via check_env."""
    check_env(standup_env.unwrapped)


def test_standup_spaces(standup_env: AiNexStandupEnv):
    """Verify action space is Box(20,) and observation space is Box(53,)."""
    assert standup_env.action_space.shape == (20,)
    assert standup_env.action_space.dtype == np.float32
    assert standup_env.observation_space.shape == (53,)
    assert standup_env.observation_space.dtype == np.float32


def test_standup_reset_prone_supine_crouch():
    """Verify reset correctly initializes prone, supine, and crouch fall orientations."""
    env_prone = AiNexStandupEnv(initial_fall_mode="prone")
    obs_p, info_p = env_prone.reset(seed=123)
    assert info_p["fall_mode"] == "prone"
    assert obs_p.shape == (53,)
    # Pitch should be positive (lying face down ~ +65 deg)
    assert float(obs_p[1]) > 0.5
    env_prone.close()

    env_supine = AiNexStandupEnv(initial_fall_mode="supine")
    obs_s, info_s = env_supine.reset(seed=234)
    assert info_s["fall_mode"] == "supine"
    assert obs_s.shape == (53,)
    # Pitch should be negative (lying face up ~ -85 deg)
    assert float(obs_s[1]) < -0.5
    env_supine.close()

    env_crouch = AiNexStandupEnv(initial_fall_mode="crouch")
    obs_c, info_c = env_crouch.reset(seed=456)
    assert info_c["fall_mode"] == "crouch"
    assert obs_c.shape == (53,)
    # Pitch in crouch is low (~13 deg)
    assert abs(float(obs_c[1])) < 0.5
    env_crouch.close()


def test_standup_step_execution(standup_env: AiNexStandupEnv):
    """Verify stepping with valid actions produces expected observations and rewards."""
    standup_env.reset(seed=42)
    zero_action = np.zeros(20, dtype=np.float32)
    obs, reward, terminated, truncated, info = standup_env.step(zero_action)

    assert obs.shape == (53,)
    assert isinstance(reward, float)
    assert not terminated
    assert not truncated
    assert "torso_height" in info
    assert "pitch_deg" in info
    assert "roll_deg" in info
    assert "is_standing" in info


def test_standup_obs_contains_sim_time(standup_env: AiNexStandupEnv):
    """Verify last obs dimension is normalised sim_time in [0, 1]."""
    standup_env.reset(seed=99)
    obs_reset = standup_env._get_obs()
    # After reset, step_count=0 so sim_time_norm should be ~0
    assert 0.0 <= float(obs_reset[-1]) <= 0.01

    # After 100 steps: sim_time = 100*0.02 = 2.0s, norm = 2.0/8.0 = 0.25
    for _ in range(100):
        standup_env.step(np.zeros(20, dtype=np.float32))
    obs_mid = standup_env._get_obs()
    assert 0.20 <= float(obs_mid[-1]) <= 0.30


def test_standup_random_mode_and_facade():
    """Verify facade import and random fall mode distribution."""
    from rl_simulation.rl.ainex_standup_env import AiNexStandupEnv as FacadeStandupEnv

    env = FacadeStandupEnv(initial_fall_mode="random")
    modes = set()
    for s in range(10):
        _, info = env.reset(seed=s)
        modes.add(info["fall_mode"])
    assert "prone" in modes or "supine" in modes
    env.close()
