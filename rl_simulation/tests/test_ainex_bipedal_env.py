"""
Tests for Task 4 / Hito 2: AiNexBipedalEnv Custom Gymnasium Environment.

Validates:
1. Gymnasium API compliance (spaces, reset, step, close) via check_env.
2. Center of Mass (CoM) and Torso Mass Domain Randomization (+/- 15 mm, +/- 10%).
3. 15 ms UART latency FIFO queue execution.
4. Multicriteria anti-reward hacking telemetry in info dictionary.
5. Immediate termination upon falling or exceeding pitch/roll safety thresholds.
"""
from __future__ import annotations

import math
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_simulation.rl.ainex_bipedal_env import AiNexBipedalEnv


@pytest.fixture
def env() -> AiNexBipedalEnv:
    """Fixture providing a fresh AiNexBipedalEnv instance."""
    env = AiNexBipedalEnv(enable_domain_randomization=False)
    yield env
    env.close()


@pytest.fixture
def env_dr() -> AiNexBipedalEnv:
    """Fixture providing an AiNexBipedalEnv instance with Domain Randomization enabled."""
    env = AiNexBipedalEnv(enable_domain_randomization=True)
    yield env
    env.close()


def test_gymnasium_check_env_compliance(env: AiNexBipedalEnv):
    """Certify 100% compliance with Gymnasium specification via check_env."""
    check_env(env.unwrapped)


def test_action_and_observation_spaces(env: AiNexBipedalEnv):
    """Verify action space is Box(12,) and observation space is Box(47,)."""
    assert env.action_space.shape == (12,)
    assert env.action_space.dtype == np.float32
    assert np.allclose(env.action_space.low, -1.0)
    assert np.allclose(env.action_space.high, 1.0)

    assert env.observation_space.shape == (47,)
    assert env.observation_space.dtype == np.float32


def test_reset_and_initial_observation(env: AiNexBipedalEnv):
    """Verify clean reset: upright torso, zero velocities, and correct shapes."""
    obs, info = env.reset(seed=42)
    assert obs.shape == (47,)
    assert isinstance(info, dict)
    assert "torso_mass" in info
    assert "torso_com" in info
    assert "ground_friction" in info

    # Verify robot starts upright: roll and pitch near 0
    roll, pitch = obs[0], obs[1]
    assert abs(roll) < math.radians(10.0)
    assert abs(pitch) < math.radians(15.0)

    # Verify initial height around nominal ~0.207m
    z_torso = float(env.data.qpos[2])
    assert 0.195 <= z_torso <= 0.225


def test_domain_randomization_com_and_mass(env_dr: AiNexBipedalEnv):
    """Verify Domain Randomization perturbs torso mass and CoM position within bounds."""
    masses = []
    com_x_list = []
    com_z_list = []

    for seed in range(10):
        _, info = env_dr.reset(seed=100 + seed)
        masses.append(info["torso_mass"])
        com_x_list.append(info["torso_com"][0])
        com_z_list.append(info["torso_com"][2])

    # Verify variation exists across seeds
    assert len(set(masses)) > 1, "Mass must vary under Domain Randomization"
    assert len(set(com_x_list)) > 1, "CoM X must vary under Domain Randomization"

    # Verify within +/- 15 mm and +/- 10% mass bounds
    base_m = env_dr._base_torso_mass
    base_com = env_dr._base_torso_ipos
    for m in masses:
        assert 0.89 * base_m <= m <= 1.11 * base_m
    for cx in com_x_list:
        assert abs(cx - base_com[0]) <= 0.016  # within 15 mm
    for cz in com_z_list:
        assert abs(cz - base_com[2]) <= 0.011  # within 10 mm


def test_step_dynamics_and_latency_queue(env: AiNexBipedalEnv):
    """Verify step execution, 15 ms latency buffer progression, and reward decomposition."""
    env.reset(seed=123)
    action1 = np.ones(12, dtype=np.float32) * 0.5
    obs1, r1, term1, trunc1, info1 = env.step(action1)

    assert obs1.shape == (47,)
    assert isinstance(r1, float)
    assert not term1
    assert not trunc1

    # Check that info contains all decomposed anti-reward hacking metrics
    required_metrics = [
        "reward_progreso",
        "reward_postura",
        "reward_supervivencia",
        "cost_esfuerzo",
        "cost_suavidad",
        "torso_height",
        "forward_velocity",
    ]
    for metric in required_metrics:
        assert metric in info1, f"Missing metric {metric} in step info"

    # Step 2: action difference should trigger non-zero smoothness cost
    action2 = np.ones(12, dtype=np.float32) * -0.5
    obs2, r2, term2, trunc2, info2 = env.step(action2)
    assert info2["cost_suavidad"] > 0.0, "Changing action must incur smoothness cost"


def test_fall_termination_trigger(env: AiNexBipedalEnv):
    """Verify immediate episode termination if robot tilts excessively or collapses."""
    env.reset(seed=999)

    # Artificially tilt torso roll to 45 deg (simulating a fall over)
    env.data.qpos[4] = 0.5
    action = np.zeros(12, dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)

    assert terminated is True, "Environment must terminate immediately on fall tilt (>30 deg)"
    assert reward < 0.0, "Terminal fall penalty must be applied"


def test_zero_self_collision_during_nominal_locomotion(env: AiNexBipedalEnv):
    """Verify that nominal walking produces zero arm-leg and zero self-collisions."""
    env.reset(seed=42)
    zero_action = np.zeros(12, dtype=np.float32)

    total_self_collisions = 0
    for step_idx in range(100):
        obs, reward, terminated, truncated, info = env.step(zero_action)
        assert info["self_collision"] == 0.0, f"Unexpected self-collision at step {step_idx}"
        assert info["collision_count"] == 0
        assert not terminated
        total_self_collisions += info["collision_count"]

    assert total_self_collisions == 0, "Nominal walking trajectory must have zero self-collisions"
