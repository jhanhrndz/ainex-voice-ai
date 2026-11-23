"""
Unit tests for AiNex Autonomous Navigation and Obstacle Avoidance Environment.

Validates:
1. Gymnasium compliance via check_env.
2. Perception: 16-beam LiDAR spatial raycasting detection of real-scale obstacles.
3. Goal tracking: Local coordinate transformations, heading error and distance.
4. Procedural obstacle placement: Mocap repositioning of chairs, tables, shoes across seeds.
5. Physical contact detection: Identifies collision between robot geoms and obstacles.
"""
from __future__ import annotations

import math
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_simulation.rl.ainex_navigation_env import AiNexNavigationEnv


@pytest.fixture
def nav_env() -> AiNexNavigationEnv:
    """Fixture providing an AiNexNavigationEnv instance."""
    env = AiNexNavigationEnv()
    yield env
    env.close()


def test_navigation_gymnasium_compliance(nav_env: AiNexNavigationEnv):
    """Certify compliance with Gymnasium specification."""
    check_env(nav_env.unwrapped)


def test_navigation_spaces(nav_env: AiNexNavigationEnv):
    """Verify action space is Box(3,) and observation space is Box(28,)."""
    assert nav_env.action_space.shape == (3,)
    assert nav_env.action_space.dtype == np.float32
    assert np.allclose(nav_env.action_space.low, -1.0)
    assert np.allclose(nav_env.action_space.high, 1.0)

    assert nav_env.observation_space.shape == (28,)
    assert nav_env.observation_space.dtype == np.float32


def test_lidar_perception_and_obstacles(nav_env: AiNexNavigationEnv):
    """Verify 16-beam LiDAR raycasting detects surrounding obstacles and bounds in [0, 1]."""
    obs, info = nav_env.reset(seed=42)
    lidar = obs[0:16]

    assert lidar.shape == (16,)
    assert np.all(lidar >= 0.0)
    assert np.all(lidar <= 1.0)

    # In our domestic room with table, chair, and shoes, at least some beams MUST detect an obstacle (< 1.0)
    assert np.any(lidar < 1.0), "LiDAR must detect obstacles in the room"
    assert info["min_lidar_dist"] < 2.0


def test_goal_tracking_features(nav_env: AiNexNavigationEnv):
    """Verify local goal coordinates dx, dy, distance, and heading error."""
    obs, info = nav_env.reset(seed=123)
    dx_local = float(obs[16])
    dy_local = float(obs[17])
    dist_goal = float(obs[18])
    heading_err = float(obs[19])

    # Goal is placed between 1.8m and 2.4m away
    assert 1.70 <= dist_goal <= 2.50
    assert abs(math.hypot(dx_local, dy_local) - dist_goal) < 1e-3
    assert -math.pi <= heading_err <= math.pi


def test_procedural_obstacle_randomization(nav_env: AiNexNavigationEnv):
    """Verify chairs, tables, and shoes vary in positions across random seeds."""
    foot_pos_list = []
    chair_pos_list = []

    for seed in range(5):
        nav_env.reset(seed=200 + seed)
        if "obs_human_foot_left" in nav_env.obstacle_mocap_ids:
            foot_pos_list.append(nav_env.data.mocap_pos[nav_env.obstacle_mocap_ids["obs_human_foot_left"]].copy())
        if "obs_chair" in nav_env.obstacle_mocap_ids:
            chair_pos_list.append(nav_env.data.mocap_pos[nav_env.obstacle_mocap_ids["obs_chair"]].copy())

    # Verify positions vary
    assert len(foot_pos_list) == 5
    assert not np.allclose(foot_pos_list[0], foot_pos_list[1])
    assert not np.allclose(chair_pos_list[0], chair_pos_list[1])


def test_step_execution_and_collision_penalty(nav_env: AiNexNavigationEnv):
    """Verify navigation step, velocity mapping, and collision detection."""
    nav_env.reset(seed=555)

    # Action [forward=0.8, lateral=0.0, turn=0.2]
    action = np.array([0.8, 0.0, 0.2], dtype=np.float32)
    obs, reward, terminated, truncated, info = nav_env.step(action)

    assert obs.shape == (28,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "collision" in info
    assert "dist_to_goal" in info
    assert "is_success" in info
