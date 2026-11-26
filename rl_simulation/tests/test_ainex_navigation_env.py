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

from rl_simulation.rl.navigation.env import AiNexNavigationEnv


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

    # Goal is placed between 0.8m and 2.0m away
    assert 0.75 <= dist_goal <= 2.10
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


def test_gait_manager_integration(nav_env: AiNexNavigationEnv):
    """Verify low-level SimulatedGaitManager keeps robot upright during forward walking."""
    nav_env.reset(seed=101)
    action = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # Full forward, straight
    for _ in range(15):  # 1.5 seconds
        obs, reward, terminated, truncated, info = nav_env.step(action)
        if terminated:
            break
    assert not info["has_fallen"], f"Robot fell during gait walking (Z={info['torso_height']:.3f}m)"
    assert info["torso_height"] > 0.175


def test_domain_randomization():
    """Verify mass, CoM, and friction vary across resets when DR is enabled."""
    env = AiNexNavigationEnv(enable_domain_randomization=True)
    masses = []
    coms = []
    frictions = []
    for seed in range(5):
        env.reset(seed=300 + seed)
        masses.append(float(env.model.body_mass[env.base_link_id]))
        coms.append(env.model.body_ipos[env.base_link_id].copy())
        frictions.append(float(env.model.geom_friction[env.floor_geom_id, 0]))
    env.close()

    assert len(set(masses)) > 1
    assert not np.allclose(coms[0], coms[1])
    assert len(set(frictions)) > 1


def test_turning_command():
    """Verify positive yaw command turns the robot left (positive yaw change) in direct command mode."""
    env = AiNexNavigationEnv(use_residual_prior=False)
    env.reset(seed=404)
    action_left = np.array([0.5, 0.0, 1.0], dtype=np.float32)
    for _ in range(10):
        obs, _, terminated, _, _ = env.step(action_left)
        if terminated:
            break
    qw, qx, qy, qz = env.data.qpos[3:7]
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    env.close()
    assert yaw > 0.02, f"Expected positive yaw turn left, got {math.degrees(yaw):.2f} deg"


def test_residual_vfh_prior_avoids_obstacle(nav_env: AiNexNavigationEnv):
    """Verify sensor-only VFH prior steers away from an obstacle directly ahead."""
    import mujoco

    nav_env.reset(seed=88)
    for mocap_id in nav_env.obstacle_mocap_ids.values():
        nav_env.data.mocap_pos[mocap_id] = [5.0, 5.0, 0.0]
    # Place box slightly right of center ahead and target straight ahead
    nav_env.data.mocap_pos[nav_env.obstacle_mocap_ids["obs_box"]] = [0.45, -0.05, 0.07]
    nav_env.data.mocap_pos[nav_env.target_mocap_id] = [1.80, 0.0, 0.10]
    nav_env.target_pos = np.array([1.80, 0.0, 0.10], dtype=np.float32)
    mujoco.mj_forward(nav_env.model, nav_env.data)

    obs = nav_env._get_obs()
    prior_cmd = nav_env._compute_vfh_prior(obs)
    assert prior_cmd.shape == (3,)
    assert abs(float(prior_cmd[2])) > 0.2, f"VFH prior should steer away from frontal box, got {prior_cmd}"


def test_lidar_ignores_nav_target_marker(nav_env: AiNexNavigationEnv):
    """Verify visual nav_target sphere does not trigger false LiDAR obstacle detections."""
    import mujoco

    nav_env.reset(seed=77)
    # Move all physical obstacles far away, place visual goal sphere directly ahead at 0.30m
    for mocap_id in nav_env.obstacle_mocap_ids.values():
        nav_env.data.mocap_pos[mocap_id] = [5.0, 5.0, 0.0]
    nav_env.data.mocap_pos[nav_env.target_mocap_id] = [0.30, 0.0, 0.10]
    mujoco.mj_forward(nav_env.model, nav_env.data)

    obs = nav_env._get_obs()
    min_lidar_dist = float(np.min(obs[0:16]) * nav_env.max_lidar_range)
    assert min_lidar_dist > 1.5, f"LiDAR falsely detected nav_target marker at {min_lidar_dist:.2f}m"


def test_explore_sim2real_mode_compliance_and_real_sensors():
    """Verify explore_sim2real mode uses strictly 22D real sensors (head_cam + IMU + prev_action) and passes check_env."""
    env = AiNexNavigationEnv(task_mode="explore_sim2real", enable_domain_randomization=True)
    try:
        assert env.observation_space.shape == (22,)
        assert env.action_space.shape == (3,)
        check_env(env.unwrapped)

        obs, info = env.reset(seed=99)
        assert obs.shape == (22,)
        assert np.all(obs[0:16] >= 0.0) and np.all(obs[0:16] <= 1.0)
        # Head tilt must be tilted slightly downward for floor/shoe visibility (pulse 430)
        assert env.natural_arm_base_pulses[24] == 430

        obs2, reward, terminated, truncated, info2 = env.step(np.zeros(3, dtype=np.float32))
        assert obs2.shape == (22,)
        assert isinstance(reward, float)
        assert "path_length" in info2
    finally:
        env.close()


def test_goal_spawn_never_inside_chair_or_table():
    """Verify nav_target stays clear of obstacles across 40 randomized resets."""
    env = AiNexNavigationEnv(task_mode="goal", enable_domain_randomization=False)
    try:
        for s in range(40):
            env.reset(seed=1000 + s)
            tx, ty = float(env.target_pos[0]), float(env.target_pos[1])
            cx, cy = env.data.mocap_pos[env.obstacle_mocap_ids["obs_chair"]][:2]
            assert math.hypot(tx - cx, ty - cy) > 0.35, f"Goal spawned under chair at seed {1000+s}"
    finally:
        env.close()
