"""
AiNex Autonomous Navigation and Obstacle Avoidance Environment.

Features:
1. Environment: `scene_obstacles.xml` with realistic domestic/lab obstacles at real scale:
   - Sillas (Chairs with 4 thin legs and seat at 0.44m).
   - Mesas (Tables with 4 thick legs and top at 0.72m).
   - Pies / Calzado humano (Human shoes/feet resting on the floor).
   - Cajas de cartón y papeleras cilíndricas.
2. Perception: Fast 16-beam synthetic LiDAR / rangefinder scan (180° FOV) projecting from
   the robot's head/torso forward sensor frame via MuJoCo C spatial raycasting (mj_ray).
3. Goal Navigation: Dynamic procedural targets (nav_target) placed at varying distances and angles.
4. Physical Collisions: Detects contacts between robot geoms and any obstacle geom.
5. Action Space: High-level navigation velocity targets [v_x*, v_y*, w_yaw*].
6. Observation Space: R^28 (16 LiDAR ranges, 4 relative goal features, 2 attitude, 3 velocities, 3 prior actions).
"""
from __future__ import annotations

import collections
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from rl_simulation.core.pulse_adapter import PulseAdapter
from rl_simulation.scripts.validate_twin import align_feet_to_floor


class AiNexNavigationEnv(gym.Env):
    """
    Gymnasium environment for autonomous navigation and obstacle avoidance.
    High-level navigation step runs at 10 Hz (every 50 MuJoCo steps of 0.002s = 0.10s).
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 10,
    }

    def __init__(
        self,
        scene_xml_path: Optional[str] = None,
        max_lidar_range: float = 2.0,
        n_lidar_rays: int = 16,
        max_episode_steps: int = 250,  # 250 steps @ 10 Hz = 25.0 seconds
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.max_lidar_range = float(max_lidar_range)
        self.n_lidar_rays = int(n_lidar_rays)
        self.max_episode_steps = int(max_episode_steps)
        self.render_mode = render_mode

        # 1. Load Obstacle Scene XML
        if scene_xml_path is None:
            rl_dir = Path(__file__).resolve().parent.parent.parent
            scene_xml_path = str(rl_dir / "assets" / "scene_obstacles.xml")

        self.scene_path = Path(scene_xml_path)
        if not self.scene_path.is_file():
            raise FileNotFoundError(f"Obstacle scene XML not found: {self.scene_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)

        # Timing: 500 Hz physics, 10 Hz navigation policy (50 substeps per decision)
        self.dt_sim = float(self.model.opt.timestep)  # 0.002 s
        self.n_substeps = 50
        self.control_dt = self.dt_sim * self.n_substeps  # 0.100 s

        # 2. Kinematic mapping and actuators
        self.adapter = PulseAdapter(profile="hiwonder_urdf_raw")
        self.walk_ready_pulses = self.adapter.get_pose_pulses("walk_ready")

        self.leg_joint_names = [self.adapter.get_target_joint_name(sid) for sid in range(1, 13)]
        self.arm_joint_names = [self.adapter.get_target_joint_name(sid) for sid in range(13, 25)]

        self.leg_qpos_indices = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
             for jn in self.leg_joint_names],
            dtype=np.int32,
        )
        self.arm_qpos_indices = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
             for jn in self.arm_joint_names],
            dtype=np.int32,
        )
        self.leg_actuator_indices = np.arange(12, dtype=np.int32)
        self.arm_actuator_indices = np.arange(12, 24, dtype=np.int32)

        self.nominal_leg_rads = np.array(
            [self.adapter.pulse_to_rad(sid, self.walk_ready_pulses[sid]) for sid in range(1, 13)],
            dtype=np.float32,
        )
        self.nominal_arm_rads = np.array(
            [self.adapter.pulse_to_rad(sid, self.walk_ready_pulses[sid]) for sid in range(13, 25)],
            dtype=np.float32,
        )

        # 3. Base references & IDs
        self.base_link_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.cam_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "camera_site")
        self.target_mocap_id = self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "nav_target")]

        # Mocap obstacle bodies
        self.obstacle_names = [
            "obs_table",
            "obs_chair",
            "obs_human_foot_left",
            "obs_human_foot_right",
            "obs_box",
            "obs_bin",
        ]
        self.obstacle_mocap_ids = {
            name: self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)]
            for name in self.obstacle_names
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) != -1
        }

        # Cache robot geoms and obstacle geoms for fast collision checking
        self.robot_body_ids = {
            i for i in range(self.model.nbody)
            if not self.model.body(i).name.startswith(("obs_", "nav_", "world"))
        }
        self.robot_geom_ids: Set[int] = {
            i for i in range(self.model.ngeom)
            if self.model.geom_bodyid[i] in self.robot_body_ids
        }
        self.obstacle_geom_ids: Set[int] = {
            i for i in range(self.model.ngeom)
            if self.model.geom(i).name.startswith(("geom_table", "geom_chair", "geom_foot", "geom_box", "geom_bin", "wall_"))
        }

        # 4. Spaces Definition
        # Action space: [v_x*, v_y*, w_yaw*] normalized in [-1.0, 1.0]
        # Maps to:
        # v_x   in [0.00, 0.12] m/s (forward walking)
        # v_y   in [-0.04, 0.04] m/s (lateral sidestepping)
        # w_yaw in [-0.50, 0.50] rad/s (turning in place)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )

        # Observation space: 28 dimensions
        # [0:16]  16 LiDAR distance beams in [0, 1] (1.0 = clear path)
        # [16:18] relative target vector [dx_local, dy_local] in meters
        # [18]    distance to target d_target (m)
        # [19]    heading error theta_error to target (rad)
        # [20:22] base roll, pitch (rad)
        # [22:25] linear velocities vx, vy and angular yaw velocity wz (m/s, rad/s)
        # [25:28] previous navigation action [a_{t-1}]
        self.observation_space = spaces.Box(
            low=-50.0,
            high=50.0,
            shape=(16 + 4 + 2 + 3 + 3,),
            dtype=np.float32,
        )

        # Precompute LiDAR ray configurations (Dual-Ring: 8 horizontal + 8 ground scanner)
        # Ring 0: 8 horizontal beams (table/chair legs, walls)
        # Ring 1: 8 downward beams (human shoes, clutter, boxes on floor)
        angles_8 = np.linspace(-math.radians(75.0), math.radians(75.0), 8)
        self.lidar_ray_configs: List[Tuple[float, float]] = []
        for a in angles_8:
            self.lidar_ray_configs.append((float(a), -0.05))  # Horizontal
        for a in angles_8:
            self.lidar_ray_configs.append((float(a), -0.32))  # Downward ground scan

        self._cached_geom_id = np.zeros(1, dtype=np.int32)
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        # Internal state trackers
        self.step_count = 0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.target_pos = np.array([2.0, 0.0, 0.10], dtype=np.float32)
        self.prev_dist_to_goal = 2.0
        self.nominal_pitch = math.radians(9.84)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        # 1. Procedural Obstacle Layout Randomization
        # Randomize human shoes (feet), chair, table, boxes along corridor
        if "obs_human_foot_left" in self.obstacle_mocap_ids and "obs_human_foot_right" in self.obstacle_mocap_ids:
            shoe_x = self.np_random.uniform(0.60, 1.10)
            shoe_y = self.np_random.uniform(-0.25, 0.25)
            self.data.mocap_pos[self.obstacle_mocap_ids["obs_human_foot_left"]] = [shoe_x, shoe_y + 0.12, 0.04]
            self.data.mocap_pos[self.obstacle_mocap_ids["obs_human_foot_right"]] = [shoe_x, shoe_y - 0.12, 0.04]

        if "obs_chair" in self.obstacle_mocap_ids:
            chair_x = self.np_random.uniform(0.80, 1.40)
            chair_y = self.np_random.choice([-0.45, 0.45]) + self.np_random.uniform(-0.1, 0.1)
            self.data.mocap_pos[self.obstacle_mocap_ids["obs_chair"]] = [chair_x, chair_y, 0.0]

        if "obs_table" in self.obstacle_mocap_ids:
            table_x = self.np_random.uniform(1.30, 1.80)
            table_y = self.np_random.uniform(-0.20, 0.20)
            self.data.mocap_pos[self.obstacle_mocap_ids["obs_table"]] = [table_x, table_y, 0.0]

        if "obs_box" in self.obstacle_mocap_ids:
            box_x = self.np_random.uniform(1.00, 1.60)
            box_y = self.np_random.uniform(-0.35, 0.35)
            self.data.mocap_pos[self.obstacle_mocap_ids["obs_box"]] = [box_x, box_y, 0.07]

        # 2. Place Navigation Target (Goal) 1.8m to 2.5m away
        target_dist = self.np_random.uniform(1.80, 2.40)
        target_angle = self.np_random.uniform(-math.radians(35.0), math.radians(35.0))
        self.target_pos = np.array([
            target_dist * math.cos(target_angle),
            target_dist * math.sin(target_angle),
            0.10,
        ], dtype=np.float32)

        if self.target_mocap_id >= 0:
            self.data.mocap_pos[self.target_mocap_id] = self.target_pos

        # 3. Initialize Robot Pose to walk_ready
        self.data.qpos[self.leg_qpos_indices] = self.nominal_leg_rads
        self.data.qpos[self.arm_qpos_indices] = self.nominal_arm_rads
        self.data.qvel[:] = 0.0

        self.data.ctrl[self.leg_actuator_indices] = self.nominal_leg_rads
        self.data.ctrl[self.arm_actuator_indices] = self.nominal_arm_rads

        align_feet_to_floor(self.model, self.data, level_foot_sole=True)
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.prev_action = np.zeros(3, dtype=np.float32)

        # Compute initial distance to goal
        robot_pos = self.data.qpos[0:2]
        self.prev_dist_to_goal = float(np.linalg.norm(self.target_pos[0:2] - robot_pos))

        obs = self._get_obs()
        info = {
            "target_pos": self.target_pos.tolist(),
            "dist_to_goal": self.prev_dist_to_goal,
            "min_lidar_dist": float(np.min(obs[0:16]) * self.max_lidar_range),
            "collision": False,
        }
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # 1. Map High-Level Action to Desired Velocity Commands
        # a[0] -> v_x: forward walking speed in [0.0, 0.10] m/s
        # a[1] -> v_y: lateral speed in [-0.03, 0.03] m/s
        # a[2] -> w_yaw: turning angular velocity in [-0.4, 0.4] rad/s
        v_x_target = float((action[0] + 1.0) * 0.5 * 0.10)
        v_y_target = float(action[1] * 0.03)
        w_yaw_target = float(action[2] * 0.40)

        # 2. Step Physics with Low-Level Kinematic Stepping (50 substeps of 0.002s = 0.10s)
        # Apply rhythmic foot sagittal / lateral displacement modulated by velocity commands
        t_phase = self.step_count * 0.10 * (2.0 * math.pi * 1.5)  # 1.5 Hz stepping cadence
        sin_phase = math.sin(t_phase)
        cos_phase = math.cos(t_phase)

        # Modulate hip and ankle pitch/roll to produce coordinated stepping
        # Left leg and right leg antiphase stepping
        delta_q = np.zeros(12, dtype=np.float32)
        stride_scale = min(1.0, max(0.1, v_x_target / 0.08))
        delta_q[2] = +0.15 * sin_phase * stride_scale  # l_ank_pitch
        delta_q[3] = -0.15 * sin_phase * stride_scale  # r_ank_pitch
        delta_q[4] = +0.22 * max(0.0, sin_phase) * stride_scale  # l_knee
        delta_q[5] = +0.22 * max(0.0, -sin_phase) * stride_scale  # r_knee
        delta_q[6] = -0.15 * sin_phase * stride_scale  # l_hip_pitch
        delta_q[7] = +0.15 * sin_phase * stride_scale  # r_hip_pitch

        # Lateral sway for weight transfer (hip roll and ankle roll)
        sway = 0.05 * cos_phase
        delta_q[0] += sway   # l_ank_roll
        delta_q[1] += sway   # r_ank_roll
        delta_q[8] += sway   # l_hip_roll
        delta_q[9] += sway   # r_hip_roll

        # Yaw turning differential
        delta_q[10] += w_yaw_target * 0.15  # l_hip_yaw
        delta_q[11] += w_yaw_target * 0.15  # r_hip_yaw

        target_ctrl = self.nominal_leg_rads + delta_q
        self.data.ctrl[self.leg_actuator_indices] = target_ctrl

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        # 3. Read Observations & State
        obs = self._get_obs()
        lidar_ranges = obs[0:16] * self.max_lidar_range
        min_lidar = float(np.min(lidar_ranges))

        robot_pos = self.data.qpos[0:2]
        curr_dist_to_goal = float(np.linalg.norm(self.target_pos[0:2] - robot_pos))
        heading_error = float(obs[19])
        z_torso = float(self.data.qpos[2])
        roll, pitch = float(obs[20]), float(obs[21])
        pitch_diff = pitch - self.nominal_pitch

        # 4. Check Physical Collisions with Obstacles
        has_collided = self._check_obstacle_collision()

        # 5. Reward Function for Autonomous Navigation and Avoidance
        # A. Progress towards goal (meters reduced)
        r_progress = 10.0 * (self.prev_dist_to_goal - curr_dist_to_goal)

        # B. Heading alignment towards goal
        r_heading = 0.20 * math.cos(heading_error)

        # C. Clearance bonus / Obstacle Proximity Cost
        c_proximity = 0.0
        if min_lidar < 0.25:
            c_proximity = float((0.25 - min_lidar) * 2.0)

        # D. Collision Penalty
        r_collision = -5.0 if has_collided else 0.0

        # E. Goal Reached Bonus (within 20 cm of target)
        goal_reached = bool(curr_dist_to_goal < 0.20)
        r_goal = +10.0 if goal_reached else 0.0

        # F. Posture Stability (penalize tilting or falling)
        r_stability = -0.5 * (abs(roll) + abs(pitch_diff))

        reward = float(r_progress + r_heading + r_collision + r_goal - c_proximity + r_stability)
        self.prev_dist_to_goal = curr_dist_to_goal
        self.prev_action = np.copy(action)

        # 6. Termination Conditions
        has_fallen = bool(z_torso < 0.16 or abs(pitch_diff) > math.radians(35.0) or abs(roll) > math.radians(30.0))
        terminated = bool(has_fallen or has_collided or goal_reached)
        if has_fallen:
            reward -= 5.0

        truncated = bool(self.step_count >= self.max_episode_steps)

        info = {
            "dist_to_goal": curr_dist_to_goal,
            "min_lidar_dist": min_lidar,
            "collision": has_collided,
            "goal_reached": goal_reached,
            "has_fallen": has_fallen,
            "reward_progress": float(r_progress),
            "reward_heading": float(r_heading),
            "is_success": goal_reached,
        }

        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        """Computes the 28-dimensional navigation observation vector."""
        # 1. 16 LiDAR distance beams using MuJoCo spatial raycasting
        cam_pos = self.data.site_xpos[self.cam_site_id]
        robot_x = float(self.data.qpos[0])
        robot_y = float(self.data.qpos[1])

        # Current robot yaw from freejoint quaternion qpos[3:7] = [w, x, y, z]
        qw, qx, qy, qz = self.data.qpos[3], self.data.qpos[4], self.data.qpos[5], self.data.qpos[6]
        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        lidar_readings = np.zeros(self.n_lidar_rays, dtype=np.float32)
        for i, (rel_angle, pitch_slope) in enumerate(self.lidar_ray_configs):
            ray_yaw = yaw + rel_angle
            ray_dir = np.array([math.cos(ray_yaw), math.sin(ray_yaw), pitch_slope], dtype=np.float64)
            ray_dir /= np.linalg.norm(ray_dir)

            start_pt = cam_pos + 0.05 * ray_dir
            dist = mujoco.mj_ray(self.model, self.data, start_pt, ray_dir, None, 1, -1, self._cached_geom_id)

            # Skip self-hits on robot body
            hit_geom = self._cached_geom_id[0]
            while hit_geom in self.robot_geom_ids and dist >= 0:
                start_pt = start_pt + (dist + 0.01) * ray_dir
                dist = mujoco.mj_ray(self.model, self.data, start_pt, ray_dir, None, 1, -1, self._cached_geom_id)
                hit_geom = self._cached_geom_id[0]

            # If hit was the flat floor beyond 1.5m or no hit, consider clear
            if dist < 0 or dist > self.max_lidar_range or hit_geom == self.floor_geom_id:
                lidar_readings[i] = 1.0  # Clear path (max range normalized)
            else:
                lidar_readings[i] = float(dist / self.max_lidar_range)

        # 2. Relative Goal Vector in Local Coordinates
        dx_world = self.target_pos[0] - robot_x
        dy_world = self.target_pos[1] - robot_y
        dist_to_goal = math.hypot(dx_world, dy_world)

        # Transform world delta to robot local coordinate frame
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        dx_local = cos_yaw * dx_world + sin_yaw * dy_world
        dy_local = -sin_yaw * dx_world + cos_yaw * dy_world

        # Heading error relative to robot's front axis
        target_heading_world = math.atan2(dy_world, dx_world)
        heading_error = target_heading_world - yaw
        # Wrap to [-pi, pi]
        heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))

        # 3. Attitude & Velocities
        # Extract roll and pitch from freejoint quaternion
        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (qw * qy - qz * qx)
        pitch = math.asin(np.clip(sinp, -1.0, 1.0))

        vx = float(self.data.qvel[0])
        vy = float(self.data.qvel[1])
        wz = float(self.data.qvel[5])

        obs = np.concatenate([
            lidar_readings,                                # [0:16]
            np.array([dx_local, dy_local], dtype=np.float32),  # [16:18]
            np.array([dist_to_goal], dtype=np.float32),    # [18]
            np.array([heading_error], dtype=np.float32),   # [19]
            np.array([roll, pitch], dtype=np.float32),     # [20:22]
            np.array([vx, vy, wz], dtype=np.float32),      # [22:25]
            self.prev_action,                              # [25:28]
        ], dtype=np.float32)

        return obs

    def _check_obstacle_collision(self) -> bool:
        """Inspects MuJoCo contact array to detect collisions between robot and any obstacle."""
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2

            # Check if one geom belongs to robot and the other belongs to obstacles/walls
            if (g1 in self.robot_geom_ids and g2 in self.obstacle_geom_ids) or \
               (g2 in self.robot_geom_ids and g1 in self.obstacle_geom_ids):
                return True

        return False
