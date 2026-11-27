"""
AiNex Autonomous Navigation and Obstacle Avoidance Environment (Hierarchical RL).

Architecture:
1. High-Level Navigation Policy (10 Hz, dt = 0.10s):
   - Perception: 96-ray Dual-Ring Sector-Min synthetic LiDAR (48 head-level + 48 ankle-level
     at Z=0.06m across [-105°, +105°], min-pooled into 16 sectors) via MuJoCo raycasting.
   - Action Space: [v_x*, v_y*, w_yaw*] normalized in [-1.0, 1.0].
   - Observation Space: R^28 (16 LiDAR ranges, 4 relative goal features, 2 attitude,
     3 velocities, 3 prior actions).
2. Low-Level Bipedal Locomotion Layer (50 Hz, dt = 0.02s -> 5 sub-steps per nav decision):
   - Driven by calibrated `SimulatedGaitManager` (`nelson_empirical` profile) with
     natural anti-phase arm swing and frontal weight transfer.
   - Modulates stride amplitude, lateral sidestepping, and hip yaw turning smoothly
     from high-level velocity commands.
3. Domain Randomization (Sim-to-Real):
   - Torso mass (+/- 10%), CoM offset (+/- 12mm X, +/- 8mm Z), floor friction (+/- 20%).
   - Procedural obstacle layout randomization (table, chair, human shoes, box).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from rl_simulation.bridge.simulated_gait import SimulatedGaitManager
from rl_simulation.core.pulse_adapter import PulseAdapter
from rl_simulation.scripts.validate_twin import align_feet_to_floor


class AiNexNavigationEnv(gym.Env):
    """
    Gymnasium environment for hierarchical autonomous navigation and obstacle avoidance.
    High-level navigation runs at 10 Hz; low-level gait control runs at 50 Hz over 500 Hz physics.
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
        max_episode_steps: int = 450,  # 450 steps @ 10 Hz = 45.0 seconds
        enable_domain_randomization: bool = True,
        use_residual_prior: bool = True,
        residual_scale: float = 0.60,
        task_mode: str = "goal",  # "goal" | "explore_sim2real"
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        if task_mode not in ("goal", "explore_sim2real"):
            raise ValueError(f"Unsupported task_mode '{task_mode}'. Choose 'goal' or 'explore_sim2real'.")

        self.max_lidar_range = float(max_lidar_range)
        self.n_lidar_rays = int(n_lidar_rays)
        self.task_mode = str(task_mode)
        self.max_episode_steps = int(300 if (task_mode == "explore_sim2real" and max_episode_steps == 450) else max_episode_steps)
        self.enable_domain_randomization = bool(enable_domain_randomization)
        self.use_residual_prior = bool(use_residual_prior)
        self.residual_scale = float(residual_scale)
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

        # Timing: 500 Hz physics, 50 Hz locomotion (10 physics steps), 10 Hz navigation (5 loco steps)
        self.dt_sim = float(self.model.opt.timestep)  # 0.002 s
        self.n_physics_substeps = 10
        self.loco_dt = self.dt_sim * self.n_physics_substeps  # 0.020 s (50 Hz)
        self.n_loco_steps = 5
        self.control_dt = self.loco_dt * self.n_loco_steps  # 0.100 s (10 Hz)

        # 2. Calibration, Kinematic Mapping & Hierarchical Gait Manager
        self.adapter = PulseAdapter(profile="nelson_empirical")
        self.walk_ready_pulses = self.adapter.get_pose_pulses("walk_ready")
        self.gait_manager = SimulatedGaitManager(adapter=self.adapter, base_pose="walk_ready")

        # Natural collision-free arm posture (matches Task 1 locomotion/env.py)
        # In explore_sim2real mode, tilt head slightly downward (servo 24 = 430, ~-17 deg)
        # so head_cam covers both upper obstacles and floor-level shoes/boxes simultaneously.
        head_tilt_pulse = 430 if self.task_mode == "explore_sim2real" else 500
        self.natural_arm_base_pulses: Dict[int, int] = {
            13: 840, 14: 160,
            15: 790, 16: 210,
            17: 570, 18: 430,
            19: 300, 20: 700,
            21: 500, 22: 500,
            23: 500, 24: head_tilt_pulse,
        }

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

        # 3. Base references & IDs
        self.base_link_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.cam_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "camera_site")
        self.target_mocap_id = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "nav_target")
        ]

        self._base_torso_mass = float(self.model.body_mass[self.base_link_id])
        self._base_torso_ipos = np.copy(self.model.body_ipos[self.base_link_id])
        self._base_floor_friction = float(self.model.geom_friction[self.floor_geom_id, 0])

        # Mocap obstacle bodies (original frontal props + 360-degree room props & pedestrians)
        self.obstacle_names = [
            "obs_table",
            "obs_chair",
            "obs_human_foot_left",
            "obs_human_foot_right",
            "obs_box",
            "obs_bin",
            "obs_chair_2",
            "obs_box_2",
            "obs_bin_2",
            "obs_person_standing",
            "obs_person_walking",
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
        self.target_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "geom_nav_target")
        self.lidar_ignore_geom_ids: Set[int] = set(self.robot_geom_ids)
        if self.target_geom_id >= 0:
            self.lidar_ignore_geom_ids.add(self.target_geom_id)
        self.obstacle_geom_ids: Set[int] = {
            i for i in range(self.model.ngeom)
            if self.model.geom(i).name.startswith(("geom_table", "geom_chair", "geom_foot", "geom_box", "geom_bin", "geom_person", "wall_"))
        }

        # 4. Spaces Definition
        # Action space: [v_x*, v_y*, w_yaw*] normalized in [-1.0, 1.0]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )

        # Observation space:
        # - goal mode: 28D (16 LiDAR, 4 goal, 2 roll/pitch, 3 vx/vy/wz, 3 prev_action)
        # - explore_sim2real mode: 22D STRICTLY real sensors (16 head_cam depth sectors,
        #   3 IMU [roll, pitch, wz], 3 prev_action) -> zero GPS, zero ankle rays, zero vx/vy
        obs_dim = 22 if self.task_mode == "explore_sim2real" else 28
        self.observation_space = spaces.Box(
            low=-50.0,
            high=50.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # Precompute ray configurations
        self._rays_per_ring = 48
        self._rays_per_sector = (2 * self._rays_per_ring) // self.n_lidar_rays
        self.lidar_ray_configs: List[Tuple[float, float]] = []
        if self.task_mode == "explore_sim2real":
            # Strictly within head_cam real FOV (+-37.6 deg horiz, fovy=60 deg tilted -17 deg down)
            # Band 0 (upper rows 22%..56%): 24 rays @ -0.08 + 24 rays @ -0.24 -> 8 sectors
            # Band 1 (lower rows 56%..86%): 24 rays @ -0.46 + 24 rays @ -0.78 -> 8 sectors
            angles_24 = np.linspace(-math.radians(37.6), math.radians(37.6), 24)
            for s in range(8):
                for a in angles_24[s * 3 : (s + 1) * 3]:
                    self.lidar_ray_configs.append((float(a), -0.08))
                    self.lidar_ray_configs.append((float(a), -0.24))
            for s in range(8):
                for a in angles_24[s * 3 : (s + 1) * 3]:
                    self.lidar_ray_configs.append((float(a), -0.46))
                    self.lidar_ray_configs.append((float(a), -0.78))
        else:
            angles_48 = np.linspace(-math.radians(105.0), math.radians(105.0), self._rays_per_ring)
            for a in angles_48:
                self.lidar_ray_configs.append((float(a), -0.05))  # Ring 0: Head-level (48 rays -> 8 sectors)
            for a in angles_48:
                self.lidar_ray_configs.append((float(a), 0.0))    # Ring 1: Ankle-level Z=0.06m (48 rays -> 8 sectors)

        self._cached_geom_id = np.zeros(1, dtype=np.int32)
        # Group 0 contains only arena floor/walls/obstacles; robot geoms live in groups 1 (visual) & 3 (collision)
        self._lidar_geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)

        # Internal state trackers
        self.step_count = 0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.prev_cmd = np.zeros(3, dtype=np.float32)
        self._last_obs = np.zeros(obs_dim, dtype=np.float32)
        self._vfh_sector_angles = np.linspace(-math.radians(91.875), math.radians(91.875), 8)
        self._vfh_cand_angles = np.linspace(-math.radians(95.0), math.radians(95.0), 39)
        self._cam_sector_angles = np.linspace(-math.radians(32.9), math.radians(32.9), 8)
        self._depth_scale_dr = 1.0
        self._prev_depth_sectors: Optional[np.ndarray] = None
        self._iir_alpha = 0.65
        self._turn_commit_dir = 0.0
        self._turn_commit_steps = 0
        self._prev_robot_xy = np.zeros(2, dtype=np.float64)
        self._ped_vel = np.zeros(2, dtype=np.float64)
        self._anchor_xy = np.zeros(2, dtype=np.float64)
        self._path_length = 0.0
        self.external_depth_sectors: Optional[np.ndarray] = None
        self.target_pos = np.array([2.0, 0.0, 0.10], dtype=np.float32)
        self.prev_dist_to_goal = 2.0
        self.nominal_pitch = math.radians(9.84)
        self._viewer = None

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # 1. Domain Randomization (Sim-to-Real Mass, CoM & Floor Friction)
        if self.enable_domain_randomization:
            mass_factor = float(self.np_random.uniform(0.90, 1.10))
            self.model.body_mass[self.base_link_id] = self._base_torso_mass * mass_factor
            dx = float(self.np_random.uniform(-0.012, 0.012))
            dy = float(self.np_random.uniform(-0.005, 0.005))
            dz = float(self.np_random.uniform(-0.008, 0.008))
            self.model.body_ipos[self.base_link_id] = self._base_torso_ipos + np.array([dx, dy, dz])
            fric_factor = float(self.np_random.uniform(0.80, 1.20))
            self.model.geom_friction[self.floor_geom_id, 0] = self._base_floor_friction * fric_factor
        else:
            self.model.body_mass[self.base_link_id] = self._base_torso_mass
            self.model.body_ipos[self.base_link_id] = np.copy(self._base_torso_ipos)
            self.model.geom_friction[self.floor_geom_id, 0] = self._base_floor_friction

        # 2. Procedural Obstacle Layout Randomization (realistic domestic room spacing >= 0.65m)
        placed_obstacles: List[Tuple[float, float, float]] = []

        def _place_clear(x_lo: float, x_hi: float, y_sampler, min_sep: float) -> Tuple[float, float]:
            bx, by = float(self.np_random.uniform(x_lo, x_hi)), float(y_sampler())
            for _ in range(30):
                cx = float(self.np_random.uniform(x_lo, x_hi))
                cy = float(y_sampler())
                if all(math.hypot(cx - ox, cy - oy) >= max(min_sep, orad) for ox, oy, orad in placed_obstacles):
                    return cx, cy
            return bx, by

        if "obs_table" in self.obstacle_mocap_ids:
            table_x, table_y = _place_clear(1.50, 2.20, lambda: self.np_random.uniform(-0.75, 0.75), 0.80)
            self.data.mocap_pos[self.obstacle_mocap_ids["obs_table"]] = [table_x, table_y, 0.0]
            placed_obstacles.append((table_x, table_y, 0.80))

        if "obs_human_foot_left" in self.obstacle_mocap_ids and "obs_human_foot_right" in self.obstacle_mocap_ids:
            shoe_x, shoe_y = _place_clear(0.95, 1.65, lambda: self.np_random.uniform(-0.65, 0.65), 0.65)
            self.data.mocap_pos[self.obstacle_mocap_ids["obs_human_foot_left"]] = [shoe_x, shoe_y + 0.12, 0.04]
            self.data.mocap_pos[self.obstacle_mocap_ids["obs_human_foot_right"]] = [shoe_x, shoe_y - 0.12, 0.04]
            placed_obstacles.append((shoe_x, shoe_y, 0.55))

        if "obs_chair" in self.obstacle_mocap_ids:
            chair_x, chair_y = _place_clear(
                1.00, 1.85, lambda: self.np_random.choice([-0.75, 0.75]) + self.np_random.uniform(-0.15, 0.15), 0.65
            )
            self.data.mocap_pos[self.obstacle_mocap_ids["obs_chair"]] = [chair_x, chair_y, 0.0]
            placed_obstacles.append((chair_x, chair_y, 0.55))

        if "obs_box" in self.obstacle_mocap_ids:
            box_x, box_y = _place_clear(1.05, 1.90, lambda: self.np_random.uniform(-0.75, 0.75), 0.65)
            self.data.mocap_pos[self.obstacle_mocap_ids["obs_box"]] = [box_x, box_y, 0.07]
            placed_obstacles.append((box_x, box_y, 0.50))

        if "obs_bin" in self.obstacle_mocap_ids:
            bin_x, bin_y = _place_clear(
                1.50, 2.20, lambda: self.np_random.choice([-0.80, 0.80]) + self.np_random.uniform(-0.15, 0.15), 0.65
            )
            self.data.mocap_pos[self.obstacle_mocap_ids["obs_bin"]] = [bin_x, bin_y, 0.13]
            placed_obstacles.append((bin_x, bin_y, 0.50))

        # 2B. 360-degree 4-quadrant props + static & walking pedestrians (explore_sim2real mode)
        self._ped_vel = np.zeros(2, dtype=np.float64)
        extra_props = ("obs_chair_2", "obs_box_2", "obs_bin_2", "obs_person_standing", "obs_person_walking")
        if self.task_mode == "explore_sim2real":
            if "obs_chair_2" in self.obstacle_mocap_ids:
                cx, cy = _place_clear(-2.10, -0.95, lambda: self.np_random.uniform(0.55, 1.85), 0.70)
                self.data.mocap_pos[self.obstacle_mocap_ids["obs_chair_2"]] = [cx, cy, 0.0]
                placed_obstacles.append((cx, cy, 0.60))
            if "obs_box_2" in self.obstacle_mocap_ids:
                bx, by = _place_clear(-2.10, -0.95, lambda: self.np_random.uniform(-1.60, 0.40), 0.65)
                self.data.mocap_pos[self.obstacle_mocap_ids["obs_box_2"]] = [bx, by, 0.07]
                placed_obstacles.append((bx, by, 0.55))
            if "obs_bin_2" in self.obstacle_mocap_ids:
                nx, ny = _place_clear(-1.90, 0.50, lambda: self.np_random.uniform(-2.00, -1.05), 0.65)
                self.data.mocap_pos[self.obstacle_mocap_ids["obs_bin_2"]] = [nx, ny, 0.13]
                placed_obstacles.append((nx, ny, 0.55))
            if "obs_person_standing" in self.obstacle_mocap_ids:
                px, py = _place_clear(0.85, 2.00, lambda: self.np_random.choice([-1.55, 1.55]) + self.np_random.uniform(-0.25, 0.25), 0.75)
                self.data.mocap_pos[self.obstacle_mocap_ids["obs_person_standing"]] = [px, py, 0.0]
                placed_obstacles.append((px, py, 0.65))
            if "obs_person_walking" in self.obstacle_mocap_ids:
                wx, wy = _place_clear(-1.35, 1.35, lambda: self.np_random.choice([-1.55, 1.55]), 0.75)
                if math.hypot(wx, wy) < 1.15:
                    wx, wy = -1.10, -1.45
                self.data.mocap_pos[self.obstacle_mocap_ids["obs_person_walking"]] = [wx, wy, 0.0]
                ped_speed = float(self.np_random.uniform(0.15, 0.22))
                ped_dir_y = 1.0 if wy < 0.0 else -1.0
                self._ped_vel = np.array([0.0, ped_dir_y * ped_speed], dtype=np.float64)
        else:
            # Keep goal-reaching mode identical to its verified benchmark distribution
            for pname in extra_props:
                if pname in self.obstacle_mocap_ids:
                    self.data.mocap_pos[self.obstacle_mocap_ids[pname]] = [10.0, 10.0, -5.0]

        # 3. Place Navigation Target (Goal) 1.0m to 2.0m away, guaranteed clear of all obstacles
        if self.task_mode == "explore_sim2real":
            # Hide visual goal sphere far out of head_cam FOV in real-sensor exploration mode
            self.target_pos = np.array([10.0, 10.0, -5.0], dtype=np.float32)
        else:
            best_margin = -1e9
            tx, ty = 1.50, 0.0
            for _ in range(30):
                target_dist = float(self.np_random.uniform(1.00, 2.00))
                target_angle = float(self.np_random.uniform(-math.radians(35.0), math.radians(35.0)))
                cx = target_dist * math.cos(target_angle)
                cy = target_dist * math.sin(target_angle)
                margin = min(
                    (math.hypot(cx - ox, cy - oy) - r_clear for ox, oy, r_clear in placed_obstacles),
                    default=1.0,
                )
                if margin > best_margin:
                    best_margin = margin
                    tx, ty = cx, cy
                if margin > 0.0:
                    break
            self.target_pos = np.array([tx, ty, 0.10], dtype=np.float32)

        if self.target_mocap_id >= 0:
            self.data.mocap_pos[self.target_mocap_id] = self.target_pos

        # 4. Initialize Robot Pose to walk_ready with natural forward arms
        initial_pulses = {**self.walk_ready_pulses, **self.natural_arm_base_pulses}
        self.adapter.apply_pulses_to_mujoco(
            self.model, self.data, initial_pulses, set_qpos=True, set_ctrl=True
        )
        self.data.qvel[:] = 0.0

        align_feet_to_floor(self.model, self.data, level_foot_sole=True)
        mujoco.mj_forward(self.model, self.data)

        # Prime Hierarchical Low-Level Gait Manager
        self.gait_manager.disable()
        self.gait_manager.enable()
        self.gait_manager.move(step_velocity=2.5, x_amplitude=0.015)

        self.step_count = 0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.prev_cmd = np.zeros(3, dtype=np.float32)
        self._depth_scale_dr = float(self.np_random.uniform(0.88, 1.12)) if self.enable_domain_randomization else 1.0
        self._prev_depth_sectors = None
        self._turn_commit_dir = 0.0
        self._turn_commit_steps = 0
        self._prev_robot_xy = np.array(self.data.qpos[0:2], dtype=np.float64)
        self._anchor_xy = np.array(self.data.qpos[0:2], dtype=np.float64)
        self._path_length = 0.0
        self.external_depth_sectors = None

        robot_pos = self.data.qpos[0:2]
        self.prev_dist_to_goal = float(np.linalg.norm(self.target_pos[0:2] - robot_pos))

        obs = self._get_obs()
        self._last_obs = obs.copy()
        info = {
            "target_pos": self.target_pos.tolist(),
            "dist_to_goal": self.prev_dist_to_goal,
            "min_lidar_dist": float(np.min(obs[0:16]) * self.max_lidar_range),
            "path_length": 0.0,
            "collision": False,
        }
        return obs, info

    def _compute_explore_vfh_prior(self, obs: np.ndarray) -> np.ndarray:
        """
        Sim-to-Real frontal VFH exploration prior using ONLY the 16 head_cam depth sectors
        (FOV +-37.6 deg, right-to-left). Maintains natural walking stride (~16-22 mm) in open
        corridors and smooth wide curves around obstacles, reserving slow pivoting only for
        close obstacles (< 0.48 m).
        """
        r_upper = obs[0:8] * self.max_lidar_range
        r_lower = obs[8:16] * self.max_lidar_range
        r = np.minimum(r_upper, r_lower)

        min_center = float(np.min(r[2:6]))
        min_all = float(np.min(r))
        right_score = float(np.mean(r[0:4]))
        left_score = float(np.mean(r[4:8]))

        obstacle_ahead = (min_center < 0.92) or (min_all < 0.72)
        if obstacle_ahead:
            if self._turn_commit_steps <= 0 or self._turn_commit_dir == 0.0:
                self._turn_commit_dir = 1.0 if left_score >= right_score else -1.0
            self._turn_commit_steps = 9
        elif self._turn_commit_steps > 0:
            self._turn_commit_steps -= 1

        if obstacle_ahead or self._turn_commit_steps > 0:
            if min_center < 0.54 or min_all < 0.44:
                # Close obstacle: controlled smooth pivot to clear obstacle safely
                a_vx = -0.92
                a_w = float(self._turn_commit_dir)
                a_vy = float(0.20 * self._turn_commit_dir)
            else:
                # Medium obstacle: steady natural stride (~12-20mm) curving around obstacle
                speed_clear = float(np.clip((min_center - 0.40) / 0.52, 0.48, 0.90))
                a_vx = 2.0 * speed_clear - 1.0
                a_w = float(self._turn_commit_dir * 0.85)
                a_vy = float(0.10 * self._turn_commit_dir)
        else:
            # Open corridor: crisp natural stride (~22mm) with minimal gentle centering
            flank_bias = float(np.clip((left_score - right_score) * 0.20, -0.18, 0.18))
            a_vx = 0.88
            a_vy = 0.0
            a_w = flank_bias

        return np.array([a_vx, a_vy, a_w], dtype=np.float32)

    def _compute_vfh_prior(self, obs: np.ndarray) -> np.ndarray:
        """Sensor-only Vector Field Histogram (VFH) prior."""
        if self.task_mode == "explore_sim2real":
            return self._compute_explore_vfh_prior(obs)

        r_head = obs[0:8] * self.max_lidar_range
        r_ankle = obs[8:16] * self.max_lidar_range
        r = np.minimum(r_head, r_ankle)
        heading_err = float(obs[19])
        prev_w = float(self.prev_cmd[2])

        best_th = heading_err
        best_cost = 1e9
        for th in self._vfh_cand_angles:
            goal_cost = abs(math.atan2(math.sin(th - heading_err), math.cos(th - heading_err)))
            hyst_cost = 0.25 * abs(th - prev_w * 0.6)
            obs_cost = 0.0
            for k in range(8):
                rk = float(r[k])
                if rk < 0.85:
                    da = abs(th - self._vfh_sector_angles[k])
                    margin = math.atan2(0.24, max(0.08, rk))
                    if da < margin:
                        pen = ((0.85 - rk) / 0.85) ** 2 * (1.0 - da / margin)
                        obs_cost += 5.0 * pen
                        if rk < 0.30:
                            obs_cost += 12.0 * (0.30 - rk) * (1.0 - da / margin)
            total = goal_cost + hyst_cost + obs_cost
            if total < best_cost:
                best_cost = total
                best_th = float(th)

        min_narrow = float(np.min(r[3:5]))
        speed_clear = float(np.clip((min_narrow - 0.20) / 0.28, 0.0, 1.0))
        speed_turn = max(0.15, math.cos(best_th)) if min_narrow > 0.24 else max(0.0, math.cos(1.2 * best_th))
        v_x_norm = float(np.clip(speed_clear * speed_turn, 0.0, 1.0))
        a_vx = 2.0 * v_x_norm - 1.0
        a_vy = float(np.clip((r[6] + r[7] - r[0] - r[1]) * 0.25, -0.4, 0.4))
        a_w = float(np.clip(best_th / 0.30, -1.0, 1.0))
        return np.array([a_vx, a_vy, a_w], dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # Residual RL composition: analytical sensor-only VFH prior + PPO residual refinement
        if self.use_residual_prior:
            prior_cmd = self._compute_vfh_prior(self._last_obs)
            raw_cmd = np.clip(prior_cmd + self.residual_scale * action, -1.0, 1.0).astype(np.float32)
        else:
            raw_cmd = action

        # Smooth command transitions in explore_sim2real to prevent abrupt torso yaw jerks
        if self.task_mode == "explore_sim2real" and self.step_count > 1:
            cmd = (0.50 * raw_cmd + 0.50 * self.prev_cmd).astype(np.float32)
        else:
            cmd = raw_cmd
        self.prev_cmd = cmd.copy()

        # 1. High-Level Velocity Commands -> Low-Level Gait Manager Modulation
        v_x_norm = float((cmd[0] + 1.0) * 0.5)
        if self.task_mode == "explore_sim2real":
            # Real-robot natural envelope matching Nelson's GaitManager (+rot = LEFT, -rot = RIGHT)
            x_amp = 0.024 * v_x_norm
            y_amp = float(cmd[1]) * 0.005
            rot_deg = float(cmd[2]) * 16.0
            step_vel = 2.8 + 0.4 * v_x_norm  # 2.8 to 3.2
        else:
            x_amp = 0.028 * v_x_norm
            y_amp = float(cmd[1]) * 0.008
            rot_deg = float(cmd[2]) * 22.0
            step_vel = 2.8 + 0.7 * v_x_norm  # 2.8 to 3.5

        self.gait_manager.move(
            step_velocity=step_vel,
            x_amplitude=x_amp,
            y_amplitude=y_amp,
            rotation_angle=rot_deg,
        )

        # 2. Execute 5 Low-Level Locomotion Steps (50 Hz) = 1 Navigation Step (10 Hz)
        has_collided = False
        arm_scale = min(1.2, max(0.0, x_amp / 0.020))
        ped_mid = self.obstacle_mocap_ids.get("obs_person_walking", -1) if self.task_mode == "explore_sim2real" else -1
        for _ in range(self.n_loco_steps):
            if ped_mid >= 0 and np.linalg.norm(self._ped_vel) > 1e-4:
                p_pos = self.data.mocap_pos[ped_mid]
                rx, ry = float(self.data.qpos[0]), float(self.data.qpos[1])
                if math.hypot(float(p_pos[0]) - rx, float(p_pos[1]) - ry) > 0.55:
                    ny = float(p_pos[1]) + float(self._ped_vel[1]) * self.loco_dt
                    if ny >= 1.65:
                        ny = 1.65
                        self._ped_vel[1] = -abs(self._ped_vel[1])
                    elif ny <= -1.65:
                        ny = -1.65
                        self._ped_vel[1] = abs(self._ped_vel[1])
                    self.data.mocap_pos[ped_mid, 1] = ny
            nominal_pulses = self.gait_manager.step(self.loco_dt)
            phi = self.gait_manager._phase
            # Biomechanical anti-phase arm swing in cos(phi) (matches leg stride phase, scaled by stride)
            arm_swing = 20.0 * arm_scale * math.cos(phi)
            arm_pulses = {
                13: int(self.natural_arm_base_pulses[13] - arm_swing),
                14: int(self.natural_arm_base_pulses[14] - arm_swing),
                15: self.natural_arm_base_pulses[15],
                16: self.natural_arm_base_pulses[16],
                17: self.natural_arm_base_pulses[17],
                18: self.natural_arm_base_pulses[18],
                19: self.natural_arm_base_pulses[19],
                20: self.natural_arm_base_pulses[20],
                21: 500, 22: 500,
                23: self.natural_arm_base_pulses[23],
                24: self.natural_arm_base_pulses[24],
            }
            full_pulses = {**nominal_pulses, **arm_pulses}
            self.adapter.apply_pulses_to_mujoco(
                self.model, self.data, full_pulses, set_qpos=False, set_ctrl=True
            )

            for _ in range(self.n_physics_substeps):
                mujoco.mj_step(self.model, self.data)

            if self._check_obstacle_collision():
                has_collided = True

        # 3. Read Observations & State
        obs = self._get_obs()
        self._last_obs = obs.copy()
        lidar_ranges = obs[0:16] * self.max_lidar_range
        min_lidar = float(np.min(lidar_ranges))

        robot_pos = np.array(self.data.qpos[0:2], dtype=np.float64)
        step_disp = float(np.linalg.norm(robot_pos - self._prev_robot_xy))
        self._path_length += step_disp
        self._prev_robot_xy = robot_pos.copy()

        curr_dist_to_goal = float(np.linalg.norm(self.target_pos[0:2] - robot_pos))
        z_torso = float(self.data.qpos[2])
        if self.task_mode == "explore_sim2real":
            roll, pitch = float(obs[16]), float(obs[17])
            heading_error = 0.0
        else:
            heading_error = float(obs[19])
            roll, pitch = float(obs[20]), float(obs[21])
        pitch_diff = pitch - self.nominal_pitch

        # 4. Reward Function
        r_stability = -0.3 * (abs(roll) + abs(pitch_diff))
        if self.task_mode == "explore_sim2real":
            # Reward covering real ground safely with smooth natural stride and minimal torso yaw jerk
            r_progress = 30.0 * step_disp
            r_heading = 0.12 if (not has_collided and step_disp > 0.002) else 0.0
            r_stability -= 0.03 * abs(float(obs[18]))  # penalize excessive torso yaw oscillation (wz)
            c_proximity = 0.0
            if min_lidar < 0.55:
                c_proximity = float((0.55 - min_lidar) * 1.2)
            if min_lidar < 0.30:
                c_proximity += float((0.30 - min_lidar) * 3.5)
            r_collision = -35.0 if has_collided else 0.0
            goal_reached = False
            r_goal = 0.0
            c_time = 0.02
        else:
            # Goal-directed navigation reward
            r_progress = 30.0 * (self.prev_dist_to_goal - curr_dist_to_goal)
            r_heading = 0.05 * math.cos(heading_error) * v_x_norm
            c_proximity = 0.0
            if min_lidar < 0.45:
                c_proximity = float((0.45 - min_lidar) * 1.2)
            if min_lidar < 0.25:
                c_proximity += float((0.25 - min_lidar) * 3.0)
            r_collision = -30.0 if has_collided else 0.0
            goal_reached = bool(curr_dist_to_goal < 0.25)
            r_goal = +60.0 if goal_reached else 0.0
            c_time = 0.05

        reward = float(r_progress + r_heading + r_collision + r_goal - c_proximity + r_stability - c_time)
        self.prev_dist_to_goal = curr_dist_to_goal
        self.prev_action = np.copy(action)

        # 5. Termination Conditions
        has_fallen = bool(
            z_torso < 0.165
            or abs(pitch_diff) > math.radians(30.0)
            or abs(roll) > math.radians(25.0)
        )
        terminated = bool(has_fallen or has_collided or goal_reached)
        if has_fallen:
            reward -= 15.0 if self.task_mode == "explore_sim2real" else 10.0

        truncated = bool(self.step_count >= self.max_episode_steps)
        if self.task_mode == "explore_sim2real":
            is_success = bool((truncated or not terminated) and not has_collided and not has_fallen and self._path_length >= 1.5)
            if truncated and not has_collided and not has_fallen:
                reward += 25.0
        else:
            is_success = goal_reached

        info = {
            "dist_to_goal": curr_dist_to_goal,
            "path_length": float(self._path_length),
            "min_lidar_dist": min_lidar,
            "collision": has_collided,
            "goal_reached": goal_reached,
            "has_fallen": has_fallen,
            "torso_height": z_torso,
            "roll_deg": math.degrees(roll),
            "pitch_deg": math.degrees(pitch),
            "reward_progress": float(r_progress),
            "reward_heading": float(r_heading),
            "is_success": is_success,
        }

        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        """Computes observation vector (28D in 'goal' mode, 22D real-sensors-only in 'explore_sim2real')."""
        cam_pos = self.data.site_xpos[self.cam_site_id]
        robot_x = float(self.data.qpos[0])
        robot_y = float(self.data.qpos[1])

        qw, qx, qy, qz = self.data.qpos[3], self.data.qpos[4], self.data.qpos[5], self.data.qpos[6]
        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        if self.external_depth_sectors is not None:
            lidar_readings = np.clip(self.external_depth_sectors, 0.0, 1.0).astype(np.float32)
        else:
            ankle_pos = np.array([robot_x, robot_y, 0.06], dtype=np.float64)
            raw_rays = np.zeros(len(self.lidar_ray_configs), dtype=np.float32)
            for i, (rel_angle, pitch_slope) in enumerate(self.lidar_ray_configs):
                ray_yaw = yaw + rel_angle
                ray_dir = np.array([math.cos(ray_yaw), math.sin(ray_yaw), pitch_slope], dtype=np.float64)
                ray_dir /= np.linalg.norm(ray_dir)

                # In explore_sim2real mode, ALL rays originate strictly from head_cam (no ankle LiDAR)
                origin = cam_pos if (self.task_mode == "explore_sim2real" or i < self._rays_per_ring) else ankle_pos
                start_pt = origin + 0.05 * ray_dir
                total_dist = 0.0
                dist = mujoco.mj_ray(
                    self.model, self.data, start_pt, ray_dir, self._lidar_geomgroup, 1, -1, self._cached_geom_id
                )

                hit_geom = self._cached_geom_id[0]
                while hit_geom in self.lidar_ignore_geom_ids and dist >= 0:
                    step_adv = dist + 0.01
                    total_dist += step_adv
                    start_pt = start_pt + step_adv * ray_dir
                    dist = mujoco.mj_ray(
                        self.model, self.data, start_pt, ray_dir, self._lidar_geomgroup, 1, -1, self._cached_geom_id
                    )
                    hit_geom = self._cached_geom_id[0]

                if dist >= 0:
                    dist = total_dist + dist

                if dist < 0 or dist > self.max_lidar_range or hit_geom == self.floor_geom_id:
                    raw_rays[i] = 1.0
                else:
                    raw_rays[i] = float(dist / self.max_lidar_range)

            lidar_readings = raw_rays.reshape(self.n_lidar_rays, self._rays_per_sector).min(axis=1)

            if self.task_mode == "explore_sim2real":
                # Inject realistic monocular depth noise + ORION temporal IIR smoothing
                if self.enable_domain_randomization:
                    noise = self.np_random.normal(0.0, 0.018, size=16).astype(np.float32)
                    lidar_readings = np.clip(lidar_readings * self._depth_scale_dr + noise, 0.05, 1.0).astype(np.float32)
                if self._prev_depth_sectors is not None:
                    lidar_readings = (
                        self._iir_alpha * lidar_readings + (1.0 - self._iir_alpha) * self._prev_depth_sectors
                    ).astype(np.float32)
                self._prev_depth_sectors = lidar_readings.copy()

        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (qw * qy - qz * qx)
        pitch = math.asin(np.clip(sinp, -1.0, 1.0))

        vx = float(self.data.qvel[0])
        vy = float(self.data.qvel[1])
        wz = float(self.data.qvel[5])

        if self.task_mode == "explore_sim2real":
            obs = np.concatenate([
                lidar_readings,                                    # [0:16] head_cam depth sectors
                np.array([roll, pitch, wz], dtype=np.float32),     # [16:19] real IMU
                self.prev_action,                                  # [19:22] prior action
            ], dtype=np.float32)
            return np.clip(obs, -50.0, 50.0).astype(np.float32)

        dx_world = self.target_pos[0] - robot_x
        dy_world = self.target_pos[1] - robot_y
        dist_to_goal = math.hypot(dx_world, dy_world)

        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        dx_local = cos_yaw * dx_world + sin_yaw * dy_world
        dy_local = -sin_yaw * dx_world + cos_yaw * dy_world

        target_heading_world = math.atan2(dy_world, dx_world)
        heading_error = target_heading_world - yaw
        heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))

        obs = np.concatenate([
            lidar_readings,                                    # [0:16]
            np.array([dx_local, dy_local], dtype=np.float32),  # [16:18]
            np.array([dist_to_goal], dtype=np.float32),        # [18]
            np.array([heading_error], dtype=np.float32),       # [19]
            np.array([roll, pitch], dtype=np.float32),         # [20:22]
            np.array([vx, vy, wz], dtype=np.float32),          # [22:25]
            self.prev_action,                                  # [25:28]
        ], dtype=np.float32)

        return np.clip(obs, -50.0, 50.0).astype(np.float32)

    def _check_obstacle_collision(self) -> bool:
        """Inspects MuJoCo contact array to detect collisions between robot and any obstacle."""
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if (g1 in self.robot_geom_ids and g2 in self.obstacle_geom_ids) or \
               (g2 in self.robot_geom_ids and g1 in self.obstacle_geom_ids):
                return True
        return False

    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        elif self.render_mode == "rgb_array":
            renderer = mujoco.Renderer(self.model, height=480, width=640)
            renderer.update_scene(self.data)
            return renderer.render()

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
