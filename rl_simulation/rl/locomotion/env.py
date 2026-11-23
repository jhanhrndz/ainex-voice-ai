"""
Task 1: AiNex Bipedal Locomotion Environment (Gymnasium).

Incorporates:
1. Exact AiNex kinematic model and actuators from `assets/scene.xml`.
2. Residual Reinforcement Learning on top of SimulatedGaitManager:
   - Base cyclical trajectory ensures coordinated bipedal walking cadence.
   - PPO learns fine-tuned residual balance offsets (alpha = 0.20) to compensate
     for mass, friction, and Center of Mass variations.
3. Natural Humanoid Arm Posture & Dynamic Momentum Arm Swing:
   - Elbows bent forward symmetrically in front of chest (~65° flexion, X ~ +5.5 cm).
   - Alternating anti-phase arm swing canceling vertical yaw torque while walking.
4. 1st-Order Low-Pass Action Filter (cutoff ~12 Hz) eliminating servo jitter.
5. Strict Anti-Waddling & Posture Rewards:
   - Roll bounded within < 3.5° (severe penalty if tilting sideways).
   - Linear progress reward coupled to upright orientation.
   - Immediate fall termination if roll > 18° or pitch tilts > 24°.
6. 15 ms UART hardware latency buffer (FIFO).
7. Domain Randomization (Sim-to-Real):
   - CoM position (+/- 15 mm in X, +/- 10 mm in Z).
   - Torso mass (+/- 10%).
   - Ground contact friction (+/- 20%).
"""
from __future__ import annotations

import collections
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from rl_simulation.bridge.simulated_gait import SimulatedGaitManager
from rl_simulation.core.pulse_adapter import PulseAdapter
from rl_simulation.scripts.validate_twin import align_feet_to_floor


class AiNexBipedalEnv(gym.Env):
    """
    Gymnasium environment for robust bipedal locomotion learning on the AiNex robot.
    Operates at 50 Hz control rate over MuJoCo 500 Hz physics stepping.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 50,
    }

    def __init__(
        self,
        scene_xml_path: Optional[str] = None,
        target_velocity: float = 0.08,  # Target forward walking speed in m/s
        max_episode_steps: int = 500,   # 500 steps @ 50 Hz = 10.0 seconds
        enable_domain_randomization: bool = True,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.target_velocity = float(target_velocity)
        self.max_episode_steps = int(max_episode_steps)
        self.enable_domain_randomization = bool(enable_domain_randomization)
        self.render_mode = render_mode

        # 1. Load MuJoCo Model and Data
        if scene_xml_path is None:
            rl_dir = Path(__file__).resolve().parent.parent.parent
            scene_xml_path = str(rl_dir / "assets" / "scene.xml")

        self.scene_path = Path(scene_xml_path)
        if not self.scene_path.is_file():
            raise FileNotFoundError(f"MuJoCo scene XML not found: {self.scene_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)

        # Simulation timing: 500 Hz physics, 50 Hz policy (10 substeps)
        self.dt_sim = float(self.model.opt.timestep)  # 0.002 s
        self.n_substeps = 10
        self.control_dt = self.dt_sim * self.n_substeps  # 0.020 s

        # 2. Calibration and Kinematic Mapping
        self.adapter = PulseAdapter(profile="nelson_empirical")
        self.walk_ready_pulses = self.adapter.get_pose_pulses("walk_ready")
        self.gait_manager = SimulatedGaitManager(adapter=self.adapter, base_pose="walk_ready")

        # Canonical collision-free natural arm pulses (arms clear of thighs by > 3.3 cm)
        self.natural_arm_base_pulses: Dict[int, int] = {
            13: 840,  # l_sho_pitch
            14: 160,  # r_sho_pitch
            15: 790,  # l_sho_roll (lateral abduction clear of hip/thigh)
            16: 210,  # r_sho_roll (lateral abduction clear of hip/thigh)
            17: 570,  # l_el_pitch (natural slight elbow flexion ~20 deg)
            18: 430,  # r_el_pitch (natural slight elbow flexion ~20 deg)
            19: 300,  # l_el_yaw (sagittal forearm alignment)
            20: 700,  # r_el_yaw (sagittal forearm alignment)
            21: 500,  # l_gripper
            22: 500,  # r_gripper
            23: 500,  # head_pan
            24: 500,  # head_tilt
        }

        # Action Filtering & Residual Configuration
        self.filter_alpha = 0.65       # 1st-order low-pass filter factor (cuts jitter)
        self.residual_scale = 0.20     # Residual RL scale (fine-tuning balance on top of gait)
        self.filtered_action = np.zeros(12, dtype=np.float32)
        self.prev_filtered_action = np.zeros(12, dtype=np.float32)
        self.prev2_filtered_action = np.zeros(12, dtype=np.float32)

        # 12 Leg actuators and dofs (servos 1..12)
        self.leg_joint_names = [self.adapter.get_target_joint_name(sid) for sid in range(1, 13)]
        self.arm_joint_names = [self.adapter.get_target_joint_name(sid) for sid in range(13, 25)]

        self.leg_qpos_indices = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
             for jn in self.leg_joint_names],
            dtype=np.int32,
        )
        self.leg_dof_indices = np.array(
            [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
             for jn in self.leg_joint_names],
            dtype=np.int32,
        )
        self.arm_qpos_indices = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
             for jn in self.arm_joint_names],
            dtype=np.int32,
        )

        # Actuator indices (0..11 are legs)
        self.leg_actuator_indices = np.arange(12, dtype=np.int32)

        # Max angular offsets permitted per joint around walk_ready (radians)
        self.delta_q_max = np.array([
            0.20,  # 01 l_ank_roll
            0.20,  # 02 r_ank_roll
            0.25,  # 03 l_ank_pitch
            0.25,  # 04 r_ank_pitch
            0.35,  # 05 l_knee
            0.35,  # 06 r_knee
            0.25,  # 07 l_hip_pitch
            0.25,  # 08 r_hip_pitch
            0.18,  # 09 l_hip_roll
            0.18,  # 10 r_hip_roll
            0.15,  # 11 l_hip_yaw
            0.15,  # 12 r_hip_yaw
        ], dtype=np.float32)

        # Sensor addresses in data.sensordata
        self.sensor_accel_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accel")
        self.sensor_gyro_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        self.sensor_quat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")
        self.sensor_ltouch_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "l_foot_touch")
        self.sensor_rtouch_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "r_foot_touch")
        self.accel_adr = self.model.sensor_adr[self.sensor_accel_id]
        self.gyro_adr = self.model.sensor_adr[self.sensor_gyro_id]
        self.quat_adr = self.model.sensor_adr[self.sensor_quat_id]
        self.ltouch_adr = self.model.sensor_adr[self.sensor_ltouch_id]
        self.rtouch_adr = self.model.sensor_adr[self.sensor_rtouch_id]

        # 3. Base Reference Properties for Domain Randomization
        self.base_link_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        # Collision geom tracking for self-collision avoidance
        self.arm_geom_ids = set()
        for name in ["r_upper_arm_col", "r_forearm_col", "r_hand_col", "l_upper_arm_col", "l_forearm_col", "l_hand_col"]:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid != -1:
                self.arm_geom_ids.add(gid)

        self.leg_geom_ids = set()
        for name in ["r_thigh_col", "r_shin_col", "r_foot_col", "l_thigh_col", "l_shin_col", "l_foot_col"]:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid != -1:
                self.leg_geom_ids.add(gid)

        self.left_leg_geom_ids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ["l_thigh_col", "l_shin_col", "l_foot_col"] if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) != -1}
        self.right_leg_geom_ids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ["r_thigh_col", "r_shin_col", "r_foot_col"] if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) != -1}
        self.torso_head_geom_ids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ["body_col", "head_col"] if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) != -1}

        self._base_torso_mass = float(self.model.body_mass[self.base_link_id])
        self._base_torso_ipos = np.copy(self.model.body_ipos[self.base_link_id])
        self._base_floor_friction = float(self.model.geom_friction[self.floor_geom_id, 0])

        self.nominal_height = 0.2074  # Canonical height in nelson_rest / walk_ready
        self.nominal_pitch = math.radians(9.84)  # Natural forward torso pitch in walk_ready (0.1717 rad)

        # 4. Spaces Definition
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(12,),
            dtype=np.float32,
        )

        # Observation space: 47 dimensions
        self.observation_space = spaces.Box(
            low=-50.0,
            high=50.0,
            shape=(47,),
            dtype=np.float32,
        )

        # 5. Hardware Latency Simulation (15 ms UART delay queue)
        self.latency_fifo: collections.deque[np.ndarray] = collections.deque(maxlen=2)

        # Internal trackers
        self.step_count = 0
        self.prev_action = np.zeros(12, dtype=np.float32)
        self._viewer = None

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        # Reset MuJoCo state to zero
        mujoco.mj_resetData(self.model, self.data)

        # 1. Apply Domain Randomization (Sim-to-Real CoM & Dynamics)
        if self.enable_domain_randomization:
            # A. Randomize Torso Mass (+/- 10%)
            mass_factor = self.np_random.uniform(0.90, 1.10)
            self.model.body_mass[self.base_link_id] = self._base_torso_mass * mass_factor

            # B. Randomize Center of Mass Position (+/- 15 mm in X, +/- 10 mm in Z)
            dx = self.np_random.uniform(-0.015, 0.015)
            dy = self.np_random.uniform(-0.005, 0.005)
            dz = self.np_random.uniform(-0.010, 0.010)
            self.model.body_ipos[self.base_link_id] = self._base_torso_ipos + np.array([dx, dy, dz])

            # C. Randomize Ground Friction (+/- 20%)
            fric_factor = self.np_random.uniform(0.80, 1.20)
            self.model.geom_friction[self.floor_geom_id, 0] = self._base_floor_friction * fric_factor

            # D. Randomize Upper-Body Arm Pose slightly around natural forward posture
            arm_variation_pulses = {
                sid: int(self.natural_arm_base_pulses[sid] + self.np_random.uniform(-20, 20))
                for sid in range(13, 25)
            }
        else:
            self.model.body_mass[self.base_link_id] = self._base_torso_mass
            self.model.body_ipos[self.base_link_id] = np.copy(self._base_torso_ipos)
            self.model.geom_friction[self.floor_geom_id, 0] = self._base_floor_friction
            arm_variation_pulses = {sid: self.natural_arm_base_pulses[sid] for sid in range(13, 25)}

        # 2. Set joint positions to nominal walk_ready with natural forward arms from frame 0
        initial_pulses = {**self.walk_ready_pulses, **arm_variation_pulses}
        self.adapter.apply_pulses_to_mujoco(
            self.model,
            self.data,
            initial_pulses,
            set_qpos=True,
            set_ctrl=True,
        )
        self.data.qvel[:] = 0.0

        # 3. Align feet flush with floor at z = 0
        align_feet_to_floor(self.model, self.data, level_foot_sole=True)
        mujoco.mj_forward(self.model, self.data)

        # 4. Reset internal states, filters & latency buffer
        self.step_count = 0
        self.prev_action = np.zeros(12, dtype=np.float32)
        self.filtered_action[:] = 0.0
        self.prev_filtered_action[:] = 0.0
        self.prev2_filtered_action[:] = 0.0
        self.latency_fifo.clear()
        self.latency_fifo.append(np.zeros(12, dtype=np.float32))
        self.latency_fifo.append(np.zeros(12, dtype=np.float32))

        # Reset and prime kinematic gait manager
        self.gait_manager.disable()
        self.gait_manager.enable()
        self.gait_manager.move(step_velocity=3.0, x_amplitude=0.025)

        obs = self._get_obs()
        info = {
            "torso_mass": float(self.model.body_mass[self.base_link_id]),
            "torso_com": self.model.body_ipos[self.base_link_id].tolist(),
            "ground_friction": float(self.model.geom_friction[self.floor_geom_id, 0]),
        }
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # 1. 1st-Order Low-Pass Filter on RL Action to Eliminate Jittering/Trembling
        self.prev2_filtered_action = np.copy(self.prev_filtered_action)
        self.prev_filtered_action = np.copy(self.filtered_action)
        self.filtered_action = self.filter_alpha * self.filtered_action + (1.0 - self.filter_alpha) * action

        # 2. Hardware Latency Emulation: Push action to 15 ms FIFO queue
        self.latency_fifo.append(np.copy(self.filtered_action))
        delayed_action = self.latency_fifo[0]

        # 3. Compute Kinematic Reference Gait Pulses for Current Step (0.020s)
        nominal_pulses = self.gait_manager.step(self.control_dt)
        phi = self.gait_manager._phase

        # 4. Natural Arm Swing with Lateral Clearance (Anti-Phase with Leg Stride)
        # Cancels vertical body yaw torque with guaranteed >3.3 cm lateral clearance from thighs
        arm_swing = 45.0 * math.sin(phi)
        arm_pulses = {
            13: int(self.natural_arm_base_pulses[13] - arm_swing),  # Left shoulder pitch
            14: int(self.natural_arm_base_pulses[14] - arm_swing),  # Right shoulder pitch
            15: self.natural_arm_base_pulses[15],                   # Left shoulder roll
            16: self.natural_arm_base_pulses[16],                   # Right shoulder roll
            17: self.natural_arm_base_pulses[17],                   # Left elbow pitch
            18: self.natural_arm_base_pulses[18],                   # Right elbow pitch
            19: self.natural_arm_base_pulses[19],                   # Left forearm yaw
            20: self.natural_arm_base_pulses[20],                   # Right forearm yaw
            21: 500, 22: 500, 23: 500, 24: 500,
        }
        self.adapter.apply_pulses_to_mujoco(self.model, self.data, arm_pulses, set_qpos=False, set_ctrl=True)

        ref_leg_rads = np.array(
            [self.adapter.pulse_to_rad(sid, nominal_pulses[sid]) for sid in range(1, 13)],
            dtype=np.float32,
        )

        # Combine Kinematic Reference Gait + Scaled Residual RL Action
        target_leg_rads = ref_leg_rads + self.residual_scale * delayed_action * self.delta_q_max
        self.data.ctrl[self.leg_actuator_indices] = target_leg_rads

        # 5. Step MuJoCo Physics (10 substeps of 0.002s = 0.020s at 50 Hz)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        # 6. Read State Observations & Orientations
        obs = self._get_obs()
        roll, pitch = float(obs[0]), float(obs[1])
        pitch_diff = pitch - self.nominal_pitch
        z_torso = float(self.data.qpos[2])
        v_actual = float(self.data.qvel[0])

        # 7. Anti-Reward Hacking Multicriteria Reward Calculation
        # A. Progress Reward (coupled to upright orientation and straightness)
        if v_actual > 0.0:
            upright_mult = max(0.0, math.cos(pitch_diff)) * max(0.0, math.cos(roll))
            r_progreso = 2.5 * min(v_actual / self.target_velocity, 1.25) * upright_mult
        else:
            r_progreso = -0.3

        # B. Posture and Height Reward (strict roll, pitch and nominal height)
        z_error = z_torso - self.nominal_height
        r_postura = 0.6 * math.exp(-(z_error ** 2) / (2.0 * (0.015 ** 2))) * math.exp(-(roll ** 2) / (2.0 * (0.04 ** 2)))

        # C. Conditioned Survival Bonus
        r_supervivencia = 0.5 if (z_torso > 0.18 and v_actual > 0.02) else 0.0

        # D. Strict Anti-Waddling & Lateral Drift Penalties
        v_lateral = float(self.data.qvel[1])
        c_lateral = float(2.5 * (v_lateral ** 2))
        c_roll = float(5.0 * (max(0.0, abs(roll) - math.radians(3.5)) ** 2))

        # E. Anti-Jittering Penalty (Second Difference on filtered actions)
        c_jitter = float(0.20 * np.sum((self.filtered_action - 2.0 * self.prev_filtered_action + self.prev2_filtered_action) ** 2))

        # F. Actuation Effort Cost
        actuator_forces = np.abs(self.data.qfrc_actuator[self.leg_dof_indices])
        c_esfuerzo = float(0.004 * np.sum((actuator_forces / 3.0) ** 2))

        # G. Smoothness Cost
        c_suavidad = float(0.08 * np.sum((action - self.prev_action) ** 2))

        # H. Physical Self-Collision Penalty (Arm-Leg, Cross-Leg, Arm-Torso)
        has_self_collision, n_self_col = self._check_self_collisions()
        c_collision = 5.0 if has_self_collision else 0.0

        reward = float(r_progreso + r_postura + r_supervivencia - c_lateral - c_roll - c_jitter - c_esfuerzo - c_suavidad - c_collision)

        # 8. Fall Termination Detection (Strict Roll < 18 deg or Physical Self-Collision)
        has_fallen = bool(
            z_torso < 0.165
            or abs(pitch_diff) > math.radians(24.0)
            or abs(roll) > math.radians(18.0)
            or has_self_collision
        )

        terminated = has_fallen
        if has_fallen:
            reward -= 5.0

        truncated = bool(self.step_count >= self.max_episode_steps)

        info = {
            "robot_x": float(self.data.qpos[0]),
            "self_collision": 1.0 if has_self_collision else 0.0,
            "collision_count": int(n_self_col),
            "reward_progreso": float(r_progreso),
            "reward_postura": float(r_postura),
            "reward_supervivencia": float(r_supervivencia),
            "cost_esfuerzo": float(c_esfuerzo),
            "cost_suavidad": float(c_suavidad),
            "torso_height": float(z_torso),
            "forward_velocity": float(v_actual),
            "x_position": float(self.data.qpos[0]),
            "pitch_deg": float(math.degrees(pitch)),
            "roll_deg": float(math.degrees(roll)),
            "is_success": bool(not has_fallen and self.step_count >= self.max_episode_steps),
        }

        self.prev_action = np.copy(action)
        return obs, reward, terminated, truncated, info

    def _check_self_collisions(self) -> Tuple[bool, int]:
        """
        Detects physical self-collisions across limbs:
        - Arm vs Leg (prevents arms clipping or striking thighs/shins)
        - Left Leg vs Right Leg (prevents knees knocking or feet tripping)
        - Arm vs Torso/Head
        Returns (has_collision, collision_count).
        """
        collision_count = 0
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if g1 == self.floor_geom_id or g2 == self.floor_geom_id:
                continue

            is_arm_leg = (g1 in self.arm_geom_ids and g2 in self.leg_geom_ids) or \
                         (g2 in self.arm_geom_ids and g1 in self.leg_geom_ids)
            is_cross_leg = (g1 in self.left_leg_geom_ids and g2 in self.right_leg_geom_ids) or \
                           (g2 in self.left_leg_geom_ids and g1 in self.right_leg_geom_ids)
            is_arm_torso = (g1 in self.arm_geom_ids and g2 in self.torso_head_geom_ids) or \
                           (g2 in self.arm_geom_ids and g1 in self.torso_head_geom_ids)

            if is_arm_leg or is_cross_leg or is_arm_torso:
                collision_count += 1

        return (collision_count > 0), collision_count

    def _get_obs(self) -> np.ndarray:
        """Computes the 47-dimensional normalized observation vector."""
        qw, qx, qy, qz = self.data.qpos[3], self.data.qpos[4], self.data.qpos[5], self.data.qpos[6]
        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (qw * qy - qz * qx)
        pitch = math.asin(np.clip(sinp, -1.0, 1.0))

        gyro = np.copy(self.data.sensordata[self.gyro_adr : self.gyro_adr + 3])
        accel = np.copy(self.data.sensordata[self.accel_adr : self.accel_adr + 3])

        nominal_leg_rads = np.array(
            [self.adapter.pulse_to_rad(sid, self.walk_ready_pulses[sid]) for sid in range(1, 13)],
            dtype=np.float32,
        )
        current_leg_qpos = self.data.qpos[self.leg_qpos_indices]
        rel_joint_pos = (current_leg_qpos - nominal_leg_rads).astype(np.float32)
        joint_vel = self.data.qvel[self.leg_dof_indices].astype(np.float32)

        l_contact = 1.0 if self.data.sensordata[self.ltouch_adr] > 0.05 else 0.0
        r_contact = 1.0 if self.data.sensordata[self.rtouch_adr] > 0.05 else 0.0

        obs = np.concatenate([
            np.array([roll, pitch], dtype=np.float32),      # [0:2]
            gyro.astype(np.float32),                        # [2:5]
            accel.astype(np.float32),                       # [5:8]
            rel_joint_pos,                                  # [8:20]
            joint_vel,                                      # [20:32]
            np.array([l_contact, r_contact], dtype=np.float32),  # [32:34]
            self.prev_action,                               # [34:46]
            np.array([self.target_velocity], dtype=np.float32),  # [46]
        ], dtype=np.float32)

        return np.clip(obs, -50.0, 50.0)

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
