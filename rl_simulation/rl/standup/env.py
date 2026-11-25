"""
AiNex Standup Environment (Humanoid Fall Recovery) — Continuous Residual RL Architecture.

Matches the Task 1 (`locomotion/env.py`) paradigm:
1. Closed-Loop Residual RL across the ENTIRE recovery (t=0 on floor -> upright standing):
   q_cmd(t) = SlewLimit(q_ref(t) + alpha_i * filtered_action_i, 4.0 rad/s)
   The PPO policy actively balances ankles, hips, knees, and arms throughout the lift
   using IMU and joint feedback—no open-loop blind Stage 2 handoff.
2. High-Inertia Action Filter (filter_alpha = 0.80) + Hardware Slew-Rate Limiter (4.0 rad/s):
   Eliminates abrupt jumps, twitching, or floor slamming.
3. Domain Randomization (Sim-to-Real):
   Randomizes torso mass (+/- 10%), CoM offset (+/- 12mm), floor friction (+/- 25%),
   and tangled initial limb configurations on every reset.
4. 2nd-Order Jerk + Rate Penalty in Reward for smooth, organic motion.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from rl_simulation.bridge.simulated_standup import SimulatedStandupManager
from rl_simulation.core.pulse_adapter import PulseAdapter


class AiNexStandupEnv(gym.Env):
    """
    Gymnasium environment for Humanoid Fall Reorientation & Posture Alignment on AiNex.
    Enforces hardware-grade smooth motor dynamics at 50 Hz control over 500 Hz MuJoCo physics.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 50,
    }

    def __init__(
        self,
        scene_xml_path: Optional[str] = None,
        max_episode_steps: int = 480,  # 9.6 seconds @ 50 Hz (covers full supine/prone recovery)
        initial_fall_mode: str = "prone",
        enable_domain_randomization: bool = True,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.max_episode_steps = int(max_episode_steps)
        self.initial_fall_mode = initial_fall_mode
        self.enable_domain_randomization = bool(enable_domain_randomization)
        self.render_mode = render_mode

        # 1. Load MuJoCo Model
        if scene_xml_path is None:
            rl_dir = Path(__file__).resolve().parent.parent.parent
            scene_xml_path = str(rl_dir / "assets" / "scene.xml")

        self.scene_path = Path(scene_xml_path)
        if not self.scene_path.is_file():
            raise FileNotFoundError(f"MuJoCo scene XML not found: {self.scene_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)

        self.dt_sim = float(self.model.opt.timestep)  # 0.002 s
        self.n_substeps = 10
        self.control_dt = self.dt_sim * self.n_substeps  # 0.020 s
        self.reference_duration = 8.0  # Reference duration for normalized sim_time obs

        # 2. Kinematics and Actuators
        self.adapter = PulseAdapter(profile="hiwonder_urdf_raw")
        self.nominal_pulses = self.adapter.get_pose_pulses("walk_ready")

        # 20 controlled servos: 1..12 legs + 13..20 arms
        self.active_servo_ids = list(range(1, 21))
        self.active_joint_names = [self.adapter.get_target_joint_name(sid) for sid in self.active_servo_ids]

        self.active_qpos_indices = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
             for jn in self.active_joint_names],
            dtype=np.int32,
        )
        self.active_dof_indices = np.array(
            [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
             for jn in self.active_joint_names],
            dtype=np.int32,
        )

        # Mapping from active servo index to MuJoCo actuator index
        self.servo_to_actuator_idx = np.zeros(20, dtype=np.int32)
        for i, sid in enumerate(self.active_servo_ids):
            jname = self.active_joint_names[i]
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            act_id = -1
            for a in range(self.model.nu):
                if self.model.actuator_trnid[a, 0] == jid:
                    act_id = a
                    break
            if act_id == -1:
                raise ValueError(f"No actuator found driving joint {jname} (servo {sid})")
            self.servo_to_actuator_idx[i] = act_id

        # 3. Kinematic Standup & Posture Manager
        self.standup_manager = SimulatedStandupManager(adapter=self.adapter)
        self.current_fall_mode = self.initial_fall_mode

        # Residual RL authority (radians) around progressive reference trajectory q_ref(t)
        # Bounded to +/- 0.10..0.20 rad so PPO balances & untangles without breaking the base lift
        self.residual_scale = np.array([
            0.12,  # 01 l_ank_roll
            0.12,  # 02 r_ank_roll
            0.15,  # 03 l_ank_pitch
            0.15,  # 04 r_ank_pitch
            0.15,  # 05 l_knee
            0.15,  # 06 r_knee
            0.15,  # 07 l_hip_pitch
            0.15,  # 08 r_hip_pitch
            0.12,  # 09 l_hip_roll
            0.12,  # 10 r_hip_roll
            0.10,  # 11 l_hip_yaw
            0.10,  # 12 r_hip_yaw
            0.20,  # 13 l_sho_pitch
            0.20,  # 14 r_sho_pitch
            0.18,  # 15 l_sho_roll
            0.18,  # 16 r_sho_roll
            0.15,  # 17 l_el_yaw
            0.15,  # 18 r_el_yaw
            0.15,  # 19 l_el_pitch
            0.15,  # 20 r_el_pitch
        ], dtype=np.float32)

        self.base_link_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._base_torso_mass = float(self.model.body_mass[self.base_link_id])
        self._base_torso_ipos = np.copy(self.model.body_ipos[self.base_link_id])
        self._base_floor_friction = float(self.model.geom_friction[self.floor_geom_id, 0])
        self.target_standing_height = 0.207

        # Sensors
        self.sensor_accel_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accel")
        self.sensor_gyro_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        self.sensor_ltouch_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "l_foot_touch")
        self.sensor_rtouch_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "r_foot_touch")
        self.accel_adr = self.model.sensor_adr[self.sensor_accel_id]
        self.gyro_adr = self.model.sensor_adr[self.sensor_gyro_id]
        self.ltouch_adr = self.model.sensor_adr[self.sensor_ltouch_id]
        self.rtouch_adr = self.model.sensor_adr[self.sensor_rtouch_id]

        # 4. Spaces: 20 continuous actuator actions [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(20,),
            dtype=np.float32,
        )

        # Observation space: 53 dimensions
        self.observation_space = spaces.Box(
            low=-50.0,
            high=50.0,
            shape=(53,),
            dtype=np.float32,
        )

        # 5. High-Inertia Action Filter & Slew-Rate Limiter (Simulating Real Servo Firmware)
        self.filter_alpha = 0.80  # 80% inertia + 20% new action: smooths out twitches over 250ms
        self.filtered_action = np.zeros(20, dtype=np.float32)
        self.prev_action = np.zeros(20, dtype=np.float32)
        self.prev_prev_action = np.zeros(20, dtype=np.float32)

        # Physical servo slew rate: max 4.0 rad/s -> max 0.080 rad per 20ms step
        self.max_angular_vel = 4.0  # rad/s
        self.max_step_change = float(self.max_angular_vel * self.control_dt)  # 0.080 rad (~4.58 deg)
        self.current_ctrl = np.zeros(20, dtype=np.float32)

        self.step_count = 0
        self.aligned_counter = 0
        self.standing_counter = 0
        self.target_mode = "prone"
        self.q_target = np.zeros(20, dtype=np.float32)
        self.target_pitch = 0.0
        self.target_roll = 0.0
        self._viewer = None

    @staticmethod
    def _euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
        """Convert Euler angles (roll, pitch, yaw in radians) to Hamilton unit quaternion [w, x, y, z]."""
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)

        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        return np.array([w, x, y, z], dtype=np.float64)

    def _get_lowest_geom_z(self) -> float:
        """Compute exact lowest floor clearance across all collision geoms."""
        lowest = 999.0
        for gid in range(1, self.model.ngeom):
            if self.model.geom_contype[gid] == 0:
                continue
            z_c = float(self.data.geom_xpos[gid, 2])
            R = self.data.geom_xmat[gid].reshape(3, 3)
            gtype = self.model.geom_type[gid]
            size = self.model.geom_size[gid]
            if gtype == 6:  # Box
                half_z = abs(R[2, 0]) * size[0] + abs(R[2, 1]) * size[1] + abs(R[2, 2]) * size[2]
            elif gtype == 2:  # Sphere
                half_z = float(size[0])
            elif gtype == 3:  # Capsule
                half_z = max(abs(R[2, 0]), abs(R[2, 1]), abs(R[2, 2])) * size[1] + size[0]
            else:
                half_z = float(max(size[0], size[1], size[2]))
            bottom_z = z_c - half_z
            if bottom_z < lowest:
                lowest = bottom_z
        return lowest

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
            fric_factor = float(self.np_random.uniform(0.75, 1.25))
            self.model.geom_friction[self.floor_geom_id, 0] = self._base_floor_friction * fric_factor
        else:
            self.model.body_mass[self.base_link_id] = self._base_torso_mass
            self.model.body_ipos[self.base_link_id] = np.copy(self._base_torso_ipos)
            self.model.geom_friction[self.floor_geom_id, 0] = self._base_floor_friction

        # 2. Determine Fall Mode
        mode = self.initial_fall_mode
        if options and "fall_mode" in options:
            mode = options["fall_mode"]
        elif mode == "random":
            mode = self.np_random.choice(
                ["prone", "supine", "lateral_left", "lateral_right", "crouch"],
                p=[0.30, 0.25, 0.18, 0.18, 0.09],
            )
        self.current_fall_mode = mode

        # 2. Determine Target Basin S_0
        if mode in ("lateral_left", "lateral_right", "lateral"):
            self.target_mode = "lateral"
        elif mode in ("supine", "lateral_left_supine", "lateral_right_supine"):
            self.target_mode = "supine"
        elif mode == "crouch":
            self.target_mode = "crouch"
        else:
            self.target_mode = "prone"

        self.q_target, self.target_pitch, self.target_roll = self.standup_manager.get_canonical_target(self.target_mode)

        # 3. Spawn Initial Posture & Perturb Limbs (Simulating Tangled Post-Fall State)
        init_pulses, pitch_base, z_init = self.standup_manager.get_initial_posture(mode)
        pitch_base, roll_base, yaw_base = self.standup_manager.get_initial_orientation(mode)

        # Apply base posture pulses
        self.adapter.apply_pulses_to_mujoco(self.model, self.data, init_pulses, set_qpos=True, set_ctrl=True)

        # Tangled limb perturbations (random offsets to simulate chaotic fall)
        if mode in ("prone", "supine", "lateral_left", "lateral_right"):
            limb_noise = self.np_random.uniform(-0.35, 0.35, size=20).astype(np.float32)
            for i, sid in enumerate(self.active_servo_ids):
                qpos_idx = self.active_qpos_indices[i]
                jmin, jmax = self.model.jnt_range[self.model.jnt_qposadr.tolist().index(qpos_idx)]
                self.data.qpos[qpos_idx] = np.clip(self.data.qpos[qpos_idx] + limb_noise[i], jmin, jmax)

        # Orientation noise
        pitch_val = pitch_base + float(self.np_random.uniform(-0.04, 0.04))
        roll_val = roll_base + float(self.np_random.uniform(-0.04, 0.04))
        yaw_val = yaw_base + float(self.np_random.uniform(-0.04, 0.04))

        quat = self._euler_to_quat(roll_val, pitch_val, yaw_val)
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = z_init
        self.data.qpos[3:7] = quat

        # Lower robot flush to floor
        mujoco.mj_forward(self.model, self.data)
        lowest_z = self._get_lowest_geom_z()
        self.data.qpos[2] -= (lowest_z - 0.001)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Settle physics for 5 substeps
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)

        # Initialize smooth control buffers to current actual joint positions
        for i, sid in enumerate(self.active_servo_ids):
            act_id = self.servo_to_actuator_idx[i]
            q_actual = float(self.data.qpos[self.active_qpos_indices[i]])
            self.current_ctrl[i] = q_actual
            self.data.ctrl[act_id] = q_actual

        self.step_count = 0
        self.aligned_counter = 0
        self.standing_counter = 0
        self.filtered_action[:] = 0.0
        self.prev_action[:] = 0.0
        self.prev_prev_action[:] = 0.0

        obs = self._get_obs()
        roll, pitch = float(obs[0]), float(obs[1])
        return obs, {
            "fall_mode": mode,
            "target_mode": self.target_mode,
            "torso_height": float(self.data.qpos[2]),
            "pitch_deg": math.degrees(pitch),
            "roll_deg": math.degrees(roll),
        }

    def step_kinematic_target(self, q_ref: np.ndarray) -> None:
        """Apply one 50 Hz slew-limited kinematic target step during Stage 2 handoff."""
        for i in range(20):
            act_id = self.servo_to_actuator_idx[i]
            ctrl_min, ctrl_max = self.model.actuator_ctrlrange[act_id]
            target_rad = float(np.clip(q_ref[i], ctrl_min, ctrl_max))
            delta = float(np.clip(target_rad - self.current_ctrl[i], -self.max_step_change, self.max_step_change))
            self.current_ctrl[i] += delta
            self.data.ctrl[act_id] = self.current_ctrl[i]

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # 1. High-Inertia Low-Pass Filter on neural network action (alpha=0.80)
        self.filtered_action = self.filter_alpha * self.filtered_action + (1.0 - self.filter_alpha) * action

        # 2. Progressive Base Reference + Residual RL + Hardware Slew-Rate Limiter (4.0 rad/s)
        t_curr = self.step_count * self.control_dt
        q_ref = self.standup_manager.get_ref_joint_rads(t_curr, mode=self.target_mode)
        t_traj_end = self.standup_manager.get_stage2_duration(self.target_mode)
        phase_progress = min(t_curr / max(t_traj_end, 1e-3), 1.0)

        for i in range(20):
            act_id = self.servo_to_actuator_idx[i]
            target_rad = float(q_ref[i] + self.residual_scale[i] * self.filtered_action[i])
            ctrl_min, ctrl_max = self.model.actuator_ctrlrange[act_id]
            target_rad = float(np.clip(target_rad, ctrl_min, ctrl_max))

            delta = float(np.clip(target_rad - self.current_ctrl[i], -self.max_step_change, self.max_step_change))
            self.current_ctrl[i] += delta
            self.data.ctrl[act_id] = self.current_ctrl[i]

        # 3. Step MuJoCo physics (10 substeps of 0.002s = 0.020s at 50 Hz)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        z_torso = float(self.data.qpos[2])
        roll, pitch = float(obs[0]), float(obs[1])
        l_contact = float(obs[50])
        r_contact = float(obs[51])

        q_active = self.data.qpos[self.active_qpos_indices].astype(np.float32)
        qdot_active = self.data.qvel[self.active_dof_indices].astype(np.float32)

        # -------------------------------------------------------------
        # CONTINUOUS RESIDUAL STANDUP REWARD (FLOOR -> BIPEDAL STAND)
        # -------------------------------------------------------------
        # 1. Trajectory & joint coordination tracking
        joint_errors = np.abs(q_active - q_ref)
        mean_joint_err = float(np.mean(joint_errors))
        r_track = 1.5 * math.exp(-mean_joint_err / 0.35)

        # 2. Upright torso alignment (weighted progressively as robot rises)
        upright_weight = 0.25 + 0.75 * phase_progress
        pitch_err = abs(pitch - math.radians(7.6))
        roll_err = abs(roll)
        r_upright = upright_weight * 4.5 * math.exp(-pitch_err / 0.35) * math.exp(-roll_err / 0.25)

        # 3. Torso elevation gated by orientation (prevents headstand/downward-dog reward hacking)
        orient_gate = math.exp(-roll_err / 0.35) * math.exp(-max(0.0, pitch_err - 0.35) / 0.60)
        z_progress = np.clip((z_torso - 0.06) / (self.target_standing_height - 0.06), 0.0, 1.1)
        r_height = 5.0 * float(z_progress) * orient_gate

        # 4. Double foot contact & kinetic settling in upright phase
        r_feet = 1.2 * (0.5 * (l_contact + r_contact)) * upright_weight
        vel_norm = float(np.linalg.norm(qdot_active))
        r_vel = 0.6 * math.exp(-vel_norm / 2.0) * (1.0 if z_torso >= 0.16 else 0.2)

        # 5. Time-step penalty prevents staying on floor to farm tracking rewards
        c_time = 1.6

        # 6. Smoothness regularizers (effort, rate, 2nd-order jerk)
        c_effort = 0.025 * float(np.sum(action ** 2))
        c_rate = 0.015 * float(np.sum((action - self.prev_action) ** 2))
        jerk = self.filtered_action - 2.0 * self.prev_action + self.prev_prev_action
        c_jerk = 0.025 * float(np.sum(jerk ** 2))

        reward = float(r_track + r_upright + r_height + r_feet + r_vel - c_time - c_effort - c_rate - c_jerk)

        self.prev_prev_action = np.copy(self.prev_action)
        self.prev_action = np.copy(self.filtered_action)

        # -------------------------------------------------------------
        # STANDING SUCCESS & TERMINATION
        # -------------------------------------------------------------
        is_standing = bool(
            z_torso >= 0.188
            and abs(pitch) < math.radians(16.0)
            and abs(roll) < math.radians(16.0)
        )
        if is_standing:
            self.standing_counter += 1
        else:
            self.standing_counter = max(0, self.standing_counter - 1)

        is_aligned = bool(mean_joint_err < 0.25 and roll_err < math.radians(22.0))
        if is_aligned:
            self.aligned_counter += 1
        else:
            self.aligned_counter = max(0, self.aligned_counter - 1)

        is_success = bool(self.standing_counter >= 15)
        if is_success:
            reward += 200.0

        terminated = bool(is_success)
        truncated = bool(self.step_count >= self.max_episode_steps)

        info = {
            "torso_height": z_torso,
            "pitch_deg": math.degrees(pitch),
            "roll_deg": math.degrees(roll),
            "mean_joint_error": mean_joint_err,
            "phase_progress": float(phase_progress),
            "is_aligned": is_aligned,
            "is_standing": is_standing,
            "is_success": is_success,
            "aligned_counter": self.aligned_counter,
            "standing_counter": self.standing_counter,
            "fall_mode": self.current_fall_mode,
            "target_mode": self.target_mode,
            "reward_track": float(r_track),
            "reward_upright": float(r_upright),
            "reward_height": float(r_height),
            "cost_jerk": float(c_jerk),
        }
        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        # Rotation matrix orientation representation
        R = self.data.xmat[self.base_link_id].reshape(3, 3)
        roll = math.asin(float(np.clip(R[2, 1], -1.0, 1.0)))
        pitch = math.atan2(-float(R[2, 0]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))

        # Smooth conditioned sensor data (avoid high-g contact spikes from destabilizing policy)
        gyro = np.clip(self.data.sensordata[self.gyro_adr : self.gyro_adr + 3], -10.0, 10.0)
        accel = np.clip(self.data.sensordata[self.accel_adr : self.accel_adr + 3], -25.0, 25.0)
        height = np.array([self.data.qpos[2]], dtype=np.float32)

        q_active = self.data.qpos[self.active_qpos_indices].astype(np.float32)
        qdot_active = np.clip(self.data.qvel[self.active_dof_indices].astype(np.float32), -15.0, 15.0)
        l_touch = 1.0 if float(self.data.sensordata[self.ltouch_adr]) > 0.05 else 0.0
        r_touch = 1.0 if float(self.data.sensordata[self.rtouch_adr]) > 0.05 else 0.0
        foot_contacts = np.array([l_touch, r_touch], dtype=np.float32)

        # Normalised simulation time [0, 1] for observation consistency (8.0s nominal span)
        sim_time = self.step_count * self.control_dt
        sim_time_norm = np.array([min(sim_time / self.reference_duration, 1.0)], dtype=np.float32)

        obs = np.concatenate([
            np.array([roll, pitch, yaw], dtype=np.float32),  # 3
            gyro.astype(np.float32),                          # 3
            accel.astype(np.float32),                         # 3
            height,                                           # 1
            q_active,                                         # 20
            qdot_active,                                      # 20
            foot_contacts,                                    # 2
            sim_time_norm,                                    # 1 → total 53
        ])
        return np.clip(obs, -50.0, 50.0).astype(np.float32)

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

    def close(self):
        if hasattr(self, "_viewer") and self._viewer is not None:
            self._viewer.close()
            self._viewer = None
