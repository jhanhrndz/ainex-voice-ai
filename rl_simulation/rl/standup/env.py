"""
AiNex Standup Environment (Humanoid Fall Recovery).

Task 2: Auto-recuperación de caídas (Standup Recovery)
- Recovers robot from prone (decúbito prono / boca abajo) and supine (decúbito supino / boca arriba).
- Full 20-DOF active control (12 legs + 8 arms for pushing off the ground).
- Dynamic joint limits enabling knees to tuck and arms to push against the floor.
- Observation space: IMU (roll, pitch, yaw), gyros, accels, joint states, contact forces (52 dims).
- Reward: Torso height elevation, upright vertical alignment, standing stability, foot grounding.
- Early termination when standing upright steadily for 25 consecutive steps.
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

from rl_simulation.core.pulse_adapter import PulseAdapter


class AiNexStandupEnv(gym.Env):
    """
    Gymnasium environment for Humanoid Standup learning on the AiNex robot.
    Operates at 50 Hz control rate over MuJoCo 500 Hz physics stepping.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 50,
    }

    def __init__(
        self,
        scene_xml_path: Optional[str] = None,
        max_episode_steps: int = 300,  # 6.0 seconds @ 50 Hz
        initial_fall_mode: str = "prone",  # "prone", "crouch", "supine", "random"
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.max_episode_steps = int(max_episode_steps)
        self.initial_fall_mode = initial_fall_mode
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

        # 2. Kinematics and Actuators
        self.adapter = PulseAdapter(profile="nelson_empirical")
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

        # Precise mapping from active servo ID to MuJoCo actuator index
        # (Resolves URDF/Nelson empirical difference where servos 17/18=yaw, 19/20=pitch)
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

        # Joint-specific action scale ranges (radians) around nominal posture:
        # Constrain lateral ankle and hip roll to 0.20 rad to prevent rolling onto sides
        self.joint_action_ranges = np.array([
            0.20,  # 01 l_ank_roll (constrained for lateral stability)
            0.20,  # 02 r_ank_roll (constrained for lateral stability)
            0.60,  # 03 l_ank_pitch
            0.60,  # 04 r_ank_pitch
            1.20,  # 05 l_knee
            1.20,  # 06 r_knee
            1.00,  # 07 l_hip_pitch
            1.00,  # 08 r_hip_pitch
            0.20,  # 09 l_hip_roll (constrained for lateral stability)
            0.20,  # 10 r_hip_roll (constrained for lateral stability)
            0.25,  # 11 l_hip_yaw
            0.25,  # 12 r_hip_yaw
            1.20,  # 13 l_sho_pitch (centered for push-up)
            1.20,  # 14 r_sho_pitch (centered for push-up)
            0.40,  # 15 l_sho_roll (tucked under chest at natural width)
            0.40,  # 16 r_sho_roll (tucked under chest at natural width)
            0.50,  # 17 l_el_yaw
            0.50,  # 18 r_el_yaw
            1.00,  # 19 l_el_pitch (elbow push flexion)
            1.00,  # 20 r_el_pitch (elbow push flexion)
        ], dtype=np.float32)

        # Standup-ready nominal joint posture:
        # Legs: walk_ready crouch
        # Arms: shoulders pitched forward (+1.2 rad) & tucked directly under chest (±1.35 rad) with bent elbows (-1.2 rad)
        #       placing palms directly on the floor in front of chest at natural shoulder width (~18 cm span) ready to push.
        self.nominal_rads = np.zeros(20, dtype=np.float32)
        for i, sid in enumerate(self.active_servo_ids):
            if sid <= 12:
                self.nominal_rads[i] = self.adapter.pulse_to_rad(sid, self.nominal_pulses[sid])
            elif sid in (13, 14):
                self.nominal_rads[i] = 1.20  # shoulders pitched forward
            elif sid == 15:
                self.nominal_rads[i] = -1.35  # left shoulder under chest (natural shoulder width)
            elif sid == 16:
                self.nominal_rads[i] = 1.35   # right shoulder under chest (natural shoulder width)
            elif sid in (17, 18):
                self.nominal_rads[i] = 0.00   # neutral elbow yaw
            elif sid in (19, 20):
                self.nominal_rads[i] = -1.20  # elbows bent ready to press

        self.base_link_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.target_standing_height = 0.207

        # Sensor addresses in data.sensordata
        self.sensor_accel_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accel")
        self.sensor_gyro_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        self.sensor_ltouch_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "l_foot_touch")
        self.sensor_rtouch_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "r_foot_touch")
        self.accel_adr = self.model.sensor_adr[self.sensor_accel_id]
        self.gyro_adr = self.model.sensor_adr[self.sensor_gyro_id]
        self.ltouch_adr = self.model.sensor_adr[self.sensor_ltouch_id]
        self.rtouch_adr = self.model.sensor_adr[self.sensor_rtouch_id]

        # 3. Spaces: 20 continuous actuator actions [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(20,),
            dtype=np.float32,
        )

        # Observation space: 52 dimensions
        self.observation_space = spaces.Box(
            low=-50.0,
            high=50.0,
            shape=(52,),
            dtype=np.float32,
        )

        # Action low-pass filter factor (0.60 = smooth, stable response without servo jerk)
        self.filter_alpha = 0.60
        self.filtered_action = np.zeros(20, dtype=np.float32)

        self.step_count = 0
        self.standing_counter = 0
        self.prev_action = np.zeros(20, dtype=np.float32)
        self._viewer = None

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Determine fall mode
        mode = self.initial_fall_mode
        if mode == "random":
            mode = "crouch" if self.np_random.random() < 0.5 else "prone"

        # Initialize joint pulses based on posture mode
        init_pulses = dict(self.nominal_pulses)
        if mode == "crouch":
            # Cuclillas: knees bent, hips flexed forward, ankles pitched, feet flat
            init_pulses[3] = 700  # l_ank_pitch
            init_pulses[4] = 300  # r_ank_pitch
            init_pulses[5] = 700  # l_knee
            init_pulses[6] = 300  # r_knee
            init_pulses[7] = 300  # l_hip_pitch
            init_pulses[8] = 700  # r_hip_pitch
            pitch_angle = self.np_random.uniform(-0.03, 0.03)
            yaw_noise = self.np_random.uniform(-0.03, 0.03)
        elif mode == "prone":
            # Decúbito prono con recogida cuadrupédica (Hiwonder lie_to_stand.d6a fase 1)
            init_pulses[3] = 830  # l_ank_pitch
            init_pulses[4] = 170  # r_ank_pitch
            init_pulses[5] = 740  # l_knee
            init_pulses[6] = 260  # r_knee
            init_pulses[7] = 120  # l_hip_pitch
            init_pulses[8] = 880  # r_hip_pitch
            init_pulses[13] = 700 # l_sho_pitch
            init_pulses[14] = 300 # r_sho_pitch
            init_pulses[15] = 200 # l_sho_roll
            init_pulses[16] = 800 # r_sho_roll
            init_pulses[17] = 300 # l_el_pitch
            init_pulses[18] = 700 # r_el_pitch
            pitch_angle = -math.radians(45.0) + self.np_random.uniform(-0.05, 0.05)
            yaw_noise = self.np_random.uniform(-0.05, 0.05)
        else:
            # Decúbito supino (boca arriba): pitch ~ +90 deg
            pitch_angle = math.pi / 2.0 + self.np_random.uniform(-0.08, 0.08)
            yaw_noise = self.np_random.uniform(-0.05, 0.05)

        # Apply posture to joints
        self.adapter.apply_pulses_to_mujoco(self.model, self.data, init_pulses, set_qpos=True, set_ctrl=True)

        # Position robot lying/crouching on the floor without initial floor penetration
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = 0.30  # Start elevated
        self.data.qpos[3] = math.cos(pitch_angle / 2.0)
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = math.sin(pitch_angle / 2.0)
        self.data.qpos[6] = math.sin(yaw_noise / 2.0)

        # Compute lowest point among all robot collision geoms
        mujoco.mj_forward(self.model, self.data)
        lowest_z = 999.0
        for gid in range(1, self.model.ngeom):
            g_z = float(self.data.geom_xpos[gid, 2] - np.max(self.model.geom_size[gid]))
            if g_z < lowest_z:
                lowest_z = g_z

        # Lower robot until lowest geom touches floor flush (z = 0.002)
        self.data.qpos[2] -= (lowest_z - 0.002)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Let physics settle onto floor for 5 substeps
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)

        self.step_count = 0
        self.standing_counter = 0
        self.prev_action = np.zeros(20, dtype=np.float32)
        self.filtered_action[:] = 0.0

        obs = self._get_obs()
        roll, pitch = float(obs[0]), float(obs[1])
        return obs, {
            "fall_mode": mode,
            "torso_height": float(self.data.qpos[2]),
            "pitch_deg": math.degrees(pitch),
            "roll_deg": math.degrees(roll),
        }

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # 1. Low-Pass Filter on actions to prevent jerky servo movements
        self.filtered_action = self.filter_alpha * self.filtered_action + (1.0 - self.filter_alpha) * action

        # 2. Apply control action scaled per joint range and clipped to valid actuator limits
        for i, sid in enumerate(self.active_servo_ids):
            act_id = self.servo_to_actuator_idx[i]
            target_rad = self.nominal_rads[i] + self.joint_action_ranges[i] * self.filtered_action[i]
            ctrl_min, ctrl_max = self.model.actuator_ctrlrange[act_id]
            self.data.ctrl[act_id] = np.clip(target_rad, ctrl_min, ctrl_max)

        # 3. Step MuJoCo physics (10 substeps of 0.002s = 0.020s at 50 Hz)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        # 4. State observations & orientation
        obs = self._get_obs()
        z_torso = float(self.data.qpos[2])
        roll, pitch = float(obs[0]), float(obs[1])

        # 5. Anti-Cheat Multicriteria Standup Reward Shaping
        height_progress = max(0.0, (z_torso - 0.08) / (self.target_standing_height - 0.08))
        l_touch = float(obs[-2])
        r_touch = float(obs[-1])
        feet_touch_factor = (l_touch + r_touch) / 2.0

        # A. Side-roll penalty (strictly penalizes any lateral roll deviation)
        abs_roll = abs(roll)
        c_side_roll = 4.0 * (abs_roll ** 2)

        # B. Progressive height elevation (Anti-cheat: requires foot contact if elevated)
        if abs_roll > math.radians(45.0):
            r_height = 0.0  # Zero height reward if lying sideways or on back
        elif z_torso > 0.13:
            r_height = 4.0 * min(height_progress, 1.25) * (0.2 + 0.8 * feet_touch_factor)
        else:
            r_height = 2.0 * min(height_progress, 1.0)

        # C. Upright vertical orientation reward (pitch -> 0, roll -> 0)
        upright_factor = max(0.0, math.cos(pitch)) * max(0.0, math.cos(roll))
        r_upright = 4.0 * (upright_factor ** 3) if (z_torso > 0.14 and abs_roll < math.radians(25.0)) else 0.0

        # D. Foot ground support reward (proportional to elevation)
        r_feet = 2.0 * feet_touch_factor * min(height_progress, 1.0)

        # E. Knee tuck / crouch progression (encourages legs tucking under elevated torso)
        knee_flex = (abs(float(self.data.qpos[self.active_qpos_indices[4]])) + abs(float(self.data.qpos[self.active_qpos_indices[5]]))) / 2.0
        r_tuck = 1.5 * min(knee_flex / 1.5, 1.0) if (z_torso > 0.10 and abs_roll < math.radians(30.0)) else 0.0

        # F. Standing stability & success (strict criteria: BOTH feet planted, vertical upright)
        is_standing = bool(
            z_torso >= 0.190
            and abs(pitch) < math.radians(14.0)
            and abs_roll < math.radians(14.0)
            and l_touch > 0.4
            and r_touch > 0.4
        )

        if is_standing:
            self.standing_counter += 1
            r_standing = 8.0 + 0.3 * min(self.standing_counter, 50)
        else:
            self.standing_counter = max(0, self.standing_counter - 1)
            r_standing = 0.0

        # G. Effort, smoothness, and arm symmetry costs
        c_effort = 0.003 * float(np.sum(action ** 2))
        c_smoothness = 0.010 * float(np.sum((action - self.prev_action) ** 2))

        # Arm symmetry cost: enforces coordinated bilateral push (arms mirror each other)
        # (idx 12/13=sho_pitch, 14/15=sho_roll, 16/17=el_yaw, 18/19=el_pitch)
        asym_sho_pitch = (self.filtered_action[12] - self.filtered_action[13]) ** 2
        asym_sho_roll = (self.filtered_action[14] + self.filtered_action[15]) ** 2
        asym_el_yaw = (self.filtered_action[16] + self.filtered_action[17]) ** 2
        asym_el_pitch = (self.filtered_action[18] - self.filtered_action[19]) ** 2
        c_arm_asym = 0.030 * float(asym_sho_pitch + asym_sho_roll + asym_el_yaw + asym_el_pitch)

        reward = float(
            r_height + r_upright + r_feet + r_tuck + r_standing
            - c_side_roll - c_effort - c_smoothness - c_arm_asym
        )
        self.prev_action = np.copy(action)

        # Early success termination: if standing steadily for 20 steps (0.40 s)
        is_success = bool(self.standing_counter >= 20)
        if is_success:
            reward += 15.0

        # Fall termination: in crouch mode, terminate immediately if the robot falls
        is_fall = bool(
            self.initial_fall_mode == "crouch"
            and self.step_count > 10
            and (abs_roll > math.radians(35.0) or abs(pitch) > math.radians(40.0) or z_torso < 0.12)
        )
        if is_fall:
            reward -= 5.0

        terminated = bool(is_success or is_fall)
        truncated = bool(self.step_count >= self.max_episode_steps)

        info = {
            "torso_height": z_torso,
            "pitch_deg": math.degrees(pitch),
            "roll_deg": math.degrees(roll),
            "is_standing": is_standing,
            "is_success": is_success,
            "standing_counter": self.standing_counter,
            "reward_height": float(r_height),
            "reward_upright": float(r_upright),
            "cost_arm_asym": float(c_arm_asym),
        }
        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        w, x, y, z = self.data.qpos[3:7]
        sinp = 2.0 * (w * y - z * x)
        pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        gyro = np.copy(self.data.sensordata[self.gyro_adr : self.gyro_adr + 3])
        accel = np.copy(self.data.sensordata[self.accel_adr : self.accel_adr + 3])
        height = np.array([self.data.qpos[2]], dtype=np.float32)

        q_active = self.data.qpos[self.active_qpos_indices].astype(np.float32)
        qdot_active = self.data.qvel[self.active_dof_indices].astype(np.float32)
        l_touch = 1.0 if float(self.data.sensordata[self.ltouch_adr]) > 0.05 else 0.0
        r_touch = 1.0 if float(self.data.sensordata[self.rtouch_adr]) > 0.05 else 0.0
        foot_contacts = np.array([l_touch, r_touch], dtype=np.float32)

        obs = np.concatenate([
            np.array([roll, pitch, yaw], dtype=np.float32),
            gyro.astype(np.float32),
            accel.astype(np.float32),
            height,
            q_active,
            qdot_active,
            foot_contacts,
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
