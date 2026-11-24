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

from rl_simulation.bridge.simulated_standup import SimulatedStandupManager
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

        # 3. Kinematic Standup Reference Trajectory Generator
        self.standup_manager = SimulatedStandupManager(adapter=self.adapter)
        self.current_fall_mode = self.initial_fall_mode

        # Residual RL action scale authority (radians) around kinematic reference q_ref(t):
        # Constrained to prevent self-collision or tipping while granting sufficient balance authority.
        self.residual_scale = np.array([
            0.12,  # 01 l_ank_roll
            0.12,  # 02 r_ank_roll
            0.22,  # 03 l_ank_pitch
            0.22,  # 04 r_ank_pitch
            0.22,  # 05 l_knee
            0.22,  # 06 r_knee
            0.25,  # 07 l_hip_pitch
            0.25,  # 08 r_hip_pitch
            0.12,  # 09 l_hip_roll
            0.12,  # 10 r_hip_roll
            0.08,  # 11 l_hip_yaw
            0.08,  # 12 r_hip_yaw
            0.20,  # 13 l_sho_pitch
            0.20,  # 14 r_sho_pitch
            0.15,  # 15 l_sho_roll
            0.15,  # 16 r_sho_roll
            0.10,  # 17 l_el_yaw
            0.10,  # 18 r_el_yaw
            0.20,  # 19 l_el_pitch
            0.20,  # 20 r_el_pitch
        ], dtype=np.float32)

        # Standup-ready nominal joint posture (fallback / reference)
        self.nominal_rads = np.zeros(20, dtype=np.float32)
        for i, sid in enumerate(self.active_servo_ids):
            self.nominal_rads[i] = self.adapter.pulse_to_rad(sid, self.nominal_pulses[sid])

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

        # 4. Spaces: 20 continuous actuator actions [-1, 1]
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

        # Action low-pass filter factor (0.70 = ultra-smooth, stable response without servo jerk)
        self.filter_alpha = 0.70
        self.filtered_action = np.zeros(20, dtype=np.float32)

        self.step_count = 0
        self.standing_counter = 0
        self.prev_action = np.zeros(20, dtype=np.float32)
        self.prev_prev_action = np.zeros(20, dtype=np.float32)
        self._viewer = None

    def _get_lowest_geom_z(self) -> float:
        """Compute exact analytical lowest floor clearance across all collision geoms."""
        lowest = 999.0
        for gid in range(1, self.model.ngeom):
            if self.model.geom_contype[gid] == 0:
                continue
            z_c = float(self.data.geom_xpos[gid, 2])
            R = self.data.geom_xmat[gid].reshape(3, 3)
            gtype = self.model.geom_type[gid]
            size = self.model.geom_size[gid]
            if gtype == 6:  # Box (e.g. feet)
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

        # Determine fall mode
        mode = self.initial_fall_mode
        if options and "fall_mode" in options:
            mode = options["fall_mode"]
        elif mode == "random":
            mode = self.np_random.choice(["prone", "supine", "crouch"], p=[0.45, 0.45, 0.10])
        self.current_fall_mode = mode

        # Query initial keyframe posture and orientation from standup manager
        init_pulses, pitch_base, z_init = self.standup_manager.get_initial_posture(mode)
        pitch_angle = pitch_base + float(self.np_random.uniform(-0.03, 0.03))
        yaw_noise = float(self.np_random.uniform(-0.03, 0.03))

        # Apply posture to joints
        self.adapter.apply_pulses_to_mujoco(self.model, self.data, init_pulses, set_qpos=True, set_ctrl=True)

        # Position robot lying/crouching on the floor without initial floor penetration
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = z_init
        self.data.qpos[3] = math.cos(pitch_angle / 2.0)
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = math.sin(pitch_angle / 2.0)
        self.data.qpos[6] = math.sin(yaw_noise / 2.0)

        # Lower robot until lowest geom touches floor flush (z = 0.001)
        mujoco.mj_forward(self.model, self.data)
        lowest_z = self._get_lowest_geom_z()
        self.data.qpos[2] -= (lowest_z - 0.001)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Let physics settle onto floor for 5 substeps
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)

        self.step_count = 0
        self.standing_counter = 0
        self.prev_action = np.zeros(20, dtype=np.float32)
        self.prev_prev_action = np.zeros(20, dtype=np.float32)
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

        # 2. Kinematic Reference Pose at simulation time t
        sim_time = self.step_count * self.control_dt
        q_ref = self.standup_manager.get_ref_joint_rads(sim_time, mode=self.current_fall_mode)

        # 3. Apply residual control action scaled per joint range and clipped to valid actuator limits
        for i, sid in enumerate(self.active_servo_ids):
            act_id = self.servo_to_actuator_idx[i]
            target_rad = q_ref[i] + self.residual_scale[i] * self.filtered_action[i]
            ctrl_min, ctrl_max = self.model.actuator_ctrlrange[act_id]
            self.data.ctrl[act_id] = np.clip(target_rad, ctrl_min, ctrl_max)

        # 4. Step MuJoCo physics (10 substeps of 0.002s = 0.020s at 50 Hz)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        # 5. State observations & orientation
        obs = self._get_obs()
        z_torso = float(self.data.qpos[2])
        roll, pitch = float(obs[0]), float(obs[1])

        # 6. Anti-Cheat Multicriteria Standup Reward Shaping
        height_progress = max(0.0, (z_torso - 0.05) / (self.target_standing_height - 0.05))
        l_touch = float(obs[-2])
        r_touch = float(obs[-1])
        feet_touch_factor = (l_touch + r_touch) / 2.0

        # A. Side-roll penalty (strictly penalizes any lateral roll deviation)
        # Gated against Euler angle gimbal lock when robot is lying flat on floor
        abs_roll = abs(roll)
        is_gimbal_locked = (z_torso < 0.12 and abs(pitch) > math.radians(60.0))
        c_side_roll = 4.0 * (abs_roll ** 2) if not is_gimbal_locked else 0.0

        # B. Progressive height elevation (Anti-cheat: requires foot contact if elevated)
        if abs_roll > math.radians(45.0) and not is_gimbal_locked:
            r_height = 0.0  # Zero height reward if tilted sideways
        elif z_torso > 0.13:
            r_height = 6.0 * min(height_progress, 1.25) * (0.3 + 0.7 * feet_touch_factor)
        else:
            r_height = 3.0 * min(height_progress, 1.0)

        # C. Continuous Upright vertical orientation reward (gradient across [0, 85 deg])
        pitch_error = abs(pitch)
        roll_error = abs_roll if not is_gimbal_locked else 0.0
        orient_progress = max(0.0, 1.0 - (pitch_error / math.radians(85.0))) * max(0.0, 1.0 - (roll_error / math.radians(30.0)))
        r_upright = 6.0 * orient_progress

        # D. Foot ground support reward (proportional to elevation)
        r_feet = 2.0 * feet_touch_factor * min(height_progress, 1.0)

        # E. Standing stability & success (strict criteria: BOTH feet planted, vertical upright)
        is_standing = bool(
            z_torso >= 0.185
            and abs(pitch) < math.radians(16.0)
            and abs_roll < math.radians(16.0)
            and l_touch > 0.3
            and r_touch > 0.3
        )

        if is_standing:
            self.standing_counter += 1
            r_standing = 15.0 + 0.5 * min(self.standing_counter, 50)
        else:
            self.standing_counter = max(0, self.standing_counter - 1)
            r_standing = 0.0

        # F. Effort, smoothness, jerk, and arm symmetry costs
        c_effort = 0.002 * float(np.sum(action ** 2))
        c_smoothness = 0.005 * float(np.sum((action - self.prev_action) ** 2))

        # 2nd-order Jerk penalty: eliminates high-frequency motor vibration and tremors
        jerk = self.filtered_action - 2.0 * self.prev_action + self.prev_prev_action
        c_jerk = 0.030 * float(np.sum(jerk ** 2))

        # Arm symmetry cost: enforces coordinated bilateral push (arms mirror each other)
        # (idx 12/13=sho_pitch, 14/15=sho_roll, 16/17=el_yaw, 18/19=el_pitch)
        asym_sho_pitch = (self.filtered_action[12] - self.filtered_action[13]) ** 2
        asym_sho_roll = (self.filtered_action[14] + self.filtered_action[15]) ** 2
        asym_el_yaw = (self.filtered_action[16] + self.filtered_action[17]) ** 2
        asym_el_pitch = (self.filtered_action[18] - self.filtered_action[19]) ** 2
        c_arm_asym = 0.020 * float(asym_sho_pitch + asym_sho_roll + asym_el_yaw + asym_el_pitch)

        reward = float(
            r_height + r_upright + r_feet + r_standing
            - c_side_roll - c_effort - c_smoothness - c_jerk - c_arm_asym
        )

        # Update action history buffers
        self.prev_prev_action = np.copy(self.prev_action)
        self.prev_action = np.copy(self.filtered_action)

        # Early success termination: if standing steadily for 25 steps (0.50 s)
        is_success = bool(self.standing_counter >= 25)
        if is_success:
            reward += 30.0

        # Fall termination: terminate if rolled onto sides or fallen after extension phase
        is_fall = bool(
            self.step_count > 35
            and (
                (abs_roll > math.radians(50.0) and z_torso > 0.12 and abs(pitch) < math.radians(65.0))
                or (sim_time > 3.8 and z_torso < 0.10)
            )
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
            "cost_jerk": float(c_jerk),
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
