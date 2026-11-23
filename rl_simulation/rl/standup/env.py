"""
AiNex Standup Environment (Humanoid Fall Recovery).

Task 2: Auto-recuperación de caídas (Standup Recovery)
- Recovers robot from prone (decúbito prono / boca abajo) and supine (decúbito supino / boca arriba).
- Full 20-DOF active control (12 legs + 8 arms for pushing off the ground).
- Observation space: IMU (roll, pitch, yaw), gyros, accels, joint states, contact forces.
- Reward: Torso height elevation, upright vertical alignment, standing stability, energy penalty.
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
        max_episode_steps: int = 500,  # 10 seconds @ 50 Hz
        initial_fall_mode: str = "random",  # "prone", "supine", "random"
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

        self.dt_sim = float(self.model.opt.timestep)
        self.n_substeps = 10
        self.control_dt = self.dt_sim * self.n_substeps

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
        self.active_actuator_indices = np.arange(20, dtype=np.int32)

        self.base_link_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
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

        # Observation space: 55 dimensions
        # - roll, pitch, yaw (3)
        # - gyro (3), accel (3)
        # - torso height (1)
        # - joint angles relative (20)
        # - joint velocities (20)
        # - foot contacts (2)
        # - prior action (20) -> or compact 3 (orientation)
        # Compact 55-dim representation
        self.observation_space = spaces.Box(
            low=-50.0,
            high=50.0,
            shape=(52,),
            dtype=np.float32,
        )

        self.step_count = 0
        self.prev_action = np.zeros(20, dtype=np.float32)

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
            mode = "prone" if self.np_random.random() < 0.5 else "supine"

        # Apply nominal resting posture to joints
        self.adapter.apply_pulses_to_mujoco(self.model, self.data, self.nominal_pulses, set_qpos=True, set_ctrl=True)

        # Position robot lying on the floor
        if mode == "prone":
            # Decúbito prono (boca abajo): pitch ~ -90 deg
            self.data.qpos[0] = 0.0
            self.data.qpos[1] = 0.0
            self.data.qpos[2] = 0.065
            # Quaternion for pitch = -pi/2
            pitch_angle = -math.pi / 2.0 + self.np_random.uniform(-0.1, 0.1)
            self.data.qpos[3] = math.cos(pitch_angle / 2.0)
            self.data.qpos[4] = 0.0
            self.data.qpos[5] = math.sin(pitch_angle / 2.0)
            self.data.qpos[6] = 0.0
        else:
            # Decúbito supino (boca arriba): pitch ~ +90 deg
            self.data.qpos[0] = 0.0
            self.data.qpos[1] = 0.0
            self.data.qpos[2] = 0.065
            pitch_angle = math.pi / 2.0 + self.np_random.uniform(-0.1, 0.1)
            self.data.qpos[3] = math.cos(pitch_angle / 2.0)
            self.data.qpos[4] = 0.0
            self.data.qpos[5] = math.sin(pitch_angle / 2.0)
            self.data.qpos[6] = 0.0

        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.prev_action = np.zeros(20, dtype=np.float32)

        obs = self._get_obs()
        return obs, {"fall_mode": mode}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # Apply control action to 20 actuators
        for i, sid in enumerate(self.active_servo_ids):
            nominal_rad = self.adapter.pulse_to_rad(sid, self.nominal_pulses[sid])
            target_rad = nominal_rad + 0.50 * action[i]
            self.data.ctrl[i] = target_rad

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        z_torso = float(self.data.qpos[2])
        w, x, y, z = self.data.qpos[3:7]

        # Orientation
        sinp = 2.0 * (w * y - z * x)
        pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))

        # Reward shaping for standup:
        # 1. Height elevation reward (encourages raising the base from 0.06 to 0.207)
        r_height = 5.0 * max(0.0, (z_torso - 0.06) / (self.target_standing_height - 0.06))

        # 2. Upright posture reward
        r_upright = 3.0 * max(0.0, math.cos(pitch)) * max(0.0, math.cos(roll)) if z_torso > 0.16 else 0.0

        # 3. Stable standing bonus
        is_standing = bool(z_torso > 0.19 and abs(pitch) < 0.20 and abs(roll) < 0.20)
        r_standing = 2.0 if is_standing else 0.0

        # 4. Energy and smoothness penalties
        c_effort = 0.005 * float(np.sum(action ** 2))
        c_smoothness = 0.01 * float(np.sum((action - self.prev_action) ** 2))

        reward = float(r_height + r_upright + r_standing - c_effort - c_smoothness)
        self.prev_action = np.copy(action)

        terminated = False
        truncated = bool(self.step_count >= self.max_episode_steps)

        info = {
            "torso_height": z_torso,
            "pitch_deg": math.degrees(pitch),
            "roll_deg": math.degrees(roll),
            "is_standing": is_standing,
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
