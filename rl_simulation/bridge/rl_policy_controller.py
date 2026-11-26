"""
Unified 3-Task RL Policy Controller for InteractiveVoiceSimulationServer.

Integrates all three trained Residual RL policies inside the MuJoCo Digital Twin:
1. Task 1 (Locomotion PPO, 50 Hz): Residual stabilization for forward walking.
2. Task 2 (Standup Recovery PPO, 50 Hz, 100% in 5 modes): Closed-loop 20-servo
   recovery from prone, supine, lateral, or crouch postures auto-detected via IMU.
3. Task 3 Sim-to-Real (Autonomous Exploration PPO, 10 Hz): Camera-only (head_cam)
   Residual VFH + PPO continuous exploration driven by either DepthPerceptionBridge
   (real rendered RGB frames) or fast head_cam raycasting.
"""
from __future__ import annotations

import logging
import math
import pickle
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import mujoco
import numpy as np

from rl_simulation.bridge.simulated_gait import SimulatedGaitManager
from rl_simulation.bridge.simulated_standup import SimulatedStandupManager
from rl_simulation.core.pulse_adapter import PulseAdapter
from rl_simulation.perception.explore_controller import ExploreCommand, ExploreSim2RealController

logger = logging.getLogger("RLPolicyController")

RL_DIR = Path(__file__).resolve().parent.parent
CHK_DIR = RL_DIR / "logs" / "checkpoints"


def _load_vecnorm_stats(norm_path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    if not norm_path.is_file():
        return None, None, 10.0
    try:
        with open(norm_path, "rb") as f:
            vn = pickle.load(f)
        return (
            np.asarray(vn.obs_rms.mean, dtype=np.float32),
            np.asarray(vn.obs_rms.var, dtype=np.float32),
            float(getattr(vn, "clip_obs", 10.0)),
        )
    except Exception as exc:
        logger.warning("Failed loading VecNormalize stats from %s: %s", norm_path, exc)
        return None, None, 10.0


def _norm_obs(
    obs: np.ndarray,
    mean: Optional[np.ndarray],
    var: Optional[np.ndarray],
    clip_obs: float = 10.0,
) -> np.ndarray:
    if mean is None or var is None:
        return obs
    return np.clip((obs - mean) / np.sqrt(var + 1e-8), -clip_obs, clip_obs).astype(np.float32)


class RLPolicyController:
    """Manages closed-loop inference for Tasks 1, 2, and 3 on a shared MuJoCo model/data."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        adapter: PulseAdapter,
        depth_backend: str = "raycast",  # "raycast" | "midas_orion" | "depth_anything_metric"
    ) -> None:
        self.model = model
        self.data = data
        self.adapter = adapter
        self.depth_backend = depth_backend

        # Joint & sensor indices
        self.base_link_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.floor_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.cam_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "camera_site")

        self.gyro_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
        self.accel_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accel")]
        self.ltouch_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "l_foot_touch")]
        self.rtouch_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "r_foot_touch")]

        self.leg_joint_names = [adapter.get_target_joint_name(sid) for sid in range(1, 13)]
        self.leg_qpos_idx = np.array(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in self.leg_joint_names],
            dtype=np.int32,
        )
        self.leg_dof_idx = np.array(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in self.leg_joint_names],
            dtype=np.int32,
        )

        self.active_standup_sids = list(range(1, 21))
        self.standup_jnames = [adapter.get_target_joint_name(sid) for sid in self.active_standup_sids]
        self.standup_qpos_idx = np.array(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in self.standup_jnames],
            dtype=np.int32,
        )
        self.standup_dof_idx = np.array(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in self.standup_jnames],
            dtype=np.int32,
        )

        self.walk_ready_pulses = adapter.get_pose_pulses("walk_ready")
        self.natural_arm_pulses: Dict[int, int] = {
            13: 840, 14: 160,
            15: 790, 16: 210,
            17: 570, 18: 430,
            19: 300, 20: 700,
            21: 500, 22: 500,
            23: 500, 24: 430,
        }

        # Task 1 (Locomotion) state
        self._loco_model = None
        self._loco_stats = (None, None, 10.0)
        self._loco_prev_action = np.zeros(12, dtype=np.float32)
        self._loco_filtered_action = np.zeros(12, dtype=np.float32)

        # Task 2 (Standup Recovery) state
        self._standup_model = None
        self._standup_stats = (None, None, 10.0)
        self._standup_mgr = SimulatedStandupManager(adapter=adapter)
        self._standup_mode = "prone"
        self._standup_elapsed_s = 0.0
        self._standup_filtered = np.zeros(20, dtype=np.float32)
        self._standup_ctrl = np.zeros(20, dtype=np.float32)
        self._standup_standing_steps = 0
        self._standup_residual_scale = np.array(
            [0.10, 0.10, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.12, 0.12,
             0.10, 0.10, 0.20, 0.20, 0.18, 0.18, 0.18, 0.18, 0.14, 0.14],
            dtype=np.float32,
        )

        # Task 3 (Sim-to-Real Exploration) state
        self.explore_ctrl = ExploreSim2RealController(require_policy=False)
        self._depth_bridge = None
        self._rgb_renderer = None
        self._prev_ray_sectors: Optional[np.ndarray] = None
        self._cached_geom_id = np.zeros(1, dtype=np.int32)
        self._lidar_geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)

        # Precompute head_cam raycast pattern matching explore_sim2real training
        robot_bodies = {
            i for i in range(model.nbody)
            if not model.body(i).name.startswith(("obs_", "nav_", "world"))
        }
        self._ignore_geoms: Set[int] = {
            i for i in range(model.ngeom) if model.geom_bodyid[i] in robot_bodies
        }
        tgt_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "geom_nav_target")
        if tgt_geom >= 0:
            self._ignore_geoms.add(tgt_geom)

        angles_24 = np.linspace(-math.radians(37.6), math.radians(37.6), 24)
        self._head_rays = []
        for s in range(8):
            for a in angles_24[s * 3 : (s + 1) * 3]:
                self._head_rays.append((float(a), -0.08))
                self._head_rays.append((float(a), -0.24))
        for s in range(8):
            for a in angles_24[s * 3 : (s + 1) * 3]:
                self._head_rays.append((float(a), -0.46))
                self._head_rays.append((float(a), -0.78))

        self._load_tasks_1_and_2()

    def _load_tasks_1_and_2(self) -> None:
        from stable_baselines3 import PPO

        loco_zip = CHK_DIR / "locomotion" / "ainex_bipedal_baseline.zip"
        loco_norm = CHK_DIR / "locomotion" / "ainex_vec_normalize.pkl"
        if loco_zip.is_file():
            self._loco_model = PPO.load(str(loco_zip), device="cpu")
            self._loco_stats = _load_vecnorm_stats(loco_norm)
            logger.info("Loaded Task 1 Locomotion PPO policy: %s", loco_zip)

        standup_zip = CHK_DIR / "standup" / "ainex_standup_policy.zip"
        standup_norm = CHK_DIR / "standup" / "ainex_standup_norm.pkl"
        if standup_zip.is_file():
            self._standup_model = PPO.load(str(standup_zip), device="cpu")
            self._standup_stats = _load_vecnorm_stats(standup_norm)
            logger.info("Loaded Task 2 Standup Recovery PPO policy: %s", standup_zip)

    @property
    def has_locomotion_policy(self) -> bool:
        return self._loco_model is not None

    @property
    def has_standup_policy(self) -> bool:
        return self._standup_model is not None

    @property
    def has_explore_policy(self) -> bool:
        return self.explore_ctrl.has_ppo_policy

    # ------------------------------------------------------------------
    # Task 1: Locomotion Residual PPO (50 Hz)
    # ------------------------------------------------------------------
    def reset_locomotion(self) -> None:
        self._loco_prev_action[:] = 0.0
        self._loco_filtered_action[:] = 0.0

    def step_locomotion_50hz(self, gait_manager: SimulatedGaitManager, dt: float = 0.02) -> Dict[int, float]:
        """Compute one 50 Hz locomotion pulse dictionary with Task 1 PPO residual."""
        nominal_pulses = gait_manager.step(dt)
        phi = gait_manager._phase
        arm_scale = min(1.2, max(0.0, abs(gait_manager._x_amplitude) / 0.020))
        arm_swing = 20.0 * arm_scale * math.cos(phi)
        pulses = {**nominal_pulses, **self.natural_arm_pulses}
        pulses[13] = float(self.natural_arm_pulses[13] - arm_swing)
        pulses[14] = float(self.natural_arm_pulses[14] - arm_swing)

        if self._loco_model is None:
            return pulses

        qw, qx, qy, qz = self.data.qpos[3:7]
        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch = math.asin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
        gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3]
        accel = self.data.sensordata[self.accel_adr : self.accel_adr + 3]

        nom_rads = np.array(
            [self.adapter.pulse_to_rad(sid, self.walk_ready_pulses[sid]) for sid in range(1, 13)],
            dtype=np.float32,
        )
        rel_q = (self.data.qpos[self.leg_qpos_idx] - nom_rads).astype(np.float32)
        qvel = self.data.qvel[self.leg_dof_idx].astype(np.float32)
        lt = 1.0 if float(self.data.sensordata[self.ltouch_adr]) > 0.05 else 0.0
        rt = 1.0 if float(self.data.sensordata[self.rtouch_adr]) > 0.05 else 0.0

        obs = np.concatenate([
            np.array([roll, pitch], dtype=np.float32),
            gyro.astype(np.float32),
            accel.astype(np.float32),
            rel_q,
            qvel,
            np.array([lt, rt], dtype=np.float32),
            self._loco_prev_action,
            np.array([0.08], dtype=np.float32),
        ])
        obs_in = _norm_obs(np.clip(obs, -50.0, 50.0), *self._loco_stats)
        action, _ = self._loco_model.predict(obs_in, deterministic=True)
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._loco_filtered_action = 0.65 * self._loco_filtered_action + 0.35 * action
        self._loco_prev_action = action.copy()

        for i, sid in enumerate(range(1, 13)):
            base_rad = self.adapter.pulse_to_rad(sid, nominal_pulses[sid])
            target_rad = base_rad + 0.20 * float(self._loco_filtered_action[i])
            pulses[sid] = float(self.adapter.clamp_pulse(sid, self.adapter.rad_to_pulse(sid, target_rad), use_safe_limits=True))
        return pulses

    # ------------------------------------------------------------------
    # Task 2: Standup Recovery Residual PPO (50 Hz, 100% in 5 modes)
    # ------------------------------------------------------------------
    def start_standup(self, requested_mode: Optional[str] = None) -> str:
        """Auto-detect fall posture from IMU (or use explicit mode) and initialize closed-loop recovery."""
        R = self.data.xmat[self.base_link_id].reshape(3, 3)
        roll = math.asin(float(np.clip(R[2, 1], -1.0, 1.0)))
        pitch = math.atan2(-float(R[2, 0]), float(R[2, 2]))
        z = float(self.data.qpos[2])

        if requested_mode in ("prone", "supine", "lateral", "crouch"):
            mode = requested_mode
        elif abs(roll) > math.radians(45.0):
            mode = "lateral"
        elif pitch < -math.radians(35.0):
            mode = "supine"
        elif z > 0.15 and abs(pitch) < math.radians(35.0):
            mode = "crouch"
        else:
            mode = "prone"

        self._standup_mode = mode
        self._standup_elapsed_s = 0.0
        self._standup_filtered[:] = 0.0
        self._standup_standing_steps = 0
        for i in range(20):
            self._standup_ctrl[i] = float(self.data.qpos[self.standup_qpos_idx[i]])
        logger.info("Starting Task 2 Residual RL Standup (mode=%s, z=%.3fm)", mode, z)
        return mode

    def step_standup_50hz(self, dt: float = 0.02) -> Tuple[Dict[int, float], bool]:
        """Compute one 50 Hz standup pulse dictionary; returns (pulses, completed)."""
        self._standup_elapsed_s += dt
        R = self.data.xmat[self.base_link_id].reshape(3, 3)
        roll = math.asin(float(np.clip(R[2, 1], -1.0, 1.0)))
        pitch = math.atan2(-float(R[2, 0]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        z_torso = float(self.data.qpos[2])

        q_ref = self._standup_mgr.get_ref_joint_rads(self._standup_elapsed_s, mode=self._standup_mode)

        if self._standup_model is not None:
            gyro = np.clip(self.data.sensordata[self.gyro_adr : self.gyro_adr + 3], -10.0, 10.0)
            accel = np.clip(self.data.sensordata[self.accel_adr : self.accel_adr + 3], -25.0, 25.0)
            q_act = self.data.qpos[self.standup_qpos_idx].astype(np.float32)
            qdot_act = np.clip(self.data.qvel[self.standup_dof_idx].astype(np.float32), -15.0, 15.0)
            lt = 1.0 if float(self.data.sensordata[self.ltouch_adr]) > 0.05 else 0.0
            rt = 1.0 if float(self.data.sensordata[self.rtouch_adr]) > 0.05 else 0.0
            t_norm = min(self._standup_elapsed_s / 8.0, 1.0)
            obs = np.concatenate([
                np.array([roll, pitch, yaw], dtype=np.float32),
                gyro.astype(np.float32),
                accel.astype(np.float32),
                np.array([z_torso], dtype=np.float32),
                q_act,
                qdot_act,
                np.array([lt, rt, t_norm], dtype=np.float32),
            ])
            obs_in = _norm_obs(np.clip(obs, -50.0, 50.0), *self._standup_stats)
            act, _ = self._standup_model.predict(obs_in, deterministic=True)
            act = np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)
            self._standup_filtered = 0.80 * self._standup_filtered + 0.20 * act
        else:
            self._standup_filtered[:] = 0.0

        max_step = 4.0 * dt
        pulses: Dict[int, float] = {21: 500.0, 22: 500.0, 23: 500.0, 24: 500.0}
        for i, sid in enumerate(self.active_standup_sids):
            target_rad = float(q_ref[i] + self._standup_residual_scale[i] * self._standup_filtered[i])
            delta = float(np.clip(target_rad - self._standup_ctrl[i], -max_step, max_step))
            self._standup_ctrl[i] += delta
            pulses[sid] = float(
                self.adapter.clamp_pulse(sid, self.adapter.rad_to_pulse(sid, self._standup_ctrl[i]), use_safe_limits=True)
            )

        is_standing = (
            z_torso >= 0.188
            and abs(pitch) < math.radians(16.0)
            and abs(roll) < math.radians(16.0)
        )
        if is_standing:
            self._standup_standing_steps += 1
        else:
            self._standup_standing_steps = max(0, self._standup_standing_steps - 1)

        done = (self._standup_standing_steps >= 15) or (self._standup_elapsed_s >= 10.0)
        return pulses, done

    # ------------------------------------------------------------------
    # Task 3 Sim-to-Real: Autonomous Exploration (10 Hz)
    # ------------------------------------------------------------------
    def reset_exploration(self) -> None:
        self.explore_ctrl.reset()
        self._prev_ray_sectors = None
        if self._depth_bridge is not None:
            self._depth_bridge.reset()

    def _sense_head_cam_sectors(self) -> np.ndarray:
        """Compute 16 depth sectors from head_cam (either ONNX RGB depth or fast raycast)."""
        if self.depth_backend in ("midas_orion", "depth_anything_metric"):
            if self._depth_bridge is None:
                from rl_simulation.perception.depth_bridge import DepthPerceptionBridge

                self._depth_bridge = DepthPerceptionBridge(backend=self.depth_backend, lazy_load=False)
                self._rgb_renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._rgb_renderer.update_scene(self.data, camera="head_cam")
            rgb = self._rgb_renderer.render()
            return self._depth_bridge.process_frame(rgb).sectors

        cam_pos = self.data.site_xpos[self.cam_site_id]
        qw, qx, qy, qz = self.data.qpos[3:7]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

        raw = np.ones(len(self._head_rays), dtype=np.float32)
        for i, (rel_a, slope) in enumerate(self._head_rays):
            ry = yaw + rel_a
            rdir = np.array([math.cos(ry), math.sin(ry), slope], dtype=np.float64)
            rdir /= np.linalg.norm(rdir)
            pt = cam_pos + 0.05 * rdir
            total_d = 0.0
            d = mujoco.mj_ray(self.model, self.data, pt, rdir, self._lidar_geomgroup, 1, -1, self._cached_geom_id)
            hg = self._cached_geom_id[0]
            while hg in self._ignore_geoms and d >= 0:
                adv = d + 0.01
                total_d += adv
                pt = pt + adv * rdir
                d = mujoco.mj_ray(self.model, self.data, pt, rdir, self._lidar_geomgroup, 1, -1, self._cached_geom_id)
                hg = self._cached_geom_id[0]
            if d >= 0:
                d += total_d
            if 0.0 <= d <= 2.0 and hg != self.floor_geom_id:
                raw[i] = float(d / 2.0)

        sectors = raw.reshape(16, 6).min(axis=1)
        if self._prev_ray_sectors is not None:
            sectors = (0.65 * sectors + 0.35 * self._prev_ray_sectors).astype(np.float32)
        self._prev_ray_sectors = sectors.copy()
        return sectors

    def step_explore_10hz(self) -> ExploreCommand:
        """Compute one 10 Hz Sim-to-Real exploration command."""
        sectors = self._sense_head_cam_sectors()
        qw, qx, qy, qz = self.data.qpos[3:7]
        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch = math.asin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
        wz = float(self.data.qvel[5])
        return self.explore_ctrl.compute_command(sectors, imu_roll_pitch_wz=(roll, pitch, wz), deterministic=True)

    def close(self) -> None:
        if self._rgb_renderer is not None:
            self._rgb_renderer.close()
            self._rgb_renderer = None
