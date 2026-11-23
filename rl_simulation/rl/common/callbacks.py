"""
Common callbacks and utilities for Stable-Baselines3 training across AiNex RL tasks.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Any
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
import mujoco


class AiNexTelemetryCallback(BaseCallback):
    """
    Callback that logs fine-grained telemetry from environment info dictionaries
    into TensorBoard rollouts.
    """

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.episode_metrics: Dict[str, List[float]] = {
            "forward_velocity": [],
            "torso_height": [],
            "pitch_deg": [],
            "roll_deg": [],
            "reward_progreso": [],
            "reward_postura": [],
            "cost_suavidad": [],
            "cost_esfuerzo": [],
            "cost_lateral": [],
            "cost_roll": [],
            # Standup recovery telemetry
            "is_standing": [],
            "is_success": [],
            "standing_counter": [],
            "reward_height": [],
            "reward_upright": [],
            "cost_arm_asym": [],
        }

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            for k in self.episode_metrics.keys():
                if k in info:
                    self.episode_metrics[k].append(float(info[k]))
        return True

    def _on_rollout_end(self) -> None:
        for k, vals in self.episode_metrics.items():
            if len(vals) > 0:
                mean_val = float(np.mean(vals))
                self.logger.record(f"telemetry/{k}", mean_val)
                vals.clear()


class LiveViewerCallback(BaseCallback):
    """
    Callback that synchronizes MuJoCo passive 3D viewer during training rollouts
    with automatic camera tracking of the robot base.
    """

    def __init__(
        self,
        viewer: Any,
        env: Any,
        fps: int = 50,
        speed: float = 1.0,
        min_z: float = 0.08,
        max_z: float = 0.35,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.viewer = viewer
        self.env = env
        self.fps = fps
        self.speed = float(speed)
        self.dt = (1.0 / max(1, fps)) / max(0.1, self.speed) if self.speed > 0 else 0.0
        self.min_z = float(min_z)
        self.max_z = float(max_z)

    def _on_step(self) -> bool:
        if not self.viewer.is_running():
            print("\n[INFO] Visor interactivo cerrado por el usuario. Deteniendo entrenamiento.")
            return False

        t0 = time.perf_counter()

        # Update camera tracking
        try:
            robot_x = float(self.env.data.qpos[0])
            robot_y = float(self.env.data.qpos[1])
            robot_z = float(self.env.data.qpos[2])

            self.viewer.cam.lookat[0] = robot_x
            self.viewer.cam.lookat[1] = robot_y
            self.viewer.cam.lookat[2] = min(self.max_z, max(self.min_z, robot_z))
        except Exception:
            pass

        self.viewer.sync()

        if self.dt > 0:
            elapsed = time.perf_counter() - t0
            if elapsed < self.dt:
                time.sleep(self.dt - elapsed)

        return True


class MultiViewerCallback(BaseCallback):
    """
    Decoupled multi-robot observer callback for MuJoCo passive viewer.

    Copies state (qpos) from N parallel training environments into a shared
    multi-robot visual scene (e.g. scene_multi4.xml) without modifying training
    physics or blocking CPU training threads.
    """

    def __init__(
        self,
        viewer: Any,
        visual_model: Any,
        visual_data: Any,
        envs: List[Any],
        offsets: List[Tuple[float, float]],
        fps: int = 50,
        realtime_lock: bool = False,
        speed: float = 1.0,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.viewer = viewer
        self.visual_model = visual_model
        self.visual_data = visual_data
        self.envs = envs
        self.offsets = offsets
        self.fps = fps
        self.realtime_lock = realtime_lock
        self.speed = float(speed)
        self.dt = (1.0 / max(1, fps)) / max(0.1, self.speed) if self.speed > 0 else 0.0
        self.last_sync_time = 0.0

    def _on_step(self) -> bool:
        if not self.viewer.is_running():
            print("\n[INFO] Visor interactivo multi-robot cerrado. Finalizando entrenamiento limpiamente.")
            return False

        now = time.perf_counter()
        elapsed = now - self.last_sync_time

        # If not locking to physical real-time, throttle viewer refresh to target FPS
        if not self.realtime_lock and elapsed < self.dt:
            return True

        self.last_sync_time = now

        # Mirror states from N parallel environments to multi-robot visual scene
        for k, env in enumerate(self.envs):
            ox, oy = self.offsets[k]
            idx = k * 31
            self.visual_data.qpos[idx + 0] = ox + float(env.data.qpos[0])
            self.visual_data.qpos[idx + 1] = oy + float(env.data.qpos[1])
            self.visual_data.qpos[idx + 2] = float(env.data.qpos[2])
            self.visual_data.qpos[idx + 3 : idx + 31] = env.data.qpos[3 : 31]

        mujoco.mj_forward(self.visual_model, self.visual_data)
        self.viewer.sync()

        # If strict real-time lock requested by user, pace simulation
        if self.realtime_lock and self.dt > 0:
            step_elapsed = time.perf_counter() - now
            if step_elapsed < self.dt:
                time.sleep(self.dt - step_elapsed)

        return True
