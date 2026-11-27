"""
Sim-to-Real Autonomous Exploration Controller (Zero MuJoCo Dependency).

Runs the identical 10 Hz Residual VFH + PPO exploration pipeline on BOTH:
- The MuJoCo Digital Twin (via SyntheticCameraServer on 127.0.0.1:8080 + TCP 9000)
- The physical Hiwonder AiNex robot Nelson (via head RGB camera on <ROBOT_IP>:8080 + TCP 9000)

Inputs (strictly real sensors):
- 16 metric obstacle sectors from `DepthPerceptionBridge` (head_cam RGB -> ONNX depth)
- 3 IMU signals (roll, pitch, yaw_rate) [defaults to 0 when operating camera-only over HTTP]
- 3 prior residual actions
Output:
- Continuous normalized velocity command `[v_x, v_y, w_yaw]` in `[-1, 1]^3`, formatted
  for TCP as `vel <vx> <vy> <rot>`.
"""
from __future__ import annotations

import logging
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger("ExploreSim2RealController")

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "logs"
    / "checkpoints"
    / "navigation"
    / "ainex_explore_sim2real_policy.zip"
)
DEFAULT_NORM_PATH = (
    Path(__file__).resolve().parent.parent
    / "logs"
    / "checkpoints"
    / "navigation"
    / "ainex_explore_sim2real_norm.pkl"
)


def compute_explore_vfh_prior(
    depth_sectors: np.ndarray,
    turn_commit_dir: float,
    turn_commit_steps: int,
    max_range_m: float = 2.0,
) -> Tuple[np.ndarray, float, int]:
    """
    Pure sensor-only frontal VFH exploration prior matching `AiNexNavigationEnv`
    in `explore_sim2real` mode (head_cam FOV +-37.6 deg, 2 bands x 8 sectors).
    """
    r_upper = depth_sectors[0:8] * max_range_m
    r_lower = depth_sectors[8:16] * max_range_m
    r = np.minimum(r_upper, r_lower)

    min_center = float(np.min(r[2:6]))
    min_all = float(np.min(r))
    right_score = float(np.mean(r[0:4]))
    left_score = float(np.mean(r[4:8]))

    obstacle_ahead = (min_center < 0.92) or (min_all < 0.72)
    if obstacle_ahead:
        if turn_commit_steps <= 0 or turn_commit_dir == 0.0:
            turn_commit_dir = 1.0 if left_score >= right_score else -1.0
        turn_commit_steps = 9
    elif turn_commit_steps > 0:
        turn_commit_steps -= 1

    if obstacle_ahead or turn_commit_steps > 0:
        if min_center < 0.54 or min_all < 0.44:
            a_vx = -0.92
            a_w = float(turn_commit_dir)
            a_vy = float(0.20 * turn_commit_dir)
        else:
            speed_clear = float(np.clip((min_center - 0.40) / 0.52, 0.48, 0.90))
            a_vx = 2.0 * speed_clear - 1.0
            a_w = float(turn_commit_dir * 0.85)
            a_vy = float(0.10 * turn_commit_dir)
    else:
        flank_bias = float(np.clip((left_score - right_score) * 0.20, -0.18, 0.18))
        a_vx = 0.88
        a_vy = 0.0
        a_w = flank_bias

    cmd = np.array([a_vx, a_vy, a_w], dtype=np.float32)
    return cmd, turn_commit_dir, turn_commit_steps


@dataclass
class ExploreCommand:
    """Normalized velocity command, physical gait parameters, and state-machine telemetry."""

    cmd: np.ndarray        # [a_vx, a_vy, a_w] in [-1, 1]^3
    x_amplitude: float     # meters [0.000 .. 0.024]
    y_amplitude: float     # meters [-0.005 .. +0.005]
    rotation_deg: float    # deg/step [-16 .. +16] (+left in GaitManager, -right)
    step_velocity: float   # [2.8 .. 3.2]
    min_distance_m: float
    state: str = "CRUISE"            # "CRUISE" | "EVADE" | "PIVOT" | "HEAD_SCAN"
    needs_head_scan: bool = False    # True when trapped >4.0s and humanoid neck scan is advised

    def to_tcp_line(self) -> str:
        """Format continuous velocity command for TCP server."""
        return f"vel {self.cmd[0]:.3f} {self.cmd[1]:.3f} {self.cmd[2]:.3f}"


class ExploreSim2RealController:
    """
    Standalone Sim-to-Real Residual VFH + PPO exploration controller with a
    wall-clock-timed 3-State Machine (`CRUISE` -> `EVADE` -> `HEAD_SCAN`):

    - `CRUISE`: Purposeful straight walking when the frontal corridor is clear
      (`min_center > 1.05 m`), gating PPO residual yaw so open corridors never spin.
    - `EVADE` / `PIVOT`: Locks turn direction upon obstacle detection (no left<->right
      oscillation on flat walls), slows down progressively (`< 0.96 m`) and pivots in
      place (`<= 0.78 m`), exiting immediately once clear for `0.45 s` (no over-turning).
    - `HEAD_SCAN`: Requested if evasion persists > `4.0 s` without clearing a wall/corner,
      allowing Nelson to pause, pan servo 23 left & right, and commit to the widest exit.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        norm_path: Optional[Path] = None,
        residual_scale: float = 0.60,
        max_range_m: float = 2.0,
        require_policy: bool = False,
        cruise_residual_scale: float = 0.15,
        evade_residual_scale: float = 0.35,
        clear_confirm_s: float = 0.45,
        stuck_scan_timeout_s: float = 4.0,
    ) -> None:
        self.model_path = Path(model_path or DEFAULT_MODEL_PATH)
        self.norm_path = Path(norm_path or DEFAULT_NORM_PATH)
        self.residual_scale = float(residual_scale)
        self.cruise_residual_scale = float(cruise_residual_scale)
        self.evade_residual_scale = float(evade_residual_scale)
        self.clear_confirm_s = float(clear_confirm_s)
        self.stuck_scan_timeout_s = float(stuck_scan_timeout_s)
        self.max_range_m = float(max_range_m)

        self._ppo = None
        self._obs_mean: Optional[np.ndarray] = None
        self._obs_var: Optional[np.ndarray] = None
        self._clip_obs: float = 10.0

        self._prev_action = np.zeros(3, dtype=np.float32)
        self._prev_cmd: Optional[np.ndarray] = None
        self._turn_commit_dir = 0.0
        self._turn_commit_steps = 0

        # Wall-clock state machine trackers
        self.state: str = "CRUISE"
        self._evade_dir: float = 0.0
        self._evade_start_t: float = 0.0
        self._clear_since_t: Optional[float] = None
        self._obs_confirm_count: int = 0
        self._forced_pivot_until_t: float = 0.0

        self._load_policy(require_policy=require_policy)

    @property
    def has_ppo_policy(self) -> bool:
        return self._ppo is not None

    def _load_policy(self, require_policy: bool = False) -> None:
        if not self.model_path.is_file():
            msg = f"Explore Sim2Real PPO policy not found: {self.model_path}"
            if require_policy:
                raise FileNotFoundError(msg)
            logger.warning("%s (falling back to VFH prior only)", msg)
            return

        from stable_baselines3 import PPO

        self._ppo = PPO.load(str(self.model_path), device="cpu")
        if self.norm_path.is_file():
            try:
                with open(self.norm_path, "rb") as f:
                    vec_norm = pickle.load(f)
                self._obs_mean = np.asarray(vec_norm.obs_rms.mean, dtype=np.float32)
                self._obs_var = np.asarray(vec_norm.obs_rms.var, dtype=np.float32)
                self._clip_obs = float(getattr(vec_norm, "clip_obs", 10.0))
            except Exception as exc:
                logger.warning("Could not load VecNormalize stats from %s: %s", self.norm_path, exc)
        logger.info("Loaded Explore Sim2Real PPO policy: %s", self.model_path)

    def reset(self) -> None:
        self._prev_action[:] = 0.0
        self._prev_cmd = None
        self._turn_commit_dir = 0.0
        self._turn_commit_steps = 0
        self.state = "CRUISE"
        self._evade_dir = 0.0
        self._evade_start_t = 0.0
        self._clear_since_t = None
        self._obs_confirm_count = 0
        self._forced_pivot_until_t = 0.0

    def apply_head_scan_result(
        self,
        left_clearance_m: float,
        right_clearance_m: float,
        now_s: Optional[float] = None,
        pivot_duration_s: float = 2.2,
    ) -> float:
        """
        Commit the controller to pivot decisively toward the clearest side measured
        during a humanoid HEAD_SCAN sweep. Returns chosen direction (+1.0 LEFT, -1.0 RIGHT).
        """
        now = time.monotonic() if now_s is None else float(now_s)
        chosen_dir = 1.0 if float(left_clearance_m) >= float(right_clearance_m) else -1.0
        self.state = "EVADE"
        self._evade_dir = chosen_dir
        self._evade_start_t = now
        self._clear_since_t = None
        self._obs_confirm_count = 0
        self._forced_pivot_until_t = now + max(0.5, float(pivot_duration_s))
        self._prev_cmd = np.array([-0.82, 0.15 * chosen_dir, chosen_dir * 0.95], dtype=np.float32)
        return chosen_dir

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        if self._obs_mean is None or self._obs_var is None:
            return obs
        normed = (obs - self._obs_mean) / np.sqrt(self._obs_var + 1e-8)
        return np.clip(normed, -self._clip_obs, self._clip_obs).astype(np.float32)

    def compute_command(
        self,
        depth_sectors: np.ndarray,
        imu_roll_pitch_wz: Tuple[float, float, float] = (0.0, 0.17, 0.0),
        deterministic: bool = True,
        now_s: Optional[float] = None,
    ) -> ExploreCommand:
        """Compute next velocity command from 16 depth sectors using CRUISE/EVADE/HEAD_SCAN FSM."""
        now = time.monotonic() if now_s is None else float(now_s)
        sectors = np.clip(np.asarray(depth_sectors, dtype=np.float32).reshape(16), 0.0, 1.0)
        obs = np.concatenate([
            sectors,
            np.asarray(imu_roll_pitch_wz, dtype=np.float32),
            self._prev_action,
        ]).astype(np.float32)

        r_upper = sectors[0:8] * self.max_range_m
        r_lower = sectors[8:16] * self.max_range_m
        r = np.minimum(r_upper, r_lower)

        min_center = float(np.min(r[2:6]))
        min_wide = float(np.min(r[1:7]))
        min_all = float(np.min(r))
        right_score = float(np.mean(r[0:4]))
        left_score = float(np.mean(r[4:8]))

        if self._ppo is not None:
            obs_in = self._normalize_obs(obs)
            residual_action, _ = self._ppo.predict(obs_in, deterministic=deterministic)
            residual_action = np.clip(np.asarray(residual_action, dtype=np.float32), -1.0, 1.0)
        else:
            residual_action = np.zeros(3, dtype=np.float32)

        needs_head_scan = False
        in_forced_pivot = now < self._forced_pivot_until_t

        # ------------------------------------------------------------------
        # Wall-clock 3-State Machine: CRUISE -> EVADE / PIVOT -> HEAD_SCAN
        # ------------------------------------------------------------------
        if self.state == "CRUISE":
            emergency_close = (min_center < 0.65) or (min_wide < 0.54)
            frontal_obstacle = (min_center < 0.96) or (min_wide < 0.78)
            if emergency_close:
                self._obs_confirm_count = 2
            elif frontal_obstacle:
                self._obs_confirm_count += 1
            else:
                self._obs_confirm_count = 0

            if self._obs_confirm_count >= 2:
                self.state = "EVADE"
                self._evade_dir = 1.0 if left_score >= right_score else -1.0
                self._evade_start_t = now
                self._clear_since_t = None
                self._obs_confirm_count = 0

        elif self.state in ("EVADE", "HEAD_SCAN"):
            corridor_clear = (min_center > 1.15) and (min_wide > 0.90)
            if corridor_clear and not in_forced_pivot:
                if self._clear_since_t is None:
                    self._clear_since_t = now
                elif (now - self._clear_since_t) >= self.clear_confirm_s:
                    # Immediate clean exit back to straight CRUISE (zero over-turning)
                    self.state = "CRUISE"
                    self._clear_since_t = None
                    self._evade_dir = 0.0
                    if self._prev_cmd is not None:
                        self._prev_cmd[2] = 0.0
            else:
                self._clear_since_t = None
                if (
                    not in_forced_pivot
                    and (now - self._evade_start_t) >= self.stuck_scan_timeout_s
                ):
                    self.state = "HEAD_SCAN"
                    needs_head_scan = True

        # ------------------------------------------------------------------
        # Command synthesis with context-gated PPO residual
        # ------------------------------------------------------------------
        if self.state == "CRUISE":
            flank_bias = float(np.clip((left_score - right_score) * 0.12, -0.10, 0.10))
            prior_cmd = np.array([0.88, 0.0, flank_bias], dtype=np.float32)
            raw_cmd = np.clip(prior_cmd + self.cruise_residual_scale * residual_action, -1.0, 1.0).astype(np.float32)
            # Prevent open-corridor PPO drift from causing spontaneous circles
            raw_cmd[0] = float(np.clip(raw_cmd[0], 0.70, 1.0))
            raw_cmd[2] = float(np.clip(raw_cmd[2], -0.18, 0.18))
            reported_state = "CRUISE"
        else:
            # EVADE or HEAD_SCAN: locked direction, progressive slowdown, early pivot
            turn_dir = self._evade_dir if self._evade_dir != 0.0 else (1.0 if left_score >= right_score else -1.0)
            close_pivot = in_forced_pivot or (min_center <= 0.78) or (min_wide <= 0.66)
            if close_pivot:
                prior_cmd = np.array([-0.82, 0.16 * turn_dir, turn_dir * 0.95], dtype=np.float32)
                raw_cmd = np.clip(prior_cmd + 0.20 * residual_action, -1.0, 1.0).astype(np.float32)
                # Safety envelope: never sprint forward into a close obstacle/flat wall
                raw_cmd[0] = float(np.clip(raw_cmd[0], -0.95, -0.55))
                reported_state = "HEAD_SCAN" if needs_head_scan else "PIVOT"
            else:
                # Medium range (0.78m..1.15m): gentle reduced forward speed + steady locked curve
                speed_norm = float(np.clip((min_center - 0.72) / 0.45, 0.25, 0.62))
                prior_vx = 2.0 * speed_norm - 1.0
                prior_cmd = np.array([prior_vx, 0.10 * turn_dir, turn_dir * 0.85], dtype=np.float32)
                raw_cmd = np.clip(prior_cmd + self.evade_residual_scale * residual_action, -1.0, 1.0).astype(np.float32)
                raw_cmd[0] = float(np.clip(raw_cmd[0], -0.50, 0.55))
                reported_state = "HEAD_SCAN" if needs_head_scan else "EVADE"

            # Anti-oscillation lock: PPO residual may modulate turn magnitude, never flip sign
            if turn_dir > 0.0:
                raw_cmd[2] = float(np.clip(raw_cmd[2], 0.45, 1.0))
            else:
                raw_cmd[2] = float(np.clip(raw_cmd[2], -1.0, -0.45))

        if self._prev_cmd is not None:
            alpha = 0.65 if self.state == "CRUISE" else 0.55
            cmd = (alpha * raw_cmd + (1.0 - alpha) * self._prev_cmd).astype(np.float32)
        else:
            cmd = raw_cmd
        self._prev_cmd = cmd.copy()
        self._prev_action = residual_action.copy()

        v_x_norm = float((cmd[0] + 1.0) * 0.5)
        x_amp = 0.024 * v_x_norm
        y_amp = float(cmd[1]) * 0.005
        rot_deg = float(cmd[2]) * 16.0
        step_vel = 2.8 + 0.4 * v_x_norm

        return ExploreCommand(
            cmd=cmd,
            x_amplitude=x_amp,
            y_amplitude=y_amp,
            rotation_deg=rot_deg,
            step_velocity=step_vel,
            min_distance_m=min_all,
            state=reported_state,
            needs_head_scan=needs_head_scan,
        )
