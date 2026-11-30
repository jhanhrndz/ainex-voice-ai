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
    state: str = "CRUISE"            # "CRUISE" | "YIELD" | "EVADE" | "PIVOT" | "HEAD_SCAN"
    needs_head_scan: bool = False    # True when trapped >6.5s and humanoid neck scan is advised
    should_pause: bool = False       # True during polite YIELD pause for crossing pedestrians
    anti_pingpong_active: bool = False

    def to_tcp_line(self) -> str:
        """Format continuous velocity command for TCP server."""
        return f"vel {self.cmd[0]:.3f} {self.cmd[1]:.3f} {self.cmd[2]:.3f}"


class ExploreSim2RealController:
    """
    Standalone Sim-to-Real Residual VFH + PPO exploration controller with a
    wall-clock-timed 4-State Machine (`CRUISE` -> `YIELD` -> `EVADE`/`PIVOT` -> `HEAD_SCAN`):

    - `CRUISE`: Purposeful straight walking when the frontal corridor is clear
      (`min_center > 1.05 m`), gating PPO residual yaw so open corridors never spin.
    - `YIELD`: Polite `0.90 s` pause (`parar`) when a tall obstacle / walking person steps
      abruptly into the upper frontal band (`< 0.60 m`), letting pedestrians pass safely
      before evading if they remain stationary.
    - `EVADE` / `PIVOT`: Locks turn direction upon obstacle detection, slows progressively
      (`< 0.96 m`) and pivots in place (`<= 0.78 m`), exiting promptly once `min_center > 1.12 m`
      for `0.35 s` (no over-turning past open corridors).
    - `HEAD_SCAN`: Requested if evasion persists > `6.5 s` without clearing a wall/corner;
      enforces anti-ping-pong direction continuity if a second scan triggers within `15.0 s`
      so Nelson completes full `120°-180°` corner escapes instead of oscillating IZQ <-> DER.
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
        clear_confirm_s: float = 0.55,
        stuck_scan_timeout_s: float = 6.5,
        yield_duration_s: float = 0.90,
        yield_cooldown_s: float = 5.0,
        scan_memory_s: float = 15.0,
    ) -> None:
        self.model_path = Path(model_path or DEFAULT_MODEL_PATH)
        self.norm_path = Path(norm_path or DEFAULT_NORM_PATH)
        self.residual_scale = float(residual_scale)
        self.cruise_residual_scale = float(cruise_residual_scale)
        self.evade_residual_scale = float(evade_residual_scale)
        self.clear_confirm_s = float(clear_confirm_s)
        self.stuck_scan_timeout_s = float(stuck_scan_timeout_s)
        self.yield_duration_s = float(yield_duration_s)
        self.yield_cooldown_s = float(yield_cooldown_s)
        self.scan_memory_s = float(scan_memory_s)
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
        self._cruise_since_t: Optional[float] = None
        self._obs_confirm_count: int = 0
        self._forced_pivot_until_t: float = 0.0
        self._blindspot_hold_until_t: float = 0.0
        self._prev_low_close: bool = False
        self._prev_low_evade_dir: float = 0.0
        self._yield_start_t: float = 0.0
        self._last_yield_t: float = -1e9
        self._prev_min_upper_center: Optional[float] = None
        self._last_scan_time_t: float = -1e9
        self._last_scan_dir: float = 0.0
        self._last_scan_kept_dir: bool = False
        self._consecutive_scan_keeps: int = 0
        self._recent_scan_count: int = 0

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
        self._cruise_since_t = None
        self._obs_confirm_count = 0
        self._forced_pivot_until_t = 0.0
        self._blindspot_hold_until_t = 0.0
        self._prev_low_close = False
        self._prev_low_evade_dir = 0.0
        self._yield_start_t = 0.0
        self._last_yield_t = -1e9
        self._prev_min_upper_center = None
        self._last_scan_time_t = -1e9
        self._last_scan_dir = 0.0
        self._last_scan_kept_dir = False
        self._consecutive_scan_keeps = 0
        self._recent_scan_count = 0

    def apply_head_scan_result(
        self,
        left_clearance_m: float,
        right_clearance_m: float,
        now_s: Optional[float] = None,
        pivot_duration_s: float = 0.55,
    ) -> float:
        """
        Commit the controller to pivot toward the clearest side measured during HEAD_SCAN.
        If a consecutive scan occurs within `scan_memory_s` (15s), retains the previous turn
        direction for at most 2 consecutive keeps (enough to complete a 120-180 deg escape out
        of deep corners without ever locking into an infinite spin).
        """
        now = time.monotonic() if now_s is None else float(now_s)
        recent_scan = (now - self._last_scan_time_t) < self.scan_memory_s
        if recent_scan and self._last_scan_dir != 0.0 and self._consecutive_scan_keeps < 2:
            chosen_dir = self._last_scan_dir
            self._last_scan_kept_dir = True
            self._consecutive_scan_keeps += 1
            self._recent_scan_count += 1
        else:
            chosen_dir = 1.0 if float(left_clearance_m) >= float(right_clearance_m) else -1.0
            self._last_scan_kept_dir = False
            self._consecutive_scan_keeps = 0
            self._recent_scan_count = (self._recent_scan_count + 1) if recent_scan else 1

        self._last_scan_time_t = now
        self._last_scan_dir = chosen_dir
        self.state = "EVADE"
        self._evade_dir = chosen_dir
        self._evade_start_t = now
        self._clear_since_t = None
        self._cruise_since_t = None
        self._obs_confirm_count = 0
        self._forced_pivot_until_t = now + max(0.25, float(pivot_duration_s))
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
        """Compute next velocity command from 16 depth sectors using CRUISE/YIELD/EVADE/HEAD_SCAN FSM."""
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

        min_upper_center = float(np.min(r_upper[2:6]))
        min_lower_center = float(np.min(r_lower[2:6]))
        min_center = float(np.min(r[2:6]))
        min_wide = float(np.min(r[1:7]))
        min_all = float(np.min(r))
        right_score = float(np.mean(r[0:4]))
        left_score = float(np.mean(r[4:8]))

        prev_upper = self._prev_min_upper_center
        self._prev_min_upper_center = min_upper_center

        if self._ppo is not None:
            obs_in = self._normalize_obs(obs)
            residual_action, _ = self._ppo.predict(obs_in, deterministic=deterministic)
            residual_action = np.clip(np.asarray(residual_action, dtype=np.float32), -1.0, 1.0)
        else:
            residual_action = np.zeros(3, dtype=np.float32)

        needs_head_scan = False
        should_pause = False
        in_forced_pivot = now < self._forced_pivot_until_t
        in_blindspot_hold = now < self._blindspot_hold_until_t

        # Strict low-object blind-spot micro-memory:
        # Only triggers if a LOW obstacle (<0.60m in lower center while upper band is clear >1.20m)
        # abruptly jumps to LIBRE (>=1.60m) while walking straight (CRUISE or <=0.40s after leaving
        # CRUISE before any real turn could move it laterally). Never triggers during normal turns.
        just_left_straight = (
            self.state == "EVADE"
            and (now - self._evade_start_t) <= 0.40
            and not in_blindspot_hold
        )
        straight_cruise = (
            self.state == "CRUISE"
            and (self._prev_cmd is None or abs(float(self._prev_cmd[2])) < 0.22)
        )
        low_object_vanished = (
            self._prev_low_close
            and (straight_cruise or just_left_straight)
            and min_lower_center >= 1.60
            and min_upper_center > 1.20
        )
        if low_object_vanished:
            self.state = "EVADE"
            if self._evade_dir == 0.0:
                self._evade_dir = self._prev_low_evade_dir or (1.0 if left_score >= right_score else -1.0)
            self._evade_start_t = now
            self._clear_since_t = None
            self._cruise_since_t = None
            self._obs_confirm_count = 0
            self._blindspot_hold_until_t = now + 0.75
            in_blindspot_hold = True
            self._prev_low_close = False
        elif (straight_cruise or just_left_straight) and min_lower_center < 0.60 and min_upper_center > 1.20:
            self._prev_low_close = True
            self._prev_low_evade_dir = 1.0 if left_score >= right_score else -1.0
        else:
            self._prev_low_close = False

        # ------------------------------------------------------------------
        # Wall-clock 4-State Machine: CRUISE -> YIELD -> EVADE/PIVOT -> HEAD_SCAN
        # ------------------------------------------------------------------
        if self.state == "CRUISE":
            if self._cruise_since_t is None:
                self._cruise_since_t = now
            elif (now - self._cruise_since_t) >= 2.0:
                # Clear sustained straight walking resets corner scan memory
                self._last_scan_dir = 0.0
                self._last_scan_kept_dir = False
                self._consecutive_scan_keeps = 0
                self._recent_scan_count = 0

            # Sudden tall obstacle / pedestrian crossing into a previously CLEAR corridor (>1.05m -> <0.58m),
            # gated by a 5.0s cooldown so wall edges never spam repeated YIELD pauses.
            sudden_pedestrian = (
                prev_upper is not None
                and prev_upper > 1.05
                and min_upper_center < 0.58
                and (prev_upper - min_upper_center) >= 0.30
                and (now - self._last_yield_t) >= self.yield_cooldown_s
            )
            if sudden_pedestrian:
                self.state = "YIELD"
                self._yield_start_t = now
                self._last_yield_t = now
                self._cruise_since_t = None
                self._obs_confirm_count = 0
            else:
                emergency_close = (min_center < 0.68) or (min_wide < 0.58)
                frontal_obstacle = (min_center < 0.98) or (min_wide < 0.80)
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
                    self._cruise_since_t = None
                    self._obs_confirm_count = 0

        elif self.state == "YIELD":
            if min_center > 1.05:
                # Pedestrian passed cleanly -> resume straight CRUISE
                self.state = "CRUISE"
                self._cruise_since_t = now
            elif (now - self._yield_start_t) >= self.yield_duration_s:
                # Person/obstacle remained stationary -> transition smoothly to EVADE/PIVOT
                self.state = "EVADE"
                self._evade_dir = 1.0 if left_score >= right_score else -1.0
                self._evade_start_t = now
                self._clear_since_t = None

        elif self.state in ("EVADE", "HEAD_SCAN"):
            # Require clear frontal cone + safe lateral clearance so feet clear low shoes cleanly
            # and Nelson angles away from parallel walls; relax slightly after repeated scans so
            # narrow furniture gaps are still navigable, and cancel forced_pivot early on wide exits.
            if self._recent_scan_count >= 2:
                corridor_clear = (min_center > 1.00) and (min_wide > 0.62)
                needed_confirm_s = min(0.25, self.clear_confirm_s)
            else:
                corridor_clear = (min_center > 1.12) and (min_wide > 0.72)
                needed_confirm_s = min(0.45, self.clear_confirm_s)

            if in_forced_pivot and (min_center > 1.15) and (min_wide > 0.72):
                # Never overshoot a wide-open exit just because forced_pivot has 0.3s remaining
                self._forced_pivot_until_t = now
                in_forced_pivot = False

            if corridor_clear and not in_forced_pivot and not in_blindspot_hold:
                if self._clear_since_t is None:
                    self._clear_since_t = now
                elif (now - self._clear_since_t) >= needed_confirm_s:
                    # Clean exit back to CRUISE with extra lateral clearance margin
                    self.state = "CRUISE"
                    self._cruise_since_t = now
                    self._clear_since_t = None
                    self._evade_dir = 0.0
                    if self._prev_cmd is not None:
                        self._prev_cmd[2] = 0.0
            else:
                self._clear_since_t = None
                if (
                    not in_forced_pivot
                    and not in_blindspot_hold
                    and (now - self._evade_start_t) >= self.stuck_scan_timeout_s
                ):
                    self.state = "HEAD_SCAN"
                    needs_head_scan = True

        # ------------------------------------------------------------------
        # Command synthesis with context-gated PPO residual
        # ------------------------------------------------------------------
        if self.state == "YIELD":
            should_pause = True
            cmd = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
            self._prev_cmd = cmd.copy()
            self._prev_action[:] = 0.0
            return ExploreCommand(
                cmd=cmd,
                x_amplitude=0.0,
                y_amplitude=0.0,
                rotation_deg=0.0,
                step_velocity=2.8,
                min_distance_m=min_all,
                state="YIELD",
                needs_head_scan=False,
                should_pause=True,
                anti_pingpong_active=self._last_scan_kept_dir,
            )

        if self.state == "CRUISE":
            # Soft flank repulsion: if a parallel wall or shoe edge sits close on extreme left/right
            # (r[0] or r[7] < 0.72m), gently push away (+left if right blocked, -right if left blocked)
            right_edge = float(min(r[0], r[1]))
            left_edge = float(min(r[6], r[7]))
            flank_repel = 0.0
            if right_edge < 0.72 and right_edge < left_edge - 0.08:
                flank_repel = float(np.clip((0.72 - right_edge) * 0.90, 0.12, 0.42))
            elif left_edge < 0.72 and left_edge < right_edge - 0.08:
                flank_repel = -float(np.clip((0.72 - left_edge) * 0.90, 0.12, 0.42))

            flank_bias = float(np.clip((left_score - right_score) * 0.12, -0.10, 0.10)) + flank_repel
            prior_cmd = np.array([0.88, 0.0, flank_bias], dtype=np.float32)
            raw_cmd = np.clip(prior_cmd + self.cruise_residual_scale * residual_action, -1.0, 1.0).astype(np.float32)
            # Keep open corridors straight (<=0.18) while allowing up to 0.45 flank repulsion off parallel walls
            yaw_limit = 0.45 if abs(flank_repel) > 0.01 else 0.18
            raw_cmd[0] = float(np.clip(raw_cmd[0], 0.70, 1.0))
            raw_cmd[2] = float(np.clip(raw_cmd[2], -yaw_limit, yaw_limit))
            reported_state = "CRUISE"
        else:
            # EVADE or HEAD_SCAN: locked direction, progressive slowdown, early pivot
            turn_dir = self._evade_dir if self._evade_dir != 0.0 else (1.0 if left_score >= right_score else -1.0)
            close_pivot = in_forced_pivot or in_blindspot_hold or (min_center <= 0.78) or (min_wide <= 0.64)
            if close_pivot:
                prior_cmd = np.array([-0.82, 0.16 * turn_dir, turn_dir * 0.95], dtype=np.float32)
                raw_cmd = np.clip(prior_cmd + 0.20 * residual_action, -1.0, 1.0).astype(np.float32)
                # Safety envelope: never sprint forward into a close obstacle/flat wall
                raw_cmd[0] = float(np.clip(raw_cmd[0], -0.95, -0.55))
                reported_state = "HEAD_SCAN" if needs_head_scan else "PIVOT"
            else:
                # Medium range (0.78m..1.12m): gentle reduced forward speed + steady locked curve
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
            should_pause=should_pause,
            anti_pingpong_active=self._last_scan_kept_dir,
        )
