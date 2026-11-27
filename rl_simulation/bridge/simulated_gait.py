"""
Simulated Bipedal Gait Manager for Hiwonder AiNex (Nelson) in MuJoCo.

Provides an analytical cycloid/sinusoidal bipedal walking trajectory generator that
mirrors Hiwonder's `GaitManager` API:
- `move(step_velocity, x_amplitude, y_amplitude, rotation_angle, arm_swap=30, step_num=0)`
- `stop()`
- `enable()`
- `disable()`
- `is_walking`: property bool
- `step(dt: float) -> Dict[int, float]`: advances simulation time by `dt` and returns
  target pulses {servo_id: pulse} for all 24 servos.

Kinematic Architecture:
- Base Pose: `walk_ready` (or `nelson_rest`) crouched standing posture.
- Frontal Plane Sway: Ankles (1, 2) and Hips (9, 10) sway periodically to transfer
  weight onto the stance foot while keeping foot soles level with the ground plane.
- Sagittal Plane Swing: Alternates swing leg with forward stride `x_amplitude` and
  foot clearance using Knee (5, 6), Hip Pitch (7, 8), and Ankle Pitch (3, 4).
- Yaw Plane Turning: Modulates Hip Yaw (11, 12) within calibrated safe limits.
- Momentum Compensation: Upper body arms (13, 14) swing in anti-phase with legs.
- Envelope Safety: Every returned pulse is strictly clamped to `safe_pulse_range`
  from `servo_calibration.yaml`.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

from rl_simulation.core.pulse_adapter import PulseAdapter


class SimulatedGaitManager:
    """Analytical bipedal gait generator for AiNex in MuJoCo matching Hiwonder GaitManager API."""

    def __init__(
        self,
        adapter: Optional[PulseAdapter] = None,
        base_pose: str = "walk_ready",
    ) -> None:
        self.adapter = adapter or PulseAdapter(profile="nelson_empirical")
        self.base_pose_name = base_pose
        self._base_pulses: Dict[int, int] = self.adapter.get_pose_pulses(base_pose)

        # Internal state
        self._enabled: bool = True
        self._is_walking: bool = False
        self._stopping: bool = False
        self._phase: float = 0.0
        self._current_scale: float = 0.0
        self._target_scale: float = 0.0

        # Motion parameters
        self._step_velocity: float = 3.0
        self._x_amplitude: float = 0.02
        self._y_amplitude: float = 0.0
        self._rotation_angle: float = 0.0
        self._arm_swap: float = 30.0
        self._step_num: int = 0
        self._steps_taken: int = 0
        self._last_phase_step: int = 0

        # Dynamics calibration constants
        self._base_cycle_period_s: float = 2.4  # T = 2.4 / velocity (0.8s @ vel=3)
        self._stride_gain_ticks_per_m: float = 1250.0  # 0.02m -> 25.0 ticks
        self._base_roll_sway_ticks: float = 32.0       # lateral weight shift
        self._lift_knee_ticks: float = 45.0            # swing foot clearance
        self._scale_transition_time_s: float = 0.35    # smooth start/stop ramp duration

    @property
    def is_walking(self) -> bool:
        """True if robot is actively walking or in stopping transition."""
        return self._enabled and self._is_walking

    @property
    def is_enabled(self) -> bool:
        """True if gait engine is enabled."""
        return self._enabled

    def enable(self) -> None:
        """Enable gait engine."""
        self._enabled = True

    def disable(self) -> None:
        """Disable gait engine immediately, stopping any active walking motion."""
        self._enabled = False
        self._is_walking = False
        self._stopping = False
        self._current_scale = 0.0
        self._target_scale = 0.0
        self._phase = 0.0
        self._steps_taken = 0

    def move(
        self,
        step_velocity: float = 3.0,
        x_amplitude: float = 0.02,
        y_amplitude: float = 0.0,
        rotation_angle: float = 0.0,
        arm_swap: float = 30.0,
        step_num: int = 0,
    ) -> None:
        """
        Command bipedal walking parameters.

        Args:
            step_velocity: Walking speed factor (typically 1.0 to 5.0, default 3.0).
            x_amplitude: Forward/backward stride amplitude in meters (e.g. 0.02 m).
            y_amplitude: Lateral stride amplitude in meters.
            rotation_angle: Turning angle per step in degrees (e.g. +8 for left, -8 for right).
            arm_swap: Upper-body arm swing amplitude in ticks/degrees (default 30).
            step_num: Total number of half-cycle steps before auto-stopping (0 = continuous).
        """
        if not self._enabled:
            return

        self._step_velocity = max(0.1, float(step_velocity))
        self._x_amplitude = float(x_amplitude)
        self._y_amplitude = float(y_amplitude)
        self._rotation_angle = float(rotation_angle)
        self._arm_swap = float(arm_swap)
        self._step_num = max(0, int(step_num))

        self._is_walking = True
        self._stopping = False
        self._target_scale = 1.0
        self._steps_taken = 0
        self._last_phase_step = int(self._phase / math.pi)

    def stop(self) -> None:
        """Smoothly initiate stop transition, returning robot to neutral standing posture."""
        if not self._is_walking:
            return
        self._stopping = True
        self._target_scale = 0.0

    def step(self, dt: float) -> Dict[int, float]:
        """
        Advance simulation time by `dt` seconds and return target pulses for all 24 servos.

        All returned pulses strictly satisfy each servo's safe_pulse_range.
        """
        if not self._enabled:
            return self._build_clamped_pulses({})

        if not self._is_walking and self._current_scale <= 0.0:
            return self._build_clamped_pulses({})

        dt = max(0.0, float(dt))

        # 1. Ramp scale towards target_scale for jerk-free start and stop
        ramp_rate = 1.0 / self._scale_transition_time_s
        if self._current_scale < self._target_scale:
            self._current_scale = min(self._target_scale, self._current_scale + ramp_rate * dt)
        elif self._current_scale > self._target_scale:
            self._current_scale = max(self._target_scale, self._current_scale - ramp_rate * dt)

        # If stop ramp complete, turn off is_walking
        if self._stopping and self._current_scale <= 1e-4:
            self._current_scale = 0.0
            self._is_walking = False
            self._stopping = False
            self._phase = 0.0
            return self._build_clamped_pulses({})

        # 2. Advance gait phase phi in [0, 2pi)
        cycle_period = self._base_cycle_period_s / self._step_velocity
        omega = 2.0 * math.pi / cycle_period
        old_phase = self._phase
        self._phase = (old_phase + omega * dt) % (2.0 * math.pi)

        # Step count tracking: a step occurs every half-cycle (pi radians)
        old_step_bin = int(old_phase / math.pi)
        new_step_bin = int(self._phase / math.pi)
        if new_step_bin != old_step_bin or (old_phase > self._phase and new_step_bin == 0):
            self._steps_taken += 1
            if self._step_num > 0 and self._steps_taken >= self._step_num:
                self.stop()

        # 3. Calculate cyclical trajectory modulations
        phi = self._phase
        scale = self._current_scale

        # Amplitudes
        a_roll = (self._base_roll_sway_ticks + self._y_amplitude * 1000.0) * scale
        a_stride = (self._x_amplitude * self._stride_gain_ticks_per_m) * scale
        a_lift = self._lift_knee_ticks * scale
        a_arm = float(self._arm_swap) * scale
        a_yaw = (self._rotation_angle / 0.24) * 0.40 * scale

        # Frontal roll sway (phi in [0, pi] -> sway < 0, weight on right foot; phi in [pi, 2pi] -> sway > 0, weight on left)
        sway = -a_roll * math.sin(phi)

        # Sagittal swing foot clearance (Left foot lifts during [0, pi]; Right foot lifts during [pi, 2pi])
        lift_l = a_lift * max(0.0, math.sin(phi))
        lift_r = a_lift * max(0.0, -math.sin(phi))

        # Sagittal forward/backward stride (cosine progression)
        stride_l = +a_stride * math.cos(phi)
        stride_r = +a_stride * math.cos(phi)

        # Upper-body momentum compensation arm swing (anti-phase with leg swing)
        arm_l = +a_arm * math.cos(phi)
        arm_r = +a_arm * math.cos(phi)

        # Turning yaw modulation (anti-phase cosine: swing foot pre-rotates in air while stance foot pivots torso;
        # +rotation_angle turns LEFT / +yaw, -rotation_angle turns RIGHT / -yaw, matching Hiwonder GaitManager)
        yaw_l = +a_yaw * math.cos(phi)
        yaw_r = -a_yaw * math.cos(phi)

        # 4. Construct pulse dictionary relative to base posture
        offsets: Dict[int, float] = {
            # Frontal roll weight shift: hip roll (9, 10) & ank roll (1, 2)
            1: sway,
            2: sway,
            9: sway,
            10: sway,
            # Left leg sagittal: hip pitch (7), knee (5), ank pitch (3)
            7: stride_l,
            5: lift_l,
            3: stride_l + lift_l,
            # Right leg sagittal: hip pitch (8), knee (6), ank pitch (4)
            8: stride_r,
            6: -lift_r,
            4: stride_r - lift_r,
            # Hip yaw turning: IDs 11, 12
            11: yaw_l,
            12: yaw_r,
            # Arm swing: IDs 13, 14
            13: arm_l,
            14: arm_r,
        }

        return self._build_clamped_pulses(offsets)

    def _build_clamped_pulses(self, offsets: Dict[int, float]) -> Dict[int, float]:
        """Combine base pulses with dynamic offsets and clamp to safe hardware envelopes."""
        result: Dict[int, float] = {}
        for sid in range(1, 25):
            raw_pulse = float(self._base_pulses.get(sid, 500)) + float(offsets.get(sid, 0.0))
            clamped = self.adapter.clamp_pulse(sid, raw_pulse, use_safe_limits=True)
            result[sid] = float(clamped)
        return result
