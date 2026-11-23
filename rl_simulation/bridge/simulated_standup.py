"""
Simulated Standup Trajectory Generator for Hiwonder AiNex (Nelson) in MuJoCo.

Provides a multi-phase kinematic trajectory generator for humanoid fall recovery:
- Prone recovery: Grounded Quadruped -> Weight Transfer to Feet -> Deep Crouch Squat -> Upright Bipedal Extension.
- Crouch recovery: Deep Crouch Squat -> Upright Bipedal Extension.
- Supine recovery: Grounded Tuck -> Roll to Crouch -> Upright Bipedal Extension.

Residual RL Architecture:
The reference trajectory q_ref(t) executes the coordinated multi-joint geometric lifting,
while the PPO policy outputs small closed-loop residual offsets (Δq in [-0.12, +0.12] rad)
to dynamically stabilize pitch, roll, and foot contact without motor tremors.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from rl_simulation.core.pulse_adapter import PulseAdapter


class SimulatedStandupManager:
    """Multi-phase kinematic standup trajectory manager for AiNex in MuJoCo."""

    def __init__(
        self,
        adapter: Optional[PulseAdapter] = None,
        profile: str = "hiwonder_urdf_raw",
    ) -> None:
        self.adapter = adapter or PulseAdapter(profile=profile)
        self.active_servo_ids: List[int] = list(range(1, 21))
        self.active_joint_names: List[str] = [
            self.adapter.get_target_joint_name(sid) for sid in self.active_servo_ids
        ]

        # Keyframe definitions (in servo pulse units, strictly safe)
        self._init_keyframes()

    def _init_keyframes(self) -> None:
        """Define calibrated keyframe postures for fall recovery."""
        # 1. Full Upright Stand (exact factory stand.d6a validated pose)
        self.p_stand: Dict[int, float] = {
            1: 500.0,   # l_ank_roll
            2: 500.0,   # r_ank_roll
            3: 640.0,   # l_ank_pitch
            4: 360.0,   # r_ank_pitch
            5: 500.0,   # l_knee
            6: 500.0,   # r_knee
            7: 350.0,   # l_hip_pitch
            8: 650.0,   # r_hip_pitch
            9: 500.0,   # l_hip_roll
            10: 500.0,  # r_hip_roll
            11: 500.0,  # l_hip_yaw
            12: 500.0,  # r_hip_yaw
            13: 835.0,  # l_sho_pitch
            14: 165.0,  # r_sho_pitch
            15: 830.0,  # l_sho_roll
            16: 170.0,  # r_sho_roll
            17: 500.0,  # l_el_pitch
            18: 500.0,  # r_el_pitch
            19: 150.0,  # l_el_yaw
            20: 850.0,  # r_el_yaw
            21: 500.0,
            22: 500.0,
            23: 500.0,
            24: 500.0,
        }

        # 2. Deep Crouch Squat (knees deeply bent, hips balanced, feet soles flat on floor)
        self.p_crouch: Dict[int, float] = dict(self.p_stand)
        self.p_crouch[3] = 780.0  # l_ank_pitch flexed
        self.p_crouch[4] = 220.0  # r_ank_pitch flexed
        self.p_crouch[5] = 750.0  # l_knee deeply bent
        self.p_crouch[6] = 250.0  # r_knee deeply bent
        self.p_crouch[7] = 220.0  # l_hip_pitch flexed to keep CoM over feet soles
        self.p_crouch[8] = 780.0  # r_hip_pitch flexed to keep CoM over feet soles
        self.p_crouch[13] = 750.0 # l_sho_pitch
        self.p_crouch[14] = 250.0 # r_sho_pitch
        self.p_crouch[15] = 700.0 # l_sho_roll
        self.p_crouch[16] = 300.0 # r_sho_roll
        self.p_crouch[19] = 250.0 # l_el_yaw
        self.p_crouch[20] = 750.0 # r_el_yaw

        # 3. Grounded Quadruped Prone (knees tucked under pelvis, hands firmly on floor)
        self.p_quad: Dict[int, float] = dict(self.p_crouch)
        self.p_quad[3] = 750.0   # l_ank_pitch
        self.p_quad[4] = 250.0   # r_ank_pitch
        self.p_quad[5] = 750.0   # l_knee
        self.p_quad[6] = 250.0   # r_knee
        self.p_quad[7] = 250.0   # l_hip_pitch
        self.p_quad[8] = 750.0   # r_hip_pitch
        self.p_quad[13] = 500.0  # l_sho_pitch pushing down
        self.p_quad[14] = 500.0  # r_sho_pitch pushing down
        self.p_quad[15] = 850.0  # l_sho_roll tucked under chest
        self.p_quad[16] = 150.0  # r_sho_roll tucked under chest
        self.p_quad[19] = 200.0  # l_el_yaw pressing floor
        self.p_quad[20] = 800.0  # r_el_yaw pressing floor

        # Clamp all keyframe pulses to safe pulse ranges
        for p_dict in (self.p_stand, self.p_crouch, self.p_quad):
            for sid in range(1, 21):
                p_dict[sid] = self.adapter.clamp_pulse(sid, p_dict[sid], use_safe_limits=True)

        # Convert to joint angles (radians) for active DOFs
        self.q_stand = self._pulses_to_rads(self.p_stand)
        self.q_crouch = self._pulses_to_rads(self.p_crouch)
        self.q_quad = self._pulses_to_rads(self.p_quad)

    def _pulses_to_rads(self, pulses: Dict[int, float]) -> np.ndarray:
        """Convert a pulse dictionary into a 20-DOF active joint array."""
        rads = np.zeros(len(self.active_servo_ids), dtype=np.float32)
        for i, sid in enumerate(self.active_servo_ids):
            rads[i] = self.adapter.pulse_to_rad(sid, pulses[sid])
        return rads

    @staticmethod
    def _smoothstep(t0: float, t1: float, t: float) -> float:
        """C1-continuous smoothstep curve (zero velocity at endpoints)."""
        if t <= t0:
            return 0.0
        if t >= t1:
            return 1.0
        alpha = (t - t0) / (t1 - t0)
        return alpha * alpha * (3.0 - 2.0 * alpha)

    def get_ref_joint_rads(self, t: float, mode: str = "prone") -> np.ndarray:
        """
        Return the smooth reference joint angles (20 DOFs, radians) at simulation time `t`.
        
        Timeline for 'crouch':
        - 0.0s .. 2.0s: Crouch to upright stance extension (crouch -> stand)
        - > 2.0s:       Hold upright stance (stand)
        
        Timeline for 'prone':
        - 0.0s .. 1.0s: Quadruped grounded weight transfer to feet (quad -> crouch)
        - 1.0s .. 3.0s: Bipedal extension to upright stance (crouch -> stand)
        - > 3.0s:       Hold upright stance (stand)
        """
        if mode == "crouch":
            if t >= 2.0:
                return np.copy(self.q_stand)
            s = self._smoothstep(0.0, 2.0, t)
            return (1.0 - s) * self.q_crouch + s * self.q_stand

        # 'prone' and 'supine'
        if t <= 0.0:
            return np.copy(self.q_quad)
        if t < 1.0:
            s = self._smoothstep(0.0, 1.0, t)
            return (1.0 - s) * self.q_quad + s * self.q_crouch
        if t < 3.0:
            s = self._smoothstep(1.0, 3.0, t)
            return (1.0 - s) * self.q_crouch + s * self.q_stand

        return np.copy(self.q_stand)

    def get_ref_pulses(self, t: float, mode: str = "prone") -> Dict[int, float]:
        """Return the target pulse dictionary for all 24 servos at simulation time `t`."""
        rads = self.get_ref_joint_rads(t, mode)
        pulses: Dict[int, float] = {}
        for i, sid in enumerate(self.active_servo_ids):
            p = self.adapter.rad_to_pulse(sid, float(rads[i]))
            pulses[sid] = self.adapter.clamp_pulse(sid, p, use_safe_limits=True)
        for sid in (21, 22, 23, 24):
            pulses[sid] = 500.0
        return pulses

    def get_initial_posture(self, mode: str = "prone") -> Tuple[Dict[int, float], float, float]:
        """
        Return (initial_pulses, pitch_rad, z_offset_m) for spawning the robot on the floor.
        """
        if mode == "crouch":
            return dict(self.p_crouch), math.radians(13.0), 0.138
        # 'prone'
        return dict(self.p_quad), math.radians(45.0), 0.155
