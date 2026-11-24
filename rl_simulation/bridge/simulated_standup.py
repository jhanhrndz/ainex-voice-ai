"""
Simulated Standup Trajectory Generator for Hiwonder AiNex (Nelson) in MuJoCo.

Provides a multi-phase kinematic trajectory generator for humanoid fall recovery:
- Prone recovery: Official Hiwonder lie_to_stand.d6a (7 phases, 2.70s)
  Grounded Quadruped -> Arm Push & Head Clearance -> Weight Transfer to Feet -> Upright Bipedal Extension.
- Supine recovery: Official Hiwonder recline_to_stand.d6a (9 phases, 3.40s)
  Grounded Tuck -> Arm Swing Inertia -> Deep Crouch Transfer -> Upright Bipedal Extension.
- Crouch recovery: Deep Crouch Squat -> Upright Bipedal Extension (2.0s).

Residual RL Architecture:
The reference trajectory q_ref(t) executes the coordinated multi-joint geometric lifting,
while the PPO policy outputs small closed-loop residual offsets (Δq in [-0.12, +0.12] rad)
to dynamically stabilize pitch, roll, and foot contact without motor tremors.
"""
from __future__ import annotations

import math
from pathlib import Path
import sqlite3
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from rl_simulation.core.pulse_adapter import PulseAdapter

D6A_DIR = Path(__file__).resolve().parent.parent / "assets" / "action_groups"


class SimulatedStandupManager:
    """Multi-phase kinematic standup trajectory manager for AiNex in MuJoCo."""

    def __init__(
        self,
        adapter: Optional[PulseAdapter] = None,
        profile: str = "hiwonder_urdf_raw",
        d6a_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.adapter = adapter or PulseAdapter(profile=profile)
        self.d6a_dir = Path(d6a_dir or D6A_DIR)
        self.active_servo_ids: List[int] = list(range(1, 21))
        self.active_joint_names: List[str] = [
            self.adapter.get_target_joint_name(sid) for sid in self.active_servo_ids
        ]

        # Keyframe definitions (in servo pulse units, strictly safe)
        self._init_keyframes()
        self._load_official_d6a_trajectories()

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

    def _load_official_d6a_trajectories(self) -> None:
        """Parse official Hiwonder lie_to_stand.d6a and recline_to_stand.d6a into continuous trajectories."""
        # A. Lie to Stand (Prone)
        lie_path = self.d6a_dir / "lie_to_stand.d6a"
        if lie_path.is_file():
            self.times_lie, self.kf_lie, self.p_init_prone = self._parse_d6a_keyframes(lie_path)
        else:
            self.times_lie = np.array([0.0, 1.0, 2.7], dtype=np.float32)
            self.kf_lie = np.array([self.q_quad, self.q_crouch, self.q_stand], dtype=np.float32)
            self.p_init_prone = dict(self.p_quad)

        # B. Recline to Stand (Supine)
        rec_path = self.d6a_dir / "recline_to_stand.d6a"
        if rec_path.is_file():
            self.times_rec, self.kf_rec, self.p_init_supine = self._parse_d6a_keyframes(rec_path)
        else:
            self.times_rec = np.array([0.0, 1.0, 3.4], dtype=np.float32)
            self.kf_rec = np.array([self.q_quad, self.q_crouch, self.q_stand], dtype=np.float32)
            self.p_init_supine = dict(self.p_quad)

    def _parse_d6a_keyframes(self, d6a_path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[int, float]]:
        conn = sqlite3.connect(str(d6a_path))
        cur = conn.cursor()
        rows = cur.execute("SELECT * FROM ActionGroup").fetchall()
        conn.close()

        times: List[float] = [0.0]
        keyframes: List[np.ndarray] = []
        t_acc = 0.0

        first_pulses: Dict[int, float] = {}
        for r in rows:
            dur_s = max(0.02, float(r[1]) / 1000.0)
            t_acc += dur_s
            times.append(t_acc)
            rads = np.zeros(20, dtype=np.float32)
            p_dict: Dict[int, float] = {}
            for sid in range(1, 21):
                p_val = float(r[sid + 1])
                p_dict[sid] = p_val
                rads[sid - 1] = self.adapter.pulse_to_rad(sid, p_val)
            if not first_pulses:
                first_pulses = dict(p_dict)
            keyframes.append(rads)

        # Prepend initial keyframe at t=0
        keyframes.insert(0, keyframes[0].copy())

        # Append final transition to q_stand at t_acc + 0.5s
        times.append(t_acc + 0.5)
        keyframes.append(self.q_stand.copy())

        return (
            np.array(times, dtype=np.float32),
            np.array(keyframes, dtype=np.float32),
            first_pulses,
        )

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

    def _interp_trajectory(self, times: np.ndarray, keyframes: np.ndarray, t: float) -> np.ndarray:
        if t <= times[0]:
            return np.copy(keyframes[0])
        if t >= times[-1]:
            return np.copy(keyframes[-1])
        idx = int(np.searchsorted(times, t)) - 1
        idx = max(0, min(idx, len(times) - 2))
        t0, t1 = float(times[idx]), float(times[idx + 1])
        span = t1 - t0
        if span <= 1e-6:
            return np.copy(keyframes[idx + 1])
        alpha = (t - t0) / span
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        return (1.0 - s) * keyframes[idx] + s * keyframes[idx + 1]

    def get_ref_joint_rads(self, t: float, mode: str = "prone") -> np.ndarray:
        """
        Return the smooth reference joint angles (20 DOFs, radians) at simulation time `t`.
        """
        if mode == "crouch":
            if t >= 2.0:
                return np.copy(self.q_stand)
            s = self._smoothstep(0.0, 2.0, t)
            return (1.0 - s) * self.q_crouch + s * self.q_stand

        if mode == "supine":
            return self._interp_trajectory(self.times_rec, self.kf_rec, t)

        # 'prone' (default)
        return self._interp_trajectory(self.times_lie, self.kf_lie, t)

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
        if mode == "supine":
            return dict(self.p_init_supine), math.radians(-85.0), 0.080
        # 'prone' (decúbito prono / boca abajo)
        return dict(self.p_init_prone), math.radians(65.0), 0.100
