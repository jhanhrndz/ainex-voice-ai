"""
Simulated Standup & Posture Manager for Hiwonder AiNex (Nelson) in MuJoCo.

Hybrid Fall Recovery Architecture:
1. Canonical Postures (Basins of Attraction):
   - p_init_prone: Official Row 0 of lie_to_stand.d6a (limbs untangled, chest aligned).
   - p_init_supine: Official Row 0 of recline_to_stand.d6a (limbs untangled, back flat).
   - p_crouch: Calibrated deep crouch squat (feet flat, CoM balanced over support polygon).
   - p_stand: Full nominal bipedal stand (Z=0.207m, Pitch=0°, Roll=0°).
   - p_kneel: Stable upright kneeling pose (shins on floor, torso vertical).
   - p_quad: Grounded quadruped keyframe.

2. Fall Classifier:
   Classifies arbitrary falls into target basins (prone vs supine).

3. Kinematic Recovery Primitives:
   Executes calibrated multi-joint transitions from canonical aligned states to full standing.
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
    """Manager for canonical postures, fall classification, and standup trajectories."""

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

        self._init_keyframes()
        self._load_official_d6a_trajectories()

    def _init_keyframes(self) -> None:
        """Define calibrated keyframe postures for fall recovery."""
        # 1. Full Upright Stand (nominal bipedal standing pose)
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

        # 2. Deep Crouch Squat (feet flat on floor, CoM balanced over foot polygon)
        self.p_crouch: Dict[int, float] = dict(self.p_stand)
        self.p_crouch[3] = 715.0   # l_ank_pitch flexed
        self.p_crouch[4] = 285.0   # r_ank_pitch flexed
        self.p_crouch[5] = 660.0   # l_knee bent
        self.p_crouch[6] = 340.0   # r_knee bent
        self.p_crouch[7] = 295.0   # l_hip_pitch flexed
        self.p_crouch[8] = 705.0   # r_hip_pitch flexed
        self.p_crouch[13] = 750.0  # l_sho_pitch
        self.p_crouch[14] = 250.0  # r_sho_pitch
        self.p_crouch[15] = 700.0  # l_sho_roll
        self.p_crouch[16] = 300.0  # r_sho_roll
        self.p_crouch[19] = 250.0  # l_el_yaw
        self.p_crouch[20] = 750.0  # r_el_yaw

        # 3. Stable Kneeling Pose (shins on floor, torso upright, Pitch=0°)
        self.p_kneel: Dict[int, float] = dict(self.p_stand)
        self.p_kneel[3] = 830.0
        self.p_kneel[4] = 170.0
        self.p_kneel[5] = 750.0
        self.p_kneel[6] = 250.0
        self.p_kneel[7] = 320.0
        self.p_kneel[8] = 680.0

        # 4. Grounded Quadruped Keyframe
        self.p_quad: Dict[int, float] = dict(self.p_crouch)
        self.p_quad[3] = 750.0
        self.p_quad[4] = 250.0
        self.p_quad[5] = 750.0
        self.p_quad[6] = 250.0
        self.p_quad[7] = 250.0
        self.p_quad[8] = 750.0
        self.p_quad[13] = 500.0
        self.p_quad[14] = 500.0
        self.p_quad[15] = 850.0
        self.p_quad[16] = 150.0
        self.p_quad[19] = 200.0
        self.p_quad[20] = 800.0

        # Clamp all keyframe pulses to safe hardware limits
        for p_dict in (self.p_stand, self.p_crouch, self.p_kneel, self.p_quad):
            for sid in range(1, 21):
                p_dict[sid] = self.adapter.clamp_pulse(sid, p_dict[sid], use_safe_limits=True)

        self.q_stand = self._pulses_to_rads(self.p_stand)
        self.q_crouch = self._pulses_to_rads(self.p_crouch)
        self.q_kneel = self._pulses_to_rads(self.p_kneel)
        self.q_quad = self._pulses_to_rads(self.p_quad)

    def _build_safe_pose(self, base_pulses: Dict[int, float], updates: Dict[int, float]) -> np.ndarray:
        """Clone a pulse pose, apply updates clamped to safe limits, and convert to radians."""
        merged = dict(base_pulses)
        merged.update(updates)
        for sid in range(1, 21):
            merged[sid] = self.adapter.clamp_pulse(sid, merged[sid], use_safe_limits=True)
        return self._pulses_to_rads(merged)

    def _load_official_d6a_trajectories(self) -> None:
        """Load Row 0 canonical postures from .d6a files and calibrated smooth standup phases."""
        lie_path = self.d6a_dir / "lie_to_stand.d6a"
        if lie_path.is_file():
            _, _, self.p_init_prone = self._parse_d6a_keyframes(lie_path)
        else:
            self.p_init_prone = dict(self.p_quad)

        rec_path = self.d6a_dir / "recline_to_stand.d6a"
        if rec_path.is_file():
            _, _, self.p_init_supine = self._parse_d6a_keyframes(rec_path)
        else:
            self.p_init_supine = dict(self.p_quad)

        self.q_init_prone = self._pulses_to_rads(self.p_init_prone)
        self.q_init_supine = self._pulses_to_rads(self.p_init_supine)

        # Calibrated smooth prone-to-stand keyframes (leg tuck + elbow push -> crouch -> stand)
        tuck_updates = {
            3: 830, 4: 170, 5: 800, 6: 200, 7: 150, 8: 850,
            13: 550, 14: 450, 15: 750, 16: 250, 19: 200, 20: 800,
        }
        push_updates = {
            **tuck_updates,
            13: 750, 14: 250, 15: 830, 16: 170, 19: 500, 20: 500,
        }
        self.q_prone_tuck = self._build_safe_pose(self.p_init_prone, tuck_updates)
        self.q_prone_push = self._build_safe_pose(self.p_init_prone, push_updates)

        self.times_lie = np.array([0.0, 0.5, 1.4, 2.5, 3.6, 5.2], dtype=np.float32)
        self.kf_lie = np.array([
            self.q_init_prone,
            self.q_init_prone,
            self.q_prone_tuck,
            self.q_prone_push,
            self.q_crouch,
            self.q_stand,
        ], dtype=np.float32)

        # Calibrated smooth supine-to-prone roll + pushup-to-stand keyframes
        roll_a_updates = {
            3: 500, 4: 500, 5: 500, 6: 500,
            7: 620, 8: 580, 9: 740, 10: 480,
            13: 280, 14: 740, 15: 890, 16: 820,
            17: 500, 18: 500, 19: 430, 20: 740,
        }
        roll_a_lateral_updates = {
            **roll_a_updates,
            9: 780, 14: 780, 16: 840, 20: 780,
        }
        roll_b_updates = {
            **roll_a_updates,
            7: 500, 8: 500, 9: 500, 10: 500,
            13: 310, 14: 520, 15: 890, 16: 785,
        }
        self.q_supine_roll_a = self._build_safe_pose(self.p_init_supine, roll_a_updates)
        self.q_lateral_roll_a = self._build_safe_pose(self.p_init_supine, roll_a_lateral_updates)
        self.q_supine_roll_b = self._build_safe_pose(self.p_init_supine, roll_b_updates)

        self.times_rec = np.array([0.0, 0.5, 1.5, 2.5, 3.4, 4.3, 5.4, 6.5, 8.1], dtype=np.float32)
        self.kf_rec = np.array([
            self.q_init_supine,
            self.q_init_supine,
            self.q_supine_roll_a,
            self.q_supine_roll_b,
            self.q_init_prone,
            self.q_prone_tuck,
            self.q_prone_push,
            self.q_crouch,
            self.q_stand,
        ], dtype=np.float32)
        self.kf_rec_lateral = np.array([
            self.q_init_supine,
            self.q_init_supine,
            self.q_lateral_roll_a,
            self.q_supine_roll_b,
            self.q_init_prone,
            self.q_prone_tuck,
            self.q_prone_push,
            self.q_crouch,
            self.q_stand,
        ], dtype=np.float32)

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

        keyframes.insert(0, keyframes[0].copy())
        times.append(t_acc + 0.5)
        keyframes.append(self.q_stand.copy())

        return (
            np.array(times, dtype=np.float32),
            np.array(keyframes, dtype=np.float32),
            first_pulses,
        )

    def _pulses_to_rads(self, pulses: Dict[int, float]) -> np.ndarray:
        rads = np.zeros(len(self.active_servo_ids), dtype=np.float32)
        for i, sid in enumerate(self.active_servo_ids):
            rads[i] = self.adapter.pulse_to_rad(sid, pulses[sid])
        return rads

    @staticmethod
    def _smoothstep(t0: float, t1: float, t: float) -> float:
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

    def classify_fall_posture(self, pitch_rad: float, roll_rad: float) -> str:
        """
        Classify post-fall orientation into target basin: 'prone', 'supine', or 'crouch'.
        For lateral falls (|roll| > 45°), resolves to 'prone' if pitch >= 0 else 'supine'.
        """
        if abs(pitch_rad) < math.radians(25.0) and abs(roll_rad) < math.radians(25.0):
            return "crouch"
        if pitch_rad >= 0.0:
            return "prone"
        return "supine"

    def get_canonical_target(self, mode: str = "prone") -> Tuple[np.ndarray, float, float]:
        """
        Return (q_target_rads, target_pitch_rad, target_roll_rad) for the canonical basin.
        """
        if mode == "crouch":
            return np.copy(self.q_crouch), math.radians(13.0), 0.0
        if mode in ("supine", "lateral", "lateral_left", "lateral_right", "lateral_left_supine", "lateral_right_supine"):
            return np.copy(self.q_init_supine), math.radians(-85.0), 0.0
        # 'prone' (default, including lateral prone basins)
        return np.copy(self.q_init_prone), math.radians(65.0), 0.0

    def get_stage2_duration(self, mode: str = "prone") -> float:
        """Return nominal duration (seconds) of Stage 2 kinematic recovery for the target basin."""
        if mode == "crouch":
            return 2.4
        if mode in ("supine", "lateral", "lateral_left", "lateral_right", "lateral_left_supine", "lateral_right_supine"):
            return float(self.times_rec[-1]) + 0.5
        return float(self.times_lie[-1]) + 0.5

    def get_ref_joint_rads(self, t: float, mode: str = "prone") -> np.ndarray:
        """Return the smooth reference joint angles (20 DOFs, radians) at time t."""
        target_mode = self.classify_fall_posture(0.0, 0.0) if mode == "crouch" else mode
        if target_mode == "crouch":
            if t >= 2.0:
                return np.copy(self.q_stand)
            s = self._smoothstep(0.0, 2.0, t)
            return (1.0 - s) * self.q_crouch + s * self.q_stand

        if target_mode in ("lateral", "lateral_left", "lateral_right"):
            return self._interp_trajectory(self.times_rec, self.kf_rec_lateral, t)

        if target_mode in ("supine", "lateral_left_supine", "lateral_right_supine"):
            return self._interp_trajectory(self.times_rec, self.kf_rec, t)

        return self._interp_trajectory(self.times_lie, self.kf_lie, t)

    def get_ref_pulses(self, t: float, mode: str = "prone") -> Dict[int, float]:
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
        Return (initial_pulses, pitch_rad, z_offset_m) for spawning the robot.
        Fully backward compatible 3-tuple return signature.
        """
        if mode == "crouch":
            return dict(self.p_crouch), math.radians(13.0), 0.138
        if mode == "supine":
            return dict(self.p_init_supine), math.radians(-85.0), 0.080
        if mode == "lateral_left":
            return dict(self.p_stand), 0.0, 0.080
        if mode == "lateral_right":
            return dict(self.p_stand), 0.0, 0.080
        return dict(self.p_init_prone), math.radians(65.0), 0.100

    def get_initial_orientation(self, mode: str = "prone") -> Tuple[float, float, float]:
        """Return (pitch_rad, roll_rad, yaw_rad) for initial fall spawn."""
        if mode == "crouch":
            return math.radians(13.0), 0.0, 0.0
        if mode == "supine":
            return math.radians(-85.0), 0.0, 0.0
        if mode == "lateral_left":
            return 0.0, math.radians(75.0), 0.0
        if mode == "lateral_right":
            return 0.0, math.radians(-75.0), 0.0
        return math.radians(65.0), 0.0, 0.0
