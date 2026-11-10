"""
Bidirectional Pulse <-> Radian Calibration Adapter for Hiwonder AiNex (24-DOF).

Supports both:
- `nelson_empirical`: Matches `robot_embedded/custom_actions/*.py`, `KINEMATICS_AND_HARDWARE.md`,
  and `ui_ainex.py` (where IDs 17/18 drive the elbow flexion hinge and IDs 19/20 drive the
  humeral/forearm axial rotation).
- `hiwonder_urdf_raw`: Raw `servo_controller.yaml` mapping used by factory `.d6a` SQLite files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple, Union

import mujoco
import numpy as np
import yaml

DEFAULT_CALIBRATION_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "servo_calibration.yaml"
)

RAD_PER_TICK_DEFAULT = (240.0 * math.pi / 180.0) / 1000.0
TICKS_PER_RAD_DEFAULT = 1000.0 / (240.0 * math.pi / 180.0)


@dataclass(frozen=True)
class ServoCalibrationEntry:
    """Verified calibration parameters for a single AiNex bus servomotor."""

    servo_id: int
    urdf_joint: str
    target_urdf_joint: str
    body_part: str
    servo_model: str
    model_verification: str
    init_pulse: int
    min_pulse: int
    max_pulse: int
    controller_flipped: bool
    urdf_sign: int
    offset_ticks: int
    angular_range_rad: Tuple[float, float]
    safe_pulse_range: Tuple[int, int]
    init_pose_rad: float
    init_pose_pulse: int
    walk_ready_pulse: int
    stand_d6a_pulse: int
    nelson_rest_pulse: int

    @property
    def hardware_pulse_bounds(self) -> Tuple[int, int]:
        """Ordered (lower, upper) hardware pulse bounds [0, 1000]."""
        return (min(self.min_pulse, self.max_pulse), max(self.min_pulse, self.max_pulse))


class PulseAdapter:
    """Bidirectional converter between Hiwonder bus servo pulses (0..1000) and MuJoCo radians."""

    def __init__(
        self,
        calibration_path: Optional[Union[str, Path]] = None,
        profile: Optional[str] = None,
    ) -> None:
        self.calibration_path = Path(calibration_path or DEFAULT_CALIBRATION_PATH)
        with open(self.calibration_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        meta = raw.get("metadata", {})
        self.rad_per_tick: float = float(meta.get("rad_per_tick", RAD_PER_TICK_DEFAULT))
        self.ticks_per_rad: float = float(meta.get("ticks_per_rad", TICKS_PER_RAD_DEFAULT))
        self.profile_name: str = profile or meta.get("default_profile", "nelson_empirical")

        profiles = raw.get("profiles", {})
        if self.profile_name not in profiles:
            raise ValueError(
                f"Unknown calibration profile '{self.profile_name}'. "
                f"Available profiles: {list(profiles.keys())}"
            )
        overrides = profiles[self.profile_name].get("joint_overrides", {})

        self.servos: Dict[int, ServoCalibrationEntry] = {}
        self.joint_to_servo_id: Dict[str, int] = {}

        for sid_key, sdata in raw["servos"].items():
            sid = int(sid_key)
            ov = overrides.get(sid, {})
            target_joint = str(ov.get("target_urdf_joint", sdata["urdf_joint"]))
            init_pulse = int(ov.get("init_pulse", sdata["init_pulse"]))
            urdf_sign = int(ov.get("urdf_sign", sdata["urdf_sign"]))

            entry = ServoCalibrationEntry(
                servo_id=sid,
                urdf_joint=str(sdata["urdf_joint"]),
                target_urdf_joint=target_joint,
                body_part=str(sdata["body_part"]),
                servo_model=str(sdata["servo_model"]),
                model_verification=str(sdata["model_verification"]),
                init_pulse=init_pulse,
                min_pulse=int(sdata["min_pulse"]),
                max_pulse=int(sdata["max_pulse"]),
                controller_flipped=bool(sdata["controller_flipped"]),
                urdf_sign=urdf_sign,
                offset_ticks=int(sdata.get("offset_ticks", 0)),
                angular_range_rad=(
                    float(sdata["angular_range_rad"][0]),
                    float(sdata["angular_range_rad"][1]),
                ),
                safe_pulse_range=(
                    int(sdata["safe_pulse_range"][0]),
                    int(sdata["safe_pulse_range"][1]),
                ),
                init_pose_rad=float(sdata["init_pose_rad"]),
                init_pose_pulse=int(sdata["init_pose_pulse"]),
                walk_ready_pulse=int(sdata["walk_ready_pulse"]),
                stand_d6a_pulse=int(sdata["stand_d6a_pulse"]),
                nelson_rest_pulse=int(sdata["nelson_rest_pulse"]),
            )
            self.servos[sid] = entry
            self.joint_to_servo_id[target_joint] = sid

    def get_entry(self, servo_id: int) -> ServoCalibrationEntry:
        if servo_id not in self.servos:
            raise KeyError(f"Invalid Servo ID {servo_id}. Valid IDs are 1..24.")
        return self.servos[servo_id]

    def get_target_joint_name(self, servo_id: int) -> str:
        return self.get_entry(servo_id).target_urdf_joint

    def get_servo_id_for_joint(self, joint_name: str) -> int:
        if joint_name not in self.joint_to_servo_id:
            raise KeyError(f"Unknown joint name '{joint_name}' in profile '{self.profile_name}'.")
        return self.joint_to_servo_id[joint_name]

    def clamp_pulse(
        self, servo_id: int, pulse: float, use_safe_limits: bool = False
    ) -> float:
        entry = self.get_entry(servo_id)
        if use_safe_limits:
            low, high = entry.safe_pulse_range
        else:
            low, high = entry.hardware_pulse_bounds
        return float(max(low, min(high, pulse)))

    def clamp_rad(self, servo_id: int, rad: float) -> float:
        entry = self.get_entry(servo_id)
        low, high = entry.angular_range_rad
        return float(max(low, min(high, rad)))

    def pulse_to_rad(
        self,
        servo_id: int,
        pulse: float,
        clamp_hardware: bool = True,
        clamp_safe: bool = False,
        apply_offset: bool = True,
    ) -> float:
        """Convert servo pulse ticks (0..1000) to MuJoCo joint angle in radians."""
        entry = self.get_entry(servo_id)
        p = float(pulse)
        if clamp_safe:
            p = self.clamp_pulse(servo_id, p, use_safe_limits=True)
        elif clamp_hardware:
            p = self.clamp_pulse(servo_id, p, use_safe_limits=False)

        effective_pulse = p + (entry.offset_ticks if apply_offset else 0)
        q_rad = entry.urdf_sign * (effective_pulse - entry.init_pulse) * self.rad_per_tick
        if clamp_hardware or clamp_safe:
            q_rad = self.clamp_rad(servo_id, q_rad)
        return float(q_rad)

    def rad_to_pulse(
        self,
        servo_id: int,
        rad: float,
        clamp_hardware: bool = True,
        clamp_safe: bool = False,
        quantize: bool = True,
        apply_offset: bool = True,
    ) -> Union[int, float]:
        """Convert MuJoCo joint angle in radians back to servo pulse ticks (0..1000)."""
        entry = self.get_entry(servo_id)
        q_rad = float(rad)
        if clamp_hardware or clamp_safe:
            q_rad = self.clamp_rad(servo_id, q_rad)

        raw_pulse = (
            entry.init_pulse
            - (entry.offset_ticks if apply_offset else 0)
            + (q_rad / (entry.urdf_sign * self.rad_per_tick))
        )
        if clamp_safe:
            raw_pulse = self.clamp_pulse(servo_id, raw_pulse, use_safe_limits=True)
        elif clamp_hardware:
            raw_pulse = self.clamp_pulse(servo_id, raw_pulse, use_safe_limits=False)

        if quantize:
            return int(round(raw_pulse))
        return float(raw_pulse)

    def get_pose_pulses(self, pose_name: str = "nelson_rest") -> Dict[int, int]:
        """Return a 24-servo dictionary {servo_id: pulse_ticks} for a named reference pose."""
        valid = {"urdf_zero", "init_pose", "walk_ready", "stand_d6a", "nelson_rest"}
        if pose_name not in valid:
            raise ValueError(f"Unknown pose_name '{pose_name}'. Choose from {sorted(valid)}.")

        result: Dict[int, int] = {}
        for sid, entry in sorted(self.servos.items()):
            if pose_name == "urdf_zero":
                result[sid] = entry.init_pulse
            elif pose_name == "init_pose":
                result[sid] = entry.init_pose_pulse
            elif pose_name == "walk_ready":
                result[sid] = entry.walk_ready_pulse
            elif pose_name == "stand_d6a":
                result[sid] = entry.stand_d6a_pulse
            elif pose_name == "nelson_rest":
                result[sid] = entry.nelson_rest_pulse
        return result

    def pulses_to_joint_radians(
        self,
        pulses: Mapping[int, float],
        clamp_hardware: bool = True,
        clamp_safe: bool = False,
    ) -> Dict[str, float]:
        """Convert {servo_id: pulse} into {target_urdf_joint_name: angle_rad}."""
        out: Dict[str, float] = {}
        for sid, pulse in pulses.items():
            joint_name = self.get_target_joint_name(int(sid))
            out[joint_name] = self.pulse_to_rad(
                int(sid),
                float(pulse),
                clamp_hardware=clamp_hardware,
                clamp_safe=clamp_safe,
            )
        return out

    def apply_pulses_to_mujoco(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        pulses: Mapping[int, float],
        set_qpos: bool = False,
        set_ctrl: bool = True,
        clamp_safe: bool = False,
    ) -> None:
        """Apply a dictionary of servo pulses {servo_id: pulse} to MuJoCo qpos and/or ctrl."""
        for sid, pulse in pulses.items():
            joint_name = self.get_target_joint_name(int(sid))
            rad = self.pulse_to_rad(int(sid), float(pulse), clamp_safe=clamp_safe)

            if set_qpos:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                if jid < 0:
                    raise KeyError(f"Joint '{joint_name}' not found in MjModel.")
                qadr = model.jnt_qposadr[jid]
                data.qpos[qadr] = rad

            if set_ctrl:
                # Find actuator driving this joint
                for aid in range(model.nu):
                    trnid = model.actuator_trnid[aid, 0]
                    if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, trnid) == joint_name:
                        data.ctrl[aid] = rad
                        break

    def extract_pulses_from_mujoco(
        self, model: mujoco.MjModel, data: mujoco.MjData, quantize: bool = True
    ) -> Dict[int, Union[int, float]]:
        """Read current joint angles from MuJoCo `data.qpos` and convert to {servo_id: pulse}."""
        result: Dict[int, Union[int, float]] = {}
        for sid in sorted(self.servos.keys()):
            joint_name = self.get_target_joint_name(sid)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            qadr = model.jnt_qposadr[jid]
            result[sid] = self.rad_to_pulse(sid, float(data.qpos[qadr]), quantize=quantize)
        return result
