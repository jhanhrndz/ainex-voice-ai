"""
Realistic Configurable Bus Servomotor Model for MuJoCo (HX-35H, HX-35HM, HX-12H).

Implements:
1. Per-family actuator parameter loading (`HX-35H`, `HX-35HM`, `HX-12H`) from `actuator_params.yaml`.
2. Pulse quantization (1 tick = 0.24 deg = 0.0041888 rad).
3. Unloaded maximum velocity (slew-rate) limiting (5.818 rad/s for HX-35H/HM, 5.236 rad/s for HX-12H).
4. UART half-duplex communication latency FIFO buffer (~8 ms mean pipeline delay).
5. `SimulatedUARTServoBus`: Emulates `ainex_controller.py`'s `fake_read: true` open-loop tracking
   alongside optional selective UART telemetry reads with realistic half-duplex bus timing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Mapping, Optional, Tuple, Union

import mujoco
import numpy as np
import yaml

from .pulse_adapter import PulseAdapter

DEFAULT_ACTUATOR_PARAMS_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "actuator_params.yaml"
)


@dataclass
class ServoFamilyDynamicSpec:
    """Consolidated documented, derived, and estimated parameters for a servo family."""

    family_name: str
    assigned_servo_ids: List[int]
    # Documented manufacturer specs
    operating_voltage_v: float
    stall_torque_kgcm: float
    no_load_speed_sec_per_60deg: float
    feedback_sensor_type: str
    # Derived analytical specs
    stall_torque_nm: float
    max_no_load_velocity_rads: float
    angular_resolution_rad: float
    # Estimated simulation parameters (configurable for SysID)
    kp_nm_per_rad: float
    kd_nms_per_rad: float
    armature_kgm2: float
    frictionloss_nm: float
    continuous_torque_limit_nm: float


class ServoActuatorModel:
    """Configurable actuator dynamics wrapper around a MuJoCo 24-DOF AiNex model."""

    def __init__(
        self,
        model: mujoco.MjModel,
        adapter: Optional[PulseAdapter] = None,
        params_path: Optional[Union[str, Path]] = None,
        enable_quantization: Optional[bool] = None,
        enable_slew_rate: Optional[bool] = None,
        enable_latency: Optional[bool] = None,
    ) -> None:
        self.model = model
        self.adapter = adapter or PulseAdapter()
        self.params_path = Path(params_path or DEFAULT_ACTUATOR_PARAMS_PATH)

        with open(self.params_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        self.timing_cfg = raw["simulation_timing"]
        self.uart_cfg = raw["uart_communication_model"]

        est_uart = self.uart_cfg["estimated"]
        self.enable_quantization = (
            est_uart["enable_pulse_quantization"]
            if enable_quantization is None
            else bool(enable_quantization)
        )
        self.enable_slew_rate = (
            est_uart["enable_slew_rate_limit"]
            if enable_slew_rate is None
            else bool(enable_slew_rate)
        )
        self.enable_latency = (
            est_uart["enable_latency_buffer"]
            if enable_latency is None
            else bool(enable_latency)
        )
        self.mean_latency_s = float(est_uart["mean_command_latency_s"])
        self.physics_dt = float(self.model.opt.timestep)
        self.latency_steps = max(1, int(round(self.mean_latency_s / self.physics_dt)))

        self.families: Dict[str, ServoFamilyDynamicSpec] = {}
        self.servo_id_to_family: Dict[int, ServoFamilyDynamicSpec] = {}

        for fam_name, fdata in raw["servo_families"].items():
            doc = fdata["documented_manufacturer_specs"]
            der = fdata["derived_analytical_params"]
            est = fdata["estimated_simulation_params"]
            ids = [int(x) for x in fdata["assigned_servo_ids"]]

            spec = ServoFamilyDynamicSpec(
                family_name=fam_name,
                assigned_servo_ids=ids,
                operating_voltage_v=float(doc["operating_voltage_v"]),
                stall_torque_kgcm=float(doc["stall_torque_kgcm_at_11_1v"]),
                no_load_speed_sec_per_60deg=float(doc["no_load_speed_sec_per_60deg_at_11_1v"]),
                feedback_sensor_type=str(doc["feedback_sensor_type"]),
                stall_torque_nm=float(der["stall_torque_nm"]),
                max_no_load_velocity_rads=float(der["max_no_load_velocity_rads"]),
                angular_resolution_rad=float(der["angular_resolution_rad"]),
                kp_nm_per_rad=float(est["kp_nm_per_rad"]),
                kd_nms_per_rad=float(est["kd_nms_per_rad"]),
                armature_kgm2=float(est["armature_kgm2"]),
                frictionloss_nm=float(est["frictionloss_nm"]),
                continuous_torque_limit_nm=float(est["continuous_torque_limit_nm"]),
            )
            self.families[fam_name] = spec
            for sid in ids:
                self.servo_id_to_family[sid] = spec

        # Map MuJoCo actuator index (0..23) -> joint_name and servo_id
        self.actuator_joint_names: List[str] = []
        self.actuator_max_vel: np.ndarray = np.zeros(self.model.nu, dtype=np.float64)
        self.joint_to_actuator_idx: Dict[str, int] = {}

        for aid in range(self.model.nu):
            jid = int(self.model.actuator_trnid[aid, 0])
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            self.actuator_joint_names.append(jname)
            self.joint_to_actuator_idx[jname] = aid
            sid = self.adapter.get_servo_id_for_joint(jname)
            fam = self.servo_id_to_family[sid]
            self.actuator_max_vel[aid] = fam.max_no_load_velocity_rads

        # State for slew-rate limiting and latency FIFO queue
        self.current_setpoint_rad: np.ndarray = np.zeros(self.model.nu, dtype=np.float64)
        self.target_rad: np.ndarray = np.zeros(self.model.nu, dtype=np.float64)
        self._latency_queue: Deque[np.ndarray] = deque(maxlen=self.latency_steps + 1)

        self.apply_parameters_to_mujoco()

    def apply_parameters_to_mujoco(self) -> None:
        """Apply per-family PD gains, force limits, armature, and frictionloss to MjModel."""
        for aid, jname in enumerate(self.actuator_joint_names):
            sid = self.adapter.get_servo_id_for_joint(jname)
            fam = self.servo_id_to_family[sid]
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            dof_adr = int(self.model.jnt_dofadr[jid])

            # Joint armature, damping (kd), and dry frictionloss
            self.model.dof_armature[dof_adr] = fam.armature_kgm2
            self.model.dof_damping[dof_adr] = fam.kd_nms_per_rad
            self.model.dof_frictionloss[dof_adr] = fam.frictionloss_nm

            # Position actuator proportional gain (kp) and torque saturation
            self.model.actuator_gainprm[aid, 0] = fam.kp_nm_per_rad
            self.model.actuator_biasprm[aid, 1] = -fam.kp_nm_per_rad
            self.model.actuator_forcerange[aid, 0] = -fam.continuous_torque_limit_nm
            self.model.actuator_forcerange[aid, 1] = fam.continuous_torque_limit_nm
            self.model.jnt_actfrcrange[jid, 0] = -fam.continuous_torque_limit_nm
            self.model.jnt_actfrcrange[jid, 1] = fam.continuous_torque_limit_nm

    def reset_from_data(self, data: mujoco.MjData) -> None:
        """Synchronize internal setpoints and FIFO queue with current `data.qpos`."""
        for aid, jname in enumerate(self.actuator_joint_names):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            qadr = int(self.model.jnt_qposadr[jid])
            self.current_setpoint_rad[aid] = float(data.qpos[qadr])
            self.target_rad[aid] = float(data.qpos[qadr])
            data.ctrl[aid] = float(data.qpos[qadr])

        self._latency_queue.clear()
        for _ in range(max(0, self.latency_steps - 1)):
            self._latency_queue.append(self.target_rad.copy())

    def command_pulses(
        self, pulses: Mapping[int, float], clamp_safe: bool = False
    ) -> None:
        """Set target positions using servo pulses {servo_id: pulse} with optional quantization."""
        new_target = self.target_rad.copy()
        for sid, pulse_val in pulses.items():
            sid_int = int(sid)
            p = round(float(pulse_val)) if self.enable_quantization else float(pulse_val)
            jname = self.adapter.get_target_joint_name(sid_int)
            aid = self.joint_to_actuator_idx[jname]
            new_target[aid] = self.adapter.pulse_to_rad(
                sid_int, p, clamp_safe=clamp_safe
            )
        self.target_rad = new_target

    def step_actuators(self, data: mujoco.MjData) -> None:
        """Advance latency queue and slew-rate limiter by one physics step (`dt = 0.002s`)."""
        if self.enable_latency:
            self._latency_queue.append(self.target_rad.copy())
            delayed_target = self._latency_queue.popleft()
        else:
            delayed_target = self.target_rad

        if self.enable_slew_rate:
            max_delta = self.actuator_max_vel * self.physics_dt
            delta = np.clip(
                delayed_target - self.current_setpoint_rad, -max_delta, max_delta
            )
            self.current_setpoint_rad += delta
        else:
            self.current_setpoint_rad[:] = delayed_target

        data.ctrl[:] = self.current_setpoint_rad


class SimulatedUARTServoBus:
    """
    Emulates the half-duplex UART servo bus (`ros_robot_controller_sdk.py` + `ainex_controller.py`).

    Demonstrates the exact difference between:
    - `fake_read = True` (default in `ainex_controller.py` during 50 Hz walking):
      `get_servo_position()` returns `goal_position` (last commanded pulse) with 0 ms bus overhead,
      hiding physical tracking error.
    - `fake_read = False` (selective real feedback over 115200 bps half-duplex UART):
      Reads true physical joint positions from `data.qpos` (quantized to integer ticks) and
      computes the exact serial bus wire time and maximum achievable control frequency.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        adapter: PulseAdapter,
        fake_read: bool = True,
    ) -> None:
        self.model = model
        self.data = data
        self.adapter = adapter
        self.fake_read = fake_read
        self.last_commanded_pulses: Dict[int, int] = adapter.get_pose_pulses("nelson_rest")

    def write_pulses(self, pulses: Mapping[int, float]) -> float:
        """Record commanded pulses and return estimated UART TX wire time in seconds."""
        for sid, p in pulses.items():
            self.last_commanded_pulses[int(sid)] = int(round(float(p)))
        # 5 header bytes + 3 bytes per servo + 2 checksum bytes @ 115200 bps (10 bits/byte)
        n_servos = len(pulses)
        total_bits = (5 + 3 * n_servos + 2) * 10
        return total_bits / 115200.0

    def read_positions(
        self, servo_ids: Optional[List[int]] = None
    ) -> Tuple[Dict[int, int], float]:
        """
        Return ({servo_id: pulse_ticks}, estimated_bus_transaction_time_s).
        - If `fake_read=True`, returns `last_commanded_pulses` in 0.0 s (open-loop assumption).
        - If `fake_read=False`, reads true MuJoCo joint positions quantized to integer ticks
          and calculates half-duplex request+response turnaround time.
        """
        ids = servo_ids or list(range(1, 25))
        if self.fake_read:
            return {sid: self.last_commanded_pulses[sid] for sid in ids}, 0.0

        true_pulses = self.adapter.extract_pulses_from_mujoco(
            self.model, self.data, quantize=True
        )
        # Per servo half-duplex query (6B TX + 8B RX = 140 bits @ 115200 bps = 1.215 ms + ~0.8 ms STM32 turnaround)
        bus_time_s = len(ids) * ((140.0 / 115200.0) + 0.0008)
        return {sid: int(true_pulses[sid]) for sid in ids}, bus_time_s
