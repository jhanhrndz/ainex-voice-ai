"""
Safe Sandbox Action Loader & MuJoCo Kinematic/Dynamic Trajectory Runner.

Supports:
1. Factory `.d6a` SQLite action groups (`sim_mujoco/assets/action_groups/*.d6a`).
2. All custom Python action scripts in `robot_embedded/custom_actions/*.py` WITHOUT modifying
   `robot_embedded/` or requiring ROS (`rospy`) / physical hardware.
3. Execution and quantitative comparison in both:
   - Kinematic mode (`mj_forward` with interpolated joint positions)
   - Dynamic free-base gravity mode (`mj_step` @ 500 Hz with `ServoActuatorModel`)
"""

from __future__ import annotations

import contextlib
import math
import runpy
import sqlite3
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import mujoco
import numpy as np

from rl_simulation.core.pulse_adapter import PulseAdapter
from rl_simulation.core.servo_model import ServoActuatorModel
from rl_simulation.scripts.validate_twin import (
    align_feet_to_floor,
    count_contacts,
    quat_to_rpy_deg,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CUSTOM_ACTIONS_DIR = (
    PROJECT_ROOT / "voice_system" / "robot_embedded" / "custom_actions"
    if (PROJECT_ROOT / "voice_system" / "robot_embedded" / "custom_actions").exists()
    else PROJECT_ROOT / "robot_embedded" / "custom_actions"
)
D6A_ACTIONS_DIR = Path(__file__).resolve().parent.parent / "assets" / "action_groups"


@dataclass
class ActionSegment:
    """A single timed servo interpolation command captured from a .d6a or .py action."""

    start_time_s: float
    duration_s: float
    target_pulses: Dict[int, float]


@dataclass
class ActionTrajectory:
    """Complete sequence of servo segments extracted from an action file."""

    action_name: str
    source_type: str  # "custom_py" or "factory_d6a"
    source_path: str
    profile: str
    total_duration_s: float
    segments: List[ActionSegment] = field(default_factory=list)


class _TimelineCapture:
    """Internal timeline recorder that intercepts ROS/Board servo commands and time.sleep."""

    def __init__(self) -> None:
        self.current_time_s: float = 0.0
        self.segments: List[ActionSegment] = []
        self.gait_disabled: bool = False

    def record_servo_command(
        self, duration_s: float, pos_list: List[Union[List[Any], Tuple[Any, ...]]]
    ) -> None:
        pulses: Dict[int, float] = {}
        for item in pos_list:
            if len(item) >= 2:
                sid = int(item[0])
                pulse = float(item[1])
                if 1 <= sid <= 24:
                    pulses[sid] = pulse
        if pulses:
            dur = max(0.02, float(duration_s))
            self.segments.append(
                ActionSegment(
                    start_time_s=self.current_time_s,
                    duration_s=dur,
                    target_pulses=pulses,
                )
            )

    def advance_time(self, dt_s: float) -> None:
        self.current_time_s += max(0.0, float(dt_s))


@contextlib.contextmanager
def _sandbox_ros_and_sleep(capture: _TimelineCapture):
    """Temporarily mock ROS/Hiwonder modules and time.sleep to extract action trajectories."""
    orig_sleep = time.sleep
    saved_modules: Dict[str, Optional[types.ModuleType]] = {}

    mock_names = [
        "rospy",
        "ainex_kinematics",
        "ainex_kinematics.gait_manager",
        "hiwonder_servo_msgs",
        "hiwonder_servo_msgs.msg",
        "hiwonder_servo_controllers",
        "hiwonder_servo_controllers.bus_servo_control",
        "ainex_sdk",
    ]
    for name in mock_names:
        saved_modules[name] = sys.modules.get(name)

    # 1. Mock rospy
    rospy_mod = types.ModuleType("rospy")
    rospy_mod.init_node = lambda *a, **kw: None
    rospy_mod.Publisher = lambda *a, **kw: object()
    rospy_mod.sleep = lambda dt: capture.advance_time(float(dt))
    rospy_mod.is_shutdown = lambda: False
    rospy_mod.loginfo = lambda *a, **kw: None
    rospy_mod.logwarn = lambda *a, **kw: None

    # 2. Mock GaitManager
    class MockGaitManager:
        def __init__(self, *a, **kw):
            pass

        def disable(self):
            capture.gait_disabled = True

        def stop(self):
            capture.gait_disabled = True

    ainex_kin_mod = types.ModuleType("ainex_kinematics")
    gm_mod = types.ModuleType("ainex_kinematics.gait_manager")
    gm_mod.GaitManager = MockGaitManager
    ainex_kin_mod.gait_manager = gm_mod

    # 3. Mock hiwonder_servo_msgs.msg
    hw_msgs_mod = types.ModuleType("hiwonder_servo_msgs")
    hw_msg_sub = types.ModuleType("hiwonder_servo_msgs.msg")
    hw_msg_sub.MultiRawIdPosDur = object
    hw_msg_sub.RawIdPosDur = object
    hw_msgs_mod.msg = hw_msg_sub

    # 4. Mock hiwonder_servo_controllers.bus_servo_control
    hw_ctrl_mod = types.ModuleType("hiwonder_servo_controllers")
    bsc_mod = types.ModuleType("hiwonder_servo_controllers.bus_servo_control")

    def _mock_set_servos(pub, duration_ms, pos_list):
        # Note: in custom_actions/*.py, duration >= 20 is in milliseconds (e.g. 300, 500, 800)
        dur_val = float(duration_ms)
        dur_s = dur_val / 1000.0 if dur_val > 10.0 else dur_val
        capture.record_servo_command(dur_s, pos_list)

    bsc_mod.set_servos = _mock_set_servos
    hw_ctrl_mod.bus_servo_control = bsc_mod

    # 5. Mock ainex_sdk.Board
    ainex_sdk_mod = types.ModuleType("ainex_sdk")

    class MockBoard:
        def __init__(self, *a, **kw):
            pass

        def bus_servo_set_position(self, duration_s, pos_list):
            dur_val = float(duration_s)
            dur_sec = dur_val / 1000.0 if dur_val > 10.0 else dur_val
            capture.record_servo_command(dur_sec, pos_list)

    ainex_sdk_mod.Board = MockBoard

    sys.modules["rospy"] = rospy_mod
    sys.modules["ainex_kinematics"] = ainex_kin_mod
    sys.modules["ainex_kinematics.gait_manager"] = gm_mod
    sys.modules["hiwonder_servo_msgs"] = hw_msgs_mod
    sys.modules["hiwonder_servo_msgs.msg"] = hw_msg_sub
    sys.modules["hiwonder_servo_controllers"] = hw_ctrl_mod
    sys.modules["hiwonder_servo_controllers.bus_servo_control"] = bsc_mod
    sys.modules["ainex_sdk"] = ainex_sdk_mod
    time.sleep = capture.advance_time

    try:
        yield capture
    finally:
        time.sleep = orig_sleep
        for name, orig_mod in saved_modules.items():
            if orig_mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig_mod


class ActionRunner:
    """Loads `.d6a` and `.py` actions and executes them in MuJoCo (kinematic or dynamic)."""

    def __init__(self, scene_xml_path: Optional[Union[str, Path]] = None) -> None:
        default_scene = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"
        self.scene_xml_path = Path(scene_xml_path or default_scene)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_xml_path))

    @staticmethod
    def load_d6a_trajectory(d6a_path: Union[str, Path]) -> ActionTrajectory:
        """Parse a Hiwonder `.d6a` SQLite action file into an `ActionTrajectory`."""
        path = Path(d6a_path)
        conn = sqlite3.connect(str(path))
        cur = conn.cursor()
        rows = cur.execute("SELECT * FROM ActionGroup").fetchall()
        conn.close()

        segments: List[ActionSegment] = []
        t_cursor = 0.0
        for row in rows:
            dur_ms = float(row[1])
            dur_s = max(0.02, dur_ms / 1000.0)
            # Note: .d6a ActionGroup tables have [Index, Time, Servo1..Servo22] (24 columns total)
            max_sid = min(24, len(row) - 2)
            pulses = {sid: float(row[1 + sid]) for sid in range(1, max_sid + 1)}
            segments.append(
                ActionSegment(
                    start_time_s=t_cursor,
                    duration_s=dur_s,
                    target_pulses=pulses,
                )
            )
            t_cursor += dur_s

        return ActionTrajectory(
            action_name=path.stem,
            source_type="factory_d6a",
            source_path=str(path),
            profile="hiwonder_urdf_raw",
            total_duration_s=t_cursor,
            segments=segments,
        )

    @staticmethod
    def load_custom_py_trajectory(py_path: Union[str, Path]) -> ActionTrajectory:
        """Execute a custom Python action script in a mock ROS sandbox to extract its trajectory.

        Nelson's custom actions in `robot_embedded/custom_actions/*.py` follow the API:
            def run(gait_manager, setBusServoPulse, setServoPulse=None):
                ...
        where `setBusServoPulse(servo_id, pulse, duration_ms)` issues position commands.
        This method imports the module, detects the `run()` function, and calls it with
        mock `GaitManager`, `setBusServoPulse`, and `setServoPulse` callbacks that capture
        the full servo command timeline without any hardware side effects.
        """
        path = Path(py_path)
        capture = _TimelineCapture()

        # Mock gait manager
        class _MockGaitMgr:
            def stop(self): capture.gait_disabled = True
            def disable(self): capture.gait_disabled = True
            def enable(self): pass

        def _mock_setBusServoPulse(servo_id, pulse, duration_ms=500):
            dur_s = max(0.02, float(duration_ms) / 1000.0)
            capture.record_servo_command(dur_s, [[int(servo_id), float(pulse)]])

        def _mock_setServoPulse(servo_id, pulse, duration_ms=500):
            dur_s = max(0.02, float(duration_ms) / 1000.0)
            capture.record_servo_command(dur_s, [[int(servo_id), float(pulse)]])

        with _sandbox_ros_and_sleep(capture):
            mod_dict = runpy.run_path(str(path), run_name="__main__")
            # If the module exposes a `run(gait_manager, setBusServoPulse, ...)` function,
            # invoke it explicitly — this is Nelson's standard custom action API.
            run_fn = mod_dict.get("run")
            if callable(run_fn):
                import inspect
                capture.current_time_s = 0.0
                capture.segments.clear()
                sig = inspect.signature(run_fn)
                n_params = len(sig.parameters)
                if n_params >= 3:
                    run_fn(_MockGaitMgr(), _mock_setBusServoPulse, _mock_setServoPulse)
                elif n_params == 2:
                    run_fn(_MockGaitMgr(), _mock_setBusServoPulse)
                elif n_params == 1:
                    run_fn(_MockGaitMgr())
                else:
                    run_fn()

        total_dur = capture.current_time_s
        if capture.segments:
            last_end = max(s.start_time_s + s.duration_s for s in capture.segments)
            total_dur = max(total_dur, last_end)

        return ActionTrajectory(
            action_name=path.stem,
            source_type="custom_py",
            source_path=str(path),
            profile="nelson_empirical",
            total_duration_s=total_dur,
            segments=capture.segments,
        )

    def load_action_by_name(self, name: str) -> ActionTrajectory:
        """Resolve an action name to either `robot_embedded/custom_actions/<name>.py` or `<name>.d6a`."""
        clean = name.replace(".py", "").replace(".d6a", "")
        py_candidate = CUSTOM_ACTIONS_DIR / f"{clean}.py"
        if py_candidate.exists():
            return self.load_custom_py_trajectory(py_candidate)

        d6a_candidate = D6A_ACTIONS_DIR / f"{clean}.d6a"
        if d6a_candidate.exists():
            return self.load_d6a_trajectory(d6a_candidate)

        raise FileNotFoundError(
            f"Action '{name}' not found in {CUSTOM_ACTIONS_DIR} or {D6A_ACTIONS_DIR}."
        )

    @staticmethod
    def build_dense_pulse_schedule(
        traj: ActionTrajectory,
        initial_pulses: Mapping[int, float],
        dt_s: float = 0.002,
        settling_time_s: float = 0.40,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Interpolate segment keyframes into a dense (N_steps, 24) pulse array at timestep `dt_s`.
        Returns (times_s, pulses_matrix_N_by_24).
        """
        total_time = traj.total_duration_s + settling_time_s
        n_steps = max(2, int(round(total_time / dt_s)))
        times = np.arange(n_steps, dtype=np.float64) * dt_s
        schedule = np.zeros((n_steps, 24), dtype=np.float64)

        for sid in range(1, 25):
            schedule[:, sid - 1] = float(initial_pulses[sid])

        # Apply each segment with linear interpolation over [start_time_s, start_time_s + duration_s]
        for seg in traj.segments:
            i_start = min(n_steps - 1, max(0, int(round(seg.start_time_s / dt_s))))
            i_end = min(
                n_steps - 1,
                max(i_start + 1, int(round((seg.start_time_s + seg.duration_s) / dt_s))),
            )
            span = max(1, i_end - i_start)
            alphas = np.linspace(0.0, 1.0, span + 1)

            for sid, target_p in seg.target_pulses.items():
                col = sid - 1
                p0 = float(schedule[i_start, col])
                p1 = float(target_p)
                schedule[i_start : i_end + 1, col] = p0 + alphas * (p1 - p0)
                if i_end + 1 < n_steps:
                    schedule[i_end + 1 :, col] = p1

        return times, schedule

    def simulate_trajectory(
        self,
        traj: ActionTrajectory,
        mode: str = "dynamic",
        settling_time_s: float = 0.40,
    ) -> Dict[str, Any]:
        """
        Run `traj` in MuJoCo in either:
        - `mode="kinematic"`: Pure forward kinematics (`mj_forward`), checking limits & self-collisions.
        - `mode="dynamic"`: Full 6-DOF free-base physics (`mj_step` @ 500 Hz) under gravity with
          `ServoActuatorModel`, measuring tracking error, torso tilt, CoM excursion, and balance.
        """
        if mode not in ("kinematic", "dynamic"):
            raise ValueError("mode must be 'kinematic' or 'dynamic'.")

        adapter = PulseAdapter(profile=traj.profile)
        base_pose_name = (
            "nelson_rest" if traj.profile == "nelson_empirical" else "walk_ready"
        )
        init_pulses = adapter.get_pose_pulses(base_pose_name)

        dt = float(self.model.opt.timestep)
        times, schedule = self.build_dense_pulse_schedule(
            traj, init_pulses, dt_s=dt, settling_time_s=settling_time_s
        )
        n_steps = len(times)

        data = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, data)
        adapter.apply_pulses_to_mujoco(
            self.model, data, init_pulses, set_qpos=True, set_ctrl=True
        )
        init_root_z = align_feet_to_floor(self.model, data)

        servo_model = ServoActuatorModel(self.model, adapter=adapter)
        servo_model.reset_from_data(data)

        max_roll_deg = 0.0
        max_pitch_deg = 0.0
        max_tracking_err_ticks = 0.0
        self_collision_steps = 0
        floor_contact_steps = 0
        min_root_z = init_root_z
        peak_joint_vel_rads = 0.0

        mid_step = n_steps // 2
        mid_qpos_snapshot: Optional[np.ndarray] = None

        for step_idx in range(n_steps):
            cmd_dict = {sid: float(schedule[step_idx, sid - 1]) for sid in range(1, 25)}

            if mode == "kinematic":
                adapter.apply_pulses_to_mujoco(
                    self.model, data, cmd_dict, set_qpos=True, set_ctrl=True
                )
                align_feet_to_floor(self.model, data)
            else:
                servo_model.command_pulses(cmd_dict)
                servo_model.step_actuators(data)
                mujoco.mj_step(self.model, data)
                peak_joint_vel_rads = max(
                    peak_joint_vel_rads, float(np.max(np.abs(data.qvel[6:])))
                )

            actual_pulses = adapter.extract_pulses_from_mujoco(
                self.model, data, quantize=False
            )
            step_err = max(
                abs(float(actual_pulses[sid]) - cmd_dict[sid]) for sid in range(1, 25)
            )
            max_tracking_err_ticks = max(max_tracking_err_ticks, step_err)

            roll, pitch, _ = quat_to_rpy_deg(data.qpos[3:7])
            max_roll_deg = max(max_roll_deg, abs(roll))
            max_pitch_deg = max(max_pitch_deg, abs(pitch))
            min_root_z = min(min_root_z, float(data.qpos[2]))

            f_con, s_con, _ = count_contacts(self.model, data)
            if f_con > 0:
                floor_contact_steps += 1
            if s_con > 0:
                self_collision_steps += 1

            if step_idx == mid_step:
                mid_qpos_snapshot = data.qpos.copy()

        final_roll, final_pitch, final_yaw = quat_to_rpy_deg(data.qpos[3:7])
        final_root_z = float(data.qpos[2])
        remained_upright = (
            final_root_z > 0.14 and max_roll_deg < 35.0 and max_pitch_deg < 35.0
        )

        return {
            "action_name": traj.action_name,
            "source_type": traj.source_type,
            "profile": traj.profile,
            "mode": mode,
            "num_segments": len(traj.segments),
            "scripted_duration_s": round(traj.total_duration_s, 3),
            "simulated_duration_s": round(float(times[-1]), 3),
            "total_steps_500hz": n_steps,
            "init_root_z_m": round(init_root_z, 4),
            "min_root_z_m": round(min_root_z, 4),
            "final_root_z_m": round(final_root_z, 4),
            "max_roll_deg": round(max_roll_deg, 2),
            "max_pitch_deg": round(max_pitch_deg, 2),
            "final_rpy_deg": [
                round(final_roll, 2),
                round(final_pitch, 2),
                round(final_yaw, 2),
            ],
            "max_tracking_error_ticks": round(max_tracking_err_ticks, 2),
            "max_tracking_error_deg": round(max_tracking_err_ticks * 0.24, 2),
            "peak_joint_velocity_rads": round(peak_joint_vel_rads, 3),
            "floor_contact_ratio": round(floor_contact_steps / float(n_steps), 4),
            "self_collision_steps": self_collision_steps,
            "remained_upright": remained_upright,
            "_mid_qpos": mid_qpos_snapshot,
            "_final_qpos": data.qpos.copy(),
        }
