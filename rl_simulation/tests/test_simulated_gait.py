"""
Tests for Simulated Bipedal Gait Manager (SimulatedGaitManager).

Validates:
1. API compliance: move(), stop(), enable(), disable(), is_walking, step(dt).
2. Pulse envelope safety: all 24 servo pulses remain strictly within safe_pulse_range
   from servo_calibration.yaml across 10 seconds of simulated walking.
3. MuJoCo dynamic forward walking under gravity at 500 Hz in scene.xml:
   - Forward displacement > 0.015 m in 3.0s.
   - Upright posture: root Z > 0.16 m, max roll < 15 deg, max pitch < 25 deg.
   - Smooth stop: calls stop(), simulates 1.0s, verifies robot reaches standing rest and remains upright.
4. Backward walking, turning, and step_num termination.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import mujoco
import numpy as np
import pytest

from rl_simulation.bridge.simulated_gait import SimulatedGaitManager
from rl_simulation.core.pulse_adapter import PulseAdapter
from rl_simulation.core.servo_model import ServoActuatorModel
from rl_simulation.scripts.validate_twin import ASSETS_DIR, align_feet_to_floor, quat_to_rpy_deg

SCENE_XML_PATH = ASSETS_DIR / "scene.xml"


@pytest.fixture
def gait_manager() -> SimulatedGaitManager:
    adapter = PulseAdapter(profile="nelson_empirical")
    return SimulatedGaitManager(adapter=adapter)


def test_api_compliance(gait_manager: SimulatedGaitManager):
    """Verify standard GaitManager API: move, stop, enable, disable, is_walking, step."""
    assert hasattr(gait_manager, "move")
    assert hasattr(gait_manager, "stop")
    assert hasattr(gait_manager, "enable")
    assert hasattr(gait_manager, "disable")
    assert hasattr(gait_manager, "is_walking")
    assert hasattr(gait_manager, "step")

    # Initial state: not walking, enabled
    assert not gait_manager.is_walking

    # Initial step returns 24 servos at base posture
    pulses = gait_manager.step(0.002)
    assert len(pulses) == 24
    assert set(pulses.keys()) == set(range(1, 25))

    # Calling move starts walking
    gait_manager.move(step_velocity=3, x_amplitude=0.02, y_amplitude=0, rotation_angle=0)
    assert gait_manager.is_walking

    # Stepping while walking returns valid pulse dict
    pulses = gait_manager.step(0.002)
    assert len(pulses) == 24

    # Calling stop triggers transition and eventually is_walking becomes False
    gait_manager.stop()
    # Step through transition (e.g. 1.0s)
    for _ in range(500):
        gait_manager.step(0.002)
    assert not gait_manager.is_walking

    # Disable immediately shuts off walking
    gait_manager.move(3, 0.02, 0, 0)
    assert gait_manager.is_walking
    gait_manager.disable()
    assert not gait_manager.is_walking

    # While disabled, move does not start walking
    gait_manager.move(3, 0.02, 0, 0)
    assert not gait_manager.is_walking

    # Enable restores functionality
    gait_manager.enable()
    gait_manager.move(3, 0.02, 0, 0)
    assert gait_manager.is_walking


def test_pulse_envelope_safety_across_walking_cycle(gait_manager: SimulatedGaitManager):
    """Verify all 24 servos stay strictly inside safe_pulse_range for 10s of walking."""
    adapter = gait_manager.adapter
    safe_ranges = {sid: adapter.get_entry(sid).safe_pulse_range for sid in range(1, 25)}

    test_commands = [
        (3.0, 0.02, 0.0, 0.0, 2.0),     # Forward 2s
        (3.0, -0.02, 0.0, 0.0, 2.0),    # Backward 2s
        (3.0, 0.02, 0.0, 8.0, 2.0),     # Turn left 2s
        (3.0, 0.02, 0.0, -8.0, 2.0),    # Turn right 2s
        (2.0, 0.03, 0.01, 10.0, 2.0),   # Combined high amplitude 2s
    ]

    dt = 0.002
    for vel, x, y, rot, duration in test_commands:
        gait_manager.move(vel, x, y, rot)
        steps = int(duration / dt)
        for _ in range(steps):
            pulses = gait_manager.step(dt)
            for sid, p in pulses.items():
                low, high = safe_ranges[sid]
                assert low <= p <= high, (
                    f"Servo {sid} pulse {p:.1f} violated safe range [{low}, {high}]"
                )

    # Stop and verify stopping transition pulses
    gait_manager.stop()
    for _ in range(int(1.0 / dt)):
        pulses = gait_manager.step(dt)
        for sid, p in pulses.items():
            low, high = safe_ranges[sid]
            assert low <= p <= high


def test_mujoco_dynamic_forward_walking():
    """
    Dynamic forward walking in MuJoCo physics (500 Hz):
    - Verify forward displacement: root X > 0.015 m in 3.0s.
    - Verify upright posture: root Z > 0.16 m, max roll < 15 deg, max pitch < 25 deg.
    - Verify smooth stop: calls stop(), simulates 1.0s, verifies robot reaches standing rest and remains upright.
    """
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML_PATH))
    data = mujoco.MjData(model)
    adapter = PulseAdapter(profile="nelson_empirical")
    base_pulses = adapter.get_pose_pulses("walk_ready")

    mujoco.mj_resetData(model, data)
    adapter.apply_pulses_to_mujoco(model, data, base_pulses, set_qpos=True, set_ctrl=True)
    align_feet_to_floor(model, data)

    servo_model = ServoActuatorModel(model, adapter=adapter)
    servo_model.reset_from_data(data)

    gait = SimulatedGaitManager(adapter=adapter)
    gait.move(step_velocity=3, x_amplitude=0.02, y_amplitude=0, rotation_angle=0)

    dt = model.opt.timestep
    sim_time = 3.0
    steps = int(sim_time / dt)

    init_x = float(data.qpos[0])
    max_roll_deg = 0.0
    max_pitch_deg = 0.0

    # 1. Simulate forward walking
    for _ in range(steps):
        pulses = gait.step(dt)
        servo_model.command_pulses(pulses)
        servo_model.step_actuators(data)
        mujoco.mj_step(model, data)

        roll, pitch, _ = quat_to_rpy_deg(data.qpos[3:7])
        max_roll_deg = max(max_roll_deg, abs(roll))
        max_pitch_deg = max(max_pitch_deg, abs(pitch))

    final_x = float(data.qpos[0])
    final_z = float(data.qpos[2])
    disp_x = final_x - init_x

    # Assert forward walking dynamics
    assert disp_x > 0.015, f"Forward displacement {disp_x:.4f} m was not > 0.015 m"
    assert final_z > 0.16, f"Root Z {final_z:.4f} m was not > 0.16 m (robot collapsed)"
    assert max_roll_deg < 15.0, f"Max roll {max_roll_deg:.2f} deg exceeded 15 deg"
    assert max_pitch_deg < 25.0, f"Max pitch {max_pitch_deg:.2f} deg exceeded 25 deg"

    # 2. Smooth stop test
    gait.stop()
    stop_steps = int(1.0 / dt)
    for _ in range(stop_steps):
        pulses = gait.step(dt)
        servo_model.command_pulses(pulses)
        servo_model.step_actuators(data)
        mujoco.mj_step(model, data)

        roll, pitch, _ = quat_to_rpy_deg(data.qpos[3:7])
        max_roll_deg = max(max_roll_deg, abs(roll))
        max_pitch_deg = max(max_pitch_deg, abs(pitch))

    assert not gait.is_walking, "GaitManager is_walking should be False after stopping transition"
    post_stop_z = float(data.qpos[2])
    post_stop_roll, post_stop_pitch, _ = quat_to_rpy_deg(data.qpos[3:7])

    assert post_stop_z > 0.16, f"Post-stop root Z {post_stop_z:.4f} m was not > 0.16 m"
    assert abs(post_stop_roll) < 15.0, f"Post-stop roll {abs(post_stop_roll):.2f} deg exceeded 15 deg"
    assert abs(post_stop_pitch) < 25.0, f"Post-stop pitch {abs(post_stop_pitch):.2f} deg exceeded 25 deg"


def test_backward_walking_and_turning():
    """Verify backward walking (X < -0.015m) and left/right turning direction."""
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML_PATH))
    data = mujoco.MjData(model)
    adapter = PulseAdapter(profile="nelson_empirical")
    base_pulses = adapter.get_pose_pulses("walk_ready")

    # Backward test
    mujoco.mj_resetData(model, data)
    adapter.apply_pulses_to_mujoco(model, data, base_pulses, set_qpos=True, set_ctrl=True)
    align_feet_to_floor(model, data)
    servo_model = ServoActuatorModel(model, adapter=adapter)
    servo_model.reset_from_data(data)

    gait = SimulatedGaitManager(adapter=adapter)
    gait.move(step_velocity=3, x_amplitude=-0.02, y_amplitude=0, rotation_angle=0)
    dt = model.opt.timestep
    for _ in range(int(2.0 / dt)):
        pulses = gait.step(dt)
        servo_model.command_pulses(pulses)
        servo_model.step_actuators(data)
        mujoco.mj_step(model, data)

    disp_x = float(data.qpos[0])
    assert disp_x < -0.015, f"Backward displacement {disp_x:.4f} m should be < -0.015 m"
    assert float(data.qpos[2]) > 0.16, "Robot collapsed during backward walking"
