"""
Comprehensive Unit Tests for AiNex 24-DOF Calibration Adapter & Actuator Model.

Verifies:
1. All 24 servos registered (including ID 21 l_gripper missing from Hiwonder's connected_ids).
2. Bidirectional conversion (pulse <-> rad) and round-trip zero-loss accuracy across all 24 servos.
3. Asymmetric calibration of knees (IDs 5, 6: init 240 vs 760) and shoulders (IDs 13, 14: init 875 vs 125).
4. Polarity and anatomical symmetry for left/right limbs and head pan/tilt (IDs 23, 24).
5. Individual offsets, hardware limits [0, 1000], and safe limits (especially hip yaw IDs 11, 12).
6. Exact correspondence between `init_pose.yaml` radians and `walk_ready.d6a` pulses.
7. Full 1-to-1 correspondence with `sim_mujoco/assets/scene.xml` joints and actuators.
8. Configurable `ServoActuatorModel` (HX-35H, HX-35HM, HX-12H slew-rate, quantization, latency FIFO)
   and `SimulatedUARTServoBus` (`fake_read=True` vs `fake_read=False`).
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rl_simulation.core.pulse_adapter import PulseAdapter
from rl_simulation.core.servo_model import ServoActuatorModel, SimulatedUARTServoBus

SCENE_XML_PATH = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"


@pytest.fixture(scope="module")
def adapter_nelson() -> PulseAdapter:
    return PulseAdapter(profile="nelson_empirical")


@pytest.fixture(scope="module")
def adapter_raw() -> PulseAdapter:
    return PulseAdapter(profile="hiwonder_urdf_raw")


@pytest.fixture(scope="module")
def mujoco_scene():
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML_PATH))
    data = mujoco.MjData(model)
    return model, data


def test_all_24_servos_registered_including_id21(adapter_nelson: PulseAdapter):
    """Verify all 24 servos (IDs 1..24) exist and ID 21 (l_gripper) is properly mapped."""
    assert len(adapter_nelson.servos) == 24
    assert set(adapter_nelson.servos.keys()) == set(range(1, 25))
    entry_21 = adapter_nelson.get_entry(21)
    assert entry_21.urdf_joint == "l_gripper"
    assert entry_21.servo_model == "HX-12H"


def test_servo_models_assigned_correctly(adapter_nelson: PulseAdapter):
    """Verify HX-35H (IDs 1..10), HX-35HM (IDs 11..12), and HX-12H (IDs 13..24)."""
    for sid in range(1, 11):
        assert adapter_nelson.get_entry(sid).servo_model == "HX-35H"
    for sid in (11, 12):
        assert adapter_nelson.get_entry(sid).servo_model == "HX-35HM"
    for sid in range(13, 25):
        assert adapter_nelson.get_entry(sid).servo_model == "HX-12H"


def test_init_pulse_maps_to_zero_radians_for_all_24_servos(adapter_nelson: PulseAdapter):
    """At each servo's init_pulse, the URDF angle must be exactly 0.0 rad."""
    for sid in range(1, 25):
        entry = adapter_nelson.get_entry(sid)
        rad = adapter_nelson.pulse_to_rad(sid, entry.init_pulse)
        assert rad == pytest.approx(0.0, abs=1e-12)
        pulse_back = adapter_nelson.rad_to_pulse(sid, 0.0, quantize=True)
        assert pulse_back == entry.init_pulse


@pytest.mark.parametrize("servo_id", list(range(1, 25)))
def test_roundtrip_pulse_rad_pulse_all_24_servos(
    adapter_nelson: PulseAdapter, servo_id: int
):
    """Verify pulse -> rad -> pulse round-trip across safe pulse range for every servo."""
    entry = adapter_nelson.get_entry(servo_id)
    low, high = entry.safe_pulse_range
    test_pulses = np.linspace(low, high, 25, dtype=int)
    for p in test_pulses:
        rad = adapter_nelson.pulse_to_rad(servo_id, int(p), clamp_hardware=True)
        p_recovered = adapter_nelson.rad_to_pulse(
            servo_id, rad, clamp_hardware=True, quantize=True
        )
        assert abs(int(p_recovered) - int(p)) <= 1


def test_asymmetric_knees_id5_id6(adapter_nelson: PulseAdapter):
    """
    Verify knee calibration:
    - ID 5 (l_knee): init_pulse = 240. At 500 (standing rest), angle = +(500-240)*0.24 deg = +62.4 deg (+1.0891 rad).
    - ID 6 (r_knee): init_pulse = 760. At 500 (standing rest), angle = +(500-760)*0.24 deg = -62.4 deg (-1.0891 rad).
    """
    q_l_knee = adapter_nelson.pulse_to_rad(5, 500)
    q_r_knee = adapter_nelson.pulse_to_rad(6, 500)
    expected_rad = 260.0 * (240.0 * math.pi / 180.0 / 1000.0)
    assert q_l_knee == pytest.approx(+expected_rad, rel=1e-6)
    assert q_r_knee == pytest.approx(-expected_rad, rel=1e-6)
    assert q_l_knee == pytest.approx(-q_r_knee, abs=1e-12)


def test_asymmetric_shoulders_id13_id14(adapter_nelson: PulseAdapter):
    """
    Verify shoulder pitch calibration:
    - ID 13 (l_sho_pitch): init_pulse = 875, urdf_sign = -1.
    - ID 14 (r_sho_pitch): init_pulse = 125, urdf_sign = +1.
    At pulse = 500 (arm pointing horizontally forward in senala.py):
    - ID 13: -1 * (500 - 875) * 0.24 deg = +90.0 deg (+pi/2 rad).
    - ID 14: +1 * (500 - 125) * 0.24 deg = +90.0 deg (+pi/2 rad).
    """
    q_l_sho = adapter_nelson.pulse_to_rad(13, 500)
    q_r_sho = adapter_nelson.pulse_to_rad(14, 500)
    assert q_l_sho == pytest.approx(math.pi / 2.0, rel=1e-5)
    assert q_r_sho == pytest.approx(math.pi / 2.0, rel=1e-5)


def test_head_tilt_and_pan_polarity_id23_id24(adapter_nelson: PulseAdapter):
    """
    Verify head_tilt (ID 24) physical parity:
    - In reverencia.py, pulse = 300 (< 500) bows head DOWN.
    - In victoria.py / servo_arriba, pulse = 630 (> 500) tilts head UP.
    With URDF head_tilt axis (0, -1, 0), positive q_rad rotates front (+X) towards zenith (+Z) (UP),
    while negative q_rad rotates towards ground (-Z) (DOWN).
    Thus pulse 630 must produce q_rad > 0 and pulse 300 must produce q_rad < 0.
    """
    q_bow = adapter_nelson.pulse_to_rad(24, 300)
    q_look_up = adapter_nelson.pulse_to_rad(24, 630)
    assert q_bow < -0.80
    assert q_look_up > 0.50


def test_hip_yaw_safe_limits_id11_id12(adapter_nelson: PulseAdapter):
    """Verify special hardware limits from ainex_controller.py L274-300 for IDs 11 and 12."""
    # ID 11 (l_hip_yaw) safe range: [385, 570]
    assert adapter_nelson.clamp_pulse(11, 200, use_safe_limits=True) == 385.0
    assert adapter_nelson.clamp_pulse(11, 800, use_safe_limits=True) == 570.0
    # ID 12 (r_hip_yaw) safe range: [430, 615]
    assert adapter_nelson.clamp_pulse(12, 200, use_safe_limits=True) == 430.0
    assert adapter_nelson.clamp_pulse(12, 800, use_safe_limits=True) == 615.0


def test_hardware_saturation_clamping(adapter_nelson: PulseAdapter):
    """Out-of-range pulses (<0 or >1000) and radians outside angular_range_rad must saturate cleanly."""
    for sid in range(1, 25):
        entry = adapter_nelson.get_entry(sid)
        low_rad, high_rad = entry.angular_range_rad
        q_low = adapter_nelson.pulse_to_rad(sid, -500, clamp_hardware=True)
        q_high = adapter_nelson.pulse_to_rad(sid, 1500, clamp_hardware=True)
        assert low_rad - 1e-6 <= q_low <= high_rad + 1e-6
        assert low_rad - 1e-6 <= q_high <= high_rad + 1e-6


def test_init_pose_yaml_matches_calibration_table(adapter_raw: PulseAdapter):
    """Verify that `init_pose_rad` in `init_pose.yaml` converts to `init_pose_pulse` within 1 tick."""
    for sid in range(1, 25):
        entry = adapter_raw.get_entry(sid)
        computed_pulse = adapter_raw.rad_to_pulse(sid, entry.init_pose_rad, quantize=True)
        assert abs(int(computed_pulse) - entry.init_pose_pulse) <= 1


def test_mujoco_scene_joint_and_actuator_correspondence(
    adapter_nelson: PulseAdapter, mujoco_scene
):
    """Verify 1-to-1 mapping between the 24 servos and MuJoCo joints/actuators."""
    model, data = mujoco_scene
    assert model.nu == 24
    # 1 freejoint (7 qpos, 6 dof) + 24 hinge joints = 25 joints, 31 qpos, 30 dof
    assert model.njnt == 25
    assert model.nq == 31
    assert model.nv == 30

    rest_pulses = adapter_nelson.get_pose_pulses("nelson_rest")
    adapter_nelson.apply_pulses_to_mujoco(
        model, data, rest_pulses, set_qpos=True, set_ctrl=True
    )
    mujoco.mj_forward(model, data)

    recovered = adapter_nelson.extract_pulses_from_mujoco(model, data, quantize=True)
    for sid, expected_pulse in rest_pulses.items():
        assert abs(int(recovered[sid]) - int(expected_pulse)) <= 1


def test_servo_actuator_model_dynamics_and_fake_read(
    adapter_nelson: PulseAdapter, mujoco_scene
):
    """Verify slew-rate limiting, latency FIFO queue, and SimulatedUARTServoBus."""
    model, data = mujoco_scene
    mujoco.mj_resetData(model, data)

    servo_model = ServoActuatorModel(
        model,
        adapter=adapter_nelson,
        enable_quantization=True,
        enable_slew_rate=True,
        enable_latency=True,
    )
    rest_pulses = adapter_nelson.get_pose_pulses("nelson_rest")
    adapter_nelson.apply_pulses_to_mujoco(
        model, data, rest_pulses, set_qpos=True, set_ctrl=True
    )
    servo_model.reset_from_data(data)

    # Command a large step on ID 14 (r_sho_pitch: 165 -> 500)
    cmd = dict(rest_pulses)
    cmd[14] = 500
    servo_model.command_pulses(cmd)

    aid_14 = servo_model.joint_to_actuator_idx[adapter_nelson.get_target_joint_name(14)]
    initial_ctrl = float(data.ctrl[aid_14])

    # During latency_steps - 1, setpoint should not move yet
    for _ in range(servo_model.latency_steps - 1):
        servo_model.step_actuators(data)
    assert float(data.ctrl[aid_14]) == pytest.approx(initial_ctrl, abs=1e-9)

    # After latency_steps, setpoint advances by at most max_vel * dt per step
    servo_model.step_actuators(data)
    max_step_rad = servo_model.actuator_max_vel[aid_14] * servo_model.physics_dt
    delta_ctrl = abs(float(data.ctrl[aid_14]) - initial_ctrl)
    assert 0.0 < delta_ctrl <= max_step_rad + 1e-9

    # Verify fake_read=True vs fake_read=False
    bus_fake = SimulatedUARTServoBus(model, data, adapter_nelson, fake_read=True)
    bus_real = SimulatedUARTServoBus(model, data, adapter_nelson, fake_read=False)
    tx_time = bus_fake.write_pulses(cmd)
    bus_real.write_pulses(cmd)
    assert tx_time == pytest.approx(790.0 / 115200.0, rel=1e-4)

    fake_pos, fake_dt = bus_fake.read_positions([14])
    real_pos, real_dt = bus_real.read_positions([14])
    # fake_read immediately reports the goal (500) with 0s bus delay, even though the physical joint is still at rest_pulses[14]!
    assert fake_pos[14] == 500
    assert fake_dt == 0.0
    assert real_pos[14] == rest_pulses[14]
    assert real_dt > 0.0015
