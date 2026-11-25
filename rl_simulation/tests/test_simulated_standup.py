"""
Tests for SimulatedStandupManager:
- Verifies initial postures, safe pulse clamping, and smooth C1 continuity.
- Verifies trajectory output for all modes ('prone', 'crouch', 'supine').
- Verifies kneel keyframe is present and valid.
"""
import math
import numpy as np
import pytest

from rl_simulation.bridge.simulated_standup import SimulatedStandupManager
from rl_simulation.core.pulse_adapter import PulseAdapter


@pytest.fixture
def standup_mgr() -> SimulatedStandupManager:
    return SimulatedStandupManager()


def test_standup_manager_initialization(standup_mgr: SimulatedStandupManager):
    """Verify manager initializes with 20 active servos and valid keyframes."""
    assert len(standup_mgr.active_servo_ids) == 20
    assert len(standup_mgr.active_joint_names) == 20
    assert standup_mgr.q_stand.shape == (20,)
    assert standup_mgr.q_crouch.shape == (20,)
    assert standup_mgr.q_kneel.shape == (20,)
    assert standup_mgr.q_quad.shape == (20,)


def test_standup_keyframes_safe_pulses(standup_mgr: SimulatedStandupManager):
    """Ensure every servo pulse across all keyframes is within safe physical envelope."""
    adapter = standup_mgr.adapter
    for kf in [standup_mgr.p_stand, standup_mgr.p_crouch, standup_mgr.p_kneel, standup_mgr.p_quad]:
        for sid in range(1, 21):
            pulse = kf[sid]
            entry = adapter.get_entry(sid)
            min_p, max_p = entry.safe_pulse_range
            assert min_p <= pulse <= max_p, f"Servo {sid} pulse {pulse} outside safe [{min_p}, {max_p}]"


def test_standup_trajectory_continuity(standup_mgr: SimulatedStandupManager):
    """Verify trajectory is smooth and continuous without jumps."""
    dt = 0.02  # 50 Hz control rate
    times = np.arange(0.0, 7.0, dt)  # Longer trajectory now (up to 6.0s)

    prev_q = standup_mgr.get_ref_joint_rads(0.0, mode="prone")
    max_d_rad = 0.0
    for t in times[1:]:
        q = standup_mgr.get_ref_joint_rads(float(t), mode="prone")
        step_diff = np.max(np.abs(q - prev_q))
        max_d_rad = max(max_d_rad, float(step_diff))
        prev_q = q

    # Max change per 20ms step should be < 0.25 rad (within physical servo slew limits)
    assert max_d_rad < 0.25, f"Max joint velocity jump {max_d_rad} rad/step exceeds smoothness threshold"


def test_standup_terminal_pose_is_upright(standup_mgr: SimulatedStandupManager):
    """Verify terminal pose at t >= 6.0s is the stable upright standing pose."""
    q_end_prone = standup_mgr.get_ref_joint_rads(7.0, mode="prone")
    q_end_crouch = standup_mgr.get_ref_joint_rads(2.0, mode="crouch")

    np.testing.assert_allclose(q_end_prone, standup_mgr.q_stand, atol=1e-5)
    np.testing.assert_allclose(q_end_crouch, standup_mgr.q_stand, atol=1e-5)


def test_standup_initial_posture_mode(standup_mgr: SimulatedStandupManager):
    """Verify get_initial_posture returns valid spawn configuration for all fall modes."""
    # Prone (face down): positive pitch (leaning forward onto chest)
    p_p, pitch_p, z_p = standup_mgr.get_initial_posture("prone")
    assert 1 <= len(p_p) <= 24
    assert 0.5 < pitch_p < 1.6
    assert 0.06 < z_p < 0.15

    # Supine (face up): negative pitch (leaning backward onto back)
    p_s, pitch_s, z_s = standup_mgr.get_initial_posture("supine")
    assert 1 <= len(p_s) <= 24
    assert -1.6 < pitch_s < -0.8
    assert 0.05 < z_s < 0.15

    # Crouch: slight positive pitch
    p_c, pitch_c, z_c = standup_mgr.get_initial_posture("crouch")
    assert 1 <= len(p_c) <= 24
    assert 0.0 < pitch_c < 0.5
    assert 0.10 < z_c < 0.20


def test_standup_kneel_keyframe(standup_mgr: SimulatedStandupManager):
    """Verify kneel keyframe exists and is distinct from stand and crouch."""
    assert standup_mgr.q_kneel is not None
    assert not np.allclose(standup_mgr.q_kneel, standup_mgr.q_stand, atol=0.01)
    assert not np.allclose(standup_mgr.q_kneel, standup_mgr.q_crouch, atol=0.01)
