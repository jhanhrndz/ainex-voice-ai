"""
Unit tests for the physical embedded TCP gait server (`voice_system/robot_embedded/T800_gait_client.py`).

Tests pure safety guards, `servo_explora`, continuous `vel` integer-gear mapping, physical clamps,
entry-only `gait_manager.enable()`, 1.8s safety watchdog auto-stop, and preservation of classical
voice locomotion commands — all without requiring ROS or Raspberry Pi hardware.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
T800_PATH = PROJECT_ROOT / "voice_system" / "robot_embedded" / "T800_gait_client.py"


def _load_t800_module():
    spec = importlib.util.spec_from_file_location("t800_gait_client_under_test", T800_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_parse_and_map_vel_enforces_integer_gear_and_physical_clamps():
    """Verify `vel` parses safely, outputs integer step_velocity (gear=3), clamps amplitudes, and applies pivot deadzone."""
    t800 = _load_t800_module()

    assert t800.parse_vel_command("vel 0.95 0.0 -0.20") == pytest.approx((0.95, 0.0, -0.20))
    assert t800.parse_vel_command("vel 5.0 -5.0 9.0") == (1.0, -1.0, 1.0)
    assert t800.parse_vel_command("vel bad input") is None
    assert t800.parse_vel_command("adelante") is None

    # Full forward + max left turn -> integer gear 3, max_x=0.020, zero lateral strafe (y=0.0), smooth max_rot=+5.5
    gear, x_amp, y_amp, rot = t800.map_vel_to_physical_gait(1.0, 1.0, 1.0)
    assert isinstance(gear, int) and gear == 3
    assert x_amp == pytest.approx(0.020, abs=1e-5)
    assert y_amp == pytest.approx(0.0, abs=1e-5)
    assert rot == pytest.approx(5.5, abs=1e-3)

    # Close pivot (-0.85 vx -> v_x_norm=0.075 -> 0.0015m < 0.002 deadzone -> clean 0.0 in-place pivot)
    gear_p, x_p, y_p, rot_p = t800.map_vel_to_physical_gait(-0.85, -0.5, -1.0)
    assert isinstance(gear_p, int) and gear_p == 3
    assert x_p == 0.0
    assert y_p == pytest.approx(0.0, abs=1e-5)
    assert rot_p == pytest.approx(-5.5, abs=1e-3)  # -RIGHT matches physical `derecha`


def test_vel_smoother_constant_gear_continuous_coupling_and_zero_crossing_hold():
    """Verify VelSmoother keeps constant gear=3 (no mid-stride shift), couples x continuously, and pauses on sign flip."""
    t800 = _load_t800_module()
    smoother = t800.VelSmoother()

    # Straight cruise ramps up smoothly at constant gear=3
    cmd0, send0 = smoother.update(0.020, 0.0, 0.0, now=1.0)
    assert send0 is True
    assert cmd0[0] == 3 and 0.002 <= cmd0[1] <= 0.004 and cmd0[3] == 0.0

    for t in (1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75):
        cmd_c, _ = smoother.update(0.020, 0.0, 0.0, now=t)
    assert cmd_c[0] == 3 and cmd_c[1] == pytest.approx(0.020, abs=0.001)

    # Entering a full-right turn ramps gradually at constant gear=3 (no 3->2 jump, no abrupt x step!)
    prev_x = cmd_c[1]
    for t in (3.00, 3.25, 3.50, 3.75, 4.00, 4.25):
        cmd_t, _ = smoother.update(0.020, 0.0, -5.5, now=t)
        assert cmd_t[0] == 3, f"Gear must stay constant (3) to avoid mid-stride DSP jump: {cmd_t}"
        assert abs(cmd_t[1] - prev_x) <= 0.0045, f"x_amp dropped abruptly: {prev_x} -> {cmd_t[1]}"
        assert cmd_t[2] == 0.0
        prev_x = cmd_t[1]
    assert cmd_t[3] == pytest.approx(-5.5, abs=0.2)
    assert cmd_t[1] <= 0.004  # coupled down smoothly during max turn

    # Reversing turn sign (-5.5 -> +5.5) must ramp through 0.0 and hold neutrally before going positive
    cmd_rev1, _ = smoother.update(0.0, 0.0, +5.5, now=4.50)
    assert cmd_rev1[3] < 0.0  # still ramping smoothly toward 0
    for t in (4.75, 5.00, 5.25, 5.50):
        cmd_zero, _ = smoother.update(0.0, 0.0, +5.5, now=t)
    assert cmd_zero[3] == pytest.approx(0.0, abs=0.2)  # neutral zero-crossing hold active!
    # After 0.30s neutral hold finishes -> smoothly ramps into positive turn
    cmd_pos, _ = smoother.update(0.0, 0.0, +5.5, now=6.00)
    assert cmd_pos[3] > 0.5


def test_imu_balance_guard_calibrates_and_neutralizes_tilt(monkeypatch):
    """Verify ImuBalanceGuard self-calibrates walk_ready lean and neutralizes vel when |d_roll| > 11 deg."""
    import math

    t800 = _load_t800_module()
    fake_gait = MagicMock()
    fake_rospy = MagicMock()
    monkeypatch.setattr(t800, "gait_manager", fake_gait)
    monkeypatch.setattr(t800, "rospy", fake_rospy)
    t800.vel_watchdog.clear()
    t800.imu_guard = t800.ImuBalanceGuard(calib_samples=3, max_tilt_deg=11.0, recover_tilt_deg=5.5, recovery_hold_s=0.45)

    def _quat_from_rp(roll_deg, pitch_deg):
        r = math.radians(roll_deg) * 0.5
        p = math.radians(pitch_deg) * 0.5
        return (
            math.sin(r) * math.cos(p),
            math.cos(r) * math.sin(p),
            -math.sin(r) * math.sin(p),
            math.cos(r) * math.cos(p),
        )

    # Calibrate on natural walk_ready lean (roll=0, pitch=+9 deg)
    for i in range(3):
        t800.imu_guard.update_orientation(*_quat_from_rp(0.0, 9.0), now=1.0 + 0.05 * i)
    assert t800.imu_guard.calibrated is True
    assert t800.imu_guard.should_stabilize(now=1.2) is False

    # Sudden +14 deg roll wobble -> triggers balance recovery and sends neutral (gear=3, 0, 0, 0)
    t800.imu_guard.update_orientation(*_quat_from_rp(14.0, 9.0), now=2.0)
    assert t800.imu_guard.should_stabilize(now=2.05) is True
    t800.ejecutar_comando("vel 0.9 0.0 1.0", now=2.05)
    fake_gait.move.assert_called_with(3, 0.0, 0.0, 0.0)

    # Once upright (roll=2 deg) for >= 0.45s -> recovers and resumes smooth motion
    t800.imu_guard.update_orientation(*_quat_from_rp(2.0, 9.0), now=2.60)
    assert t800.imu_guard.should_stabilize(now=2.60) is False
    t800.ejecutar_comando("vel 0.9 0.0 0.0", now=2.65)
    assert fake_gait.move.call_args[0][1] > 0.0


def test_servo_explora_and_vel_entry_enable_and_watchdog(monkeypatch):
    """Verify servo_explora=430, enable() only on vel entry transition, and 1.8s watchdog auto-stop."""
    t800 = _load_t800_module()
    fake_gait = MagicMock()
    fake_rospy = MagicMock()
    fake_servo = MagicMock()

    monkeypatch.setattr(t800, "gait_manager", fake_gait)
    monkeypatch.setattr(t800, "rospy", fake_rospy)
    monkeypatch.setattr(t800, "setServoPulse", fake_servo)
    monkeypatch.setattr(t800, "sleep", lambda _s: None)
    t800.vel_watchdog.clear()

    # 1. servo_explora moves vertical servo 24 gently (1000ms) to calibrated physical pulse (480)
    t800.ejecutar_comando("servo_explora")
    fake_servo.assert_called_with(24, 480, 1000)

    # Smooth pan scaling: center->left (250 pulses) uses 1100ms; left->right (500 pulses) uses 1800ms
    t800._current_pan_pulse = 500
    t800.ejecutar_comando("servo_izquierda")
    fake_servo.assert_called_with(23, 750, 1100)
    t800.ejecutar_comando("servo_derecha")
    fake_servo.assert_called_with(23, 250, 1800)

    # 2. First vel command enables gait_manager once and starts gently ramped walking with int gear
    t800.ejecutar_comando("vel 0.8 0.0 0.5", now=10.0)
    assert fake_gait.enable.call_count == 1
    assert fake_gait.move.call_count == 1
    args1 = fake_gait.move.call_args[0]
    assert isinstance(args1[0], int) and args1[0] == 3
    assert 0.002 <= args1[1] <= 0.006  # gentle initial ramp
    assert args1[2] == 0.0             # zero lateral strafe
    assert 0.5 <= args1[3] <= 2.2      # gentle initial turn ramp

    # 3. Second vel command does NOT call enable() redundantly (avoids physical ROS gait stutter)
    t800.ejecutar_comando("vel 0.6 0.0 -0.8", now=10.2)
    assert fake_gait.enable.call_count == 1
    assert fake_gait.move.call_count == 2

    # 4. Watchdog not expired at 11.5s (1.3s elapsed), expires at 12.1s (1.9s > 1.8s) -> calls stop()
    assert t800.verificar_watchdog(now=11.5) is False
    assert fake_gait.stop.call_count == 0
    assert t800.verificar_watchdog(now=12.1) is True
    assert fake_gait.stop.call_count == 1
    assert t800.vel_watchdog.active is False


def test_classical_locomotion_commands_preserved(monkeypatch):
    """Verify existing physical voice commands (adelante/atras/izquierda/derecha/parar) remain unchanged."""
    t800 = _load_t800_module()
    fake_gait = MagicMock()
    fake_rospy = MagicMock()

    monkeypatch.setattr(t800, "gait_manager", fake_gait)
    monkeypatch.setattr(t800, "rospy", fake_rospy)
    t800.vel_watchdog.clear()

    t800.ejecutar_comando("adelante")
    fake_gait.move.assert_called_with(3, 0.02, 0, 0)
    assert fake_gait.stop.call_count == 1

    t800.ejecutar_comando("izquierda")
    fake_gait.move.assert_called_with(3, 0.02, 0, 8)

    t800.ejecutar_comando("derecha")
    fake_gait.move.assert_called_with(3, 0.02, 0, -8)

    t800.ejecutar_comando("parar")
    assert fake_gait.stop.call_count == 4
