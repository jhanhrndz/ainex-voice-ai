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

    # Full forward + max left turn -> integer gear 3, max_x=0.020, zero lateral strafe (y=0.0), smooth max_rot=+6.5
    gear, x_amp, y_amp, rot = t800.map_vel_to_physical_gait(1.0, 1.0, 1.0)
    assert isinstance(gear, int) and gear == 3
    assert x_amp == pytest.approx(0.020, abs=1e-5)
    assert y_amp == pytest.approx(0.0, abs=1e-5)
    assert rot == pytest.approx(6.5, abs=1e-3)

    # Close pivot (-0.85 vx -> v_x_norm=0.075 -> 0.0015m < 0.002 deadzone -> clean 0.0 in-place pivot)
    gear_p, x_p, y_p, rot_p = t800.map_vel_to_physical_gait(-0.85, -0.5, -1.0)
    assert isinstance(gear_p, int) and gear_p == 3
    assert x_p == 0.0
    assert y_p == pytest.approx(0.0, abs=1e-5)
    assert rot_p == pytest.approx(-6.5, abs=1e-3)  # -RIGHT matches physical `derecha`


def test_vel_smoother_ramps_gently_and_switches_turn_gear():
    """Verify VelSmoother ramps x_amp and rot_deg gradually and drops cadence from gear 3 -> 2 while turning."""
    t800 = _load_t800_module()
    smoother = t800.VelSmoother()

    # Straight cruise starts smoothly at gear 3 (ramps up without jumping straight to 0.020)
    cmd0, send0 = smoother.update(0.020, 0.0, 0.0, now=1.0)
    assert send0 is True
    assert cmd0[0] == 3 and 0.003 <= cmd0[1] <= 0.006 and cmd0[3] == 0.0

    # After ~1.0s straight, reaches full 0.020m at gear 3
    for t in (1.25, 1.50, 1.75, 2.00):
        cmd_c, _ = smoother.update(0.020, 0.0, 0.0, now=t)
    assert cmd_c[0] == 3 and cmd_c[1] == pytest.approx(0.020, abs=0.001)

    # Sudden full-right turn command -> ramps gradually (never jumps 0 -> -6.5 in 1 step!) and drops to gear 2
    cmd_t1, send_t1 = smoother.update(0.0, 0.0, -6.5, now=2.25)
    assert send_t1 is True
    assert abs(cmd_t1[3]) <= 2.2, f"Turn jumped too abruptly on 1st tick: {cmd_t1}"
    cmd_t2, _ = smoother.update(0.0, 0.0, -6.5, now=2.50)
    assert cmd_t2[0] == 2, f"Expected calmer turn gear=2 once |rot|>=3 deg, got {cmd_t2}"
    assert cmd_t2[2] == 0.0  # zero lateral strafe

    # Duplicate steady command does not spam GaitManager.move()
    for t in (2.75, 3.00, 3.25):
        smoother.update(0.0, 0.0, -6.5, now=t)
    cmd_steady, send_steady = smoother.update(0.0, 0.0, -6.5, now=3.50)
    assert cmd_steady[0] == 2 and cmd_steady[3] == pytest.approx(-6.5, abs=0.2)
    assert send_steady is False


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
