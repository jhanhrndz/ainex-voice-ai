"""
Integration Tests for Interactive Voice Simulation Server (InteractiveVoiceSimulationServer).

Validates:
1. Non-loopback IP safety check (throws ValueError on 192.168.149.1 or non-loopback hosts).
2. Level 1 camera commands (servo_derecha, servo_arriba, servo_centro) update head pan/tilt.
3. Level 1 locomotion (adelante) starts SimulatedGaitManager, advances displacement, and parar stops it.
4. Level 2 custom actions (reverencia, guardia) execute with nelson_empirical profile.
5. Level 3 factory action groups (greet, wave, saluda) execute with hiwonder_urdf_raw profile.
6. Level 4 unrecognized command fail-safe keeps the socket alive and processes subsequent commands.
"""

from __future__ import annotations

import socket
import time
from typing import Generator

import mujoco
import pytest

from sim_mujoco.bridge.interactive_voice_server import InteractiveVoiceSimulationServer


@pytest.fixture
def headless_server() -> Generator[InteractiveVoiceSimulationServer, None, None]:
    """Yield a running headless InteractiveVoiceSimulationServer on a dynamic port."""
    server = InteractiveVoiceSimulationServer(host="127.0.0.1", port=0, visual=False)
    server.start()
    yield server
    server.stop()


def _send_line(port: int, cmd: str) -> None:
    """Helper to open a client socket, send a newline-terminated command, and close."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        sock.connect(("127.0.0.1", port))
        sock.sendall(f"{cmd}\n".encode("utf-8"))


# -----------------------------------------------------------------------------
# Test 1: Non-loopback IP safety check
# -----------------------------------------------------------------------------
def test_non_loopback_ip_safety():
    """Verify any remote/non-loopback IP throws ValueError immediately."""
    with pytest.raises(ValueError, match="loopback"):
        InteractiveVoiceSimulationServer(host="192.168.149.1", port=19090, visual=False)

    with pytest.raises(ValueError, match="loopback"):
        InteractiveVoiceSimulationServer(host="0.0.0.0", port=19090, visual=False)

    with pytest.raises(ValueError, match="loopback"):
        InteractiveVoiceSimulationServer(host="10.0.0.1", port=19090, visual=False)

    # Valid loopback hosts do not throw
    s1 = InteractiveVoiceSimulationServer(host="127.0.0.1", port=0, visual=False)
    assert s1.host == "127.0.0.1"

    s2 = InteractiveVoiceSimulationServer(host="localhost", port=0, visual=False)
    assert s2.host == "localhost"


# -----------------------------------------------------------------------------
# Test 2: Level 1 camera commands update head joint angles
# -----------------------------------------------------------------------------
def test_level1_camera_commands(headless_server: InteractiveVoiceSimulationServer):
    """Verify camera pan (servo 23) and tilt (servo 24) change joint angles."""
    server = headless_server
    port = server.port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        sock.connect(("127.0.0.1", port))

        # Initial state: head servos centered at 500
        assert server.head_pulses[23] == 500
        assert server.head_pulses[24] == 500

        # Command servo_derecha (pan = 250)
        sock.sendall(b"servo_derecha\n")
        time.sleep(0.35)
        assert server.head_pulses[23] == 250
        pan_jid = mujoco.mj_name2id(server.model, mujoco.mjtObj.mjOBJ_JOINT, "head_pan")
        pan_qadr = server.model.jnt_qposadr[pan_jid]
        # At pulse 250 with urdf_sign=-1, angle is positive (+1.047 rad)
        assert server.data.qpos[pan_qadr] > 0.4, (
            f"Expected pan angle > 0.4 rad, got {server.data.qpos[pan_qadr]}"
        )

        # Command servo_arriba (tilt = 630)
        sock.sendall(b"servo_arriba\n")
        time.sleep(0.35)
        assert server.head_pulses[24] == 630
        tilt_jid = mujoco.mj_name2id(server.model, mujoco.mjtObj.mjOBJ_JOINT, "head_tilt")
        tilt_qadr = server.model.jnt_qposadr[tilt_jid]
        # At pulse 630 with urdf_sign=1, angle is positive (+0.54 rad, head tilted UP)
        assert server.data.qpos[tilt_qadr] > 0.2, (
            f"Expected tilt angle > 0.2 rad, got {server.data.qpos[tilt_qadr]}"
        )

        # Return to center
        sock.sendall(b"servo_centro\n")
        sock.sendall(b"servo_frente\n")
        time.sleep(0.85)
        assert server.head_pulses[23] == 500
        assert server.head_pulses[24] == 500
        assert abs(server.data.qpos[pan_qadr]) < 0.2
        assert abs(server.data.qpos[tilt_qadr]) < 0.2


# -----------------------------------------------------------------------------
# Test 3: Level 1 locomotion moves robot forward, and parar stops it
# -----------------------------------------------------------------------------
def test_level1_locomotion_adelante_and_parar(headless_server: InteractiveVoiceSimulationServer):
    """Verify 'adelante' starts walking, moves forward, and 'parar' stops it."""
    server = headless_server
    port = server.port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        sock.connect(("127.0.0.1", port))

        init_x = float(server.data.qpos[0])
        assert server.status == "STANDBY"
        assert not server.gait_manager.is_walking

        # Start forward walking
        sock.sendall(b"adelante\n")
        time.sleep(0.25)

        assert server.status == "WALKING"
        assert server.gait_manager.is_walking

        # Allow robot to take several walking steps
        time.sleep(0.8)
        current_x = float(server.data.qpos[0])
        assert current_x > init_x + 0.005, (
            f"Robot did not move forward: init_x={init_x:.4f}, current_x={current_x:.4f}"
        )

        # Stop walking
        sock.sendall(b"parar\n")
        time.sleep(0.25)

        assert server.status in ("STOPPED", "STANDBY")
        assert not server.gait_manager.is_walking

        # Verify upright posture
        root_z = float(server.data.qpos[2])
        assert root_z > 0.15, f"Robot collapsed after stop: root_z={root_z:.4f}"


# -----------------------------------------------------------------------------
# Test 4: Level 2 custom actions execute with nelson_empirical profile
# -----------------------------------------------------------------------------
def test_level2_custom_actions(headless_server: InteractiveVoiceSimulationServer):
    """Verify custom Python actions (reverencia, guardia) execute smoothly."""
    server = headless_server
    port = server.port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        sock.connect(("127.0.0.1", port))

        # Command reverencia
        sock.sendall(b"reverencia\n")
        time.sleep(0.2)

        assert server.status == "ACTION"
        assert server.current_command == "reverencia"
        assert server.active_schedule is not None
        assert server.active_profile == "nelson_empirical"

        # Command guardia (overrides or executes next action)
        sock.sendall(b"guardia\n")
        time.sleep(0.2)

        assert server.status == "ACTION"
        assert server.current_command == "guardia"
        assert server.active_profile == "nelson_empirical"


# -----------------------------------------------------------------------------
# Test 5: Level 3 factory action groups execute with hiwonder_urdf_raw profile
# -----------------------------------------------------------------------------
def test_level3_factory_actions(headless_server: InteractiveVoiceSimulationServer):
    """Verify factory .d6a actions and aliases (saluda -> greet, wave) execute."""
    server = headless_server
    port = server.port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        sock.connect(("127.0.0.1", port))

        # Command alias saluda (resolves to greet.d6a)
        sock.sendall(b"saluda\n")
        time.sleep(0.2)

        assert server.status == "ACTION"
        assert server.current_command in ("saluda", "greet")
        assert server.active_schedule is not None
        assert server.active_profile == "hiwonder_urdf_raw"

        # Command wave.d6a directly
        sock.sendall(b"wave\n")
        time.sleep(0.2)

        assert server.status == "ACTION"
        assert server.current_command == "wave"
        assert server.active_profile == "hiwonder_urdf_raw"


# -----------------------------------------------------------------------------
# Test 6: Level 4 unrecognized command fail-safe keeps socket alive
# -----------------------------------------------------------------------------
def test_level4_unrecognized_command_fail_safe(headless_server: InteractiveVoiceSimulationServer):
    """Verify unknown command logs warning without terminating client connection."""
    server = headless_server
    port = server.port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        sock.connect(("127.0.0.1", port))

        # Send unknown command
        sock.sendall(b"comando_invalido_xyz_test\n")
        time.sleep(0.1)

        # Connection should remain alive; send valid command on same socket
        sock.sendall(b"servo_derecha\n")
        time.sleep(0.35)

        assert server.head_pulses[23] == 250
        diag = server.get_diagnostic_state()
        assert diag["head_pulses"][23] == 250
        assert "root_position" in diag
        assert "root_orientation_rpy" in diag
        assert "status" in diag


# -----------------------------------------------------------------------------
# Test 7: Action completion restores active rest posture (elbows flexed, not straight)
# -----------------------------------------------------------------------------
def test_action_completion_restores_active_rest_pose(headless_server: InteractiveVoiceSimulationServer):
    """Verify that after an action completes, arms return to active rest (flexed) rather than factory zero (180° straight)."""
    server = headless_server
    port = server.port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        sock.connect(("127.0.0.1", port))

        # Command short action or let's verify that completing schedule returns to base_pulses
        sock.sendall(b"saluda\n")
        time.sleep(0.3)
        assert server.status == "ACTION"

        # Wait for trajectory to complete (greet.d6a duration is ~3.5s)
        t0 = time.time()
        while server.status == "ACTION" and (time.time() - t0) < 5.0:
            time.sleep(0.1)

        assert server.status == "STANDBY"
        # Verify elbows are at active rest flexion rather than factory zero (500)
        rest_pulses = server._adapter_raw.get_pose_pulses(server.base_pose_name)
        assert server._current_target_pulses[17] == rest_pulses[17]
        assert server._current_target_pulses[18] == rest_pulses[18]
        assert server._current_target_pulses[19] == rest_pulses[19]
        assert server._current_target_pulses[20] == rest_pulses[20]
        # In walk_ready, forearm bend servos (19, 20) are flexed forward at 40 / 960 (not straight at 500)
        assert server._current_target_pulses[19] != 500
        assert server._current_target_pulses[20] != 500
        assert server._current_target_pulses[13] == rest_pulses[13]
        assert server._current_target_pulses[14] == rest_pulses[14]
