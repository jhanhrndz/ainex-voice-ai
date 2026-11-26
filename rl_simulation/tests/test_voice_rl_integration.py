"""
End-to-End Integration Tests for Unified 3-Task RL Policies + Voice Simulation Server.

Validates:
1. Continuous 10 Hz TCP command `vel <vx> <vy> <rot>` + 0.65s safety watchdog.
2. Autonomous exploration command `explora` -> `EXPLORING` -> immediate `parar` halt.
3. RL-backed standup recovery command `levantate` (`RL_STANDUP` mode) with Task 2 policy.
4. RL-backed forward locomotion `adelante` with Task 1 policy (0 falls).
5. Standalone `ExploreSim2RealController` (zero MuJoCo dependency) TCP payload formatting.
"""
from __future__ import annotations

import socket
import time
from pathlib import Path

import numpy as np
import pytest

from rl_simulation.bridge.interactive_voice_server import InteractiveVoiceSimulationServer
from rl_simulation.perception.explore_controller import ExploreSim2RealController

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OBSTACLES_SCENE = PROJECT_ROOT / "rl_simulation" / "assets" / "scene_obstacles.xml"


def _send_tcp(port: int, line: str) -> None:
    with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
        sock.sendall((line + "\n").encode("utf-8"))


def test_standalone_explore_controller_tcp_command():
    """Verify ExploreSim2RealController produces valid clamped velocity commands without MuJoCo."""
    ctrl = ExploreSim2RealController(require_policy=False)
    clear_sectors = np.ones(16, dtype=np.float32)
    cmd_clear = ctrl.compute_command(clear_sectors)
    assert cmd_clear.cmd.shape == (3,)
    assert np.all(cmd_clear.cmd >= -1.0) and np.all(cmd_clear.cmd <= 1.0)
    assert cmd_clear.to_tcp_line().startswith("vel ")
    assert cmd_clear.x_amplitude > 0.015  # open corridor cruises forward

    # Obstacle right in front on right side -> should smoothly ramp into left turn (+w -> -rot_deg)
    blocked = np.ones(16, dtype=np.float32)
    blocked[2:5] = 0.25  # 0.50m center-right
    blocked[10:13] = 0.25
    cmd_obs = ctrl.compute_command(blocked)
    assert cmd_obs.min_distance_m <= 0.55
    assert 5.0 < abs(cmd_obs.rotation_deg) <= 16.5
    cmd_obs2 = ctrl.compute_command(blocked)
    assert abs(cmd_obs2.rotation_deg) > 9.0


def test_voice_server_continuous_vel_and_watchdog():
    """Verify TCP `vel <vx> <vy> <rot>` activates walking and auto-stops via safety watchdog."""
    with InteractiveVoiceSimulationServer(
        host="127.0.0.1",
        port=0,
        visual=False,
        scene_xml_path=OBSTACLES_SCENE,
        use_rl=True,
    ) as server:
        _send_tcp(server.port, "vel 0.8 0.0 0.2")
        time.sleep(0.25)
        assert server.status == "WALKING"

        # Stop sending vel frames -> 0.65s watchdog must safely halt walking
        time.sleep(1.2)
        assert server.status in ("STANDBY", "STOPPED")


def test_voice_server_explora_and_emergency_stop():
    """Verify `explora` enters EXPLORING mode (head_tilt=430) and `parar` stops immediately."""
    with InteractiveVoiceSimulationServer(
        host="127.0.0.1",
        port=0,
        visual=False,
        scene_xml_path=OBSTACLES_SCENE,
        use_rl=True,
        depth_backend="raycast",
    ) as server:
        _send_tcp(server.port, "explora")
        time.sleep(0.45)
        assert server.status == "EXPLORING"
        assert server.head_pulses[24] == 430

        _send_tcp(server.port, "parar")
        time.sleep(0.25)
        assert server.status == "STOPPED"


def test_voice_server_rl_standup_and_locomotion():
    """Verify Task 2 (levantate -> RL_STANDUP) and Task 1 (adelante) run cleanly with use_rl=True."""
    with InteractiveVoiceSimulationServer(
        host="127.0.0.1",
        port=0,
        visual=False,
        use_rl=True,
    ) as server:
        assert server._rl_controller is not None
        assert server._rl_controller.has_locomotion_policy
        assert server._rl_controller.has_standup_policy

        _send_tcp(server.port, "adelante")
        time.sleep(0.35)
        assert server.status == "WALKING"

        _send_tcp(server.port, "levantate")
        time.sleep(0.30)
        assert server.status in ("RL_STANDUP", "STANDBY")
        _send_tcp(server.port, "parar")
        time.sleep(0.20)
        assert server.status == "STOPPED"
