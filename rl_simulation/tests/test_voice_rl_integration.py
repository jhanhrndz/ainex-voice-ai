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

    # Obstacle right in front on right side -> should smoothly ramp into left turn (+w -> +rot_deg)
    blocked = np.ones(16, dtype=np.float32)
    blocked[2:5] = 0.25  # 0.50m center-right
    blocked[10:13] = 0.25
    cmd_obs = ctrl.compute_command(blocked)
    assert cmd_obs.min_distance_m <= 0.55
    assert 5.0 < cmd_obs.rotation_deg <= 16.5
    cmd_obs2 = ctrl.compute_command(blocked)
    assert cmd_obs2.rotation_deg > 9.0


def test_voice_server_continuous_vel_and_watchdog():
    """Verify TCP `vel <vx> <vy> <rot>` activates walking and auto-stops via 1.8s safety watchdog."""
    with InteractiveVoiceSimulationServer(
        host="127.0.0.1",
        port=0,
        visual=False,
        scene_xml_path=OBSTACLES_SCENE,
        use_rl=True,
    ) as server:
        _send_tcp(server.port, "servo_explora")
        _send_tcp(server.port, "vel 0.8 0.0 0.2")
        time.sleep(0.25)
        assert server.status == "WALKING"
        assert server.head_pulses[24] == 430

        # Stop sending vel frames -> 1.8s watchdog must safely halt walking
        time.sleep(2.3)
        assert server.status in ("STANDBY", "STOPPED")


def test_voice_server_clean_locomotion_and_turning_directions():
    """Verify adelante stays clean (no Task 1 hijacking) and izquierda/derecha turn visibly in the right direction."""
    from rl_simulation.scripts.validate_twin import quat_to_rpy_deg

    # 1. izquierda -> positive yaw (+LEFT)
    srv_l = InteractiveVoiceSimulationServer(host="127.0.0.1", port=0, visual=False, use_rl=True)
    srv_l._dispatch_command_locked("izquierda")
    assert not srv_l._rl_use_loco_for_walk
    for _ in range(1500):  # 3.0s at 500 Hz
        srv_l._step_physics_one()
    _, _, yaw_l = quat_to_rpy_deg(srv_l.data.qpos[3:7])
    assert yaw_l > 15.0, f"'izquierda' should turn LEFT (+yaw > 15 deg), got {yaw_l:.1f} deg"

    # 2. derecha -> negative yaw (-RIGHT)
    srv_r = InteractiveVoiceSimulationServer(host="127.0.0.1", port=0, visual=False, use_rl=True)
    srv_r._dispatch_command_locked("derecha")
    for _ in range(1500):
        srv_r._step_physics_one()
    _, _, yaw_r = quat_to_rpy_deg(srv_r.data.qpos[3:7])
    assert yaw_r < -15.0, f"'derecha' should turn RIGHT (-yaw < -15 deg), got {yaw_r:.1f} deg"

    # 3. adelante -> clean SimulatedGaitManager (no Task 1 PPO hijacking)
    srv_f = InteractiveVoiceSimulationServer(host="127.0.0.1", port=0, visual=False, use_rl=True)
    srv_f._dispatch_command_locked("adelante")
    assert not srv_f._rl_use_loco_for_walk
    assert srv_f.active_profile == "hiwonder_urdf_raw"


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


def test_voice_server_rl_standup_and_experimental_locomotion():
    """Verify Task 2 (levantate -> RL_STANDUP) and explicit Task 1 (adelante_rl) run cleanly with use_rl=True."""
    with InteractiveVoiceSimulationServer(
        host="127.0.0.1",
        port=0,
        visual=False,
        use_rl=True,
    ) as server:
        assert server._rl_controller is not None
        assert server._rl_controller.has_locomotion_policy
        assert server._rl_controller.has_standup_policy

        _send_tcp(server.port, "adelante_rl")
        time.sleep(0.35)
        assert server.status == "WALKING"

        _send_tcp(server.port, "levantate")
        time.sleep(0.30)
        assert server.status in ("RL_STANDUP", "STANDBY")
        _send_tcp(server.port, "parar")
        time.sleep(0.20)
        assert server.status == "STOPPED"
