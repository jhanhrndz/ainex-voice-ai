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

    # Floor obstacle right in front on right side (lower band) -> should immediately pivot left (+rot_deg)
    blocked = np.ones(16, dtype=np.float32)
    blocked[10:13] = 0.25  # 0.50m lower-band center-right
    cmd_obs = ctrl.compute_command(blocked, now_s=1.0)
    assert cmd_obs.min_distance_m <= 0.55
    assert cmd_obs.state == "PIVOT"
    assert 5.0 < cmd_obs.rotation_deg <= 16.5
    cmd_obs2 = ctrl.compute_command(blocked, now_s=1.2)
    assert cmd_obs2.rotation_deg > 9.0


def test_explore_fsm_cruise_anti_oscillation_and_head_scan():
    """Verify CRUISE straightness, flat-wall lock, anti-ping-pong corner scans, early exit, and pedestrian YIELD."""
    ctrl = ExploreSim2RealController(
        require_policy=False,
        clear_confirm_s=0.35,
        stuck_scan_timeout_s=6.5,
        yield_duration_s=0.90,
        scan_memory_s=15.0,
    )

    # 1. CRUISE in open corridor -> straight walking (|cmd_w| <= 0.18)
    clear = np.ones(16, dtype=np.float32)
    c0 = ctrl.compute_command(clear, now_s=0.0)
    assert c0.state == "CRUISE"
    assert c0.cmd[0] >= 0.70 and abs(c0.cmd[2]) <= 0.18

    # 2. Sudden pedestrian stepping into upper frontal band (<0.60m) -> polite YIELD pause!
    ped = clear.copy()
    ped[2:6] = 0.24  # 0.48m in upper band
    y1 = ctrl.compute_command(ped, now_s=0.5)
    assert y1.state == "YIELD" and y1.should_pause
    # If pedestrian passes cleanly before 0.9s -> immediately resumes CRUISE
    c_resume = ctrl.compute_command(clear, now_s=0.9)
    assert c_resume.state == "CRUISE" and not c_resume.should_pause

    # If pedestrian stays stationary >0.9s (after cooldown expires) -> transitions from YIELD to EVADE/PIVOT
    ctrl.compute_command(clear, now_s=6.0)
    y2 = ctrl.compute_command(ped, now_s=6.2)
    assert y2.state == "YIELD" and y2.should_pause
    e_after_yield = ctrl.compute_command(ped, now_s=7.2)
    assert e_after_yield.state in ("EVADE", "PIVOT") and not e_after_yield.should_pause

    # 3. Reset & test flat-wall lock + anti-ping-pong corner escape
    ctrl.reset()
    ctrl.compute_command(clear, now_s=0.0)
    wall_a = np.full(16, 0.38, dtype=np.float32)  # 0.76m
    wall_a[4:8] = 0.40  # left slightly clearer -> should lock LEFT (+1)
    ctrl.compute_command(wall_a, now_s=1.0)  # confirm frame 1
    e1 = ctrl.compute_command(wall_a, now_s=1.2)  # confirm frame 2 -> enters PIVOT LEFT
    assert e1.state == "PIVOT"
    assert e1.cmd[2] > 0.3 and e1.cmd[0] < 0.0

    # Flip sensor noise -> direction MUST STAY LOCKED LEFT (+1)!
    wall_b = np.full(16, 0.38, dtype=np.float32)
    wall_b[0:4] = 0.42
    e2 = ctrl.compute_command(wall_b, now_s=2.0)
    assert e2.cmd[2] > 0.3, f"Turn direction oscillated against flat wall: {e2.cmd}"
    assert not e2.needs_head_scan

    # 4. After >6.5s blocked -> requests HEAD_SCAN #1 favoring RIGHT (-1)
    e_stuck = ctrl.compute_command(wall_b, now_s=8.0)
    assert e_stuck.needs_head_scan and e_stuck.state == "HEAD_SCAN"
    chosen1 = ctrl.apply_head_scan_result(left_clearance_m=0.65, right_clearance_m=1.60, now_s=11.0, pivot_duration_s=0.55)
    assert chosen1 == -1.0

    # 5. If a 2nd and 3rd HEAD_SCAN trigger within 15s (deep corner), anti-ping-pong keeps RIGHT (-1.0)
    # for up to 2 consecutive keeps to complete 120-180 deg escape, then releases on the 4th scan so it
    # can NEVER lock into an infinite same-direction spin!
    chosen2 = ctrl.apply_head_scan_result(left_clearance_m=1.90, right_clearance_m=0.70, now_s=18.0, pivot_duration_s=0.55)
    assert chosen2 == -1.0, "Anti-ping-pong must keep previous scan direction on 1st keep within 15s!"
    chosen3 = ctrl.apply_head_scan_result(left_clearance_m=1.90, right_clearance_m=0.70, now_s=24.0, pivot_duration_s=0.55)
    assert chosen3 == -1.0, "Anti-ping-pong allows up to 2 consecutive keeps for deep 180-deg escape!"
    chosen4 = ctrl.apply_head_scan_result(left_clearance_m=1.90, right_clearance_m=0.70, now_s=30.0, pivot_duration_s=0.55)
    assert chosen4 == 1.0, "After 2 consecutive keeps, scan must release and choose the genuinely open side!"

    # 6. Once center is clear -> exits promptly to CRUISE (cancelling forced_pivot early on wide-open exit)
    ctrl.compute_command(clear, now_s=30.2)
    c_exit = ctrl.compute_command(clear, now_s=30.6)
    assert c_exit.state == "CRUISE"
    assert abs(c_exit.cmd[2]) <= 0.18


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
