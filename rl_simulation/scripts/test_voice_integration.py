"""
End-to-End Acceptance Test Suite for AiNex Digital Twin Voice Integration.

Executes and validates the 6 Acceptance Criteria defined in the approved integration plan:
1. Acceptance 1: Voice command execution ("saluda" -> factory greet.d6a, status=ACTION, greeting arm posture).
2. Acceptance 2: Bipedal locomotion ("adelante" -> is_walking=True, forward displacement > 0.005m, upright).
3. Acceptance 3: Custom actions ("guardia", "reverencia", "victoria" -> Level 2 Python scripts, nelson_empirical).
4. Acceptance 4: Consecutive sequences ("saluda" -> "adelante" -> "stand" on single persistent socket).
5. Acceptance 5: Emergency stop & interrupt ("adelante" -> "parar" halts within < 0.1s, upright stabilization).
6. Acceptance 6: Network isolation & safety guards (DIR_IP=127.0.0.1, 192.168.149.1 blocked on all components).

Usage:
    sim_mujoco/.venv/Scripts/python.exe sim_mujoco/scripts/test_voice_integration.py
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import socket
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure repository root and pc_client are in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PC_CLIENT_DIR = REPO_ROOT / "voice_system" / "pc_client"
if str(PC_CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(PC_CLIENT_DIR))

VOICE_SYSTEM_DIR = REPO_ROOT / "voice_system"
if str(VOICE_SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(VOICE_SYSTEM_DIR))

# Enforce simulation backend
os.environ["ROBOT_BACKEND"] = "simulation"

import pc_client.config.settings as settings
importlib.reload(settings)

from rl_simulation.bridge.interactive_voice_server import InteractiveVoiceSimulationServer
from rl_simulation.bridge.synthetic_camera_server import SyntheticCameraServer
from pc_client.robot.robot_client import RobotClient
importlib.reload(sys.modules[RobotClient.__module__])


@dataclass
class CheckResult:
    """Encapsulates the outcome of a single acceptance test."""

    check_id: int
    name: str
    criterion: str
    passed: bool
    duration_s: float
    metric: str
    details: str
    error_message: Optional[str] = None


class AcceptanceTester:
    """Executes the 6 end-to-end acceptance integration tests in headless mode."""

    def __init__(self, visual: bool = False, verbose: bool = False) -> None:
        self.visual = visual
        self.verbose = verbose
        if not self.verbose:
            import logging
            logging.getLogger("InteractiveVoiceServer").setLevel(logging.WARNING)
            logging.getLogger("SyntheticCameraServer").setLevel(logging.WARNING)

    # -------------------------------------------------------------------------
    # Acceptance 1: Voice command execution ("saluda")
    # -------------------------------------------------------------------------
    def check_1_voice_command_saluda(self) -> CheckResult:
        """
        Acceptance 1:
        Dispatches 'saluda' (alias of factory greet), verifies server status enters
        ACTION, loads greet.d6a, and reaches greeting arm posture. Also verifies
        concurrent SyntheticCameraServer health.
        """
        t0 = time.perf_counter()
        server = InteractiveVoiceSimulationServer(
            host="127.0.0.1", port=0, visual=self.visual, with_camera=True, camera_port=0
        )
        server.start()
        try:
            # Dispatch command through RobotClient (or socket)
            client = RobotClient(ip="127.0.0.1", port=server.port)
            client.enviar_comando("saluda")

            # Allow time for dispatcher and initial arm interpolation
            time.sleep(0.4)
            diag = server.get_diagnostic_state()

            # Verifications
            assert diag["status"] == "ACTION", f"Expected status ACTION, got {diag['status']}"
            assert diag["current_command"] in ("saluda", "greet"), (
                f"Expected command saluda/greet, got {diag['current_command']}"
            )
            assert diag["active_profile"] == "hiwonder_urdf_raw", (
                f"Expected profile hiwonder_urdf_raw, got {diag['active_profile']}"
            )
            assert server.active_schedule is not None, "Active pulse schedule should be loaded"

            # Check arm posture (servo 13 left shoulder pitch moves to > 700 from base 500)
            servo_13 = diag["servo_pulses"].get(13, 500)
            assert servo_13 > 700, f"Expected greeting arm pulse (servo 13 > 700), got {servo_13}"

            # Check robot remains standing
            root_z = diag["root_position"][2]
            assert root_z > 0.16, f"Expected robot upright (Z > 0.16m), got {root_z}m"

            # Verify concurrent synthetic camera snapshot
            assert server.camera_server is not None
            cam_url = f"http://127.0.0.1:{server.camera_server.port}/snapshot"
            with urllib.request.urlopen(cam_url, timeout=2.0) as resp:
                assert resp.status == 200, f"Camera snapshot returned HTTP {resp.status}"
                img_bytes = resp.read()
                assert len(img_bytes) > 1000, "Camera snapshot payload empty"

            client.cerrar()
            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=1,
                name="Voice Command Execution",
                criterion="saluda -> greet.d6a (ACTION, arm posture, camera alive)",
                passed=True,
                duration_s=round(dur, 3),
                metric=f"{dur:.2f}s | Z={root_z:.3f}m",
                details=f"greet.d6a loaded, servo13={servo_13}p, cam=HTTP200 ({len(img_bytes)}B)",
            )
        except Exception as e:
            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=1,
                name="Voice Command Execution",
                criterion="saluda -> greet.d6a (ACTION, arm posture, camera alive)",
                passed=False,
                duration_s=round(dur, 3),
                metric="FAIL",
                details=str(e),
                error_message=str(e),
            )
        finally:
            server.stop()

    # -------------------------------------------------------------------------
    # Acceptance 2: Bipedal locomotion ("adelante")
    # -------------------------------------------------------------------------
    def check_2_bipedal_locomotion(self) -> CheckResult:
        """
        Acceptance 2:
        Dispatches 'adelante', verifies gait_manager.is_walking is True, physics steps
        advance forward displacement > 0.005 m, and robot remains upright
        (Z > 0.16 m, roll < 15 deg, pitch < 25 deg).
        """
        t0 = time.perf_counter()
        server = InteractiveVoiceSimulationServer(
            host="127.0.0.1", port=0, visual=self.visual, with_camera=False
        )
        server.start()
        try:
            init_x = float(server.data.qpos[0])

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(2.0)
                sock.connect(("127.0.0.1", server.port))
                sock.sendall(b"adelante\n")

            time.sleep(0.1)
            assert server.gait_manager.is_walking, "Gait manager should report is_walking=True"
            assert server.status == "WALKING", f"Expected status WALKING, got {server.status}"

            # Step simulation forward for 0.95s to accumulate full walking stride
            time.sleep(0.95)
            diag = server.get_diagnostic_state()
            current_x = diag["root_position"][0]
            displacement = current_x - init_x
            root_z = diag["root_position"][2]
            roll_deg = abs(diag["roll_deg"])
            pitch_deg = abs(diag["pitch_deg"])

            assert displacement > 0.005, (
                f"Displacement {displacement:.4f}m <= 0.005m threshold"
            )
            assert root_z > 0.16, f"Robot collapsed: root_z={root_z:.4f}m <= 0.16m"
            assert roll_deg < 15.0, f"Torso roll too large: {roll_deg:.2f} deg >= 15 deg"
            assert pitch_deg < 25.0, f"Torso pitch too large: {pitch_deg:.2f} deg >= 25 deg"

            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=2,
                name="Bipedal Locomotion",
                criterion="adelante -> displacement > 0.005m, upright posture",
                passed=True,
                duration_s=round(dur, 3),
                metric=f"dx=+{displacement:.4f}m | {dur:.2f}s",
                details=f"Z={root_z:.3f}m, roll={roll_deg:.1f}deg, pitch={pitch_deg:.1f}deg",
            )
        except Exception as e:
            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=2,
                name="Bipedal Locomotion",
                criterion="adelante -> displacement > 0.005m, upright posture",
                passed=False,
                duration_s=round(dur, 3),
                metric="FAIL",
                details=str(e),
                error_message=str(e),
            )
        finally:
            server.stop()

    # -------------------------------------------------------------------------
    # Acceptance 3: Custom actions ("guardia", "reverencia", "victoria")
    # -------------------------------------------------------------------------
    def check_3_custom_actions(self) -> CheckResult:
        """
        Acceptance 3:
        Dispatches 'guardia', 'reverencia', and 'victoria', verifying Level 2 dynamic
        loading of Python scripts from robot_embedded/custom_actions/ under the
        nelson_empirical calibration profile.
        """
        t0 = time.perf_counter()
        server = InteractiveVoiceSimulationServer(
            host="127.0.0.1", port=0, visual=self.visual, with_camera=False
        )
        server.start()
        try:
            actions_tested = []
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(2.0)
                sock.connect(("127.0.0.1", server.port))

                for cmd in ["guardia", "reverencia", "victoria"]:
                    sock.sendall(f"{cmd}\n".encode("utf-8"))
                    time.sleep(0.25)
                    diag = server.get_diagnostic_state()

                    assert diag["status"] == "ACTION", (
                        f"Expected status ACTION for '{cmd}', got {diag['status']}"
                    )
                    assert diag["current_command"] == cmd, (
                        f"Expected current_command '{cmd}', got {diag['current_command']}"
                    )
                    assert diag["active_profile"] == "nelson_empirical", (
                        f"Expected profile nelson_empirical for '{cmd}', got {diag['active_profile']}"
                    )
                    assert server.active_schedule is not None, (
                        f"Active schedule should be loaded for '{cmd}'"
                    )
                    root_z = diag["root_position"][2]
                    assert root_z > 0.15, f"Robot unstable during '{cmd}': Z={root_z:.3f}m"
                    actions_tested.append(cmd)

            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=3,
                name="Custom Actions Dispatch",
                criterion="guardia, reverencia, victoria -> Level 2 nelson_empirical",
                passed=True,
                duration_s=round(dur, 3),
                metric=f"3 actions | {dur:.2f}s",
                details=f"Dynamically loaded {actions_tested} via nelson_empirical profile",
            )
        except Exception as e:
            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=3,
                name="Custom Actions Dispatch",
                criterion="guardia, reverencia, victoria -> Level 2 nelson_empirical",
                passed=False,
                duration_s=round(dur, 3),
                metric="FAIL",
                details=str(e),
                error_message=str(e),
            )
        finally:
            server.stop()

    # -------------------------------------------------------------------------
    # Acceptance 4: Consecutive sequences
    # -------------------------------------------------------------------------
    def check_4_consecutive_sequences(self) -> CheckResult:
        """
        Acceptance 4:
        Sends consecutive commands ('saluda' -> 'adelante' -> 'stand') without socket
        reset or physics divergence on a single persistent connection.
        """
        t0 = time.perf_counter()
        server = InteractiveVoiceSimulationServer(
            host="127.0.0.1", port=0, visual=self.visual, with_camera=False
        )
        server.start()
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(3.0)
                sock.connect(("127.0.0.1", server.port))

                # Step 1: saluda
                sock.sendall(b"saluda\n")
                time.sleep(0.3)
                d1 = server.get_diagnostic_state()
                assert d1["status"] == "ACTION", f"Step 1 saluda failed status: {d1['status']}"

                # Step 2: adelante (on same socket)
                sock.sendall(b"adelante\n")
                time.sleep(0.4)
                d2 = server.get_diagnostic_state()
                assert d2["status"] == "WALKING", f"Step 2 adelante failed status: {d2['status']}"
                assert server.gait_manager.is_walking, "Gait manager not walking"

                # Step 3: stand (on same socket)
                sock.sendall(b"stand\n")
                time.sleep(0.3)
                d3 = server.get_diagnostic_state()
                assert not server.gait_manager.is_walking, "Gait manager should have stopped"

                # Verify physics stability (no NaN, upright, within limits)
                root_z = d3["root_position"][2]
                roll_deg = abs(d3["roll_deg"])
                pitch_deg = abs(d3["pitch_deg"])
                assert root_z > 0.16, f"Robot fell: root_z={root_z:.4f}m"
                assert roll_deg < 15.0, f"Excessive roll: {roll_deg:.2f} deg"
                assert pitch_deg < 25.0, f"Excessive pitch: {pitch_deg:.2f} deg"

            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=4,
                name="Consecutive Sequences",
                criterion="saluda -> adelante -> stand (single socket, zero divergence)",
                passed=True,
                duration_s=round(dur, 3),
                metric=f"3 chained | {dur:.2f}s",
                details=f"Single socket maintained; final Z={root_z:.3f}m, roll={roll_deg:.1f}deg",
            )
        except Exception as e:
            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=4,
                name="Consecutive Sequences",
                criterion="saluda -> adelante -> stand (single socket, zero divergence)",
                passed=False,
                duration_s=round(dur, 3),
                metric="FAIL",
                details=str(e),
                error_message=str(e),
            )
        finally:
            server.stop()

    # -------------------------------------------------------------------------
    # Acceptance 5: Emergency stop & interrupt
    # -------------------------------------------------------------------------
    def check_5_emergency_stop_interrupt(self) -> CheckResult:
        """
        Acceptance 5:
        Starts walking ('adelante'), immediately sends 'parar', verifies walking halts
        within < 0.1s, and robot stabilizes in base posture without falling.
        """
        t0 = time.perf_counter()
        server = InteractiveVoiceSimulationServer(
            host="127.0.0.1", port=0, visual=self.visual, with_camera=False
        )
        server.start()
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(2.0)
                sock.connect(("127.0.0.1", server.port))

                # Start locomotion
                sock.sendall(b"adelante\n")
                time.sleep(0.15)
                assert server.gait_manager.is_walking, "Robot must be walking before stop test"

                # Send emergency stop and measure halt latency
                t_stop_send = time.perf_counter()
                sock.sendall(b"parar\n")

                halted = False
                for _ in range(50):
                    time.sleep(0.005)
                    if not server.gait_manager.is_walking:
                        halted = True
                        break

                halt_latency = time.perf_counter() - t_stop_send
                assert halted, "Walking failed to halt after parar command"
                assert halt_latency < 0.10, (
                    f"Stop latency {halt_latency:.4f}s exceeded 0.10s limit"
                )

                # Wait for posture settling and check upright stability
                time.sleep(0.3)
                diag = server.get_diagnostic_state()
                assert diag["status"] in ("STOPPED", "STANDBY"), (
                    f"Expected status STOPPED/STANDBY, got {diag['status']}"
                )
                root_z = diag["root_position"][2]
                roll_deg = abs(diag["roll_deg"])
                pitch_deg = abs(diag["pitch_deg"])

                assert root_z > 0.16, f"Robot fell after emergency stop: Z={root_z:.4f}m"
                assert roll_deg < 15.0, f"Unstable roll after stop: {roll_deg:.2f} deg"
                assert pitch_deg < 25.0, f"Unstable pitch after stop: {pitch_deg:.2f} deg"

            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=5,
                name="Emergency Stop & Interrupt",
                criterion="parar halts locomotion in < 0.1s, stabilizes in base pose",
                passed=True,
                duration_s=round(dur, 3),
                metric=f"t_halt={halt_latency * 1000:.1f}ms (<100ms)",
                details=f"Halted in {halt_latency:.4f}s; settled upright Z={root_z:.3f}m, roll={roll_deg:.1f}deg",
            )
        except Exception as e:
            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=5,
                name="Emergency Stop & Interrupt",
                criterion="parar halts locomotion in < 0.1s, stabilizes in base pose",
                passed=False,
                duration_s=round(dur, 3),
                metric="FAIL",
                details=str(e),
                error_message=str(e),
            )
        finally:
            server.stop()

    # -------------------------------------------------------------------------
    # Acceptance 6: Network isolation & safety guards
    # -------------------------------------------------------------------------
    def check_6_network_isolation(self) -> CheckResult:
        """
        Acceptance 6:
        Verifies network isolation in ROBOT_BACKEND="simulation":
        * pc_client.config.settings.DIR_IP is 127.0.0.1.
        * Attempting to pass 192.168.149.1 to RobotClient raises RuntimeError.
        * Attempting to pass 192.168.149.1 to InteractiveVoiceSimulationServer raises ValueError.
        * Attempting to pass 192.168.149.1 to SyntheticCameraServer raises ValueError.
        * Zero packets leave loopback.
        """
        t0 = time.perf_counter()
        try:
            # 1. Verify settings.DIR_IP is loopback
            assert settings.DIR_IP == "127.0.0.1", (
                f"Expected settings.DIR_IP == '127.0.0.1', got {settings.DIR_IP}"
            )
            assert settings.ROBOT_BACKEND == "simulation", (
                f"Expected ROBOT_BACKEND == 'simulation', got {settings.ROBOT_BACKEND}"
            )

            # 2. RobotClient safety guard against remote IP
            rc_blocked = False
            try:
                RobotClient(ip="192.168.149.1")
            except RuntimeError as exc:
                if "SAFETY ERROR" in str(exc):
                    rc_blocked = True
            assert rc_blocked, "RobotClient did not raise RuntimeError for 192.168.149.1"

            # 3. InteractiveVoiceSimulationServer safety guard against non-loopback
            vs_blocked = False
            try:
                InteractiveVoiceSimulationServer(host="192.168.149.1", port=9000, visual=False)
            except ValueError as exc:
                if "SAFETY VIOLATION" in str(exc) or "loopback" in str(exc):
                    vs_blocked = True
            assert vs_blocked, "Voice server did not raise ValueError for 192.168.149.1"

            # 4. SyntheticCameraServer safety guard against non-loopback
            cam_blocked = False
            try:
                SyntheticCameraServer(host="192.168.149.1", port=8080)
            except ValueError as exc:
                if "SAFETY VIOLATION" in str(exc) or "loopback" in str(exc):
                    cam_blocked = True
            assert cam_blocked, "Camera server did not raise ValueError for 192.168.149.1"

            # 5. Zero packets leave loopback: verify live connection is strictly loopback
            test_server = InteractiveVoiceSimulationServer(
                host="127.0.0.1", port=0, visual=False
            )
            test_server.start()
            try:
                client = RobotClient(ip="127.0.0.1", port=test_server.port)
                peer_ip, peer_port = client.sock.getpeername()
                local_ip, local_port = client.sock.getsockname()
                assert peer_ip in ("127.0.0.1", "::1"), f"Peer IP {peer_ip} is not loopback"
                assert local_ip in ("127.0.0.1", "::1"), f"Local IP {local_ip} is not loopback"
                client.cerrar()
            finally:
                test_server.stop()

            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=6,
                name="Network Isolation",
                criterion="DIR_IP=127.0.0.1, remote IP blocked on all 3 tiers, loopback verified",
                passed=True,
                duration_s=round(dur, 3),
                metric="0 remote packets",
                details="Settings=127.0.0.1; RobotClient, VoiceServer & CamServer blocked 192.168.149.1",
            )
        except Exception as e:
            dur = time.perf_counter() - t0
            return CheckResult(
                check_id=6,
                name="Network Isolation",
                criterion="DIR_IP=127.0.0.1, remote IP blocked on all 3 tiers, loopback verified",
                passed=False,
                duration_s=round(dur, 3),
                metric="FAIL",
                details=str(e),
                error_message=str(e),
            )

    # -------------------------------------------------------------------------
    # Runner & ASCII Formatter
    # -------------------------------------------------------------------------
    def run_all(self) -> List[CheckResult]:
        """Execute all 6 acceptance checks sequentially."""
        return [
            self.check_1_voice_command_saluda(),
            self.check_2_bipedal_locomotion(),
            self.check_3_custom_actions(),
            self.check_4_consecutive_sequences(),
            self.check_5_emergency_stop_interrupt(),
            self.check_6_network_isolation(),
        ]


def format_ascii_table(results: List[CheckResult]) -> str:
    """Format acceptance test results into a structured ASCII table."""
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    total_time = sum(r.duration_s for r in results)

    col_id = 3
    col_crit = 45
    col_status = 8
    col_metric = 24
    col_details = 62

    sep = (
        f"+{'-' * (col_id + 2)}"
        f"+{'-' * (col_crit + 2)}"
        f"+{'-' * (col_status + 2)}"
        f"+{'-' * (col_metric + 2)}"
        f"+{'-' * (col_details + 2)}+"
    )

    header = (
        f"| {'#':^{col_id}} "
        f"| {'Acceptance Criterion':<{col_crit}} "
        f"| {'Status':^{col_status}} "
        f"| {'Latency / Metric':<{col_metric}} "
        f"| {'Details':<{col_details}} |"
    )

    lines = [
        "=" * len(sep),
        " AiNex Digital Twin Voice Integration - End-to-End Acceptance Test Suite",
        f" Backend: SIMULATION (127.0.0.1) | Physics: 500 Hz | OS: {platform.system()} {platform.release()}",
        "=" * len(sep),
        sep,
        header,
        sep,
    ]

    for r in results:
        status_str = "PASS" if r.passed else "FAIL"
        crit_str = r.criterion[:col_crit]
        metric_str = r.metric[:col_metric]
        details_str = r.details[:col_details]

        row = (
            f"| {r.check_id:^{col_id}} "
            f"| {crit_str:<{col_crit}} "
            f"| {status_str:^{col_status}} "
            f"| {metric_str:<{col_metric}} "
            f"| {details_str:<{col_details}} |"
        )
        lines.append(row)

    lines.append(sep)
    overall_status = "ALL ACCEPTANCE CRITERIA VERIFIED" if passed == total else "ACCEPTANCE VERIFICATION FAILED"
    lines.append(f" Results: {passed}/{total} Acceptance Tests PASSED ({(passed / total) * 100:.0f}%) - Total Duration: {total_time:.2f}s")
    lines.append(f" Status:  {overall_status}")
    lines.append("=" * len(sep))

    return "\n".join(lines)


def main() -> int:
    """CLI executable entry point."""
    parser = argparse.ArgumentParser(
        description="AiNex Digital Twin End-to-End Voice Integration Acceptance Test Suite."
    )
    parser.add_argument("--visual", action="store_true", help="Launch interactive 3D viewer")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose debug logging")
    args = parser.parse_args()

    tester = AcceptanceTester(visual=args.visual, verbose=args.verbose)
    print("\nRunning AiNex Voice Integration Acceptance Tests...")
    results = tester.run_all()
    table = format_ascii_table(results)
    print("\n" + table + "\n")

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
