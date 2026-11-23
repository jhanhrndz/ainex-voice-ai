"""
Local-Only TCP Mock Server Emulating `T800_gait_client.py` Inside MuJoCo.

Security & Hardware Isolation Guarantees:
- Strictly binds ONLY to loopback (`127.0.0.1` / `localhost`). Raises `ValueError` if any
  non-loopback IP (such as `192.168.149.1` or `0.0.0.0`) is passed.
- Uses a safe non-privileged port (`19000` by default, configurable) so it cannot collide
  with production ports.
- Accepts the exact TCP command grammar used by `pc_client` and `robot_embedded/T800_gait_client.py`:
  * `ACTION:<name>` (e.g. `ACTION:reverencia`, `ACTION:guardia`, `ACTION:wave`)
  * `HEAD:<pan_pulse>,<tilt_pulse>` (e.g. `HEAD:400,600`)
  * `WALK`, `BACKWARD`, `TURN_LEFT`, `TURN_RIGHT`, `STOP`
  * `POSE:<pose_name>` (e.g. `POSE:nelson_rest`, `POSE:walk_ready`)
  * `STATUS` (returns JSON snapshot of simulated robot state)
"""

from __future__ import annotations

import json
import socket
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import mujoco

from rl_simulation.bridge.action_runner import ActionRunner
from rl_simulation.core.pulse_adapter import PulseAdapter
from rl_simulation.core.servo_model import ServoActuatorModel
from rl_simulation.scripts.validate_twin import align_feet_to_floor, quat_to_rpy_deg

ALLOWED_LOOPBACK_HOSTS = {"127.0.0.1", "localhost"}


class LocalMuJoCoTCPServer:
    """Thread-safe local TCP server routing T800 commands to the MuJoCo digital twin."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 19000,
        scene_xml_path: Optional[Path] = None,
    ) -> None:
        if host not in ALLOWED_LOOPBACK_HOSTS:
            raise ValueError(
                f"SAFETY VIOLATION: LocalMuJoCoTCPServer only allows loopback hosts "
                f"{ALLOWED_LOOPBACK_HOSTS}, got '{host}'."
            )
        self.host = host
        self.port = int(port)
        self.runner = ActionRunner(scene_xml_path=scene_xml_path)
        self.model = self.runner.model
        self.data = mujoco.MjData(self.model)
        self.adapter = PulseAdapter(profile="nelson_empirical")
        self.servo_model = ServoActuatorModel(self.model, adapter=self.adapter)

        self.command_log: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server_sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

        self.reset_to_pose("nelson_rest")

    def reset_to_pose(self, pose_name: str = "nelson_rest") -> Dict[str, Any]:
        with self._lock:
            mujoco.mj_resetData(self.model, self.data)
            pulses = self.adapter.get_pose_pulses(pose_name)
            self.adapter.apply_pulses_to_mujoco(
                self.model, self.data, pulses, set_qpos=True, set_ctrl=True
            )
            align_feet_to_floor(self.model, self.data)
            self.servo_model.reset_from_data(self.data)
            self.servo_model.command_pulses(pulses)
            return self._get_status_unlocked(last_cmd=f"POSE:{pose_name}")

    def _get_status_unlocked(self, last_cmd: str = "") -> Dict[str, Any]:
        roll, pitch, yaw = quat_to_rpy_deg(self.data.qpos[3:7])
        pulses = self.adapter.extract_pulses_from_mujoco(
            self.model, self.data, quantize=True
        )
        return {
            "status": "OK",
            "last_command": last_cmd,
            "sim_time_s": round(float(self.data.time), 3),
            "root_z_m": round(float(self.data.qpos[2]), 4),
            "torso_rpy_deg": [round(roll, 2), round(pitch, 2), round(yaw, 2)],
            "head_pulses": {"23": int(pulses[23]), "24": int(pulses[24])},
        }

    def process_command(self, raw_cmd: str) -> Dict[str, Any]:
        """Parse and execute a single T800 TCP command inside the MuJoCo twin."""
        cmd = raw_cmd.strip()
        if not cmd:
            return {"status": "EMPTY"}

        upper = cmd.upper()
        with self._lock:
            if upper.startswith("HEAD:"):
                parts = cmd.split(":", 1)[1].split(",")
                pan_p = float(parts[0].strip())
                tilt_p = float(parts[1].strip())
                cur_pulses = self.adapter.extract_pulses_from_mujoco(
                    self.model, self.data, quantize=False
                )
                cur_pulses[23] = pan_p
                cur_pulses[24] = tilt_p
                self.servo_model.command_pulses(cur_pulses, clamp_safe=True)
                # Step 0.35s (175 steps @ 500 Hz) to settle head movement
                for _ in range(175):
                    self.servo_model.step_actuators(self.data)
                    mujoco.mj_step(self.model, self.data)
                res = self._get_status_unlocked(last_cmd=cmd)

            elif upper.startswith("ACTION:"):
                act_name = cmd.split(":", 1)[1].strip()
                traj = self.runner.load_action_by_name(act_name)
                sim_res = self.runner.simulate_trajectory(traj, mode="dynamic")
                self.data.qpos[:] = sim_res["_final_qpos"]
                mujoco.mj_forward(self.model, self.data)
                res = {
                    "status": "OK",
                    "last_command": cmd,
                    "action_name": traj.action_name,
                    "duration_s": sim_res["simulated_duration_s"],
                    "remained_upright": sim_res["remained_upright"],
                    "max_pitch_deg": sim_res["max_pitch_deg"],
                    "max_roll_deg": sim_res["max_roll_deg"],
                    "max_tracking_error_ticks": sim_res["max_tracking_error_ticks"],
                }

            elif upper.startswith("POSE:"):
                pose_name = cmd.split(":", 1)[1].strip().lower()
                mujoco.mj_resetData(self.model, self.data)
                pulses = self.adapter.get_pose_pulses(pose_name)
                self.adapter.apply_pulses_to_mujoco(
                    self.model, self.data, pulses, set_qpos=True, set_ctrl=True
                )
                align_feet_to_floor(self.model, self.data)
                self.servo_model.reset_from_data(self.data)
                res = self._get_status_unlocked(last_cmd=cmd)

            elif upper in ("STOP", "WALK", "BACKWARD", "TURN_LEFT", "TURN_RIGHT"):
                # In Phase 2 (pre-locomotion RL), STOP/gait commands hold/settle walk_ready or nelson_rest
                for _ in range(100):
                    self.servo_model.step_actuators(self.data)
                    mujoco.mj_step(self.model, self.data)
                res = self._get_status_unlocked(last_cmd=upper)
                res["note"] = "Phase 2 gait stub (locomotion RL scheduled for Phase 4)"

            elif upper == "STATUS":
                res = self._get_status_unlocked(last_cmd="STATUS")

            else:
                res = {"status": "UNKNOWN_CMD", "last_command": cmd}

            self.command_log.append(res)
            return res

    def start_background(self) -> None:
        if self._running:
            return
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.host, self.port))
        self._server_sock.listen(5)
        self._server_sock.settimeout(0.25)
        self._running = True
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    def _serve_loop(self) -> None:
        assert self._server_sock is not None
        while self._running:
            try:
                conn, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            with conn:
                conn.settimeout(2.0)
                try:
                    data_bytes = conn.recv(4096)
                    if not data_bytes:
                        continue
                    for line in data_bytes.decode("utf-8", errors="ignore").splitlines():
                        line_str = line.strip()
                        if line_str:
                            resp = self.process_command(line_str)
                            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                except socket.timeout:
                    pass

    def stop(self) -> None:
        self._running = False
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
