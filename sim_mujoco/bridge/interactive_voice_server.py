"""
Interactive MuJoCo Digital Twin Voice Server with 4-Level Cascading Dispatcher.

Architecture & Functional Layers:
1. Safety Isolation:
   - Strictly binds to loopback (127.0.0.1 or localhost) on port 9000 (configurable).
   - Any remote IP (e.g. 192.168.149.1, 0.0.0.0) is rejected with ValueError.
2. 4-Level Cascading Command Dispatcher (matching T800_gait_client.py):
   - Level 1: Hardware base and locomotion (GaitManager / Head servos):
     * servo_derecha (pan=250), servo_centro (500), servo_izquierda (750) -> Servo 23
     * servo_arriba (tilt=630), servo_frente (500), servo_abajo (350) -> Servo 24
     * parar, stop, detener -> immediately stops walking and aborts active action
     * adelante, atras, izquierda, derecha -> 3.0s locomotion via SimulatedGaitManager
   - Level 2: Custom Python actions (robot_embedded/custom_actions/*.py):
     * reverencia, guardia, levanta_mano, senala, victoria, aplauso, pensativo, duda, meme_67
     * Executed with nelson_empirical profile
   - Level 3: Official Hiwonder kinematics (assets/action_groups/*.d6a):
     * greet, wave, twist, right_shot, stand, walk_ready, lie_to_stand, recline_to_stand, hand_back
     * Executed with hiwonder_urdf_raw profile and aliases (saluda, baila, pase_robot, etc.)
   - Level 4: Fail-Safe:
     * Unrecognized commands handled gracefully with warning, keeping socket open
3. 3D Viewer & Simulation:
   - visual=True: Passive 3D viewer (mujoco.viewer.launch_passive) rendered at 60 FPS
   - visual=False: Headless simulation for automated unit tests
   - 500 Hz (dt=0.002s) dynamic physics with ServoActuatorModel
   - Thread-safe command queue between TCP listener and physics loop
"""

from __future__ import annotations

import argparse
import logging
import math
import queue
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sim_mujoco.bridge.action_runner import ActionRunner
from sim_mujoco.bridge.simulated_gait import SimulatedGaitManager
from sim_mujoco.core.pulse_adapter import PulseAdapter
from sim_mujoco.core.servo_model import ServoActuatorModel
from sim_mujoco.scripts.validate_twin import ASSETS_DIR, align_feet_to_floor, quat_to_rpy_deg

logger = logging.getLogger("InteractiveVoiceServer")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s %(message)s")

ALLOWED_LOOPBACK_HOSTS = {"127.0.0.1", "localhost"}

# Official kinematics aliases matching T800_gait_client.py
FACTORY_ALIASES: Dict[str, str] = {
    "saluda": "greet",
    "saludar": "greet",
    "greet": "greet",
    "baila": "twist",
    "bailar": "twist",
    "baile": "twist",
    "twist": "twist",
    "pase_robot": "wave",
    "pase": "wave",
    "pase_del_robot": "wave",
    "wave": "wave",
    "ola": "wave",
    "stand": "stand",
    "firmes": "stand",
    "parate": "stand",
    "walk_ready": "walk_ready",
    "listo": "walk_ready",
    "posicion_caminar": "walk_ready",
    "patea": "right_shot",
    "patea_der": "right_shot",
    "right_shot": "right_shot",
    "patada_derecha": "right_shot",
    "patea_izq": "left_shot",
    "left_shot": "left_shot",
    "patada_izquierda": "left_shot",
    "levantate": "lie_to_stand",
    "recuperate": "lie_to_stand",
    "lie_to_stand": "lie_to_stand",
    "recline_to_stand": "recline_to_stand",
    "brazos_atras": "hand_back",
    "hand_back": "hand_back",
    "abre_brazos": "hand_open",
    "hand_open": "hand_open",
}


class InteractiveVoiceSimulationServer:
    """Thread-safe interactive simulation server routing voice/TCP commands to the MuJoCo twin."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9000,
        visual: bool = False,
        scene_xml_path: Optional[Union[str, Path]] = None,
        base_pose: str = "nelson_rest",
        with_camera: bool = False,
        camera_port: int = 8080,
    ) -> None:
        if host not in ALLOWED_LOOPBACK_HOSTS:
            raise ValueError(
                f"SAFETY VIOLATION: InteractiveVoiceSimulationServer only allows loopback hosts "
                f"{ALLOWED_LOOPBACK_HOSTS}, got '{host}'."
            )
        self.host = host
        self.port = int(port)
        self.visual = bool(visual)
        self.base_pose_name = base_pose
        self.with_camera = bool(with_camera)
        self.camera_port = int(camera_port)

        # Assets & paths
        self.scene_xml_path = Path(scene_xml_path or (ASSETS_DIR / "scene.xml"))
        self.custom_actions_dir = PROJECT_ROOT / "robot_embedded" / "custom_actions"
        self.factory_actions_dir = ASSETS_DIR / "action_groups"

        # MuJoCo Physics Model and Adapters
        self.runner = ActionRunner(scene_xml_path=self.scene_xml_path)
        self._model = self.runner.model
        self._data = mujoco.MjData(self._model)
        self.dt = float(self._model.opt.timestep)

        self._adapter_nelson = PulseAdapter(profile="nelson_empirical")
        self._adapter_raw = PulseAdapter(profile="hiwonder_urdf_raw")
        base_adap = (
            self._adapter_nelson
            if self.base_pose_name == "nelson_rest"
            else self._adapter_raw
        )
        self._active_profile = base_adap.profile_name

        # Actuator Dynamics Model
        self._servo_model = ServoActuatorModel(self._model, adapter=base_adap)

        # Gait Engine
        self._gait_manager = SimulatedGaitManager(
            adapter=base_adap, base_pose=self.base_pose_name
        )

        # State Variables
        self._lock = threading.RLock()
        self._command_queue: queue.Queue[str] = queue.Queue()
        self._robot_status: str = "STANDBY"  # "STANDBY", "WALKING", "ACTION", "STOPPED"
        self._current_command: str = ""

        # Synthetic Camera Server
        self.camera_server: Optional[Any] = None
        if self.with_camera:
            from sim_mujoco.bridge.synthetic_camera_server import SyntheticCameraServer
            self.camera_server = SyntheticCameraServer(
                model=self._model,
                data=self._data,
                host=self.host,
                port=self.camera_port,
                lock=self._lock,
            )
        self._head_pulses: Dict[int, int] = {23: 500, 24: 500}
        self._target_head_pulses: Dict[int, float] = {23: 500.0, 24: 500.0}
        self._current_head_pulses: Dict[int, float] = {23: 500.0, 24: 500.0}
        self._head_slew_rate: float = 500.0  # pulses/sec (0.50s for 45 deg, 1.0s for 90 deg)
        self._current_target_pulses: Dict[int, float] = {}

        # Trajectory execution tracking
        self._active_schedule: Optional[np.ndarray] = None
        self._schedule_step_idx: int = 0
        self._walking_timer: float = 0.0

        # Networking & Concurrency
        self._running: bool = False
        self._server_sock: Optional[socket.socket] = None
        self._tcp_thread: Optional[threading.Thread] = None
        self._physics_thread: Optional[threading.Thread] = None
        self._client_socks: List[socket.socket] = []
        self._client_threads: List[threading.Thread] = []

        # Diagnostics snapshot cache
        self._diagnostic_state: Dict[str, Any] = {}

        # Initialize robot posture to base pose
        self._reset_to_base_posture()

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------
    @property
    def status(self) -> str:
        with self._lock:
            return self._robot_status

    @property
    def current_command(self) -> str:
        with self._lock:
            return self._current_command

    @property
    def head_pulses(self) -> Dict[int, int]:
        with self._lock:
            return dict(self._head_pulses)

    @property
    def active_profile(self) -> str:
        with self._lock:
            return self._active_profile

    @property
    def active_schedule(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._active_schedule

    @property
    def gait_manager(self) -> SimulatedGaitManager:
        return self._gait_manager

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def data(self) -> mujoco.MjData:
        return self._data

    @property
    def adapter(self) -> PulseAdapter:
        with self._lock:
            return (
                self._adapter_raw
                if self._active_profile == "hiwonder_urdf_raw"
                else self._adapter_nelson
            )

    @property
    def base_adapter(self) -> PulseAdapter:
        with self._lock:
            if self.base_pose_name == "nelson_rest":
                return self._adapter_nelson
            return self._adapter_raw

    @property
    def servo_model(self) -> ServoActuatorModel:
        return self._servo_model

    @property
    def diagnostic_state(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._diagnostic_state)

    def get_diagnostic_state(self) -> Dict[str, Any]:
        return self.diagnostic_state

    # -------------------------------------------------------------------------
    # Initialization & State Setup
    # -------------------------------------------------------------------------
    def _reset_to_base_posture(self) -> None:
        with self._lock:
            mujoco.mj_resetData(self._model, self._data)
            base_adap = self.base_adapter
            base_pulses = base_adap.get_pose_pulses(self.base_pose_name)
            self._head_pulses = {23: 500, 24: 500}
            self._target_head_pulses = {23: 500.0, 24: 500.0}
            self._current_head_pulses = {23: 500.0, 24: 500.0}
            base_pulses[23] = 500
            base_pulses[24] = 500

            base_adap.apply_pulses_to_mujoco(
                self._model, self._data, base_pulses, set_qpos=True, set_ctrl=True
            )
            align_feet_to_floor(self._model, self._data)
            self._servo_model.adapter = base_adap
            self._servo_model.reset_from_data(self._data)
            self._current_target_pulses = {
                sid: float(p) for sid, p in base_pulses.items()
            }
            self._active_profile = base_adap.profile_name
            self._robot_status = "STANDBY"
            self._active_schedule = None
            self._schedule_step_idx = 0
            self._walking_timer = 0.0
            self._update_diagnostics_locked()

    def _update_diagnostics_locked(self) -> None:
        roll, pitch, yaw = quat_to_rpy_deg(self._data.qpos[3:7])
        cur_adapter = (
            self._adapter_raw
            if self._active_profile == "hiwonder_urdf_raw"
            else self._adapter_nelson
        )
        pulses = cur_adapter.extract_pulses_from_mujoco(
            self._model, self._data, quantize=True
        )
        self._diagnostic_state = {
            "status": self._robot_status,
            "current_command": self._current_command,
            "active_profile": self._active_profile,
            "sim_time_s": round(float(self._data.time), 3),
            "root_position": [
                round(float(self._data.qpos[0]), 4),
                round(float(self._data.qpos[1]), 4),
                round(float(self._data.qpos[2]), 4),
            ],
            "root_orientation_rpy": [round(roll, 2), round(pitch, 2), round(yaw, 2)],
            "roll_deg": round(roll, 2),
            "pitch_deg": round(pitch, 2),
            "head_pulses": dict(self._head_pulses),
            "active_servos": list(range(1, 25)),
            "servo_pulses": {sid: int(pulses[sid]) for sid in range(1, 25)},
        }

    # -------------------------------------------------------------------------
    # Command Queueing & Dispatching
    # -------------------------------------------------------------------------
    def queue_command(self, cmd: str) -> None:
        """Enqueue a command line string for execution in the physics loop."""
        self._command_queue.put(cmd)

    def _dispatch_command_locked(self, raw_cmd: str) -> bool:
        """
        4-Level Cascading Command Dispatcher.
        Returns True if command recognized, False if Level 4 unrecognized.
        """
        cmd = raw_cmd.strip().lower()
        if not cmd:
            return True

        # -------------------------------------------------------------
        # LEVEL 1: Hardware base and locomotion (Gait / Head servos)
        # -------------------------------------------------------------
        if cmd == "servo_derecha":
            self._head_pulses[23] = 250
            self._target_head_pulses[23] = 250.0
            self._current_command = raw_cmd
            logger.info("Camera horizontal pan set to RIGHT (pulse=250)")
            return True
        elif cmd == "servo_centro":
            self._head_pulses[23] = 500
            self._target_head_pulses[23] = 500.0
            self._current_command = raw_cmd
            logger.info("Camera horizontal pan set to CENTER (pulse=500)")
            return True
        elif cmd == "servo_izquierda":
            self._head_pulses[23] = 750
            self._target_head_pulses[23] = 750.0
            self._current_command = raw_cmd
            logger.info("Camera horizontal pan set to LEFT (pulse=750)")
            return True
        elif cmd == "servo_arriba":
            self._head_pulses[24] = 630
            self._target_head_pulses[24] = 630.0
            self._current_command = raw_cmd
            logger.info("Camera vertical tilt set to UP (pulse=630)")
            return True
        elif cmd == "servo_frente":
            self._head_pulses[24] = 500
            self._target_head_pulses[24] = 500.0
            self._current_command = raw_cmd
            logger.info("Camera vertical tilt set to FRONT (pulse=500)")
            return True
        elif cmd == "servo_abajo":
            self._head_pulses[24] = 350
            self._target_head_pulses[24] = 350.0
            self._current_command = raw_cmd
            logger.info("Camera vertical tilt set to DOWN (pulse=350)")
            return True
        elif cmd in ("parar", "stop", "detener"):
            logger.info("Stop command received: halting motion and stabilizing")
            self._gait_manager.stop()
            self._gait_manager.disable()
            self._active_schedule = None
            self._schedule_step_idx = 0
            self._walking_timer = 0.0
            self._robot_status = "STOPPED"
            self._current_command = raw_cmd
            self._active_profile = "hiwonder_urdf_raw"
            self._servo_model.adapter = self._adapter_raw
            rest_pulses = self._adapter_raw.get_pose_pulses(self.base_pose_name)
            rest_pulses[23] = self._head_pulses[23]
            rest_pulses[24] = self._head_pulses[24]
            self._current_target_pulses = {sid: float(p) for sid, p in rest_pulses.items()}
            self._servo_model.command_pulses(self._current_target_pulses)
            self._gait_manager.enable()
            return True
        elif cmd == "adelante":
            logger.info("Locomotion forward commanded (duration=3.0s)")
            self._active_schedule = None
            self._active_profile = "hiwonder_urdf_raw"
            self._servo_model.adapter = self._adapter_raw
            self._gait_manager.enable()
            self._gait_manager.move(step_velocity=3, x_amplitude=0.02, y_amplitude=0, rotation_angle=0)
            self._walking_timer = 3.0
            self._robot_status = "WALKING"
            self._current_command = raw_cmd
            return True
        elif cmd == "atras":
            logger.info("Locomotion backward commanded (duration=3.0s)")
            self._active_schedule = None
            self._active_profile = "hiwonder_urdf_raw"
            self._servo_model.adapter = self._adapter_raw
            self._gait_manager.enable()
            self._gait_manager.move(step_velocity=3, x_amplitude=-0.02, y_amplitude=0, rotation_angle=0)
            self._walking_timer = 3.0
            self._robot_status = "WALKING"
            self._current_command = raw_cmd
            return True
        elif cmd == "izquierda":
            logger.info("Locomotion turn left commanded (duration=3.0s)")
            self._active_schedule = None
            self._active_profile = "hiwonder_urdf_raw"
            self._servo_model.adapter = self._adapter_raw
            self._gait_manager.enable()
            self._gait_manager.move(step_velocity=3, x_amplitude=0.02, y_amplitude=0, rotation_angle=8)
            self._walking_timer = 3.0
            self._robot_status = "WALKING"
            self._current_command = raw_cmd
            return True
        elif cmd == "derecha":
            logger.info("Locomotion turn right commanded (duration=3.0s)")
            self._active_schedule = None
            self._active_profile = "hiwonder_urdf_raw"
            self._servo_model.adapter = self._adapter_raw
            self._gait_manager.enable()
            self._gait_manager.move(step_velocity=3, x_amplitude=0.02, y_amplitude=0, rotation_angle=-8)
            self._walking_timer = 3.0
            self._robot_status = "WALKING"
            self._current_command = raw_cmd
            return True

        clean_name = cmd.replace(".py", "").replace(".d6a", "").replace(" ", "_")

        # -------------------------------------------------------------
        # LEVEL 2: Custom Python actions (robot_embedded/custom_actions/*.py)
        # -------------------------------------------------------------
        custom_py_path = self.custom_actions_dir / f"{clean_name}.py"
        if custom_py_path.exists():
            logger.info("[Level 2] Executing custom Python action: %s.py", clean_name)
            self._gait_manager.stop()
            self._gait_manager.disable()
            self._walking_timer = 0.0
            self._current_command = raw_cmd
            self._active_profile = "nelson_empirical"
            self._servo_model.adapter = self._adapter_nelson

            traj = self.runner.load_custom_py_trajectory(custom_py_path)
            cur_pulses = self._adapter_nelson.extract_pulses_from_mujoco(
                self._model, self._data, quantize=False
            )
            _, schedule = self.runner.build_dense_pulse_schedule(
                traj, cur_pulses, dt_s=self.dt, settling_time_s=0.3
            )
            self._active_schedule = schedule
            self._schedule_step_idx = 0
            self._robot_status = "ACTION"
            return True

        custom_d6a_path = self.custom_actions_dir / f"{clean_name}.d6a"
        if custom_d6a_path.exists():
            logger.info("[Level 2] Executing custom .d6a action: %s.d6a", clean_name)
            self._gait_manager.stop()
            self._gait_manager.disable()
            self._walking_timer = 0.0
            self._current_command = raw_cmd
            self._active_profile = "hiwonder_urdf_raw"
            self._servo_model.adapter = self._adapter_raw
            self._servo_model.reset_from_data(self._data)

            traj = self.runner.load_d6a_trajectory(custom_d6a_path)
            cur_pulses = self._adapter_raw.extract_pulses_from_mujoco(
                self._model, self._data, quantize=False
            )
            _, schedule = self.runner.build_dense_pulse_schedule(
                traj, cur_pulses, dt_s=self.dt, settling_time_s=0.3
            )
            self._active_schedule = schedule
            self._schedule_step_idx = 0
            self._robot_status = "ACTION"
            return True

        # -------------------------------------------------------------
        # LEVEL 3: Official Hiwonder kinematics (assets/action_groups/*.d6a)
        # -------------------------------------------------------------
        target_action = FACTORY_ALIASES.get(clean_name, clean_name)
        factory_d6a_path = self.factory_actions_dir / f"{target_action}.d6a"
        if factory_d6a_path.exists():
            logger.info("[Level 3] Executing factory action: %s.d6a", target_action)
            self._gait_manager.stop()
            self._gait_manager.disable()
            self._walking_timer = 0.0
            self._current_command = raw_cmd
            self._active_profile = "hiwonder_urdf_raw"
            self._servo_model.adapter = self._adapter_raw
            self._servo_model.reset_from_data(self._data)

            traj = self.runner.load_d6a_trajectory(factory_d6a_path)
            cur_pulses = self._adapter_raw.extract_pulses_from_mujoco(
                self._model, self._data, quantize=False
            )
            _, schedule = self.runner.build_dense_pulse_schedule(
                traj, cur_pulses, dt_s=self.dt, settling_time_s=0.3
            )
            self._active_schedule = schedule
            self._schedule_step_idx = 0
            self._robot_status = "ACTION"
            return True

        # -------------------------------------------------------------
        # LEVEL 4: Fail-Safe (Unrecognized command)
        # -------------------------------------------------------------
        logger.warning("Unrecognized command received: '%s'", raw_cmd)
        return False

    # -------------------------------------------------------------------------
    # Physics Simulation Stepping
    # -------------------------------------------------------------------------
    def _step_physics_one(self) -> None:
        """Advance one simulation step (500 Hz, dt=0.002s)."""
        with self._lock:
            # 1. Drain pending commands
            while not self._command_queue.empty():
                try:
                    cmd = self._command_queue.get_nowait()
                    self._dispatch_command_locked(cmd)
                except queue.Empty:
                    break

            # 2. Smoothly slew head servos towards commanded targets (matching physical servo firmware)
            max_head_delta = self._head_slew_rate * self.dt
            for hid in (23, 24):
                diff = self._target_head_pulses[hid] - self._current_head_pulses[hid]
                if abs(diff) <= max_head_delta:
                    self._current_head_pulses[hid] = self._target_head_pulses[hid]
                else:
                    self._current_head_pulses[hid] += math.copysign(max_head_delta, diff)

            # 3. Compute actuator target pulses according to robot mode
            if self._robot_status == "ACTION" and self._active_schedule is not None:
                if self._schedule_step_idx < len(self._active_schedule):
                    row = self._active_schedule[self._schedule_step_idx]
                    cmd_dict = {sid: float(row[sid - 1]) for sid in range(1, 25)}
                    self._current_target_pulses = cmd_dict
                    self._servo_model.command_pulses(cmd_dict)
                    self._schedule_step_idx += 1
                else:
                    # Trajectory execution finished
                    base_adap = self.base_adapter
                    base_pulses = base_adap.get_pose_pulses(self.base_pose_name)
                    base_pulses[23] = float(self._current_head_pulses[23])
                    base_pulses[24] = float(self._current_head_pulses[24])

                    # Check if smooth transition schedule is required to return to base pose
                    cur_pulses = base_adap.extract_pulses_from_mujoco(
                        self._model, self._data, quantize=False
                    )
                    max_diff = max(
                        abs(cur_pulses[sid] - base_pulses[sid]) for sid in range(1, 25)
                    )

                    if max_diff > 15.0 and self._robot_status == "ACTION":
                        logger.info(
                            "Action trajectory ended with max joint delta %.1f ticks; "
                            "running smooth return to %s (0.35s)",
                            max_diff,
                            self.base_pose_name,
                        )
                        settle_steps = max(2, int(round(0.35 / self.dt)))
                        alphas = np.linspace(0.0, 1.0, settle_steps)
                        smooth_sched = np.zeros((settle_steps, 24), dtype=np.float64)
                        for sid in range(1, 25):
                            p0 = float(cur_pulses[sid])
                            p1 = float(base_pulses[sid])
                            smooth_sched[:, sid - 1] = p0 + alphas * (p1 - p0)

                        self._active_schedule = smooth_sched
                        self._schedule_step_idx = 0
                        self._active_profile = base_adap.profile_name
                        self._servo_model.adapter = base_adap
                    else:
                        logger.info("Action trajectory completed; returning to STANDBY")
                        self._active_schedule = None
                        self._schedule_step_idx = 0
                        self._robot_status = "STANDBY"
                        self._gait_manager.enable()
                        self._active_profile = base_adap.profile_name
                        self._servo_model.adapter = base_adap
                        self._servo_model.reset_from_data(self._data)
                        self._current_target_pulses = {
                            sid: float(p) for sid, p in base_pulses.items()
                        }
                        self._servo_model.command_pulses(self._current_target_pulses)

            elif self._robot_status == "WALKING" or self._gait_manager.is_walking:
                if self._walking_timer > 0.0:
                    self._walking_timer -= self.dt
                    if self._walking_timer <= 0.0:
                        logger.info("Locomotion timer expired; initiating gait stop")
                        self._gait_manager.stop()

                pulses = self._gait_manager.step(self.dt)
                pulses[23] = float(self._current_head_pulses[23])
                pulses[24] = float(self._current_head_pulses[24])
                self._current_target_pulses = pulses
                base_adap = self.base_adapter
                self._active_profile = base_adap.profile_name
                self._servo_model.adapter = base_adap
                self._servo_model.command_pulses(pulses)

                if not self._gait_manager.is_walking:
                    self._robot_status = "STANDBY"

            else:
                # STANDBY or STOPPED: hold current target pose overlaid with head servos
                pulses = dict(self._current_target_pulses)
                pulses[23] = float(self._current_head_pulses[23])
                pulses[24] = float(self._current_head_pulses[24])
                self._servo_model.command_pulses(pulses)

            # 4. Advance actuator dynamics and MuJoCo free-base physics
            self._servo_model.step_actuators(self._data)
            mujoco.mj_step(self._model, self._data)

            # 4. Refresh diagnostic cache
            self._update_diagnostics_locked()

    def _physics_loop(self) -> None:
        """Headless background physics loop stepping at 500 Hz with real-time pacing."""
        wall_start = time.perf_counter()
        sim_start = float(self._data.time)

        while self._running:
            target_sim_time = (time.perf_counter() - wall_start) + sim_start
            steps_taken = 0
            while self._data.time < target_sim_time and steps_taken < 25 and self._running:
                self._step_physics_one()
                steps_taken += 1

            time.sleep(0.001)

    # -------------------------------------------------------------------------
    # TCP Server & Network Receiver
    # -------------------------------------------------------------------------
    def _tcp_listen_loop(self) -> None:
        assert self._server_sock is not None
        while self._running:
            try:
                conn, addr = self._server_sock.accept()
            except (socket.timeout, OSError):
                continue

            logger.info("TCP Client connected from %s", addr)
            client_thread = threading.Thread(
                target=self._handle_client,
                args=(conn, addr),
                daemon=True,
                name=f"TCPClient-{addr}",
            )
            with self._lock:
                self._client_socks.append(conn)
                self._client_threads.append(client_thread)
            client_thread.start()

    def _handle_client(self, conn: socket.socket, addr: Tuple[str, int]) -> None:
        try:
            conn.settimeout(0.5)
        except OSError:
            return
        buffer = ""
        with conn:
            while self._running:
                try:
                    data = conn.recv(1024)
                    if not data:
                        logger.info("TCP Client %s disconnected.", addr)
                        break
                    buffer += data.decode("utf-8", errors="ignore")
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        clean_cmd = line.strip()
                        if clean_cmd:
                            self.queue_command(clean_cmd)
                except socket.timeout:
                    continue
                except (ConnectionResetError, BrokenPipeError, OSError):
                    break

    # -------------------------------------------------------------------------
    # Lifecycle: Start, Stop, Serve
    # -------------------------------------------------------------------------
    def start(self) -> None:
        """Start TCP listener and headless physics simulation threads."""
        if self._running:
            return

        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.host, self.port))
        self.port = self._server_sock.getsockname()[1]
        self._server_sock.listen(5)
        self._server_sock.settimeout(0.2)

        self._running = True

        self._tcp_thread = threading.Thread(
            target=self._tcp_listen_loop, daemon=True, name="TCPListenLoop"
        )
        self._tcp_thread.start()

        if not self.visual:
            self._physics_thread = threading.Thread(
                target=self._physics_loop, daemon=True, name="HeadlessPhysicsLoop"
            )
            self._physics_thread.start()

        if self.camera_server is not None:
            self.camera_server.start()

        logger.info(
            "InteractiveVoiceSimulationServer listening on %s:%d (visual=%s)",
            self.host,
            self.port,
            self.visual,
        )

    def stop(self) -> None:
        """Gracefully terminate networking, physics, and client threads."""
        self._running = False

        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None

        with self._lock:
            for c_sock in self._client_socks:
                try:
                    c_sock.close()
                except OSError:
                    pass
            self._client_socks.clear()

        if self._tcp_thread is not None and self._tcp_thread != threading.current_thread():
            self._tcp_thread.join(timeout=1.0)
            self._tcp_thread = None

        if self._physics_thread is not None and self._physics_thread != threading.current_thread():
            self._physics_thread.join(timeout=1.0)
            self._physics_thread = None

        if self.camera_server is not None:
            self.camera_server.stop()

    def serve_forever(self) -> None:
        """Run the server main loop (interactive 3D viewer if visual=True)."""
        if self.visual:
            self._run_visual_loop()
        else:
            self.start()
            try:
                while self._running:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                pass
            finally:
                self.stop()

    def _run_visual_loop(self) -> None:
        """Launch passive MuJoCo viewer on the main thread and sync at 60 FPS."""
        import mujoco.viewer

        # Start TCP networking
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.host, self.port))
        self.port = self._server_sock.getsockname()[1]
        self._server_sock.listen(5)
        self._server_sock.settimeout(0.2)

        self._running = True

        self._tcp_thread = threading.Thread(
            target=self._tcp_listen_loop, daemon=True, name="TCPListenLoop"
        )
        self._tcp_thread.start()

        if self.camera_server is not None:
            self.camera_server.start()

        logger.info(
            "Visual 3D Digital Twin Viewer running on %s:%d. Rendering @ 60 FPS...",
            self.host,
            self.port,
        )

        try:
            with mujoco.viewer.launch_passive(self._model, self._data) as viewer:
                viewer.cam.lookat[:] = [0.0, 0.0, 0.21]
                viewer.cam.distance = 0.62
                viewer.cam.elevation = -14
                viewer.cam.azimuth = 140

                wall_start = time.perf_counter()
                sim_start = float(self._data.time)
                last_render_time = time.perf_counter()
                render_dt = 1.0 / 60.0

                while viewer.is_running() and self._running:
                    loop_start = time.perf_counter()
                    target_sim_time = (loop_start - wall_start) + sim_start

                    # Step physics to match real-time progression (cap at 25 steps per frame)
                    steps_taken = 0
                    while self._data.time < target_sim_time and steps_taken < 25 and self._running:
                        self._step_physics_one()
                        steps_taken += 1

                    now = time.perf_counter()
                    if now - last_render_time >= render_dt:
                        with self._lock:
                            viewer.sync()
                        last_render_time = now

                    # Pace to prevent busy-waiting if ahead of schedule
                    elapsed = time.perf_counter() - loop_start
                    sleep_s = min(self.dt, 0.002) - elapsed
                    if sleep_s > 0:
                        time.sleep(sleep_s)
        finally:
            self.stop()

    def __enter__(self) -> "InteractiveVoiceSimulationServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive MuJoCo Digital Twin Voice Server (AiNex Nelson)."
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Loopback host to bind to (must be 127.0.0.1 or localhost).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9000,
        help="TCP port to listen on (default 9000).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode without passive 3D viewer.",
    )
    parser.add_argument(
        "--with-camera",
        action="store_true",
        help="Also run synthetic camera HTTP streaming server on port 8080.",
    )
    parser.add_argument(
        "--camera-port",
        type=int,
        default=8080,
        help="Port for synthetic camera HTTP server (default 8080).",
    )
    args = parser.parse_args()

    server = InteractiveVoiceSimulationServer(
        host=args.host,
        port=args.port,
        visual=not args.headless,
        with_camera=args.with_camera,
        camera_port=args.camera_port,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Interrupted by user. Exiting...")
    finally:
        server.stop()


if __name__ == "__main__":
    main()
