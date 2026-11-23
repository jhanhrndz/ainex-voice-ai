"""
Interactive 3D Viewer for the Hiwonder AiNex (Nelson) MuJoCo Digital Twin.

Usage examples (from repo root):
  sim_mujoco\\.venv\\Scripts\\python.exe sim_mujoco/scripts/view_twin.py --pose nelson_rest
  sim_mujoco\\.venv\\Scripts\\python.exe sim_mujoco/scripts/view_twin.py --action reverencia --mode dynamic
  sim_mujoco\\.venv\\Scripts\\python.exe sim_mujoco/scripts/view_twin.py --action guardia --mode kinematic
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl_simulation.bridge.action_runner import ActionRunner
from rl_simulation.core.pulse_adapter import PulseAdapter
from rl_simulation.core.servo_model import ServoActuatorModel
from rl_simulation.scripts.validate_twin import align_feet_to_floor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive 3D viewer for the AiNex (Nelson) MuJoCo Digital Twin."
    )
    parser.add_argument(
        "--pose",
        type=str,
        default="nelson_rest",
        choices=["urdf_zero", "stand_d6a", "init_pose", "walk_ready", "nelson_rest"],
        help="Initial reference pose to load.",
    )
    parser.add_argument(
        "--action",
        type=str,
        default=None,
        help="Optional action name to loop (e.g., reverencia, guardia, victoria, wave).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="dynamic",
        choices=["kinematic", "dynamic"],
        help="Simulation mode: 'kinematic' (mj_forward) or 'dynamic' (free-base gravity).",
    )
    args = parser.parse_args()

    runner = ActionRunner()
    model = runner.model
    data = mujoco.MjData(model)

    if args.action:
        traj = runner.load_action_by_name(args.action)
        profile = traj.profile
        base_pose = "nelson_rest" if profile == "nelson_empirical" else "walk_ready"
    else:
        traj = None
        profile = (
            "nelson_empirical" if args.pose == "nelson_rest" else "hiwonder_urdf_raw"
        )
        base_pose = args.pose

    adapter = PulseAdapter(profile=profile)
    init_pulses = adapter.get_pose_pulses(base_pose)
    adapter.apply_pulses_to_mujoco(
        model, data, init_pulses, set_qpos=True, set_ctrl=True
    )
    align_feet_to_floor(model, data)

    servo_model = ServoActuatorModel(model, adapter=adapter)
    servo_model.reset_from_data(data)

    schedule = None
    if traj is not None:
        _, schedule = runner.build_dense_pulse_schedule(
            traj, init_pulses, dt_s=float(model.opt.timestep), settling_time_s=0.6
        )

    step_idx = 0
    dt = float(model.opt.timestep)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.21]
        viewer.cam.distance = 0.62
        viewer.cam.elevation = -14
        viewer.cam.azimuth = 140

        while viewer.is_running():
            t0 = time.perf_counter()
            if schedule is not None:
                row = schedule[step_idx % len(schedule)]
                cmd = {sid: float(row[sid - 1]) for sid in range(1, 25)}
                if step_idx % len(schedule) == 0:
                    mujoco.mj_resetData(model, data)
                    adapter.apply_pulses_to_mujoco(
                        model, data, init_pulses, set_qpos=True, set_ctrl=True
                    )
                    align_feet_to_floor(model, data)
                    servo_model.reset_from_data(data)
                step_idx += 1
            else:
                cmd = init_pulses

            if args.mode == "kinematic":
                adapter.apply_pulses_to_mujoco(
                    model, data, cmd, set_qpos=True, set_ctrl=True
                )
                align_feet_to_floor(model, data)
            else:
                servo_model.command_pulses(cmd)
                servo_model.step_actuators(data)
                mujoco.mj_step(model, data)

            viewer.sync()
            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)


if __name__ == "__main__":
    main()
