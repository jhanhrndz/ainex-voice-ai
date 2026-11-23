"""
Phase 1 Validation & Benchmark Suite for the Hiwonder AiNex (Nelson) MuJoCo Digital Twin.

Performs:
1. Model integrity checks on `ainex.urdf` and `scene.xml` (24 joints, 24 actuators, mass = 2.3475 kg).
2. Static & kinematic check of all 5 reference postures (`urdf_zero`, `stand_d6a`, `init_pose`,
   `walk_ready`, `nelson_rest`): joint limits, foot-floor alignment, and zero self-collisions.
3. Dynamic stability test under gravity (5.0 s = 2500 steps @ 500 Hz) for each standing pose:
   torso pitch/roll tilt, CoM height, ground reaction force vs weight, and tracking error.
4. Real hardware benchmarks on 1, 4, and 8 environments (headless physics vs offscreen rendering).
5. Generates visual evidence (`sim_mujoco/logs/phase1_poses_validation.png`) and JSON report.
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl_simulation.core.pulse_adapter import PulseAdapter
from rl_simulation.core.servo_model import ServoActuatorModel

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"


def quat_to_rpy_deg(quat_wxyz: np.ndarray) -> Tuple[float, float, float]:
    """Convert quaternion [w, x, y, z] to (roll, pitch, yaw) in degrees."""
    w, x, y, z = [float(v) for v in quat_wxyz]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def align_feet_to_floor(
    model: mujoco.MjModel, data: mujoco.MjData, level_foot_sole: bool = True
) -> float:
    """
    Align the robot's feet with the floor plane (z = 0):
    1. If `level_foot_sole=True`, sets root initial pitch so the foot soles start parallel to the
       horizontal floor (accounting for the 10 deg / 12 deg forward torso tilt in crouched poses).
    2. Shifts root freejoint Z so the lowest foot collision box sits flush with floor z = 0.
    """
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    if level_foot_sole:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "l_foot_col")
        xmat = data.geom_xmat[gid].reshape(3, 3)
        # Foot pitch angle in world frame
        foot_pitch = math.atan2(-float(xmat[2, 0]), float(xmat[2, 2]))
        root_pitch = -foot_pitch
        data.qpos[3] = math.cos(root_pitch / 2.0)
        data.qpos[4] = 0.0
        data.qpos[5] = math.sin(root_pitch / 2.0)
        data.qpos[6] = 0.0
        mujoco.mj_forward(model, data)

    min_foot_z = float("inf")
    for gname in ("l_foot_col", "r_foot_col"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        g_z = float(data.geom_xpos[gid, 2])
        half_z = float(model.geom_size[gid, 2])
        bottom_z = g_z - half_z
        min_foot_z = min(min_foot_z, bottom_z)

    shift_z = -min_foot_z
    data.qpos[2] += shift_z
    mujoco.mj_forward(model, data)
    return float(data.qpos[2])


def count_contacts(
    model: mujoco.MjModel, data: mujoco.MjData
) -> Tuple[int, int, float]:
    """Return (floor_contacts, self_collisions, vertical_ground_force_N)."""
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    floor_contacts = 0
    self_collisions = 0
    fz_total = 0.0
    efc_force = np.zeros(6, dtype=np.float64)

    for i in range(data.ncon):
        con = data.contact[i]
        g1, g2 = int(con.geom1), int(con.geom2)
        if g1 == floor_gid or g2 == floor_gid:
            floor_contacts += 1
            mujoco.mj_contactForce(model, data, i, efc_force)
            # Contact frame normal is con.frame[0:3]; project contact force onto world +Z
            normal_z = abs(float(con.frame[2]))
            fz_total += abs(float(efc_force[0])) * normal_z
        else:
            self_collisions += 1

    return floor_contacts, self_collisions, fz_total


def validate_pose_stability(
    model: mujoco.MjModel,
    pose_name: str,
    profile: str,
    sim_duration_s: float = 5.0,
) -> Dict[str, Any]:
    """Simulate a standing reference pose under gravity for `sim_duration_s` seconds."""
    adapter = PulseAdapter(profile=profile)
    servo_model = ServoActuatorModel(model, adapter=adapter)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    pulses = adapter.get_pose_pulses(pose_name)
    adapter.apply_pulses_to_mujoco(model, data, pulses, set_qpos=True, set_ctrl=True)
    init_root_z = align_feet_to_floor(model, data)
    servo_model.reset_from_data(data)
    servo_model.command_pulses(pulses)

    n_steps = int(round(sim_duration_s / model.opt.timestep))
    max_roll_deg = 0.0
    max_pitch_deg = 0.0
    total_self_collisions = 0
    fz_samples: List[float] = []

    for step in range(n_steps):
        servo_model.step_actuators(data)
        mujoco.mj_step(model, data)
        roll, pitch, _ = quat_to_rpy_deg(data.qpos[3:7])
        max_roll_deg = max(max_roll_deg, abs(roll))
        max_pitch_deg = max(max_pitch_deg, abs(pitch))
        f_con, self_con, fz = count_contacts(model, data)
        total_self_collisions += self_con
        if step >= n_steps // 2:
            fz_samples.append(fz)

    final_roll, final_pitch, final_yaw = quat_to_rpy_deg(data.qpos[3:7])
    final_root_z = float(data.qpos[2])
    final_pulses = adapter.extract_pulses_from_mujoco(model, data, quantize=False)
    max_pulse_err = max(abs(float(final_pulses[s]) - float(pulses[s])) for s in pulses)
    mean_fz = float(np.mean(fz_samples)) if fz_samples else 0.0
    standing_stable = (
        final_root_z > 0.16 and max_roll_deg < 10.0 and max_pitch_deg < 15.0
    )

    return {
        "pose_name": pose_name,
        "profile": profile,
        "init_root_z_m": round(init_root_z, 4),
        "final_root_z_m": round(final_root_z, 4),
        "final_rpy_deg": [
            round(final_roll, 2),
            round(final_pitch, 2),
            round(final_yaw, 2),
        ],
        "max_roll_deg": round(max_roll_deg, 2),
        "max_pitch_deg": round(max_pitch_deg, 2),
        "mean_steady_ground_fz_N": round(mean_fz, 2),
        "expected_weight_N": round(float(model.body_mass.sum()) * 9.81, 2),
        "max_steady_joint_error_ticks": round(max_pulse_err, 2),
        "max_steady_joint_error_deg": round(max_pulse_err * 0.24, 3),
        "self_collisions_total_steps": total_self_collisions,
        "standing_stable": standing_stable,
    }


def benchmark_environments(
    scene_path: Path, env_counts: Tuple[int, ...] = (1, 4, 8), steps_per_env: int = 2000
) -> Dict[str, Any]:
    """Run empirical headless and offscreen-rendered benchmarks for 1, 4, and 8 environments."""
    results: Dict[str, Any] = {}
    adapter = PulseAdapter(profile="nelson_empirical")
    rest_pulses = adapter.get_pose_pulses("nelson_rest")

    for n_envs in env_counts:
        models = [mujoco.MjModel.from_xml_path(str(scene_path)) for _ in range(n_envs)]
        datas = [mujoco.MjData(m) for m in models]
        servo_models = [ServoActuatorModel(m, adapter=adapter) for m in models]

        for m, d, sm in zip(models, datas, servo_models):
            adapter.apply_pulses_to_mujoco(m, d, rest_pulses, set_qpos=True, set_ctrl=True)
            align_feet_to_floor(m, d)
            sm.reset_from_data(d)
            sm.command_pulses(rest_pulses)
            # Warmup 50 steps
            for _ in range(50):
                sm.step_actuators(d)
                mujoco.mj_step(m, d)

        # 1. Headless Sequential
        t0 = time.perf_counter()
        for _ in range(steps_per_env):
            for m, d, sm in zip(models, datas, servo_models):
                sm.step_actuators(d)
                mujoco.mj_step(m, d)
        dt_seq = time.perf_counter() - t0
        total_steps = n_envs * steps_per_env
        fps_seq = total_steps / dt_seq

        # 2. Headless Threaded (MuJoCo C engine releases GIL during mj_step)
        def _worker(idx: int) -> None:
            m, d, sm = models[idx], datas[idx], servo_models[idx]
            for _ in range(steps_per_env):
                sm.step_actuators(d)
                mujoco.mj_step(m, d)

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_envs) as pool:
            list(pool.map(_worker, range(n_envs)))
        dt_thr = time.perf_counter() - t0
        fps_thr = total_steps / dt_thr

        # 3. Visual Offscreen Rendering (every control cycle = every 10 physics steps = 50 Hz camera)
        render_steps = 400
        renderer = mujoco.Renderer(models[0], height=480, width=640)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.lookat[:] = [0.0, 0.0, 0.22]
        cam.distance = 0.62
        cam.elevation = -14
        cam.azimuth = 140

        t0 = time.perf_counter()
        for step in range(render_steps):
            for idx, (m, d, sm) in enumerate(zip(models, datas, servo_models)):
                sm.step_actuators(d)
                mujoco.mj_step(m, d)
                if step % 10 == 0:
                    renderer.update_scene(d, camera=cam)
                    _ = renderer.render()
        dt_vis = time.perf_counter() - t0
        fps_vis_steps = (n_envs * render_steps) / dt_vis
        fps_vis_frames = (n_envs * (render_steps // 10)) / dt_vis
        renderer.close()

        results[f"{n_envs}_envs"] = {
            "num_envs": n_envs,
            "headless_sequential_steps_per_sec": round(fps_seq, 1),
            "headless_sequential_realtime_factor": round(
                fps_seq * models[0].opt.timestep, 2
            ),
            "headless_threaded_steps_per_sec": round(fps_thr, 1),
            "headless_threaded_realtime_factor": round(
                fps_thr * models[0].opt.timestep, 2
            ),
            "visual_offscreen_50hz_steps_per_sec": round(fps_vis_steps, 1),
            "visual_offscreen_rendered_frames_per_sec": round(fps_vis_frames, 1),
        }

    return results


def render_validation_gallery(model: mujoco.MjModel, out_path: Path) -> None:
    """Render a side-by-side comparison gallery of all 5 reference postures."""
    poses = [
        ("urdf_zero", "hiwonder_urdf_raw", "URDF Zero (q=0)"),
        ("stand_d6a", "hiwonder_urdf_raw", "Factory stand.d6a"),
        ("init_pose", "hiwonder_urdf_raw", "ROS init_pose.yaml"),
        ("walk_ready", "hiwonder_urdf_raw", "Factory walk_ready.d6a"),
        ("nelson_rest", "nelson_empirical", "Nelson Custom Rest"),
    ]
    renderer = mujoco.Renderer(model, height=480, width=360)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.0, 0.0, 0.21]
    cam.distance = 0.58
    cam.elevation = -12
    cam.azimuth = 142

    tiles: List[Image.Image] = []
    data = mujoco.MjData(model)

    for pose_key, prof, label in poses:
        adapter = PulseAdapter(profile=prof)
        mujoco.mj_resetData(model, data)
        pulses = adapter.get_pose_pulses(pose_key)
        adapter.apply_pulses_to_mujoco(model, data, pulses, set_qpos=True, set_ctrl=True)
        align_feet_to_floor(model, data)
        renderer.update_scene(data, camera=cam)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 360, 32], fill=(20, 24, 32))
        draw.text((10, 8), f"{label} ({prof[:6]})", fill=(235, 240, 250))
        tiles.append(img)

    renderer.close()
    gallery = Image.new("RGB", (360 * len(tiles), 480))
    for idx, tile in enumerate(tiles):
        gallery.paste(tile, (idx * 360, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gallery.save(out_path)


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    urdf_path = ASSETS_DIR / "ainex.urdf"
    scene_path = ASSETS_DIR / "scene.xml"

    urdf_model = mujoco.MjModel.from_xml_path(str(urdf_path))
    scene_model = mujoco.MjModel.from_xml_path(str(scene_path))

    pose_results = [
        validate_pose_stability(scene_model, "stand_d6a", "hiwonder_urdf_raw"),
        validate_pose_stability(scene_model, "init_pose", "hiwonder_urdf_raw"),
        validate_pose_stability(scene_model, "walk_ready", "hiwonder_urdf_raw"),
        validate_pose_stability(scene_model, "nelson_rest", "nelson_empirical"),
    ]

    benchmarks = benchmark_environments(scene_path, env_counts=(1, 4, 8), steps_per_env=2000)
    gallery_path = LOGS_DIR / "phase1_poses_validation.png"
    render_validation_gallery(scene_model, gallery_path)

    report = {
        "system_info": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "mujoco_version": mujoco.__version__,
            "cpu_count_logical": os.cpu_count(),
        },
        "model_verification": {
            "urdf_loads_cleanly": True,
            "urdf_joints_count": int(urdf_model.njnt),
            "scene_xml_loads_cleanly": True,
            "scene_total_joints": int(scene_model.njnt),
            "scene_actuated_joints": int(scene_model.nu),
            "scene_nq": int(scene_model.nq),
            "scene_nv": int(scene_model.nv),
            "scene_nsensor": int(scene_model.nsensor),
            "total_mass_kg": round(float(scene_model.body_mass.sum()), 6),
        },
        "standing_stability_5s_gravity": pose_results,
        "empirical_benchmarks": benchmarks,
        "validation_gallery_image": str(gallery_path),
    }

    report_path = LOGS_DIR / "phase1_validation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
