"""
Phase 2 Action Replay & TCP Mock Verification Suite for AiNex (Nelson).

Replays:
1. All 9 custom Python actions from `robot_embedded/custom_actions/*.py`:
   `reverencia`, `guardia`, `levanta_mano`, `senala`, `victoria`, `aplauso`,
   `pensativo`, `duda`, `meme_67`.
2. Factory `.d6a` SQLite action groups from `sim_mujoco/assets/action_groups/*.d6a`:
   `stand`, `walk_ready`, `greet`, `wave`, `twist`.
3. Compares **Kinematic Mode** (`mj_forward`) vs. **Dynamic Free-Base Gravity Mode** (`mj_step` @ 500 Hz).
4. Tests `LocalMuJoCoTCPServer` over `127.0.0.1:19000` (including safety check blocking `192.168.149.1`).
5. Saves visual gallery (`sim_mujoco/logs/phase2_actions_gallery.png`) and JSON report.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List

import mujoco
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl_simulation.bridge.action_runner import ActionRunner
from rl_simulation.bridge.tcp_mock_server import LocalMuJoCoTCPServer

LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"

CUSTOM_ACTION_NAMES = [
    "reverencia",
    "guardia",
    "levanta_mano",
    "senala",
    "victoria",
    "aplauso",
    "pensativo",
    "duda",
    "meme_67",
]

D6A_ACTION_NAMES = [
    "stand",
    "walk_ready",
    "greet",
    "wave",
    "twist",
]


def strip_private_arrays(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def verify_tcp_mock_server() -> Dict[str, Any]:
    """Verify localhost TCP server protocol and hardware IP safety block."""
    blocked_non_loopback = False
    try:
        _ = LocalMuJoCoTCPServer(host="192.168.149.1", port=19000)
    except ValueError:
        blocked_non_loopback = True

    server = LocalMuJoCoTCPServer(host="127.0.0.1", port=19055)
    server.start_background()
    responses: List[Dict[str, Any]] = []

    try:
        test_commands = [
            "POSE:nelson_rest",
            "HEAD:400,600",
            "ACTION:senala",
            "ACTION:reverencia",
            "STOP",
            "STATUS",
        ]
        for cmd in test_commands:
            with socket.create_connection(("127.0.0.1", 19055), timeout=5.0) as sock:
                sock.sendall((cmd + "\n").encode("utf-8"))
                raw_reply = sock.recv(4096).decode("utf-8").strip()
                responses.append(json.loads(raw_reply.splitlines()[0]))
    finally:
        server.stop()

    return {
        "non_loopback_ip_blocked": blocked_non_loopback,
        "bound_address": "127.0.0.1:19055",
        "commands_tested": len(responses),
        "all_commands_succeeded": all(r.get("status") == "OK" for r in responses),
        "responses": responses,
    }


def render_action_snapshot(
    model: mujoco.MjModel, qpos: np.ndarray, title: str, subtitle: str
) -> Image.Image:
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=360, width=320)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.0, 0.0, 0.22]
    cam.distance = 0.58
    cam.elevation = -12
    cam.azimuth = 140

    renderer.update_scene(data, camera=cam)
    img = Image.fromarray(renderer.render())
    renderer.close()

    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 320, 44], fill=(18, 22, 30))
    draw.text((8, 6), title, fill=(240, 245, 255))
    draw.text((8, 24), subtitle, fill=(160, 215, 185))
    return img


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    runner = ActionRunner()

    comparisons: List[Dict[str, Any]] = []
    snapshot_tiles: List[Image.Image] = []

    all_actions = CUSTOM_ACTION_NAMES + D6A_ACTION_NAMES
    gallery_targets = set(CUSTOM_ACTION_NAMES + ["wave"])

    for act_name in all_actions:
        traj = runner.load_action_by_name(act_name)
        kin_res = runner.simulate_trajectory(traj, mode="kinematic")
        dyn_res = runner.simulate_trajectory(traj, mode="dynamic")

        if act_name in gallery_targets and dyn_res.get("_mid_qpos") is not None:
            title = f"{act_name} ({traj.source_type})"
            sub = (
                f"Dyn pitch:{dyn_res['max_pitch_deg']}d | "
                f"err:{dyn_res['max_tracking_error_ticks']:.1f}t | "
                f"up:{dyn_res['remained_upright']}"
            )
            tile = render_action_snapshot(
                runner.model, dyn_res["_mid_qpos"], title, sub
            )
            snapshot_tiles.append(tile)

        comparisons.append(
            {
                "action_name": act_name,
                "source_type": traj.source_type,
                "profile": traj.profile,
                "num_segments": len(traj.segments),
                "scripted_duration_s": round(traj.total_duration_s, 3),
                "kinematic": strip_private_arrays(kin_res),
                "dynamic": strip_private_arrays(dyn_res),
            }
        )

    # Compose 2x5 gallery (10 tiles of 320x360)
    cols = 5
    rows = (len(snapshot_tiles) + cols - 1) // cols
    gallery = Image.new("RGB", (cols * 320, rows * 360), color=(15, 18, 24))
    for i, tile in enumerate(snapshot_tiles):
        r, c = divmod(i, cols)
        gallery.paste(tile, (c * 320, r * 360))

    gallery_path = LOGS_DIR / "phase2_actions_gallery.png"
    gallery.save(gallery_path)

    tcp_verification = verify_tcp_mock_server()

    report = {
        "total_actions_evaluated": len(comparisons),
        "custom_py_actions_count": len(CUSTOM_ACTION_NAMES),
        "factory_d6a_actions_count": len(D6A_ACTION_NAMES),
        "all_dynamic_actions_remained_upright": all(
            c["dynamic"]["remained_upright"] for c in comparisons
        ),
        "action_comparisons": comparisons,
        "tcp_mock_server_verification": tcp_verification,
        "gallery_image_path": str(gallery_path),
    }

    report_path = LOGS_DIR / "phase2_replay_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
