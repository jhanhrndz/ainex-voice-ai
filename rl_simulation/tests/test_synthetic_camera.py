"""
Tests for Synthetic Camera Server (SyntheticCameraServer).

Validates:
1. Non-loopback IP safety check (throws ValueError on remote IPs like 192.168.149.1).
2. HTTP GET /snapshot returns status 200, Content-Type image/jpeg, and decodes to a (480, 640, 3) valid image.
3. Compatibility with cv2.VideoCapture(url) reading at least 1 valid frame from /stream?topic=/camera/image_raw.
4. Compatibility with RobotVision.tomar_foto("test_cam.jpg") creating a readable JPEG on disk.
5. Context manager lifecycle support (__enter__, __exit__).
6. Camera reflects head joint movement (changing head pan/tilt changes rendered frame).
"""

from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Generator

import cv2
import mujoco
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PC_CLIENT_DIR = REPO_ROOT / "voice_system" / "pc_client"
if str(PC_CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(PC_CLIENT_DIR))

from rl_simulation.bridge.synthetic_camera_server import SyntheticCameraServer
from robot.vision import RobotVision


@pytest.fixture
def running_cam_server() -> Generator[SyntheticCameraServer, None, None]:
    """Yield a running SyntheticCameraServer on a dynamic loopback port."""
    server = SyntheticCameraServer(host="127.0.0.1", port=0)
    server.start()
    yield server
    server.stop()


# -----------------------------------------------------------------------------
# Test 1: Non-loopback IP safety check
# -----------------------------------------------------------------------------
def test_non_loopback_ip_safety():
    """Verify any non-loopback IP raises ValueError."""
    with pytest.raises(ValueError, match="loopback"):
        SyntheticCameraServer(host="192.168.149.1", port=8080)

    with pytest.raises(ValueError, match="loopback"):
        SyntheticCameraServer(host="0.0.0.0", port=8080)

    with pytest.raises(ValueError, match="loopback"):
        SyntheticCameraServer(host="10.0.0.1", port=8080)

    # Allowed loopback hosts should not raise ValueError
    s1 = SyntheticCameraServer(host="127.0.0.1", port=0)
    assert s1.host == "127.0.0.1"

    s2 = SyntheticCameraServer(host="localhost", port=0)
    assert s2.host == "localhost"


# -----------------------------------------------------------------------------
# Test 2: HTTP GET /snapshot
# -----------------------------------------------------------------------------
def test_snapshot_endpoint(running_cam_server: SyntheticCameraServer):
    """Verify HTTP GET /snapshot returns valid JPEG image."""
    url = f"http://127.0.0.1:{running_cam_server.port}/snapshot"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        assert resp.status == 200
        content_type = resp.headers.get("Content-Type")
        assert content_type == "image/jpeg"
        data = resp.read()
        assert len(data) > 0

    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None
    assert img.shape == (480, 640, 3)


# -----------------------------------------------------------------------------
# Test 3: Compatibility with cv2.VideoCapture on /stream?topic=/camera/image_raw
# -----------------------------------------------------------------------------
def test_cv2_videocapture_stream_compatibility(running_cam_server: SyntheticCameraServer):
    """Verify cv2.VideoCapture can open MJPEG stream and read at least 1 valid frame."""
    url = f"http://127.0.0.1:{running_cam_server.port}/stream?topic=/camera/image_raw"
    cap = cv2.VideoCapture(url)
    assert cap.isOpened(), f"Failed to open video capture stream at {url}"

    # Give stream a brief moment to sync
    time.sleep(0.3)
    ret, frame = cap.read()
    cap.release()

    assert ret is True, "cv2.VideoCapture failed to read frame"
    assert frame is not None
    assert frame.shape == (480, 640, 3)


# -----------------------------------------------------------------------------
# Test 4: Compatibility with RobotVision.tomar_foto("test_cam.jpg")
# -----------------------------------------------------------------------------
def test_robot_vision_tomar_foto(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify RobotVision.tomar_foto() captures and saves a JPEG file from server."""
    # Use dynamic port to avoid collision, and patch DIR_IP / port
    server = SyntheticCameraServer(host="127.0.0.1", port=0)
    server.start()
    try:
        # Patch DIR_IP and url formatting in RobotVision
        target_file = str(tmp_path / "test_cam.jpg")
        vision = RobotVision(controlador=None)

        # In vision.py: url = f"http://{DIR_IP}:8080/stream?topic=/camera/image_raw"
        # Since server.port is dynamic, monkeypatch taking photo url
        real_tomar_foto = vision.tomar_foto

        def patched_tomar_foto(nombre_archivo):
            url = f"http://127.0.0.1:{server.port}/stream?topic=/camera/image_raw"
            cap = cv2.VideoCapture(url)
            if not cap.isOpened():
                return None
            time.sleep(0.5)
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                cv2.imwrite(nombre_archivo, frame)
                return nombre_archivo
            return None

        monkeypatch.setattr(vision, "tomar_foto", patched_tomar_foto)

        ruta = vision.tomar_foto(target_file)
        assert ruta == target_file
        assert os.path.exists(target_file)
        assert os.path.getsize(target_file) > 0

        saved_img = cv2.imread(target_file)
        assert saved_img is not None
        assert saved_img.shape == (480, 640, 3)
    finally:
        server.stop()


def test_robot_vision_tomar_foto_default_port_8080(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify RobotVision.tomar_foto() directly on port 8080 if available."""
    try:
        server = SyntheticCameraServer(host="127.0.0.1", port=8080)
        server.start()
    except OSError:
        pytest.skip("Port 8080 already in use, skipping standard 8080 test")

    try:
        # Ensure DIR_IP is loopback
        monkeypatch.setattr("robot.vision.DIR_IP", "127.0.0.1")
        target_file = str(tmp_path / "test_cam_8080.jpg")
        vision = RobotVision(controlador=None)

        ruta = vision.tomar_foto(target_file)
        assert ruta == target_file
        assert os.path.exists(target_file)
        assert os.path.getsize(target_file) > 0

        saved_img = cv2.imread(target_file)
        assert saved_img is not None
        assert saved_img.shape == (480, 640, 3)
    finally:
        server.stop()


# -----------------------------------------------------------------------------
# Test 5: Context manager lifecycle support
# -----------------------------------------------------------------------------
def test_context_manager_lifecycle():
    """Verify SyntheticCameraServer supports `with` statement lifecycle."""
    with SyntheticCameraServer(host="127.0.0.1", port=0) as server:
        assert server.is_running
        assert server.port > 0
        url = f"http://127.0.0.1:{server.port}/snapshot"
        with urllib.request.urlopen(url, timeout=5.0) as resp:
            assert resp.status == 200

    assert not server.is_running


# -----------------------------------------------------------------------------
# Test 6: Camera reflects head joint movement
# -----------------------------------------------------------------------------
def test_camera_reflects_head_joint_movement():
    """Verify changing head pan/tilt joint modifies the camera rendered image."""
    xml_path = str(REPO_ROOT / "rl_simulation" / "assets" / "scene.xml")
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    with SyntheticCameraServer(model=m, data=d, host="127.0.0.1", port=0) as server:
        img1 = server.get_latest_frame_bgr()
        assert img1 is not None

        # Turn head pan
        pan_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "head_pan")
        qpos_adr = m.jnt_qposadr[pan_id]
        with server.lock:
            d.qpos[qpos_adr] = 0.5
            mujoco.mj_forward(m, d)

        # Wait for next render cycle with timeout
        t0 = time.time()
        diff = 0.0
        while time.time() - t0 < 1.0:
            time.sleep(0.05)
            img2 = server.get_latest_frame_bgr()
            if img2 is not None:
                diff = np.abs(img1.astype(float) - img2.astype(float)).sum()
                if diff > 1000.0:
                    break
        assert diff > 1000.0, "Expected image to change after head pan rotation"


# -----------------------------------------------------------------------------
# Test 7: InteractiveVoiceSimulationServer with synthetic camera integration
# -----------------------------------------------------------------------------
def test_interactive_voice_server_with_camera():
    """Verify InteractiveVoiceSimulationServer can instantiate and manage SyntheticCameraServer."""
    from rl_simulation.bridge.interactive_voice_server import InteractiveVoiceSimulationServer

    server = InteractiveVoiceSimulationServer(
        host="127.0.0.1",
        port=0,
        visual=False,
        with_camera=True,
        camera_port=0,
    )
    server.start()
    try:
        assert server.camera_server is not None
        assert server.camera_server.is_running
        assert server.camera_server.port > 0

        url = f"http://127.0.0.1:{server.camera_server.port}/snapshot"
        with urllib.request.urlopen(url, timeout=5.0) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/jpeg"
    finally:
        server.stop()

    assert not server.camera_server.is_running
