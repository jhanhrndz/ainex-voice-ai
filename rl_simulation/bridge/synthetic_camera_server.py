"""
Synthetic Camera HTTP Server for MuJoCo Digital Twin.

Provides an offscreen rendering HTTP streaming server compatible with
`RobotVision.tomar_foto()` and `cv2.VideoCapture` on endpoint:
`/stream?topic=/camera/image_raw`

Key Features:
1. Safety Isolation: Strictly whitelists loopback hosts ('127.0.0.1', 'localhost', '::1').
   Rejects any remote IP with ValueError.
2. Direct /stream and /snapshot HTTP endpoints matching physical robot camera topics.
3. Thread-safe offscreen rendering via `mujoco.Renderer` at camera 'head_cam'.
4. Full lifecycle management (start, stop, context manager).
"""

from __future__ import annotations

import http.server
import logging
import socket
import socketserver
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Optional, Set

import cv2
import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("SyntheticCameraServer")

ALLOWED_LOOPBACK_HOSTS: Set[str] = {"127.0.0.1", "localhost", "::1"}


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Threaded HTTP server to support concurrent MJPEG streams and snapshot requests."""
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, RequestHandlerClass, synthetic_camera: "SyntheticCameraServer"):
        super().__init__(server_address, RequestHandlerClass)
        self.synthetic_camera = synthetic_camera


class _CameraHTTPHandler(http.server.BaseHTTPRequestHandler):
    """HTTP request handler serving MJPEG streams and snapshot JPEGs."""

    server: _ThreadedHTTPServer

    def log_message(self, format: str, *args) -> None:
        """Suppress default stdout/stderr logging during normal operation."""
        pass

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        cam_server = self.server.synthetic_camera

        if path in ("/snapshot", "/snapshot.jpg"):
            self._handle_snapshot(cam_server)
        elif path == "/stream":
            # Check if caller explicitly requested a single frame snapshot via query or Accept header
            accept_header = self.headers.get("Accept", "")
            if query.get("snapshot") == ["1"] or ("image/jpeg" in accept_header and "multipart" not in accept_header):
                self._handle_snapshot(cam_server)
            else:
                self._handle_stream(cam_server)
        else:
            self.send_error(404, f"Path not found: {path}")

    def _handle_snapshot(self, cam_server: "SyntheticCameraServer") -> None:
        jpeg_bytes = cam_server.get_latest_jpeg()
        if jpeg_bytes is None:
            self.send_error(503, "Camera frame not available yet")
            return

        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(jpeg_bytes)))
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        try:
            self.wfile.write(jpeg_bytes)
        except (BrokenPipeError, ConnectionResetError, socket.error, OSError):
            pass

    def _handle_stream(self, cam_server: "SyntheticCameraServer") -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=--frame")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.send_header("Connection", "close")
        self.end_headers()

        target_period = 1.0 / max(1, cam_server.fps)
        try:
            while not cam_server._stop_event.is_set():
                t0 = time.perf_counter()
                jpeg_bytes = cam_server.get_latest_jpeg()
                if jpeg_bytes is not None:
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg_bytes)).encode("ascii") + b"\r\n\r\n"
                    )
                    self.wfile.write(header + jpeg_bytes + b"\r\n")
                    self.wfile.flush()

                elapsed = time.perf_counter() - t0
                to_sleep = target_period - elapsed
                if to_sleep > 0:
                    time.sleep(to_sleep)
        except (BrokenPipeError, ConnectionResetError, socket.error, OSError):
            # Normal client disconnection (e.g. cv2.VideoCapture released)
            pass


class SyntheticCameraServer:
    """
    Synthetic Camera HTTP Server for MuJoCo Digital Twin.

    Renders camera frames from the MuJoCo simulation model and serves them
    over HTTP as single JPEG snapshots or MJPEG multipart streams.
    """

    def __init__(
        self,
        model: Optional[mujoco.MjModel] = None,
        data: Optional[mujoco.MjData] = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        fps: int = 20,
        width: int = 640,
        height: int = 480,
        lock: Optional[threading.Lock] = None,
        camera_name: str = "head_cam",
        jpeg_quality: int = 85,
    ) -> None:
        if host not in ALLOWED_LOOPBACK_HOSTS:
            raise ValueError(
                f"SAFETY VIOLATION: SyntheticCameraServer only allows loopback hosts {ALLOWED_LOOPBACK_HOSTS}, got '{host}'."
            )

        self.host = host
        self.requested_port = port
        self.port = port
        self.fps = fps
        self.width = width
        self.height = height
        self.camera_name = camera_name
        self.jpeg_quality = jpeg_quality

        # Shared data lock with physics/voice simulation loop
        self.lock = lock or threading.Lock()

        # Model and data setup
        if model is None:
            scene_xml = PROJECT_ROOT / "rl_simulation" / "assets" / "scene.xml"
            ainex_xml = PROJECT_ROOT / "rl_simulation" / "assets" / "ainex.xml"
            if scene_xml.exists():
                xml_path = str(scene_xml)
            elif ainex_xml.exists():
                xml_path = str(ainex_xml)
            else:
                raise FileNotFoundError(f"Neither {scene_xml} nor {ainex_xml} found.")
            self.model = mujoco.MjModel.from_xml_path(xml_path)
        else:
            self.model = model

        if data is None:
            self.data = mujoco.MjData(self.model)
            mujoco.mj_forward(self.model, self.data)
        else:
            self.data = data

        # Verify camera exists in model
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, self.camera_name)
        if cam_id < 0:
            raise ValueError(f"Camera '{self.camera_name}' not found in MuJoCo model.")
        self.camera_id = cam_id

        # Internal state
        self._is_running = False
        self._stop_event = threading.Event()
        self._first_frame_event = threading.Event()

        self._frame_lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None

        self._httpd: Optional[_ThreadedHTTPServer] = None
        self._http_thread: Optional[threading.Thread] = None
        self._render_thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._is_running

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Return the latest rendered JPEG encoded bytes, or None if not ready."""
        with self._frame_lock:
            return self._latest_jpeg

    def get_latest_frame_bgr(self) -> Optional[np.ndarray]:
        """Return a copy of the latest rendered BGR frame array, or None if not ready."""
        with self._frame_lock:
            if self._latest_bgr is not None:
                return self._latest_bgr.copy()
            return None

    def _render_worker(self) -> None:
        """Background thread dedicated to offscreen rendering and frame encoding."""
        try:
            renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            render_data = mujoco.MjData(self.model)
        except Exception as e:
            logger.error("Failed to initialize MuJoCo Renderer: %s", e)
            return

        target_period = 1.0 / max(1, self.fps)

        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                with self.lock:
                    render_data.qpos[:] = self.data.qpos[:]
                    render_data.qvel[:] = self.data.qvel[:]
                    if self.model.nmocap > 0:
                        render_data.mocap_pos[:] = self.data.mocap_pos[:]
                        render_data.mocap_quat[:] = self.data.mocap_quat[:]
                    render_data.time = self.data.time
                    mujoco.mj_forward(self.model, render_data)

                renderer.update_scene(render_data, camera=self.camera_name)
                rgb = renderer.render()

                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                ret, jpeg = cv2.imencode(
                    ".jpg",
                    bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
                )
                if ret:
                    jpeg_bytes = jpeg.tobytes()
                    with self._frame_lock:
                        self._latest_bgr = bgr
                        self._latest_jpeg = jpeg_bytes
                        self._first_frame_event.set()
            except Exception as e:
                logger.error("Error in synthetic camera render loop: %s", e)

            elapsed = time.perf_counter() - t0
            to_sleep = target_period - elapsed
            if to_sleep > 0:
                time.sleep(to_sleep)

    def start(self) -> None:
        """Start the background rendering worker and HTTP streaming server."""
        if self._is_running:
            return

        self._stop_event.clear()
        self._first_frame_event.clear()

        # Start background rendering thread
        self._render_thread = threading.Thread(
            target=self._render_worker,
            name="SyntheticCameraRenderWorker",
            daemon=True,
        )
        self._render_thread.start()

        # Wait for the first frame to render before exposing HTTP service
        if not self._first_frame_event.wait(timeout=5.0):
            logger.warning("First camera frame took longer than 5s to render.")

        # Bind HTTP server
        self._httpd = _ThreadedHTTPServer(
            (self.host, self.requested_port),
            _CameraHTTPHandler,
            synthetic_camera=self,
        )
        self.port = self._httpd.server_address[1]

        # Start HTTP server thread
        self._http_thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="SyntheticCameraHTTPServer",
            daemon=True,
        )
        self._http_thread.start()

        self._is_running = True
        logger.info("SyntheticCameraServer running on http://%s:%d", self.host, self.port)

    def stop(self) -> None:
        """Stop HTTP server and rendering worker gracefully."""
        if not self._is_running:
            return

        self._stop_event.set()

        if self._httpd:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception as e:
                logger.warning("Error shutting down HTTP server: %s", e)
            self._httpd = None

        if self._http_thread and self._http_thread.is_alive():
            self._http_thread.join(timeout=2.0)
            self._http_thread = None

        if self._render_thread and self._render_thread.is_alive():
            self._render_thread.join(timeout=2.0)
            self._render_thread = None

        self._is_running = False
        logger.info("SyntheticCameraServer stopped.")

    def __enter__(self) -> "SyntheticCameraServer":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
