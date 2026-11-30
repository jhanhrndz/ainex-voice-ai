"""
Real-Time Monocular Depth Perception Bridge (ORION Pipeline + ONNX Depth Backends).

Converts RGB frames from AiNex's head camera (`head_cam`, FOV 75.2° x 60°, tilted
downward at ~17° via servo 24 = 430) into a 16-sector normalized obstacle distance
vector `[0.0 .. 1.0]` (2 vertical bands x 8 horizontal columns, mapped to [0, 2.0m]).

Supported ONNX backends (CPU via onnxruntime -> 0 MB GPU VRAM conflict with Whisper/Ollama):
- `depth_anything_metric`: `onnx-community/depth-anything-v2-small` (`model_quantized.onnx`),
  empirically calibrated to metric depth (corr=0.993, MAE=3.6 cm, ~5 FPS CPU).
- `midas_orion`: `Heliosoph/midas-small-onnx` (`midas_v21_small_256.onnx`), same model
  family as ORION, calibrated with fixed affine metric scale (corr=0.960, MAE=7.9 cm,
  ~14.8 FPS CPU).
"""
from __future__ import annotations

import gc
import logging
import math
import os
import sys
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("DepthPerceptionBridge")

_DLL_HANDLES = []


def _register_gpu_dll_dirs() -> None:
    """
    On Windows, ensure CUDA Toolkit (e.g. v13.0/bin/x64 for ORT-GPU 1.32+) and
    venv NVIDIA packages (cuDNN 9 / cuBLAS) are visible to onnxruntime_providers_cuda.dll.
    Safe and idempotent; silently no-ops on non-Windows or missing paths.
    """
    if os.name != "nt":
        return

    candidates = []
    # 1. Explicit CUDA_PATH and installed CUDA Toolkit versions (newest first)
    cuda_env = os.environ.get("CUDA_PATH")
    if cuda_env:
        candidates.append(os.path.join(cuda_env, "bin", "x64"))
        candidates.append(os.path.join(cuda_env, "bin"))

    cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_root.is_dir():
        for ver_dir in sorted(cuda_root.iterdir(), reverse=True):
            if ver_dir.is_dir():
                candidates.append(str(ver_dir / "bin" / "x64"))
                candidates.append(str(ver_dir / "bin"))

    # 2. Venv site-packages/nvidia/{cudnn,cublas,cuda_nvrtc,cuda_runtime}/bin
    for pkg in ("cudnn", "cublas", "cuda_nvrtc", "cuda_runtime"):
        candidates.append(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", pkg, "bin"))

    cur_path = os.environ.get("PATH", "")
    for d in candidates:
        if os.path.isdir(d):
            if hasattr(os, "add_dll_directory"):
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(d))
                except (AttributeError, OSError):
                    pass
            if d not in cur_path:
                cur_path = d + ";" + cur_path
    os.environ["PATH"] = cur_path

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Supported ONNX depth backends (CPU via onnxruntime -> 0 MB GPU VRAM conflict with Whisper/Ollama):
# - `depth_anything_metric`: Official `Depth-Anything-V2-Metric-Hypersim-Small` (true indoor metric depth
#   in direct linear meters, dynamic ONNX at 280x210, ~195 ms CPU) with geometric floor-plane anchoring
#   (compensating focal/height scale between 518x518 human cameras and Nelson's 0.34m head_cam).
# - `depth_anything_relative`: `onnx-community/depth-anything-v2-small` (relative inverse depth with fixed
#   affine metric calibration, INT8 quantized ONNX at 224x224, ~260 ms CPU).
# - `midas_orion`: `Heliosoph/midas-small-onnx` (`midas_v21_small_256.onnx`), same model family as ORION,
#   relative inverse depth with fixed affine scale (~90 ms CPU).
BACKEND_SPECS = {
    "depth_anything_metric": {
        "repo_id": "CodeChefJeff/depth2depth-vits-hypersim",
        "filename": "da2_metric_hypersim_vits.onnx",
        "input_size": (280, 210),
        "is_direct_metric": True,
        "metric_scale_nominal": 0.165,
        "default_floor_margin": 0.80,
    },
    "depth_anything_relative": {
        "repo_id": "onnx-community/depth-anything-v2-small",
        "filename": "onnx/model_quantized.onnx",
        "input_size": (224, 224),
        "is_direct_metric": False,
        "inv_scale_a": 0.474109,
        "inv_bias_b": 0.077994,
        "default_floor_margin": 0.78,
    },
    "midas_orion": {
        "repo_id": "Heliosoph/midas-small-onnx",
        "filename": "midas_v21_small_256.onnx",
        "input_size": (256, 256),
        "is_direct_metric": False,
        "inv_scale_a": 0.003185,
        "inv_bias_b": -0.028492,
        "default_floor_margin": 0.74,
    },
}


@dataclass
class DepthSectorResult:
    """Structured output of a single perception bridge cycle."""

    sectors: np.ndarray          # shape (16,), float32 in [0.0, 1.0] (1.0 = max_range_m clear)
    min_distance_m: float        # closest obstacle across all 16 sectors in meters
    latency_ms: float            # inference + post-processing latency
    backend: str
    depth_map: Optional[np.ndarray] = None  # optional metric depth map (H, W) in meters for HUD heatmap


class LatestHttpFrameReader:
    """
    ORION-style decoupled 1-frame HTTP camera reader.

    Continuously polls the robot's HTTP snapshot endpoint on a background daemon thread
    and discards stale frames so the 10 Hz control loop always consumes the freshest
    RGB observation with minimal latency (< 40 ms).
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8080,
        poll_hz: float = 20.0,
        timeout_s: float = 0.8,
        camera_topic: Optional[str] = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.poll_period = 1.0 / max(1.0, float(poll_hz))
        self.timeout_s = float(timeout_s)
        self.camera_topic = camera_topic or os.environ.get("CAMERA_TOPIC", "/camera/image_raw")
        self._urls = (
            f"http://{self.host}:{self.port}/snapshot?topic={self.camera_topic}",
            f"http://{self.host}:{self.port}/snapshot",
            f"http://{self.host}:{self.port}/snapshot.jpg",
        )
        self._stream_url = f"http://{self.host}:{self.port}/stream?topic={self.camera_topic}"
        self._active_url_idx = 0
        self.active_endpoint: str = self._urls[0]
        self._lock = threading.Lock()
        self._latest_rgb: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active_stream = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="LatestHttpFrameReader"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        stream = self._active_stream
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
            self._active_stream = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], float]:
        """Return (rgb_uint8_frame, monotonic_timestamp) or (None, 0.0)."""
        with self._lock:
            if self._latest_rgb is None:
                return None, 0.0
            return self._latest_rgb.copy(), self._latest_ts

    def _fetch_from_mjpeg_stream(self) -> Optional[np.ndarray]:
        """Fallback: extract a single JPEG frame directly from ROS web_video_server MJPEG /stream."""
        try:
            req = urllib.request.Request(
                self._stream_url,
                headers={"User-Agent": "AiNexDepthBridge/1.0", "Accept": "image/jpeg"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as stream:
                buf = b""
                deadline = time.perf_counter() + self.timeout_s
                while time.perf_counter() < deadline:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    buf += chunk
                    a = buf.find(b"\xff\xd8")
                    b = buf.find(b"\xff\xd9", a + 2) if a != -1 else -1
                    if a != -1 and b != -1:
                        arr = np.frombuffer(buf[a : b + 2], dtype=np.uint8)
                        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if bgr is not None and bgr.size > 0:
                            self.active_endpoint = self._stream_url
                            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        buf = buf[b + 2 :]
        except Exception:
            pass
        return None

    def fetch_once(self) -> Optional[np.ndarray]:
        """Synchronously fetch one RGB uint8 frame from snapshot endpoints, falling back to MJPEG /stream."""
        for offset in range(len(self._urls)):
            idx = (self._active_url_idx + offset) % len(self._urls)
            url = self._urls[idx]
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "AiNexDepthBridge/1.0"})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    if resp.status == 200:
                        raw = resp.read()
                        if len(raw) > 200:
                            arr = np.frombuffer(raw, dtype=np.uint8)
                            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if bgr is not None and bgr.size > 0:
                                self._active_url_idx = idx
                                self.active_endpoint = url
                                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            except Exception:
                continue
        return self._fetch_from_mjpeg_stream()

    def _stream_mjpeg_loop(self) -> bool:
        """
        Keep a SINGLE persistent HTTP MJPEG `/stream` connection open so ROS `web_video_server`
        on Raspberry Pi holds only 1 subscriber and never leaks CLOSE-WAIT sockets.
        Returns True if at least one valid frame was received before stream end/error.
        """
        received_any = False
        try:
            req = urllib.request.Request(
                self._stream_url,
                headers={"User-Agent": "AiNexDepthBridge/2.0", "Accept": "multipart/x-mixed-replace,image/jpeg"},
            )
            with urllib.request.urlopen(req, timeout=max(2.0, self.timeout_s)) as stream:
                self._active_stream = stream
                buf = b""
                while not self._stop_event.is_set():
                    chunk = stream.read(16384)
                    if not chunk:
                        break
                    buf += chunk
                    # Always keep only the newest complete JPEG frame inside the buffer (drop stale backlog)
                    last_jpg = None
                    while True:
                        a = buf.find(b"\xff\xd8")
                        if a == -1:
                            buf = b""
                            break
                        b = buf.find(b"\xff\xd9", a + 2)
                        if b == -1:
                            if a > 0:
                                buf = buf[a:]
                            if len(buf) > 1_500_000:
                                buf = b""
                            break
                        last_jpg = buf[a : b + 2]
                        buf = buf[b + 2 :]

                    if last_jpg is not None:
                        arr = np.frombuffer(last_jpg, dtype=np.uint8)
                        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if bgr is not None and bgr.size > 0:
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            self.active_endpoint = self._stream_url
                            received_any = True
                            with self._lock:
                                self._latest_rgb = rgb
                                self._latest_ts = time.perf_counter()
        except Exception:
            pass
        return received_any

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            # 1. Prefer persistent MJPEG stream (1 socket, 1 ROS subscriber, 20-30 FPS, zero CLOSE-WAIT leaks)
            had_stream = self._stream_mjpeg_loop()
            if self._stop_event.is_set():
                break
            if had_stream:
                # Brief backoff before reconnecting persistent MJPEG stream
                self._stop_event.wait(0.35)
                continue

            # 2. Fallback: gentle snapshot polling (<= 4 Hz) for snapshot-only servers
            t0 = time.perf_counter()
            rgb = self.fetch_once()
            if rgb is not None:
                with self._lock:
                    self._latest_rgb = rgb
                    self._latest_ts = time.perf_counter()
            elapsed = time.perf_counter() - t0
            sleep_s = max(0.25, self.poll_period) - elapsed
            if sleep_s > 0:
                self._stop_event.wait(sleep_s)

    def __enter__(self) -> "LatestHttpFrameReader":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


class DepthPerceptionBridge:
    """
    Monocular RGB -> 16-sector metric obstacle distance bridge.

    Pipeline per frame:
    1. Resize & ImageNet-normalize RGB frame -> ONNX Runtime CPU inference.
    2. Convert affine inverse-depth prediction to metric distance (meters) via fixed
       calibration (no per-frame min-max stretching).
    3. Temporal IIR smoothing (D_t = alpha * D_t + (1 - alpha) * D_{t-1}) inherited
       from ORION to suppress gait pitch jitter.
    4. Analytical flat-floor plane masking using known head_cam height (0.36m) and tilt
       (-17 deg) so empty floor does not trigger false proximity warnings.
    5. Spatial P10 distance (equivalent to ORION's P90 closeness) across 2 vertical bands
       x 8 horizontal columns -> 16 sectors in [0.0, 1.0].
    """

    def __init__(
        self,
        backend: str = "depth_anything_metric",
        max_range_m: float = 2.0,
        min_range_m: float = 0.15,
        iir_alpha: float = 0.65,
        camera_height_m: float = 0.338,
        camera_tilt_deg: float = -26.8,
        camera_fovy_deg: float = 60.0,
        floor_margin_ratio: Optional[float] = None,
        lazy_load: bool = True,
        model_path: Optional[Path] = None,
        ort_threads: int = 4,
        median_window: int = 3,
        device: Optional[str] = None,
        gpu_mem_limit_mb: int = 768,
    ) -> None:
        if backend not in BACKEND_SPECS:
            raise ValueError(f"Unsupported depth backend '{backend}'. Choose from {list(BACKEND_SPECS)}")

        self.backend = backend
        self.spec = BACKEND_SPECS[backend]
        self.max_range_m = float(max_range_m)
        self.min_range_m = float(min_range_m)
        self.iir_alpha = float(np.clip(iir_alpha, 0.05, 1.0))
        self.camera_height_m = float(camera_height_m)
        env_tilt = os.environ.get("DEPTH_CAMERA_TILT_DEG")
        eff_tilt_deg = float(env_tilt) if env_tilt not in (None, "") else float(camera_tilt_deg)
        self.camera_tilt_rad = math.radians(eff_tilt_deg)
        self.camera_fovy_rad = math.radians(float(camera_fovy_deg))
        env_margin = os.environ.get("DEPTH_FLOOR_MARGIN")
        if floor_margin_ratio is not None:
            self.floor_margin_ratio = float(floor_margin_ratio)
        elif env_margin not in (None, ""):
            self.floor_margin_ratio = float(env_margin)
        else:
            self.floor_margin_ratio = float(self.spec.get("default_floor_margin", 0.80))
        self.model_path = Path(model_path) if model_path is not None else None
        self.ort_threads = int(ort_threads)
        self.median_window = max(1, int(median_window))
        self.depth_scale_factor = float(os.environ.get("DEPTH_SCALE_FACTOR", "1.0"))
        eff_device = (device if device is not None else os.environ.get("DEPTH_DEVICE", "auto")).strip().lower()
        if eff_device not in ("auto", "cuda", "cpu"):
            eff_device = "auto"
        self.device: str = eff_device
        self._gpu_mem_limit_bytes: int = max(256, int(gpu_mem_limit_mb)) * 1024 * 1024
        self.active_provider: str = "UNLOADED"

        self._session = None
        self._input_name: str = ""
        self._prev_sectors: Optional[np.ndarray] = None
        self._sector_history: Deque[np.ndarray] = deque(maxlen=self.median_window)
        self._floor_profile_cache: dict[tuple[int, float], np.ndarray] = {}
        self._last_floor_scale: float = float(self.spec.get("metric_scale_nominal", 1.0))
        self._floor_scale_initialized: bool = False

        if not lazy_load:
            self._ensure_session()

    def reset(self) -> None:
        """Reset temporal median & IIR filter state (call at start of each episode/exploration)."""
        self._prev_sectors = None
        self._sector_history.clear()
        self._last_floor_scale = float(self.spec.get("metric_scale_nominal", 1.0))
        self._floor_scale_initialized = False

    def close(self) -> None:
        """Release ONNX Runtime session and free GPU VRAM arena cleanly."""
        if self._session is not None:
            self._session = None
            self._input_name = ""
            self.active_provider = "UNLOADED"
            gc.collect()

    def _ensure_session(self) -> None:
        if self._session is not None:
            return
        if self.device != "cpu":
            _register_gpu_dll_dirs()

        import onnxruntime as ort

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        if self.model_path is not None and self.model_path.is_file():
            onnx_file = str(self.model_path)
        else:
            from huggingface_hub import hf_hub_download

            onnx_file = hf_hub_download(
                repo_id=self.spec["repo_id"],
                filename=self.spec["filename"],
            )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, self.ort_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available = set(ort.get_available_providers())
        providers: list = []
        if self.device in ("auto", "cuda"):
            if "CUDAExecutionProvider" in available:
                providers.append(
                    (
                        "CUDAExecutionProvider",
                        {
                            "gpu_mem_limit": self._gpu_mem_limit_bytes,
                            "arena_extend_strategy": "kSameAsRequested",
                        },
                    )
                )
            if "DmlExecutionProvider" in available:
                providers.append("DmlExecutionProvider")
        providers.append("CPUExecutionProvider")

        try:
            self._session = ort.InferenceSession(
                onnx_file,
                sess_options=opts,
                providers=providers,
            )
        except Exception as exc:
            logger.warning(
                "GPU provider initialization failed for '%s' (%s); falling back to CPUExecutionProvider.",
                self.backend,
                exc,
            )
            self._session = ort.InferenceSession(
                onnx_file,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

        active = self._session.get_providers()
        primary = active[0] if active else "CPUExecutionProvider"
        if primary == "CUDAExecutionProvider":
            self.active_provider = "CUDA"
        elif primary == "DmlExecutionProvider":
            self.active_provider = "DML"
        else:
            self.active_provider = "CPU"

        self._input_name = self._session.get_inputs()[0].name
        # Warm up CUDA/cuDNN kernels once at load time so frame #1 has no autotune stall
        if self.active_provider in ("CUDA", "DML"):
            try:
                w_in, h_in = self.spec["input_size"]
                dummy = np.zeros((1, 3, h_in, w_in), dtype=np.float32)
                self._session.run(None, {self._input_name: dummy})
            except Exception:
                pass
        logger.info(
            "Loaded ONNX depth backend '%s' on %s (%s) from %s",
            self.backend,
            self.active_provider,
            primary,
            onnx_file,
        )

    def _get_expected_floor_depth(self, height: int, tilt_rad: Optional[float] = None) -> np.ndarray:
        """
        Compute expected distance (m) to an unobstructed flat floor for each image row.
        Rows pointing at or above the horizon return +inf (no floor intersection).
        """
        eff_tilt = self.camera_tilt_rad if tilt_rad is None else float(tilt_rad)
        cache_key = (height, round(eff_tilt, 4))
        cached = self._floor_profile_cache.get(cache_key)
        if cached is not None:
            return cached

        tan_half_fovy = math.tan(self.camera_fovy_rad * 0.5)
        rows = np.arange(height, dtype=np.float32)
        # Normalized vertical coordinate: +1 at top edge, -1 at bottom edge
        v_norm = 1.0 - 2.0 * (rows + 0.5) / float(height)
        pixel_pitch = eff_tilt + np.arctan(v_norm * tan_half_fovy)

        floor_dist = np.full(height, np.inf, dtype=np.float32)
        downward = pixel_pitch < -0.05
        floor_dist[downward] = self.camera_height_m / np.sin(-pixel_pitch[downward])
        self._floor_profile_cache[cache_key] = floor_dist
        return floor_dist

    def preprocess(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Resize RGB uint8 frame to model input size and normalize to NCHW float32."""
        if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got {rgb_uint8.shape}")
        w, h = self.spec["input_size"]
        resized = cv2.resize(rgb_uint8, (w, h), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    def raw_to_metric_depth(
        self,
        raw_pred: np.ndarray,
        tilt_rad: Optional[float] = None,
        update_floor_anchor: bool = True,
    ) -> np.ndarray:
        """
        Convert raw model output into metric depth (meters).

        - Direct metric backends (`is_direct_metric=True`, e.g. Depth-Anything-V2-Metric-Hypersim-Small)
          output linear distance in meters; we anchor the focal/height scale geometrically to the
          known flat-floor perspective ramp (rows 64%..88%) whenever a floor slope (`> 1.15`) is
          present, falling back to the last calibrated floor scale when facing a close vertical wall.
        - Relative inverse-depth backends (`is_direct_metric=False`, e.g. midas_orion) use a fixed
          affine inverse-depth mapping `1 / (a * raw + b)`.
        """
        raw = raw_pred.astype(np.float32)
        if bool(self.spec.get("is_direct_metric", False)):
            h = raw.shape[0]
            fp = self._get_expected_floor_depth(h, tilt_rad=tilt_rad)[:, None]
            r_top = max(0, min(h - 4, int(h * 0.64)))
            r_bot = max(r_top + 4, min(h, int(h * 0.86)))
            d_top = float(np.median(raw[r_top : r_top + 4, :]))
            d_bot = float(np.median(raw[r_bot - 4 : r_bot, :]))
            slope_ratio = d_top / max(d_bot, 1e-4)

            if slope_ratio > 1.15:
                s0 = int(h * 0.76)
                s1 = max(s0 + 1, int(h * 0.88))
                strip_fp = fp[s0:s1, :]
                valid_rows = np.isfinite(strip_fp[:, 0]) & (strip_fp[:, 0] > 0.05)
                if np.any(valid_rows):
                    strip_ratio = raw[s0:s1, :][valid_rows, :] / strip_fp[valid_rows, :]
                    # Use P72 (farther floor pixels) instead of P50 so a small close object entering
                    # the lower strip cannot inflate scale and erase itself; freeze scale when the
                    # strip has high lateral spread (P75/P25 > 1.35) and smooth clean updates via EMA.
                    p25, p72, p75 = np.percentile(strip_ratio, [25, 72, 75])
                    is_uniform_floor = (float(p75) / max(float(p25), 1e-4)) <= 1.35
                    cand_scale = float(np.clip(1.0 / max(float(p72), 1e-4), 0.08, 1.50))

                    if not self._floor_scale_initialized:
                        scale = cand_scale
                        if update_floor_anchor:
                            self._last_floor_scale = scale
                            self._floor_scale_initialized = True
                    elif is_uniform_floor:
                        scale = 0.80 * self._last_floor_scale + 0.20 * cand_scale
                        if update_floor_anchor:
                            self._last_floor_scale = scale
                    else:
                        # Small/close object or legs invading lower strip: freeze last clean floor scale
                        scale = self._last_floor_scale
                else:
                    scale = self._last_floor_scale
            else:
                # Close vertical wall filling the bottom strip: preserve last floor-anchored scale
                scale = self._last_floor_scale

            depth_m = raw * scale * self.depth_scale_factor
            return np.clip(depth_m, self.min_range_m, self.max_range_m).astype(np.float32)

        a = float(self.spec["inv_scale_a"])
        b = float(self.spec["inv_bias_b"])
        inv_z = np.maximum(a * raw + b, 1.0 / (self.max_range_m * 1.5))
        depth_m = (1.0 / inv_z) * self.depth_scale_factor
        return np.clip(depth_m, self.min_range_m, self.max_range_m).astype(np.float32)

    def estimate_depth_map(
        self,
        rgb_uint8: np.ndarray,
        tilt_rad: Optional[float] = None,
        update_floor_anchor: bool = True,
    ) -> np.ndarray:
        """Run ONNX monocular depth estimation and return metric depth map (H_out, W_out) in meters."""
        self._ensure_session()
        assert self._session is not None
        inp = self.preprocess(rgb_uint8)
        raw = self._session.run(None, {self._input_name: inp})[0]
        if raw.ndim == 4:
            raw = raw[0, 0]
        elif raw.ndim == 3:
            raw = raw[0]
        return self.raw_to_metric_depth(raw, tilt_rad=tilt_rad, update_floor_anchor=update_floor_anchor)

    def extract_16_sectors(self, depth_m: np.ndarray, apply_floor_mask: bool = True) -> np.ndarray:
        """
        Convert metric depth map (H, W) into 16 normalized obstacle clearance sectors [0, 1].

        Layout (matching AiNexNavigationEnv head_camera mode):
        - sectors[0:8]: Upper band (rows 22%..56%), 8 columns ordered right-to-left
          (matching ray angle order -38 deg .. +38 deg where +angle is robot's LEFT).
        - sectors[8:16]: Lower band (rows 56%..88%), 8 columns ordered right-to-left.
        """
        h, w = depth_m.shape[:2]
        work = np.clip(depth_m.astype(np.float32), self.min_range_m, self.max_range_m).copy()

        if apply_floor_mask:
            floor_profile = self._get_expected_floor_depth(h)[:, None]
            # Unobstructed flat floor tracks `floor_profile` within [floor_margin_ratio, 1.35].
            # When a flat/featureless vertical wall fills the close foreground (fp <= 0.90m),
            # flagging pixels > 1.35*fp prevents erasing flat walls as "floor".
            fg_wall_occluded = (
                (floor_profile <= 0.90)
                & (work > 1.35 * floor_profile)
                & (work < self.max_range_m * 0.98)
            )
            is_floor = (work >= (self.floor_margin_ratio * floor_profile)) & (~fg_wall_occluded)
            work[is_floor] = self.max_range_m
            if np.any(fg_wall_occluded):
                fp_2d = np.broadcast_to(floor_profile, work.shape)
                work[fg_wall_occluded] = np.minimum(work[fg_wall_occluded], fp_2d[fg_wall_occluded])

        y0 = int(h * 0.22)
        y1 = int(h * 0.56)
        y2 = int(h * 0.91)
        bands = (work[y0:y1, :], work[y1:y2, :])

        # Columns in image go left (+yaw) -> right (-yaw); reverse so sector 0 = right (-38 deg), sector 7 = left (+38 deg)
        col_edges = np.linspace(0, w, 9, dtype=np.int32)
        sectors = np.ones(16, dtype=np.float32)

        for band_idx, band in enumerate(bands):
            # Upper band keeps P10 (ORION); lower band uses P6 so small/thin objects (6-10% cell area)
            # are detected reliably while keeping the 20% floor margin + 3-frame median spike guard.
            pct = 10 if band_idx == 0 else 6
            for s in range(8):
                img_col_idx = 7 - s
                c0, c1 = int(col_edges[img_col_idx]), int(col_edges[img_col_idx + 1])
                patch = band[:, c0:c1]
                if patch.size == 0:
                    dist_m = self.max_range_m
                else:
                    dist_m = float(np.percentile(patch, pct))
                sectors[band_idx * 8 + s] = float(np.clip(dist_m / self.max_range_m, 0.0, 1.0))

        # 3-frame temporal median spike rejection (eliminates isolated 1-frame stride/floor glitches
        # once buffer is full while keeping fast 2-frame detection of real obstacles)
        self._sector_history.append(sectors.copy())
        if self.median_window >= 3 and len(self._sector_history) == self.median_window:
            filtered = np.median(np.stack(self._sector_history, axis=0), axis=0).astype(np.float32)
        else:
            filtered = sectors.copy()

        # Fast-brake bypass on UPPER frontal band (sectors 2..5: human legs/torso, never flat floor):
        # if a moving person steps abruptly within <0.60m, react in 1 frame without median/IIR lag.
        urgent_upper_thresh = 0.60 / self.max_range_m
        urgent_upper = np.zeros(16, dtype=bool)
        for s in range(2, 6):
            if sectors[s] < urgent_upper_thresh:
                filtered[s] = min(float(filtered[s]), float(sectors[s]))
                urgent_upper[s] = True

        # Temporal IIR smoothing (ORION anti-flicker filter)
        if self._prev_sectors is None:
            smoothed = filtered
        else:
            smoothed = self.iir_alpha * filtered + (1.0 - self.iir_alpha) * self._prev_sectors
            if np.any(urgent_upper):
                smoothed[urgent_upper] = np.minimum(smoothed[urgent_upper], sectors[urgent_upper])
        self._prev_sectors = smoothed.copy()
        return smoothed.astype(np.float32)

    def estimate_static_clearance(
        self,
        rgb_uint8: np.ndarray,
        lateral_scan: bool = True,
    ) -> float:
        """
        Stateless frontal clearance measurement (meters) for humanoid HEAD_SCAN sweeps.
        Does not mutate temporal median/IIR filter state.

        When `lateral_scan=True` (head panned +-60 deg), compensates for the torso's forward
        lean rotating into lateral roll (effective world pitch rises from -26.8 deg to -21.9 deg)
        and evaluates upper-to-mid frontal rows without strict foreground wall-occlusion clamping.
        """
        if lateral_scan:
            lat_pitch_rad = math.radians(-21.9)
            depth_m = self.estimate_depth_map(rgb_uint8, tilt_rad=lat_pitch_rad, update_floor_anchor=False)
            h, w = depth_m.shape[:2]
            work = np.clip(depth_m.astype(np.float32), self.min_range_m, self.max_range_m).copy()
            floor_profile = self._get_expected_floor_depth(h, tilt_rad=lat_pitch_rad)[:, None]
            is_floor = work >= (self.floor_margin_ratio * floor_profile)
            work[is_floor] = self.max_range_m
            # Focus on upper-mid rows (22%..68%) to read real room exits cleanly despite +-8.5 deg roll
            band = work[int(h * 0.22) : int(h * 0.68), int(w * 0.25) : int(w * 0.75)]
            if band.size == 0:
                return self.max_range_m
            return float(np.clip(np.percentile(band, 15), self.min_range_m, self.max_range_m))

        depth_m = self.estimate_depth_map(rgb_uint8, update_floor_anchor=False)
        saved_prev = None if self._prev_sectors is None else self._prev_sectors.copy()
        saved_hist = list(self._sector_history)
        try:
            self._prev_sectors = None
            self._sector_history.clear()
            sectors = self.extract_16_sectors(depth_m, apply_floor_mask=True)
            r = np.minimum(sectors[0:8], sectors[8:16]) * self.max_range_m
            return float(np.mean(r[2:6]))
        finally:
            self._prev_sectors = saved_prev
            self._sector_history.clear()
            self._sector_history.extend(saved_hist)

    def process_frame(
        self,
        rgb_uint8: np.ndarray,
        return_depth_map: bool = False,
    ) -> DepthSectorResult:
        """Full end-to-end RGB -> calibrated depth -> floor mask -> IIR -> 16 sectors."""
        t0 = time.perf_counter()
        depth_m = self.estimate_depth_map(rgb_uint8)
        sectors = self.extract_16_sectors(depth_m, apply_floor_mask=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return DepthSectorResult(
            sectors=sectors,
            min_distance_m=float(np.min(sectors) * self.max_range_m),
            latency_ms=latency_ms,
            backend=self.backend,
            depth_map=depth_m if return_depth_map else None,
        )
