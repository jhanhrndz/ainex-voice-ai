"""
Unit tests for Sim-to-Real Monocular Depth Perception Bridge (ORION + ONNX).
"""
from __future__ import annotations

import numpy as np
import pytest

from rl_simulation.perception.depth_bridge import (
    DepthPerceptionBridge,
    LatestHttpFrameReader,
)


def test_invalid_backend_raises():
    with pytest.raises(ValueError):
        DepthPerceptionBridge(backend="unknown_model", lazy_load=True)


def test_floor_plane_masking_clears_empty_floor():
    """Verify an unobstructed flat floor produces clear (~1.0) sectors across all 16 bins."""
    bridge = DepthPerceptionBridge(backend="midas_orion", lazy_load=True, iir_alpha=1.0)
    h, w = 256, 256
    floor_profile = bridge._get_expected_floor_depth(h)
    depth_map = np.repeat(np.minimum(floor_profile[:, None], 2.0), w, axis=1).astype(np.float32)

    sectors = bridge.extract_16_sectors(depth_map, apply_floor_mask=True)
    assert sectors.shape == (16,)
    assert np.allclose(sectors, 1.0, atol=1e-3), f"Empty floor triggered false obstacle: {sectors}"


def test_obstacle_detection_column_ordering_and_bands():
    """Verify obstacle on the left side of image maps to high sector index (+yaw = left)."""
    bridge = DepthPerceptionBridge(backend="depth_anything_metric", lazy_load=True, iir_alpha=1.0)
    h, w = 256, 256
    depth_map = np.full((h, w), 2.0, dtype=np.float32)

    # Place close obstacle (0.40m) on LEFT side of image (cols 0..32) in lower band (rows 150..210)
    depth_map[150:210, 0:32] = 0.40

    sectors = bridge.extract_16_sectors(depth_map, apply_floor_mask=True)
    # Lower band = sectors[8:16], image left column = sector 7 (+yaw left) -> index 15
    assert sectors[15] == pytest.approx(0.20, abs=0.02)
    # Right side (sector 8) and upper band (sector 7) should remain clear
    assert sectors[8] > 0.95
    assert sectors[7] > 0.95


def test_temporal_iir_smoothing():
    """Verify ORION-style temporal IIR filter smooths gradual frame-to-frame depth changes (>0.60m)."""
    bridge = DepthPerceptionBridge(backend="midas_orion", lazy_load=True, iir_alpha=0.5)
    h, w = 128, 128
    clear_map = np.full((h, w), 2.0, dtype=np.float32)
    obs_map = np.full((h, w), 0.80, dtype=np.float32)  # 0.40 normalized (>0.60m pedestrian bypass)

    s1 = bridge.extract_16_sectors(clear_map, apply_floor_mask=False)
    assert np.allclose(s1, 1.0)

    s2 = bridge.extract_16_sectors(obs_map, apply_floor_mask=False)
    # 0.5 * 0.40 + 0.5 * 1.0 = 0.70
    assert np.allclose(s2, 0.70, atol=1e-3)

    bridge.reset()
    s3 = bridge.extract_16_sectors(obs_map, apply_floor_mask=False)
    assert np.allclose(s3, 0.40, atol=1e-3)


def test_median_filter_rejects_isolated_stride_glitch():
    """Verify 3-frame median rejects a 1-frame floor glitch while detecting a persistent obstacle."""
    bridge = DepthPerceptionBridge(backend="midas_orion", lazy_load=True, iir_alpha=1.0, median_window=3)
    h, w = 64, 64
    clear_map = np.full((h, w), 2.0, dtype=np.float32)
    glitch_map = np.full((h, w), 0.36, dtype=np.float32)

    bridge.extract_16_sectors(clear_map, apply_floor_mask=False)
    bridge.extract_16_sectors(clear_map, apply_floor_mask=False)
    # Single isolated glitch frame in LOWER band -> median([1.0, 1.0, 0.18]) == 1.0 (rejected!)
    lower_glitch_map = clear_map.copy()
    lower_glitch_map[int(h * 0.56) : int(h * 0.88), :] = 0.36
    s_glitch = bridge.extract_16_sectors(lower_glitch_map, apply_floor_mask=False)
    assert np.allclose(s_glitch[8:16], 1.0, atol=1e-3), f"1-frame lower glitch should be rejected: {s_glitch[8:16]}"

    # Persistent real obstacle on 2nd consecutive frame -> median([1.0, 0.18, 0.18]) == 0.18 (detected!)
    s_real = bridge.extract_16_sectors(lower_glitch_map, apply_floor_mask=False)
    assert np.allclose(s_real[8:16], 0.18, atol=1e-3), f"2-frame lower obstacle should be detected: {s_real[8:16]}"


def test_upper_band_fast_brake_bypass_for_sudden_pedestrian():
    """Verify a sudden close person (<0.60m) in upper frontal band bypasses 3-frame median in 1 frame."""
    bridge = DepthPerceptionBridge(backend="depth_anything_metric", lazy_load=True, iir_alpha=0.65, median_window=3)
    h, w = 64, 64
    clear_map = np.full((h, w), 2.0, dtype=np.float32)
    bridge.extract_16_sectors(clear_map, apply_floor_mask=False)
    bridge.extract_16_sectors(clear_map, apply_floor_mask=False)

    # Person's legs suddenly appear at 0.45m in upper frontal band (rows 22%..56%, center cols)
    ped_map = clear_map.copy()
    ped_map[int(h * 0.22) : int(h * 0.56), int(w * 0.30) : int(w * 0.70)] = 0.45
    s_ped = bridge.extract_16_sectors(ped_map, apply_floor_mask=False)
    assert float(np.min(s_ped[2:6]) * bridge.max_range_m) <= 0.48, (
        f"Upper-band sudden pedestrian should trigger 1-frame fast brake, got {s_ped[2:6]*2}"
    )


def test_flat_wall_foreground_occlusion_not_erased_as_floor():
    """Verify a scale-shifted flat wall (0.88m across foreground rows) is detected, not erased as floor."""
    bridge = DepthPerceptionBridge(backend="depth_anything_metric", lazy_load=True, iir_alpha=1.0)
    h, w = 224, 224
    # Simulate a featureless vertical wall filling lower foreground rows at 0.88m
    wall_map = np.full((h, w), 0.88, dtype=np.float32)
    sectors = bridge.extract_16_sectors(wall_map, apply_floor_mask=True)
    assert float(np.min(sectors) * bridge.max_range_m) < 0.65, (
        f"Flat foreground wall was erroneously masked as floor: min={np.min(sectors)*2:.2f}m"
    )


def test_direct_metric_floor_anchoring_and_vertical_wall_guard():
    """Verify direct metric backend auto-anchors to floor plane scale and preserves scale on close walls."""
    bridge = DepthPerceptionBridge(backend="depth_anything_metric", lazy_load=True, iir_alpha=1.0)
    assert bridge.spec["is_direct_metric"] is True
    h, w = 210, 280
    fp = bridge._get_expected_floor_depth(h)
    # Simulate a 5x scale-shifted raw metric floor (e.g. focal/height ratio 5.0)
    raw_floor = np.repeat((np.minimum(fp, 2.0) * 5.0)[:, None], w, axis=1).astype(np.float32)
    dm_floor = bridge.raw_to_metric_depth(raw_floor)
    # Floor anchor should recover scale ~0.20 so floor matches expected profile (~0.45m at bottom)
    assert bridge._last_floor_scale == pytest.approx(0.20, rel=0.10)
    sectors_floor = bridge.extract_16_sectors(dm_floor, apply_floor_mask=True)
    assert np.allclose(sectors_floor, 1.0, atol=1e-2)

    # Close vertical wall (constant 1.5m raw -> 0.30m real at scale 0.20, slope=1.00 <= 1.15)
    # must NOT be rescaled up to floor depth!
    raw_wall = np.full((h, w), 1.5, dtype=np.float32)
    dm_wall = bridge.raw_to_metric_depth(raw_wall)
    assert float(np.median(dm_wall)) == pytest.approx(0.30, abs=0.05)


def test_depth_anything_metric_hypersim_onnx_inference_on_synthetic_frame():
    """Smoke test true Depth-Anything-V2-Metric-Hypersim-Small ONNX inference (CUDA or CPU)."""
    bridge = DepthPerceptionBridge(backend="depth_anything_metric", lazy_load=False)
    try:
        rgb = np.full((240, 320, 3), 120, dtype=np.uint8)
        result = bridge.process_frame(rgb)

        assert result.sectors.shape == (16,)
        assert np.all(result.sectors >= 0.0)
        assert np.all(result.sectors <= 1.0)
        assert result.latency_ms < 1500.0
        assert result.backend == "depth_anything_metric"
    finally:
        bridge.close()


def test_midas_orion_onnx_inference_on_synthetic_frame():
    """Smoke test real ONNX inference with midas_orion backend (CUDA or CPU)."""
    bridge = DepthPerceptionBridge(backend="midas_orion", lazy_load=False)
    try:
        rgb = np.full((240, 320, 3), 120, dtype=np.uint8)
        result = bridge.process_frame(rgb)

        assert result.sectors.shape == (16,)
        assert np.all(result.sectors >= 0.0)
        assert np.all(result.sectors <= 1.0)
        assert result.latency_ms < 1000.0
        assert result.backend == "midas_orion"
    finally:
        bridge.close()


def test_latest_http_frame_reader_lifecycle():
    """Verify LatestHttpFrameReader starts and stops cleanly without blocking."""
    reader = LatestHttpFrameReader(host="127.0.0.1", port=19999, poll_hz=5.0, timeout_s=0.05)
    reader.start()
    frame, ts = reader.get_latest_frame()
    assert frame is None and ts == 0.0
    reader.stop()


def test_latest_http_frame_reader_mjpeg_stream_fallback():
    """Verify LatestHttpFrameReader falls back to MJPEG /stream when /snapshot returns 404."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading
    import cv2

    img_bgr = np.full((60, 80, 3), (40, 120, 200), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img_bgr)
    assert ok
    jpeg_bytes = enc.tobytes()

    class _MjpegOnlyHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/stream"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n")
                self.wfile.flush()
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _MjpegOnlyHandler)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        reader = LatestHttpFrameReader(host="127.0.0.1", port=port, poll_hz=5.0, timeout_s=0.8)
        rgb = reader.fetch_once()
        assert rgb is not None
        assert rgb.shape == (60, 80, 3)
        assert "/stream" in reader.active_endpoint
    finally:
        server.shutdown()
        server.server_close()


def test_depth_bridge_env_calibration_overrides(monkeypatch):
    """Verify DEPTH_SCALE_FACTOR, DEPTH_CAMERA_TILT_DEG, and DEPTH_FLOOR_MARGIN env vars apply cleanly."""
    import math

    monkeypatch.setenv("DEPTH_SCALE_FACTOR", "0.85")
    monkeypatch.setenv("DEPTH_CAMERA_TILT_DEG", "-24.0")
    monkeypatch.setenv("DEPTH_FLOOR_MARGIN", "0.77")
    bridge = DepthPerceptionBridge(backend="depth_anything_metric", lazy_load=True)
    assert bridge.depth_scale_factor == pytest.approx(0.85)
    assert bridge.camera_tilt_rad == pytest.approx(math.radians(-24.0))
    assert bridge.floor_margin_ratio == pytest.approx(0.77)


def test_depth_bridge_device_selection_depth_map_and_close():
    """Verify CPU device override, return_depth_map=True, active_provider reporting, and close() cleanup."""
    bridge = DepthPerceptionBridge(backend="midas_orion", device="cpu", lazy_load=False)
    try:
        assert bridge.active_provider == "CPU"
        rgb = np.full((240, 320, 3), 100, dtype=np.uint8)
        res_no_map = bridge.process_frame(rgb, return_depth_map=False)
        assert res_no_map.depth_map is None

        res_with_map = bridge.process_frame(rgb, return_depth_map=True)
        assert res_with_map.depth_map is not None
        assert res_with_map.depth_map.ndim == 2
        assert np.all(res_with_map.depth_map >= bridge.min_range_m - 1e-4)
        assert np.all(res_with_map.depth_map <= bridge.max_range_m + 1e-4)
    finally:
        bridge.close()
    assert bridge.active_provider == "UNLOADED"


def test_explore_hud_render_with_and_without_heatmap():
    """Verify render_hud_frame renders cleanly in both 640x480 and 880x480 (with depth heatmap) modes."""
    from rl_simulation.perception.explore_hud import HudTelemetry, render_hud_frame

    rgb = np.full((480, 640, 3), 90, dtype=np.uint8)
    depth_map = np.linspace(0.3, 2.0, 210 * 280, dtype=np.float32).reshape(210, 280)
    telem = HudTelemetry(
        sectors=np.full(16, 0.75, dtype=np.float32),
        state="CRUISE",
        cmd_vx=0.5,
        cmd_w=0.0,
        min_dist_m=1.50,
        latency_ms=19.2,
        floor_scale=0.17,
        provider="CUDA",
        depth_map=depth_map,
    )

    frame_no_map = render_hud_frame(rgb, telemetry=telem, show_heatmap=False, hud_fps=24.0)
    assert frame_no_map.shape == (480, 640, 3)

    frame_with_map = render_hud_frame(rgb, telemetry=telem, show_heatmap=True, hud_fps=24.0)
    assert frame_with_map.shape == (480, 880, 3)

    frame_wait = render_hud_frame(rgb, telemetry=None, show_heatmap=True, hud_fps=0.0)
    assert frame_wait.shape == (480, 880, 3)


def test_floor_anchor_immune_to_close_small_object_invasion():
    """Verify a small close object entering rows 76%..88% does not inflate scale or erase itself."""
    bridge = DepthPerceptionBridge(backend="depth_anything_metric", lazy_load=True, iir_alpha=1.0, median_window=1)
    h, w = 210, 280
    fp = bridge._get_expected_floor_depth(h)

    # Frame 1: unobstructed clean floor at 5x raw scale -> anchors to 0.20
    raw_floor = np.repeat((np.minimum(fp, 2.0) * 5.0)[:, None], w, axis=1).astype(np.float32)
    dm1 = bridge.raw_to_metric_depth(raw_floor)
    assert bridge._last_floor_scale == pytest.approx(0.20, rel=0.05)
    assert np.allclose(bridge.extract_16_sectors(dm1, apply_floor_mask=True), 1.0, atol=1e-2)

    # Frame 2: small close object at 0.35m (raw=1.75) invades center 45% of bottom strip 70%..90%
    raw_with_obj = raw_floor.copy()
    raw_with_obj[int(h * 0.70) : int(h * 0.90), int(w * 0.28) : int(w * 0.72)] = 1.75
    dm2 = bridge.raw_to_metric_depth(raw_with_obj)
    # Scale must remain anchored (~0.20), not inflated by the invading close object!
    assert bridge._last_floor_scale == pytest.approx(0.20, rel=0.08)
    sectors2 = bridge.extract_16_sectors(dm2, apply_floor_mask=True)
    # Center lower sectors (10..13) must detect the close object (< 0.45m)
    assert float(np.min(sectors2[10:14]) * bridge.max_range_m) < 0.45


def test_lower_band_p6_detects_small_thin_object():
    """Verify P6 in lower band detects a small object covering ~7.5% of a sector while empty floor stays clear."""
    bridge = DepthPerceptionBridge(backend="depth_anything_metric", lazy_load=True, iir_alpha=1.0, median_window=1)
    h, w = 200, 320
    depth_map = np.full((h, w), 2.0, dtype=np.float32)
    # Lower band is rows 56%..91% = 70 rows; column width = 40 px -> 2800 px per sector.
    # Place small 15x15 px (~8% area) object at 0.44m inside center-left lower sector
    depth_map[130:145, 130:145] = 0.44
    sectors = bridge.extract_16_sectors(depth_map, apply_floor_mask=False)
    assert float(np.min(sectors[8:16]) * bridge.max_range_m) == pytest.approx(0.44, abs=0.02)
    assert np.all(sectors[0:8] > 0.99)


def test_blindspot_micro_memory_triggers_only_on_low_vanish_from_straight_cruise():
    """Verify 0.75s blind-spot hold triggers when a low object vanishes from straight CRUISE, not after turning."""
    from rl_simulation.perception.explore_controller import ExploreSim2RealController

    ctrl = ExploreSim2RealController(require_policy=False, clear_confirm_s=0.35)
    clear = np.ones(16, dtype=np.float32)

    # 1. Straight CRUISE
    c0 = ctrl.compute_command(clear, now_s=1.0)
    assert c0.state == "CRUISE"

    # 2. Low close obstacle appears in lower center (0.48m), upper clear (2.0m)
    low_obs = np.ones(16, dtype=np.float32)
    low_obs[11:13] = 0.24  # 0.48m
    c1 = ctrl.compute_command(low_obs, now_s=1.1)
    assert c1.state == "PIVOT"

    # 3. 0.1s later, low object drops below camera edge -> jumps to LIBRE (2.0m)
    c2 = ctrl.compute_command(clear, now_s=1.2)
    assert c2.state == "PIVOT"
    # Even at +0.60s (past clear_confirm_s=0.35s), must still hold PIVOT during the 0.75s blind-spot window
    c3 = ctrl.compute_command(clear, now_s=1.80)
    assert c3.state == "PIVOT"
    # After 0.75s hold expires (1.95s) + confirm (0.35s) -> cleanly resumes CRUISE
    ctrl.compute_command(clear, now_s=2.00)
    c4 = ctrl.compute_command(clear, now_s=2.45)
    assert c4.state == "CRUISE"

    # 4. Contrast case: tall obstacle cleared after 1.0s of turning must NOT trigger blind-spot hold
    ctrl.reset()
    tall_obs = np.ones(16, dtype=np.float32)
    tall_obs[2:6] = 0.25
    tall_obs[10:14] = 0.25
    ctrl.compute_command(tall_obs, now_s=10.0)
    ctrl.compute_command(tall_obs, now_s=11.0)
    ctrl.compute_command(clear, now_s=11.1)
    assert ctrl._blindspot_hold_until_t <= 11.1
