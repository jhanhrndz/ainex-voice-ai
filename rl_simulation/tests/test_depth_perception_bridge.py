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
    bridge = DepthPerceptionBridge(backend="midas_orion", lazy_load=True, iir_alpha=1.0)
    h, w = 256, 256
    depth_map = np.full((h, w), 2.0, dtype=np.float32)

    # Place close obstacle (0.50m) on LEFT side of image (cols 0..32) in lower band (rows 150..210)
    depth_map[150:210, 0:32] = 0.50

    sectors = bridge.extract_16_sectors(depth_map, apply_floor_mask=True)
    # Lower band = sectors[8:16], image left column = sector 7 (+yaw left) -> index 15
    assert sectors[15] == pytest.approx(0.25, abs=0.02)
    # Right side (sector 8) and upper band (sector 7) should remain clear
    assert sectors[8] > 0.95
    assert sectors[7] > 0.95


def test_temporal_iir_smoothing():
    """Verify ORION-style temporal IIR filter smooths abrupt frame-to-frame depth jumps."""
    bridge = DepthPerceptionBridge(backend="midas_orion", lazy_load=True, iir_alpha=0.5)
    h, w = 128, 128
    clear_map = np.full((h, w), 2.0, dtype=np.float32)
    obs_map = np.full((h, w), 0.40, dtype=np.float32)

    s1 = bridge.extract_16_sectors(clear_map, apply_floor_mask=False)
    assert np.allclose(s1, 1.0)

    s2 = bridge.extract_16_sectors(obs_map, apply_floor_mask=False)
    # 0.5 * 0.20 + 0.5 * 1.0 = 0.60
    assert np.allclose(s2, 0.60, atol=1e-3)

    bridge.reset()
    s3 = bridge.extract_16_sectors(obs_map, apply_floor_mask=False)
    assert np.allclose(s3, 0.20, atol=1e-3)


def test_median_filter_rejects_isolated_stride_glitch():
    """Verify 3-frame median rejects a 1-frame floor glitch while detecting a persistent obstacle."""
    bridge = DepthPerceptionBridge(backend="midas_orion", lazy_load=True, iir_alpha=1.0, median_window=3)
    h, w = 64, 64
    clear_map = np.full((h, w), 2.0, dtype=np.float32)
    glitch_map = np.full((h, w), 0.36, dtype=np.float32)

    bridge.extract_16_sectors(clear_map, apply_floor_mask=False)
    bridge.extract_16_sectors(clear_map, apply_floor_mask=False)
    # Single isolated glitch frame -> median([1.0, 1.0, 0.18]) == 1.0 (rejected!)
    s_glitch = bridge.extract_16_sectors(glitch_map, apply_floor_mask=False)
    assert np.allclose(s_glitch, 1.0, atol=1e-3), f"1-frame glitch should be rejected: {s_glitch}"

    # Persistent real obstacle on 2nd consecutive frame -> median([1.0, 0.18, 0.18]) == 0.18 (detected!)
    s_real = bridge.extract_16_sectors(glitch_map, apply_floor_mask=False)
    assert np.allclose(s_real, 0.18, atol=1e-3), f"2-frame obstacle should be detected: {s_real}"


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


def test_midas_orion_onnx_inference_on_synthetic_frame():
    """Smoke test real ONNX CPU inference with midas_orion backend (0 VRAM)."""
    bridge = DepthPerceptionBridge(backend="midas_orion", lazy_load=False)
    rgb = np.full((240, 320, 3), 120, dtype=np.uint8)
    result = bridge.process_frame(rgb)

    assert result.sectors.shape == (16,)
    assert np.all(result.sectors >= 0.0)
    assert np.all(result.sectors <= 1.0)
    assert result.latency_ms < 1000.0
    assert result.backend == "midas_orion"


def test_latest_http_frame_reader_lifecycle():
    """Verify LatestHttpFrameReader starts and stops cleanly without blocking."""
    reader = LatestHttpFrameReader(host="127.0.0.1", port=19999, poll_hz=5.0, timeout_s=0.05)
    reader.start()
    frame, ts = reader.get_latest_frame()
    assert frame is None and ts == 0.0
    reader.stop()
