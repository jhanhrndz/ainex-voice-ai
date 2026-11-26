"""
Sim-to-Real Monocular Depth Perception Bridge for AiNex (Nelson).

Combines ORION's real-time vision engineering (1-frame lag-free reader, temporal
IIR filtering, percentile spatial aggregation) with calibrated ONNX monocular
depth backends (Depth-Anything-V2-Small and MiDaS_small) to produce 16 metric
obstacle-clearance sectors directly from the head RGB camera.
"""
from rl_simulation.perception.depth_bridge import (
    DepthPerceptionBridge,
    DepthSectorResult,
    LatestHttpFrameReader,
)

__all__ = [
    "DepthPerceptionBridge",
    "DepthSectorResult",
    "LatestHttpFrameReader",
]
