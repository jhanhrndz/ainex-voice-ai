"""
Pytest configuration for rl_simulation test suite.
Ensures repository root and voice_system/pc_client are available on sys.path.
"""
from __future__ import annotations

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
RL_SIM_DIR = TESTS_DIR.parent
PROJECT_ROOT = RL_SIM_DIR.parent

paths_to_add = [
    PROJECT_ROOT,
    PROJECT_ROOT / "rl_simulation",
    PROJECT_ROOT / "voice_system",
    PROJECT_ROOT / "voice_system" / "pc_client",
]

for p in paths_to_add:
    p_str = str(p)
    if p.exists() and p_str not in sys.path:
        sys.path.insert(0, p_str)
