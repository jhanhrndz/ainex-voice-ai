"""
Pytest Suite for AiNex Digital Twin End-to-End Voice Integration (Task 6).

Validates the 6 Acceptance Criteria from the approved implementation plan:
1. Acceptance 1: Voice command execution ("saluda" -> factory greet.d6a, status=ACTION, greeting arm posture).
2. Acceptance 2: Bipedal locomotion ("adelante" -> is_walking=True, forward displacement > 0.005m, upright).
3. Acceptance 3: Custom actions ("guardia", "reverencia", "victoria" -> Level 2 Python scripts, nelson_empirical).
4. Acceptance 4: Consecutive sequences ("saluda" -> "adelante" -> "stand" on single persistent socket).
5. Acceptance 5: Emergency stop & interrupt ("adelante" -> "parar" halts within < 0.1s, upright stabilization).
6. Acceptance 6: Network isolation & safety guards (DIR_IP=127.0.0.1, 192.168.149.1 blocked on all components).

Usage:
    sim_mujoco/.venv/Scripts/python.exe -m pytest sim_mujoco/tests/test_e2e_voice_integration.py -v
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Generator

import pytest

# Ensure repository root and pc_client are in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PC_CLIENT_DIR = REPO_ROOT / "voice_system" / "pc_client"
if str(PC_CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(PC_CLIENT_DIR))

VOICE_SYSTEM_DIR = REPO_ROOT / "voice_system"
if str(VOICE_SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(VOICE_SYSTEM_DIR))

# Enforce simulation mode
os.environ["ROBOT_BACKEND"] = "simulation"

import pc_client.config.settings as settings
importlib.reload(settings)

from rl_simulation.scripts.test_voice_integration import (
    AcceptanceTester,
    CheckResult,
    format_ascii_table,
)


@pytest.fixture(scope="module")
def tester() -> AcceptanceTester:
    """Fixture providing an AcceptanceTester instance configured for headless testing."""
    os.environ["ROBOT_BACKEND"] = "simulation"
    importlib.reload(settings)
    return AcceptanceTester(visual=False, verbose=False)


def test_acceptance_1_voice_command_execution(tester: AcceptanceTester):
    """
    Acceptance 1:
    Dispatches 'saluda' (alias of factory greet), verifies server status enters
    ACTION, loads greet.d6a, reaches greeting arm posture, and verifies
    concurrent SyntheticCameraServer health.
    """
    res: CheckResult = tester.check_1_voice_command_saluda()
    assert res.passed, f"Acceptance 1 Failed: {res.details} - {res.error_message}"
    assert res.check_id == 1
    assert "greet.d6a" in res.details
    assert "cam=HTTP200" in res.details


def test_acceptance_2_bipedal_locomotion(tester: AcceptanceTester):
    """
    Acceptance 2:
    Dispatches 'adelante', verifies gait_manager.is_walking is True, physics steps
    advance forward displacement > 0.005 m, and robot remains upright
    (Z > 0.16 m, roll < 15 deg, pitch < 25 deg).
    """
    res: CheckResult = tester.check_2_bipedal_locomotion()
    assert res.passed, f"Acceptance 2 Failed: {res.details} - {res.error_message}"
    assert res.check_id == 2
    assert "dx=+" in res.metric
    assert "Z=" in res.details


def test_acceptance_3_custom_actions(tester: AcceptanceTester):
    """
    Acceptance 3:
    Dispatches 'guardia', 'reverencia', and 'victoria', verifying Level 2 dynamic
    loading of Python scripts from robot_embedded/custom_actions/ under the
    nelson_empirical calibration profile.
    """
    res: CheckResult = tester.check_3_custom_actions()
    assert res.passed, f"Acceptance 3 Failed: {res.details} - {res.error_message}"
    assert res.check_id == 3
    assert "guardia" in res.details
    assert "reverencia" in res.details
    assert "victoria" in res.details
    assert "nelson_empirical" in res.details


def test_acceptance_4_consecutive_sequences(tester: AcceptanceTester):
    """
    Acceptance 4:
    Sends consecutive commands ('saluda' -> 'adelante' -> 'stand') without socket
    reset or physics divergence on a single persistent connection.
    """
    res: CheckResult = tester.check_4_consecutive_sequences()
    assert res.passed, f"Acceptance 4 Failed: {res.details} - {res.error_message}"
    assert res.check_id == 4
    assert "Single socket maintained" in res.details


def test_acceptance_5_emergency_stop_interrupt(tester: AcceptanceTester):
    """
    Acceptance 5:
    Starts walking ('adelante'), immediately sends 'parar', verifies walking halts
    within < 0.1s, and robot stabilizes in base posture without falling.
    """
    res: CheckResult = tester.check_5_emergency_stop_interrupt()
    assert res.passed, f"Acceptance 5 Failed: {res.details} - {res.error_message}"
    assert res.check_id == 5
    assert "(<100ms)" in res.metric
    assert "settled upright" in res.details


def test_acceptance_6_network_isolation(tester: AcceptanceTester):
    """
    Acceptance 6:
    Verifies that in ROBOT_BACKEND="simulation":
    * pc_client.config.settings.DIR_IP is 127.0.0.1.
    * Attempting to pass 192.168.149.1 to RobotClient raises RuntimeError.
    * Attempting to pass 192.168.149.1 to InteractiveVoiceSimulationServer raises ValueError.
    * Attempting to pass 192.168.149.1 to SyntheticCameraServer raises ValueError.
    * Zero packets leave loopback.
    """
    res: CheckResult = tester.check_6_network_isolation()
    assert res.passed, f"Acceptance 6 Failed: {res.details} - {res.error_message}"
    assert res.check_id == 6
    assert "0 remote packets" in res.metric


def test_e2e_full_acceptance_suite_runner_and_table(tester: AcceptanceTester):
    """
    Verifies that AcceptanceTester.run_all() executes all 6 checks successfully,
    and that format_ascii_table outputs a properly structured summary report.
    """
    results = tester.run_all()
    assert len(results) == 6, f"Expected 6 acceptance results, got {len(results)}"
    assert all(r.passed for r in results), "All acceptance tests must pass"

    table_output = format_ascii_table(results)
    assert "ALL ACCEPTANCE CRITERIA VERIFIED" in table_output
    assert "6/6 Acceptance Tests PASSED (100%)" in table_output
    assert "AiNex Digital Twin Voice Integration" in table_output
