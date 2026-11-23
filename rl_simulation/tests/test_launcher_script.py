"""
Tests for Task 5: All-in-One PowerShell Launcher Script and Simulation Config.

Validates:
1. `sim_mujoco/config/simulation_backend.yaml` syntax, types, and required configuration keys.
2. `sim_mujoco/scripts/run_voice_simulation.ps1` syntax validity using PowerShell AST parser.
3. Parameter signatures, types, and default values via PowerShell command metadata.
4. Active parameter parsing invocation (-ServerOnly, -Headless, -NoCamera, -Port, -CameraPort).
5. Enforced safety environment variable ($env:ROBOT_BACKEND = "simulation"), TCP probe, and cleanup trap.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "rl_simulation" / "config" / "simulation_backend.yaml"
SCRIPT_PATH = PROJECT_ROOT / "rl_simulation" / "scripts" / "run_voice_simulation.ps1"


def test_simulation_backend_yaml_exists_and_valid():
    """Verify simulation_backend.yaml exists and contains required keys with correct types."""
    assert CONFIG_PATH.is_file(), f"Configuration file not found: {CONFIG_PATH}"

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert isinstance(config, dict), "Config file must contain a YAML dictionary"

    # Required top-level keys
    assert config.get("mode") == "simulation"
    assert config.get("tcp_host") == "127.0.0.1"
    assert config.get("tcp_port") == 9000
    assert config.get("camera_host") == "127.0.0.1"
    assert config.get("camera_port") == 8080
    assert config.get("visual_viewer") is True
    assert config.get("physics_hz") == 500

    # Ensure loopback isolation
    assert config["tcp_host"] in ("127.0.0.1", "localhost")
    assert config["camera_host"] in ("127.0.0.1", "localhost")


def test_powershell_script_exists_and_syntax_valid():
    """Verify run_voice_simulation.ps1 exists and has zero syntax errors using PowerShell AST."""
    assert SCRIPT_PATH.is_file(), f"Launcher script not found: {SCRIPT_PATH}"

    script_path_str = str(SCRIPT_PATH).replace("\\", "/")
    ps_cmd = (
        f"$errors = $null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{script_path_str}', [ref]$null, [ref]$tokens, [ref]$errors); "
        f"if ($errors.Count -gt 0) {{ "
        f"    $errors | ForEach-Object {{ Write-Error $_.Message }}; "
        f"    exit 1 "
        f"}} else {{ exit 0 }}"
    )

    res = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"PowerShell syntax validation failed:\n{res.stderr}\n{res.stdout}"


def test_powershell_script_parameter_definitions():
    """Verify run_voice_simulation.ps1 defines all required parameters and default values."""
    assert SCRIPT_PATH.is_file(), f"Launcher script not found: {SCRIPT_PATH}"

    script_path_str = str(SCRIPT_PATH).replace("\\", "/")
    ps_inspect_cmd = (
        f"Get-Command '{script_path_str}' | "
        f"Select-Object -ExpandProperty Parameters | "
        f"ConvertTo-Json -Depth 3"
    )

    res = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_inspect_cmd],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Failed to extract PowerShell parameters:\n{res.stderr}"

    params = json.loads(res.stdout)
    param_names = set(params.keys())

    # Required parameters: Headless, NoCamera, ServerOnly, Port, CameraPort
    assert "Headless" in param_names, "Missing [switch]$Headless parameter"
    assert "NoCamera" in param_names, "Missing [switch]$NoCamera parameter"
    assert "ServerOnly" in param_names, "Missing [switch]$ServerOnly parameter"
    assert "Port" in param_names, "Missing [int]$Port parameter"
    assert "CameraPort" in param_names, "Missing [int]$CameraPort parameter"

    assert params["Headless"]["ParameterType"]["Name"] == "SwitchParameter"
    assert params["NoCamera"]["ParameterType"]["Name"] == "SwitchParameter"
    assert params["ServerOnly"]["ParameterType"]["Name"] == "SwitchParameter"
    assert params["Port"]["ParameterType"]["Name"] in ("Int32", "int")
    assert params["CameraPort"]["ParameterType"]["Name"] in ("Int32", "int")


def test_powershell_script_parameter_parsing_invocation():
    """Verify PowerShell parameter binding and execution with -ServerOnly, -Headless, -Port."""
    assert SCRIPT_PATH.is_file(), f"Launcher script not found: {SCRIPT_PATH}"

    res = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(SCRIPT_PATH),
            "-Headless",
            "-ServerOnly",
            "-NoCamera",
            "-Port",
            "9099",
            "-CameraPort",
            "8099",
            "-DryRun",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Script invocation failed:\n{res.stderr}\n{res.stdout}"
    output = res.stdout

    # Verify dry-run output contains our parsed options
    assert "ROBOT_BACKEND=simulation" in output
    assert "9099" in output
    assert "--headless" in output
    assert "Validation complete" in output


def test_powershell_script_safety_and_orchestration_patterns():
    """Verify the script enforces ROBOT_BACKEND='simulation', probes TCP, and handles cleanup."""
    assert SCRIPT_PATH.is_file(), f"Launcher script not found: {SCRIPT_PATH}"

    content = SCRIPT_PATH.read_text(encoding="utf-8")

    # Safety: backend must be set to simulation
    assert '$env:ROBOT_BACKEND = "simulation"' in content or "$env:ROBOT_BACKEND = 'simulation'" in content

    # Active probe using System.Net.Sockets.TcpClient
    assert "System.Net.Sockets.TcpClient" in content

    # Clean termination / process management
    assert "Stop-Process" in content or "kill" in content.lower()
    assert "finally" in content.lower()

    # Reference to InteractiveVoiceSimulationServer / interactive_voice_server.py
    assert "interactive_voice_server.py" in content
    assert "pc_client" in content and "main.py" in content
