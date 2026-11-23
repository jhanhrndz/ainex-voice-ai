import importlib
import os
import sys
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PC_CLIENT_DIR = REPO_ROOT / "voice_system" / "pc_client"
if str(PC_CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(PC_CLIENT_DIR))


def _clean_env(monkeypatch):
    monkeypatch.delenv("ROBOT_BACKEND", raising=False)
    monkeypatch.delenv("ROBOT_IP", raising=False)
    monkeypatch.delenv("ROBOT_PORT", raising=False)


def test_default_backend_selection_defaults_to_physical(monkeypatch):
    _clean_env(monkeypatch)
    import config.settings as settings
    importlib.reload(settings)

    assert settings.ROBOT_BACKEND == "physical"
    assert settings.DIR_IP == "192.168.149.1"
    assert settings.ROBOT_PORT == 9000


def test_physical_backend_with_custom_env_vars(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ROBOT_BACKEND", "physical")
    monkeypatch.setenv("ROBOT_IP", "192.168.1.50")
    monkeypatch.setenv("ROBOT_PORT", "9050")

    import config.settings as settings
    importlib.reload(settings)

    assert settings.ROBOT_BACKEND == "physical"
    assert settings.DIR_IP == "192.168.1.50"
    assert settings.ROBOT_PORT == 9050


def test_simulation_backend_forces_loopback_ip(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ROBOT_BACKEND", "simulation")

    import config.settings as settings
    importlib.reload(settings)

    assert settings.ROBOT_BACKEND == "simulation"
    assert settings.DIR_IP == "127.0.0.1"
    assert settings.ROBOT_PORT == 9000


def test_simulation_backend_ignores_robot_ip_and_forces_loopback(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ROBOT_BACKEND", "simulation")
    monkeypatch.setenv("ROBOT_IP", "192.168.149.1")

    import config.settings as settings
    importlib.reload(settings)

    assert settings.ROBOT_BACKEND == "simulation"
    assert settings.DIR_IP == "127.0.0.1"


def test_simulation_backend_with_custom_port(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ROBOT_BACKEND", "simulation")
    monkeypatch.setenv("ROBOT_PORT", "9090")

    import config.settings as settings
    importlib.reload(settings)

    assert settings.ROBOT_BACKEND == "simulation"
    assert settings.DIR_IP == "127.0.0.1"
    assert settings.ROBOT_PORT == 9090


def test_robot_client_safety_guard_blocks_remote_ip_in_simulation(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ROBOT_BACKEND", "simulation")

    import config.settings as settings
    importlib.reload(settings)

    import robot.robot_client as rc
    importlib.reload(rc)

    # Force a non-loopback IP despite simulation backend to test safety invariant
    monkeypatch.setattr(rc, "DIR_IP", "192.168.149.1")
    monkeypatch.setattr(rc, "ROBOT_BACKEND", "simulation")
    monkeypatch.setattr(settings, "DIR_IP", "192.168.149.1")
    monkeypatch.setattr(settings, "ROBOT_BACKEND", "simulation")

    with pytest.raises(RuntimeError, match=r"SAFETY ERROR: In simulation mode, DIR_IP must be 127\.0\.0\.1"):
        rc.RobotClient()


def test_simulation_backend_case_insensitive(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ROBOT_BACKEND", "SIMULATION")

    import config.settings as settings
    importlib.reload(settings)

    assert settings.ROBOT_BACKEND == "simulation"
    assert settings.DIR_IP == "127.0.0.1"


def test_robot_client_safety_guard_blocks_remote_ip_via_argument_in_simulation(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ROBOT_BACKEND", "simulation")

    import config.settings as settings
    importlib.reload(settings)

    import robot.robot_client as rc
    importlib.reload(rc)

    with pytest.raises(RuntimeError, match=r"SAFETY ERROR: In simulation mode, DIR_IP must be 127\.0\.0\.1"):
        rc.RobotClient(ip="192.168.1.100")


def test_robot_client_allows_remote_ip_in_physical_mode(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ROBOT_BACKEND", "physical")

    import config.settings as settings
    importlib.reload(settings)

    import robot.robot_client as rc
    importlib.reload(rc)

    # Mock socket.connect to prevent network timeout
    monkeypatch.setattr("socket.socket.connect", lambda self, addr: None)

    client = rc.RobotClient(ip="192.168.149.1")
    assert client.ip == "192.168.149.1"
    client.cerrar()


def test_robot_client_allows_localhost_and_127_in_simulation(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ROBOT_BACKEND", "simulation")

    import config.settings as settings
    importlib.reload(settings)

    import robot.robot_client as rc
    importlib.reload(rc)

    # Mock socket.connect to prevent network timeout or connection error during test
    monkeypatch.setattr("socket.socket.connect", lambda self, addr: None)

    client = rc.RobotClient()
    assert client is not None
    assert client.ip == "127.0.0.1"
    client.cerrar()

    client_lh = rc.RobotClient(ip="localhost")
    assert client_lh.ip == "localhost"
    client_lh.cerrar()
