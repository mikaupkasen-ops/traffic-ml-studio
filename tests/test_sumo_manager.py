"""Unit tests for simulation.sumo_manager."""

import os
from pathlib import Path
from unittest.mock import patch
import pytest

from simulation.sumo_manager import SumoManager


def test_sumo_manager_initialization():
    mgr = SumoManager()
    assert mgr.custom_sumo_home is None


def test_sumo_manager_custom_home_nonexistent():
    mgr = SumoManager(custom_sumo_home="C:/NonExistentPath/Sumo")
    # Nonexistent path should not be accepted as valid sumo_home unless it exists
    assert mgr.sumo_home is None or not str(mgr.sumo_home).startswith("C:/NonExistentPath")


def test_sumo_manager_detect_environment_structure():
    mgr = SumoManager()
    status = mgr.detect_environment(force_refresh=True)

    assert isinstance(status, dict)
    expected_keys = [
        "sumo_installed",
        "sumo_home",
        "binaries",
        "traci_available",
        "mode",
        "message",
        "install_guide",
    ]
    for k in expected_keys:
        assert k in status

    assert isinstance(status["binaries"], dict)
    for b in ["sumo", "sumo-gui", "netconvert"]:
        assert b in status["binaries"]

    assert status["mode"] in ["native_sumo", "microscopic_krauss_builtin"]


def test_sumo_manager_fallback_mode_when_missing():
    mgr = SumoManager()
    with patch.object(mgr, "find_binary", return_value=None):
        status = mgr.detect_environment(force_refresh=True)
        assert status["sumo_installed"] is False
        assert status["mode"] == "microscopic_krauss_builtin"
        assert "Krauss" in status["message"] or "built-in" in status["message"]


def test_sumo_manager_find_binary_mocked():
    mgr = SumoManager()
    with patch("shutil.which", return_value="C:/MockPath/bin/sumo.exe"):
        bin_path = mgr.find_binary("sumo")
        assert bin_path is not None
        assert "sumo" in str(bin_path).lower()


def test_sumo_manager_installation_guide():
    mgr = SumoManager()
    guide = mgr.get_installation_guide()
    assert isinstance(guide, str)
    assert "winget install Eclipse.SUMO" in guide
    assert "SUMO_HOME" in guide
