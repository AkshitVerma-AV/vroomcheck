"""The MCP launcher picks the project's virtualenv on macOS/Linux and on Windows."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_server import launch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _venv(tmp_path, *parts):
    p = tmp_path.joinpath(".venv", *parts)
    p.parent.mkdir(parents=True)
    p.write_text("")
    return p


def test_mac_and_linux_layout(tmp_path, monkeypatch):
    mac = _venv(tmp_path, "bin", "python")
    monkeypatch.setattr(launch, "VENV_PYTHONS", (mac, tmp_path / ".venv" / "Scripts" / "python.exe"))
    assert launch.project_python() == str(mac)


def test_windows_layout(tmp_path, monkeypatch):
    win = _venv(tmp_path, "Scripts", "python.exe")
    monkeypatch.setattr(launch, "VENV_PYTHONS", (tmp_path / ".venv" / "bin" / "python", win))
    assert launch.project_python() == str(win)


def test_no_venv_falls_back_to_the_running_python(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "VENV_PYTHONS", (tmp_path / "none", tmp_path / "none.exe"))
    assert launch.project_python() == sys.executable


def test_mcp_json_uses_the_launcher_not_an_os_specific_path():
    cfg = json.loads((ROOT / ".mcp.json").read_text())["mcpServers"]["vroomcheck"]
    assert cfg["args"] == ["mcp_server/launch.py"]
    assert ".venv" not in cfg["command"]
