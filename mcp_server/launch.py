"""Start the Vroomcheck MCP server with the project's virtualenv, on macOS, Linux or Windows.

.mcp.json runs `python mcp_server/launch.py`. Any Python can start this file: it finds the project's
own interpreter (.venv/bin/python on macOS and Linux, .venv\\Scripts\\python.exe on Windows), so the
server always runs with the project's packages, and falls back to the Python that started it.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHONS = (ROOT / ".venv" / "bin" / "python", ROOT / ".venv" / "Scripts" / "python.exe")


def project_python() -> str:
    return str(next((p for p in VENV_PYTHONS if p.exists()), Path(sys.executable)))


def main() -> int:
    os.chdir(ROOT)                        # the server and .env are found from the project root
    cmd = [project_python(), "-m", "mcp_server.server", *sys.argv[1:]]
    if os.name == "nt":                   # Windows has no real exec: run it as a child that shares stdin/stdout
        return subprocess.call(cmd)
    os.execv(cmd[0], cmd)                 # macOS / Linux: become the server, so the client talks to it directly
    return 0                              # not reached


if __name__ == "__main__":
    sys.exit(main())
