"""
gwbpy.setup_env

One-time setup of the physics environment at ~/.gwbpy/dynamics-env
(pyseobnr + lalsuite on Python 3.11). The work is done by
scripts/install_env.sh, which runs on Linux or inside WSL. On Windows,
Blender runs natively, so the script is run through wsl.exe.

Supported platforms: Ubuntu, and Windows with WSL (Ubuntu). Other
platforms are untested.
"""

import os
import subprocess
import sys

from .physics import _wsl_prefix, _to_wsl_path

SCRIPT = os.path.join(os.path.dirname(__file__), "scripts", "install_env.sh")


def setup(force: bool = False) -> bool:
    """
    Create the physics environment (pyseobnr + lalsuite on Python 3.11).
    Run once from Blender's scripting tab:

        import gwbpy
        gwbpy.setup()

    Takes several minutes the first time, and Blender may look frozen
    meanwhile (Window > Toggle System Console shows the progress).
    If system libraries are missing, it prints the exact apt command to
    run once in a Linux/WSL terminal.

    Parameters
    ----------
    force : bool
        Delete and rebuild the environment even if it already works.

    Returns
    -------
    bool
        True if the environment is ready.
    """
    if not os.path.exists(SCRIPT):
        print(f"[gwbpy] ERROR: setup script not found at {SCRIPT}")
        return False

    extra = ["--force"] if force else []
    if sys.platform == "win32":
        cmd = _wsl_prefix() + ["-e", "bash", _to_wsl_path(SCRIPT), *extra]
    else:
        cmd = ["bash", SCRIPT, *extra]

    print("[gwbpy] Starting setup...")
    try:
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
    except FileNotFoundError:
        print("[gwbpy] ERROR: could not start the setup command "
              "(is WSL installed? On Windows, run 'wsl --install' in PowerShell).")
        return False

    if process.stdout:
        for line in process.stdout:
            print(f"    {line.rstrip()}")
    process.wait()

    if process.returncode == 0:
        print("[gwbpy] Setup finished. You can now call animate_binary_physical().")
        return True
    if process.returncode == 2:
        print("[gwbpy] Setup stopped: install the system packages listed above, "
              "then run gwbpy.setup() again.")
    else:
        print(f"[gwbpy] ERROR: setup failed (exit code {process.returncode}). "
              "See the output above. If there is no output at all on Windows, "
              "WSL may not be installed or set up.")
    return False
