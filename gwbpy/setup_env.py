"""
gwbpy.setup_env

Creates (or reuses) a dedicated virtual environment outside of Blender's
bundled Python, and installs the heavy gravitational-wave physics
dependencies (lalsuite, pycbc, ...) into it. Meant to be called once by
the user from Blender's scripting console:

    import gwbpy
    gwbpy.setup()

Later calls to gwbpy's animation functions will shell out to this
venv's Python for any physics computation, keeping lalsuite/pycbc
entirely out of Blender's own Python.
"""

import os
import subprocess
import sys
import shutil

# --- Configuration -----------------------------------------------------

# NOTE: hardcoded for now. Turning this into a configurable path is a
# small follow-up (just add a `venv_dir=None` param to setup() that
# falls back to this default) -- not something to solve yet.
VENV_DIR = os.path.expanduser("~/.gwbpy/gwbpyvenv")

# TODO: pin exact versions once you've settled on a tested combination,
# e.g. "lalsuite==7.26.15", "pycbc==2.11.0". Unpinned for now during
# early development.
REQUIRED_PACKAGES = [
    "lalsuite",
    "pycbc",
]


# --- Helpers -------------------------------------------------------------

def _venv_python(venv_dir: str) -> str:
    """Path to the Python executable inside a venv, cross-platform."""
    if sys.platform == "win32":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def _stream_subprocess(cmd: list[str]) -> int:
    """
    Run a command, printing its output line-by-line as it happens
    (rather than waiting for it to finish) so Blender's console shows
    live progress instead of appearing frozen. Returns the exit code.
    """
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if process.stdout:
        for line in process.stdout:
            print(f"    {line.rstrip()}")
    process.wait()
    return process.returncode


# --- Main entry point --------------------------------------------------

def setup(force: bool = False) -> bool:
    """
    Set up the gwbpy physics environment.

    Parameters
    ----------
    force : bool
        If True, delete and recreate the venv even if one already
        exists. Default False (skip setup if the venv is already
        there).

    Returns
    -------
    bool
        True if the environment is ready to use, False if something
        failed.
    """
    print("[gwbpy] Checking for existing environment...")

    if os.path.isdir(VENV_DIR) and not force:
        print(f"[gwbpy] Found existing environment at {VENV_DIR}, skipping setup.")
        print("[gwbpy] (call gwbpy.setup(force=True) to reinstall)")
        return True

    if force and os.path.isdir(VENV_DIR):
        print(f"[gwbpy] force=True, removing existing environment at {VENV_DIR}...")
        shutil.rmtree(VENV_DIR)

    # Use system Python to create the venv -- Blender's embedded Python
    # may not have the venv module available.
    system_python = shutil.which("python3") or shutil.which("python")
    if not system_python:
        print("[gwbpy] ERROR: no system Python found.")
        print("[gwbpy] Please ensure Python 3 is installed and on your PATH.")
        return False

    print(f"[gwbpy] Creating virtual environment at {VENV_DIR}...")
    os.makedirs(os.path.dirname(VENV_DIR), exist_ok=True)
    rc = _stream_subprocess([system_python, "-m", "venv", VENV_DIR])
    if rc != 0:
        print(f"[gwbpy] ERROR: failed to create venv (exit code {rc}).")
        return False

    python_path = _venv_python(VENV_DIR)
    if not os.path.exists(python_path):
        print(f"[gwbpy] ERROR: expected venv Python at {python_path} but it's not there.")
        return False

    print("[gwbpy] Upgrading pip...")
    rc = _stream_subprocess([python_path, "-m", "pip", "install", "--upgrade", "pip"])
    if rc != 0:
        print(f"[gwbpy] ERROR: pip upgrade failed (exit code {rc}).")
        return False

    print(f"[gwbpy] Installing physics dependencies: {', '.join(REQUIRED_PACKAGES)}")
    print("[gwbpy] This can take a few minutes on first run...")
    rc = _stream_subprocess([python_path, "-m", "pip", "install", *REQUIRED_PACKAGES])
    if rc != 0:
        print(f"[gwbpy] ERROR: dependency install failed (exit code {rc}).")
        print("[gwbpy] Check the output above for the specific package/error.")
        return False

    print("[gwbpy] Setup complete. Environment ready at:")
    print(f"    {VENV_DIR}")
    return True
