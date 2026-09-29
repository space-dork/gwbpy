"""
gwbpy.physics

Bridges Blender's Python (which cannot import lalsuite/pycbc directly)
to the separate gwbpyvenv environment. On Linux, this calls the venv's
Python directly. On Windows, Blender runs natively while the venv lives
inside WSL, so calls are bridged through wsl.exe instead.
"""

import os
import re
import subprocess
import sys
import tempfile
import numpy as np

from .setup_env import VENV_DIR, _venv_python

WORKER_DIR = os.path.join(os.path.dirname(__file__), "workers")
IS_WINDOWS = sys.platform == "win32"

# TODO: hardcoded for the current dev setup (WSL distro "Ubuntu", user
# "spacedork"). Make this discoverable/configurable once things are
# stable rather than assumed.
WSL_VENV_PYTHON = "/home/spacedork/.gwbpy/gwbpyvenv/bin/python"


def _wsl_native_path(win_unc_path: str) -> str:
    """Convert \\\\wsl$\\Ubuntu\\home\\... (as Windows sees it) into
    /home/... (as WSL itself sees it)."""
    match = re.match(r"^\\\\wsl\$\\[^\\]+\\(.*)$", win_unc_path)
    if not match:
        raise RuntimeError(f"Could not convert to WSL-native path: {win_unc_path}")
    return "/" + match.group(1).replace("\\", "/")


def _win_path_to_wsl_mount(win_path: str) -> str:
    """Convert a plain Windows path (e.g. temp dir) to its /mnt/<drive>
    equivalent, so WSL can read/write files there."""
    drive, rest = os.path.splitdrive(win_path)
    return f"/mnt/{drive.rstrip(':').lower()}{rest.replace(chr(92), '/')}"


def _run_worker(worker_name: str, args: list) -> None:
    worker_path = os.path.join(WORKER_DIR, worker_name)
    if not os.path.exists(worker_path):
        raise RuntimeError(f"Worker script not found: {worker_path}")

    if IS_WINDOWS:
        worker_path_native = _wsl_native_path(worker_path)
        translated_args = [
            _win_path_to_wsl_mount(a) if re.match(r"^[A-Za-z]:\\", a) else a
            for a in args
        ]
        cmd = ["wsl.exe", "-d", "Ubuntu", "-e", WSL_VENV_PYTHON,
               worker_path_native, *translated_args]
    else:
        python_path = _venv_python(VENV_DIR)
        if not os.path.exists(python_path):
            raise RuntimeError(
                "gwbpy physics environment not found. Run gwbpy.setup() first."
            )
        cmd = [python_path, worker_path, *args]

    print(f"[gwbpy] Running physics worker: {worker_name}")
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
    if process.stdout:
        for line in process.stdout:
            print(f"    {line.rstrip()}")
    process.wait()

    if process.returncode != 0:
        raise RuntimeError(
            f"Physics worker '{worker_name}' failed (exit code {process.returncode})."
        )


def generate_waveform(m1: float, m2: float, f_lower: float = 20.0,
                       approximant: str = "SEOBNRv4") -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "waveform_result.npz")
        _run_worker(
            "waveform_worker.py",
            ["--m1", str(m1), "--m2", str(m2), "--f-lower", str(f_lower),
             "--approximant", approximant, "--out", out_path],
        )
        data = np.load(out_path)
        result = {key: data[key] for key in data.files}
        data.close()  # release the file handle before tempdir cleanup runs
                       # (Windows is stricter than Linux/Mac about this)
    return result
