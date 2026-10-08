"""
gwbpy.physics

Bridges Blender's Python to the separate physics environments. On Linux
the worker Python is called directly. On Windows, Blender runs natively
while the environments live inside WSL, so calls go through wsl.exe.

Two worker environments currently exist:
  - gwbpyvenv  : lalsuite/pycbc (strain-based waveform_worker.py)
  - pseobtest  : pyseobnr on Python 3.11 (dynamics_worker.py)
"""

import os
import re
import subprocess
import sys
import tempfile
import numpy as np

WORKER_DIR = os.path.join(os.path.dirname(__file__), "workers")
IS_WINDOWS = sys.platform == "win32"

# TODO: hardcoded for the current dev setup (WSL distro "Ubuntu", user
# "spacedork"). Make discoverable/configurable before publishing.
WSL_WAVEFORM_PYTHON = "/home/spacedork/.gwbpy/gwbpyvenv/bin/python"
WSL_DYNAMICS_PYTHON = "/home/spacedork/pseobtest/bin/python"
NATIVE_WAVEFORM_PYTHON = os.path.expanduser("~/.gwbpy/gwbpyvenv/bin/python")
NATIVE_DYNAMICS_PYTHON = os.path.expanduser("~/pseobtest/bin/python")


def _wsl_native_path(win_unc_path: str) -> str:
    """Convert \\\\wsl$\\Ubuntu\\home\\... into /home/... (WSL's view)."""
    match = re.match(r"^\\\\wsl\$\\[^\\]+\\(.*)$", win_unc_path)
    if not match:
        raise RuntimeError(f"Could not convert to WSL-native path: {win_unc_path}")
    return "/" + match.group(1).replace("\\", "/")


def _win_path_to_wsl_mount(win_path: str) -> str:
    """Convert a plain Windows path to its /mnt/<drive> equivalent."""
    drive, rest = os.path.splitdrive(win_path)
    return f"/mnt/{drive.rstrip(':').lower()}{rest.replace(chr(92), '/')}"


def _run_worker(worker_name: str, args: list, wsl_python: str, native_python: str) -> None:
    worker_path = os.path.join(WORKER_DIR, worker_name)
    if not os.path.exists(worker_path):
        raise RuntimeError(f"Worker script not found: {worker_path}")

    if IS_WINDOWS:
        worker_path_native = _wsl_native_path(worker_path)
        translated_args = [
            _win_path_to_wsl_mount(a) if re.match(r"^[A-Za-z]:\\", a) else a
            for a in args
        ]
        cmd = ["wsl.exe", "-d", "Ubuntu", "-e", wsl_python,
               worker_path_native, *translated_args]
    else:
        if not os.path.exists(native_python):
            raise RuntimeError(f"Physics environment not found: {native_python}")
        cmd = [native_python, worker_path, *args]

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


def _load_npz(out_path: str) -> dict:
    data = np.load(out_path)
    result = {key: data[key] for key in data.files}
    data.close()  # Windows is strict about open handles before tempdir cleanup
    return result


def generate_waveform(m1: float, m2: float, f_lower: float = 20.0,
                       approximant: str = "SEOBNRv4") -> dict:
    """Strain-based reconstruction (lalsuite/pycbc). Kept for comparison."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "waveform_result.npz")
        _run_worker(
            "waveform_worker.py",
            ["--m1", str(m1), "--m2", str(m2), "--f-lower", str(f_lower),
             "--approximant", approximant, "--out", out_path],
            WSL_WAVEFORM_PYTHON, NATIVE_WAVEFORM_PYTHON,
        )
        return _load_npz(out_path)


def generate_dynamics(m1: float, m2: float, f_lower: float = 20.0,
                       chi1: float = 0.0, chi2: float = 0.0) -> dict:
    """
    Real EOB dynamics (SEOBNRv5HM via pyseobnr): separation and orbital
    phase vs time. Returns times (s), radius_m, orbital_angle, merger_idx.
    m1, m2 in solar masses; chi1, chi2 are aligned dimensionless spins.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "dynamics_result.npz")
        _run_worker(
            "dynamics_worker.py",
            ["--m1", str(m1), "--m2", str(m2), "--f-lower", str(f_lower),
             "--chi1", str(chi1), "--chi2", str(chi2), "--out", out_path],
            WSL_DYNAMICS_PYTHON, NATIVE_DYNAMICS_PYTHON,
        )
        return _load_npz(out_path)
